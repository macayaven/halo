"""Visitor credentials and transactional persistence for Studio's private workflows."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

VISITOR_COOKIE = "piguard_visitor"
_VISITOR = ContextVar[str | None]("piguard_visitor_owner", default=None)
_CREDENTIAL = re.compile(r"[A-Za-z0-9_-]{43}")
DAY = 86400
_PROJECT_TTL = 30 * DAY
_RECORD_LIMITS = {
    "project": (80, 5000),
    "proof": (160, 10000),
    "guide": (240, 15000),
    "oauth": (30, 2000),
    "approval": (40, 2000),
}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def credential() -> str:
    return secrets.token_urlsafe(32)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def visitor_context(raw_cookie: str | None):
    return _VISITOR.set(digest(raw_cookie) if raw_cookie and _CREDENTIAL.fullmatch(raw_cookie) else None)


def finish_visitor_context(token) -> None:
    _VISITOR.reset(token)


def visitor_owner(*, required: bool = True) -> str | None:
    owner = _VISITOR.get()
    if required and owner is None:
        raise HTTPException(401, "A Studio visitor session is required.")
    return owner


def _parse_origin(raw: str) -> str:
    try:
        parts = urlsplit(raw)
        if (
            parts.scheme in {"http", "https"}
            and parts.hostname
            and not parts.username
            and parts.password is None
            and parts.path in {"", "/"}
            and not parts.query
            and not parts.fragment
            and not re.search(r"[^a-zA-Z0-9.:[\]-]", parts.netloc)
        ):
            port = parts.port
            host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
            return f"{parts.scheme}://{host}" + (
                f":{port}" if port is not None and port != {"http": 80, "https": 443}[parts.scheme] else ""
            )
    except ValueError:
        pass
    return ""


def public_origin(request: Request) -> str:
    """Canonical HTTPS origin in a deployment, loopback only for a development server."""
    configured = os.environ.get("PIGUARD_PUBLIC_ORIGIN", "").strip()
    if configured:
        origin = _parse_origin(configured)
        if origin.startswith("https://"):
            return origin
        raise HTTPException(503, "Configure PIGUARD_PUBLIC_ORIGIN as one HTTPS origin.")
    # TestClient uses a distinct non-network peer. Real clients may use a loopback listener for local development.
    local = _parse_origin(str(request.base_url))
    if request.url.hostname in {"localhost", "127.0.0.1", "::1"} or (
        request.client and request.client.host == "testclient" and request.url.hostname == "testserver"
    ):
        return local
    raise HTTPException(503, "Configure PIGUARD_PUBLIC_ORIGIN for hosted Studio.")


def browser_origins(canonical: str) -> set[str]:
    extras = {_parse_origin(item.strip()) for item in os.environ.get("PIGUARD_TRUSTED_BROWSER_ORIGINS", "").split(",")}
    return {canonical, *(item for item in extras if item.startswith("https://"))}


def origin_allowed(raw: str | None, allowed: set[str]) -> bool:
    return raw is None or bool(raw) and _parse_origin(raw) in allowed


class VisitorStore:
    """Versioned, bounded records separate from the shared electrical-verifier cache."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Create with restrictive permissions before SQLite first opens the file.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.transaction(write=True) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS studio_authority_v1 (
                    kind TEXT NOT NULL, owner TEXT NOT NULL, handle TEXT NOT NULL,
                    payload TEXT NOT NULL, expires REAL NOT NULL,
                    PRIMARY KEY (kind, owner, handle)
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS studio_authority_v1_expiry
                ON studio_authority_v1 (expires)
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS studio_authority_v1_lookup
                ON studio_authority_v1 (kind, handle)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS studio_pairing_v1 (
                    handle TEXT PRIMARY KEY, owner TEXT NOT NULL, device_hash TEXT NOT NULL,
                    pairing_expiry REAL NOT NULL, expires REAL NOT NULL, deadline REAL NOT NULL,
                    paired INTEGER NOT NULL DEFAULT 0, revision INTEGER NOT NULL DEFAULT 0, payload TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS studio_pairing_v1_owner ON studio_pairing_v1(owner)")
            db.execute("CREATE INDEX IF NOT EXISTS studio_pairing_v1_expiry ON studio_pairing_v1(expires)")

    @contextmanager
    def transaction(self, *, write: bool = False):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db
        finally:
            db.close()

    def save_project(self, owner: str, handle: str, document: dict[str, Any]) -> None:
        self.save("project", owner, handle, document, ttl=_PROJECT_TTL)

    def save(self, kind: str, owner: str, handle: str, document: dict[str, Any], *, ttl: float) -> None:
        encoded = canonical_json(document)
        if len(encoded.encode()) > 1_000_000:
            raise HTTPException(413, "Studio record exceeds the storage limit.")
        with self.transaction(write=True) as db:
            now = time.time()
            db.execute("DELETE FROM studio_authority_v1 WHERE expires <= ?", (now,))
            if self._find(db, kind, owner, handle, now) is None:
                own_limit, global_limit = _RECORD_LIMITS[kind]
                own, total = db.execute(
                    """
                    SELECT count(CASE WHEN owner = ? THEN 1 END), count(*)
                    FROM studio_authority_v1 WHERE kind = ?
                """,
                    (owner, kind),
                ).fetchone()
                if own >= own_limit or total >= global_limit:
                    raise HTTPException(429, "Studio record capacity temporarily reached.")
            db.execute(
                """
                INSERT INTO studio_authority_v1 (kind, owner, handle, payload, expires) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (kind, owner, handle) DO UPDATE SET payload=excluded.payload, expires=excluded.expires
            """,
                (kind, owner, handle, encoded, now + ttl),
            )

    @staticmethod
    def _find(db, kind: str, owner: str, handle: str, now: float):
        return db.execute(
            """
            SELECT payload FROM studio_authority_v1 WHERE kind=? AND owner=? AND handle=? AND expires>?
        """,
            (kind, owner, handle, now),
        ).fetchone()

    def read(self, kind: str, owner: str, handle: str) -> dict[str, Any] | None:
        with self.transaction() as db:
            row = self._find(db, kind, owner, handle, time.time())
            return json.loads(row["payload"]) if row else None

    def find_oauth_owner(self, handle: str) -> str | None:
        with self.transaction() as db:
            row = db.execute(
                """
                SELECT owner FROM studio_authority_v1 WHERE kind='oauth' AND handle=? AND expires>?
            """,
                (handle, time.time()),
            ).fetchone()
            return row["owner"] if row else None

    def redeem(self, kind: str, owner: str, handle: str, permits) -> dict[str, Any] | None:
        with self.transaction(write=True) as db:
            row = self._find(db, kind, owner, handle, time.time())
            if row is not None:
                value = json.loads(row["payload"])
                if permits(value):
                    db.execute(
                        "DELETE FROM studio_authority_v1 WHERE kind=? AND owner=? AND handle=?", (kind, owner, handle)
                    )
                    return value
        return None

    def decide(self, owner: str, handle: str, board: str, approved: bool) -> dict[str, Any] | None:
        with self.transaction(write=True) as db:
            row = self._find(db, "approval", owner, handle, time.time())
            if row is not None:
                grant = json.loads(row["payload"])
                if grant["board"] == board and grant["decision"] == "pending":
                    grant["decision"] = "approved" if approved else "denied"
                    db.execute(
                        """
                        UPDATE studio_authority_v1 SET payload=?
                        WHERE kind='approval' AND owner=? AND handle=?
                    """,
                        (canonical_json(grant), owner, handle),
                    )
                    return grant
        return None

    def add_pairing(self, owner: str, handle: str, secret: str, entry: dict[str, Any], *, idle: float) -> None:
        with self.transaction(write=True) as db:
            now = time.time()
            db.execute("DELETE FROM studio_pairing_v1 WHERE expires <= ?", (now,))
            own, total = db.execute(
                """
                SELECT count(CASE WHEN owner=? THEN 1 END), count(*) FROM studio_pairing_v1
            """,
                (owner,),
            ).fetchone()
            if own >= 12 or total >= 300:
                raise HTTPException(429, "Pairing capacity temporarily reached.")
            db.execute(
                """
                INSERT INTO studio_pairing_v1 (handle, owner, device_hash, pairing_expiry, expires, deadline, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (handle, owner, digest(secret), now + 600, now + idle, now + 4 * 3600, canonical_json(entry)),
            )

    def revoke_pairing(self, handle: str, owner: str) -> bool:
        with self.transaction(write=True) as db:
            return bool(
                db.execute(
                    "DELETE FROM studio_pairing_v1 WHERE handle=? AND owner=?",
                    (handle, owner),
                ).rowcount
            )

    @contextmanager
    def pairing(self, handle: str, owner: str | None, secret: str | None, *, idle: float, intent: str):
        missing = HTTPException(404, "Unknown bring-up session.")
        with self.transaction(write=intent != "read" or secret is not None) as db:
            now = time.time()
            row = db.execute("SELECT * FROM studio_pairing_v1 WHERE handle=? AND expires>?", (handle, now)).fetchone()
            if row is None:
                raise missing
            is_owner = owner is not None and hmac.compare_digest(owner, row["owner"])
            is_device = (
                secret is not None
                and _CREDENTIAL.fullmatch(secret)
                and (row["paired"] or row["pairing_expiry"] > now)
                and hmac.compare_digest(digest(secret), row["device_hash"])
            )
            if (intent == "heartbeat" and not is_device) or (intent == "rewind" and not is_owner):
                raise missing
            if not (is_device or is_owner):
                raise missing
            entry = json.loads(row["payload"])
            entry["session_revision"] = row["revision"]
            yield entry
            paired = bool(row["paired"] or is_device)
            expires = min(now + idle, row["deadline"]) if intent == "heartbeat" else row["expires"]
            revision = entry["session_revision"]
            if paired != row["paired"] or intent != "read":
                entry["session_revision"] = revision
                db.execute(
                    """
                    UPDATE studio_pairing_v1 SET paired=?, expires=?, revision=?, payload=? WHERE handle=?
                """,
                    (int(paired), expires, revision, canonical_json(entry), handle),
                )


@lru_cache(maxsize=8)
def _load_store(path: str) -> VisitorStore:
    return VisitorStore(path)


def visitor_store() -> VisitorStore:
    path = os.environ.get("PIGUARD_VISITOR_DB_PATH") or str(
        Path(__file__).parent / "data" / "visitor_authority.sqlite"
    )
    return _load_store(path)
