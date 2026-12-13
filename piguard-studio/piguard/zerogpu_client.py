"""Authenticated named Gradio requests for PiGuard's two private ZeroGPU Spaces."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

_SPACE_HOSTS = {
    "macayaven/piguard-architect-pro-review": "macayaven-piguard-architect-pro-review.hf.space",
    "macayaven/piguard-controller-pro-review": "macayaven-piguard-controller-pro-review.hf.space",
}
_QUOTA_HOST = "huggingface.co"
_QUOTA_PATH = "/api/spaces/zero-gpu/quota"
_DAILY_SECONDS = 2400
_RESERVATION_SECONDS = 120
_BUFFER_SECONDS = 120
_WINDOW_SECONDS = 24 * 60 * 60
_MAX_BYTES = 2_000_000
_USER_AGENT = "piguard-studio/1.0"
_QUOTA_RETRY_BACKOFFS = (1.0, 2.0)
_MAX_RETRY_AFTER_S = 3.0
_sleep = time.sleep


class ZeroGPUQuotaError(ValueError):
    """The available included quota could not cover another GPU request."""


class ZeroGPURateLimitError(ValueError):
    """Upstream rate-limited the request before GPU allocation succeeded."""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def _safe_path(path: str) -> str:
    clean = path.split("?", 1)[0]
    return re.sub(r"^(/gradio_api/call/[a-zA-Z0-9_-]+)/[^/]+$", r"\1/<id>", clean)


def _header_value(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    val = headers.get(name)
    if not isinstance(val, str):
        return None
    sanitized = re.sub(r"[^A-Za-z0-9.,;= _-]", "", val)[:64].strip()
    return sanitized or None


def _retry_after_seconds(response: Any) -> float | None:
    val = _header_value(response, "Retry-After")
    if not val or not re.fullmatch(r"\d+(?:\.\d+)?", val):
        return None
    parsed = float(val)
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return min(parsed, _MAX_RETRY_AFTER_S)


def _log_diag(event: str, **fields: Any) -> None:
    parts = [f"{k}={v}" for k, v in fields.items() if v is not None]
    line = f"[zerogpu] {event}" + (f" {' '.join(parts)}" if parts else "")
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except OSError:
        pass


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("The private ZeroGPU request timed out.")
    return remaining


def _target(space_id: str, token: str, timeout_s: float) -> tuple[str, float]:
    host = _SPACE_HOSTS.get(space_id)
    if host is None:
        raise ValueError("The ZeroGPU Space is outside the private PiGuard allowlist.")
    if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+", token):
        raise ValueError("The private ZeroGPU request requires Hugging Face authentication.")
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("The ZeroGPU request timeout is invalid.")
    return host, time.monotonic() + timeout_s


@contextmanager
def _open(host: str, path: str, token: str, deadline: float, *, data: bytes | None = None, sse: bool = False):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream" if sse else "application/json",
        "User-Agent": _USER_AGENT,
    }
    method = "GET"
    if data is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"

    # Direct TLS does not consult ambient proxies, retry, or follow redirects.
    with closing(http.client.HTTPSConnection(host, timeout=_remaining(deadline))) as conn:
        try:
            conn.connect()
            sock = conn.sock
            sock.settimeout(_remaining(deadline))
            conn.request(method, path, body=data, headers=headers)
            sock.settimeout(_remaining(deadline))
            with closing(conn.getresponse()) as response:
                if response.status == 429:
                    retry_after = _retry_after_seconds(response)
                    ratelimit = _header_value(response, "RateLimit")
                    _log_diag(
                        "http_error",
                        host=host,
                        method=method,
                        path=_safe_path(path),
                        status=429,
                        retry_after=retry_after,
                        ratelimit=ratelimit,
                    )
                    raise ZeroGPURateLimitError(
                        "Hugging Face reported a temporary upstream rate limit.",
                        retry_after=retry_after,
                    )
                if response.status != 200:
                    _log_diag(
                        "http_error",
                        host=host,
                        method=method,
                        path=_safe_path(path),
                        status=response.status,
                    )
                    raise ValueError("The authenticated Hugging Face Space request was rejected.")
                yield response, sock
        except (OSError, http.client.HTTPException):
            raise ValueError("The authenticated Hugging Face Space connection did not complete.") from None


def _chunks(response, sock, deadline: float, limit: int):
    size = 0
    while True:
        sock.settimeout(_remaining(deadline))
        chunk = response.read1(min(65536, limit - size + 1))
        if not chunk:
            return
        size += len(chunk)
        if size > limit:
            raise ValueError("The ZeroGPU response is too large.")
        yield chunk


def _decode(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Hugging Face returned invalid response data.") from None


def _read_json(host: str, path: str, token: str, deadline: float, *, data: bytes | None = None) -> dict:
    with _open(host, path, token, deadline, data=data) as (response, sock):
        value = _decode(b"".join(_chunks(response, sock, deadline, 65536)))
    if not isinstance(value, dict):
        raise ValueError("Hugging Face returned an invalid response object.")
    return value


def _included_remaining(token: str, deadline: float) -> int:
    for attempt in range(len(_QUOTA_RETRY_BACKOFFS) + 1):
        try:
            quota = _read_json(_QUOTA_HOST, _QUOTA_PATH, token, min(deadline, time.monotonic() + 10))
            break
        except ZeroGPURateLimitError as exc:
            if attempt >= len(_QUOTA_RETRY_BACKOFFS):
                raise
            delay = (
                exc.retry_after
                if (exc.retry_after is not None and exc.retry_after > 0)
                else _QUOTA_RETRY_BACKOFFS[attempt]
            )
            remaining = deadline - time.monotonic()
            if remaining <= delay + 1.0:
                raise
            _log_diag("quota_preflight_retry", attempt=attempt + 1, wait_s=round(delay, 2))
            _sleep(delay)

    base, current, extra = (quota.get(key) for key in ("base", "current", "overquotaUsed"))
    if (
        type(base) not in (int, float)
        or base != _DAILY_SECONDS
        or type(current) not in (int, float)
        or not 0 <= current <= base
        or type(extra) not in (int, float)
        or not 0 <= extra <= 1_000_000
    ):
        raise ValueError("The authenticated Hugging Face response did not confirm the included PRO allowance.")
    if extra > 0:
        _log_diag("overquota", base=int(base), current=math.floor(current), overquota=math.ceil(extra))
        raise ZeroGPUQuotaError("Hugging Face reported over-quota usage.")
    return math.floor(current)


def _ledger_path() -> Path:
    override = os.environ.get("PIGUARD_ZEROGPU_LEDGER", "").strip()
    path = Path(override).expanduser() if override else Path.home() / ".cache" / "piguard" / "zerogpu-quota.sqlite3"
    if not path.is_absolute():
        raise ValueError("The ZeroGPU ledger requires an absolute local path.")
    return path


def _reserve_gpu(token: str, deadline: float) -> None:
    try:
        path = _ledger_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        with closing(sqlite3.connect(path, timeout=min(10, _remaining(deadline)))) as ledger:
            ledger.execute("BEGIN IMMEDIATE")
            ledger.execute(
                "CREATE TABLE IF NOT EXISTS reservations(seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL)"
            )
            ledger.execute(
                "CREATE TABLE IF NOT EXISTS snapshots(at REAL NOT NULL, remaining INTEGER NOT NULL, last_reservation INTEGER NOT NULL)"
            )

            # Read the provider snapshot while holding the same database lock used for admission.
            available = _included_remaining(token, deadline)
            now = time.time()
            latest = ledger.execute("SELECT MAX(at) FROM snapshots").fetchone()[0]
            if latest is not None and latest > now:
                raise ValueError("The ZeroGPU ledger clock moved backwards.")
            cutoff = now - _WINDOW_SECONDS
            ledger.execute("DELETE FROM snapshots WHERE at <= ?", (cutoff,))
            ledger.execute("DELETE FROM reservations WHERE at <= ?", (cutoff,))

            historical = ledger.execute(
                """SELECT MIN(snapshot.remaining - ? * (
                       SELECT COUNT(*) FROM reservations WHERE seq > snapshot.last_reservation
                   )) FROM snapshots AS snapshot""",
                (_RESERVATION_SECONDS,),
            ).fetchone()[0]
            reserved, anchor = ledger.execute("SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM reservations").fetchone()
            balance = min(available, _DAILY_SECONDS - reserved * _RESERVATION_SECONDS)
            if historical is not None:
                balance = min(balance, historical)
            admitted = balance >= _RESERVATION_SECONDS + _BUFFER_SECONDS
            ledger.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (now, available, anchor))
            if admitted:
                ledger.execute("INSERT INTO reservations(at) VALUES (?)", (now,))
            ledger.commit()
    except (OSError, sqlite3.Error):
        raise ValueError("The shared ZeroGPU quota ledger is unavailable.") from None

    if not admitted:
        _log_diag(
            "ledger_rejected",
            available=available,
            reserved=reserved,
            balance=balance,
            required=_RESERVATION_SECONDS + _BUFFER_SECONDS,
        )
        raise ZeroGPUQuotaError("The included ZeroGPU allowance cannot cover another request and its safety buffer.")


def _event_lines(response, sock, deadline: float):
    pending = b""
    for chunk in _chunks(response, sock, deadline, _MAX_BYTES):
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            yield line.removesuffix(b"\r")


def _finish_call(host: str, path: str, token: str, deadline: float) -> dict:
    event = b""
    data: list[bytes] = []
    with _open(host, path, token, deadline, sse=True) as (response, sock):
        for line in _event_lines(response, sock, deadline):
            if line.startswith(b"event:"):
                event = line[6:].lstrip()
            elif line.startswith(b"data:"):
                data.append(line[5:].lstrip())
            elif not line:
                if event == b"error":
                    joined = b" ".join(data).lower()
                    has_quota = b"quota" in joined
                    has_auth = b"authorization" in joined or b"auth" in joined
                    has_rate = b"rate" in joined or b"429" in joined
                    has_queue = b"queue" in joined
                    req_match = re.search(rb"(\d+)\s*s\s+requested", joined)
                    left_match = re.search(rb"(\d+)\s*s\s+left", joined)
                    _log_diag(
                        "sse_error",
                        host=host,
                        path=_safe_path(path),
                        has_quota=has_quota,
                        has_auth=has_auth,
                        has_rate=has_rate,
                        has_queue=has_queue,
                        req_s=int(req_match.group(1)) if req_match else None,
                        left_s=int(left_match.group(1)) if left_match else None,
                        bytes=len(joined),
                    )
                    if has_quota:
                        raise ZeroGPUQuotaError("Hugging Face rejected the request for insufficient ZeroGPU quota.")
                    raise ValueError("The private Hugging Face Space did not complete the request.")
                if event == b"complete":
                    value = _decode(b"\n".join(data))
                    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
                        return value[0]
                    raise ValueError("The private Hugging Face Space returned an invalid completion.")
                event, data = b"", []
    raise ValueError("The private Hugging Face Space ended without a complete response.")


def _gradio_call(host: str, operation: str, token: str, data: bytes, deadline: float) -> dict:
    path = f"/gradio_api/call/{operation}"
    event_id = _read_json(host, path, token, deadline, data=data).get("event_id")
    if not isinstance(event_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", event_id):
        raise ValueError("The private Hugging Face Space returned an invalid event identifier.")
    return _finish_call(host, f"{path}/{event_id}", token, deadline)


def list_models(space_id: str, token: str, timeout_s: float = 30) -> dict:
    """Read the authenticated, CPU-only model descriptor from a known Space."""
    host, deadline = _target(space_id, token, timeout_s)
    return _gradio_call(host, "models", token, b'{"data":[]}', deadline)


def complete_chat(space_id: str, token: str, body: dict, timeout_s: float = 240) -> dict:
    """Reserve included PRO quota, dispatch one GPU chat request, and wait for its result."""
    host, deadline = _target(space_id, token, timeout_s)
    if not isinstance(body, dict):
        raise ValueError("A ZeroGPU chat completion requires a JSON object.")
    try:
        data = json.dumps({"data": [body]}, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise ValueError("The ZeroGPU chat payload is invalid.") from None
    if len(data) > _MAX_BYTES:
        raise ValueError("The ZeroGPU chat payload is too large.")

    # Keep the reservation even if the POST outcome is ambiguous. Never retry a GPU dispatch.
    _reserve_gpu(token, deadline)
    return _gradio_call(host, "chat", token, data, deadline)
