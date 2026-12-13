"""Export and secret-scrub coding agent session trajectories for Halo Competition submission."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
from pathlib import Path
from typing import Any

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}")),
    ("prefixed_key", re.compile(r"\b(?:ak|wc|ops|ghp|gho|github_pat|xoxb|xoxp|xapp)_[A-Za-z0-9_-]{10,}")),
    ("sk_token", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}")),
    ("bearer_header", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    ("tailnet_url", re.compile(r"https?://[A-Za-z0-9.-]+\.ts\.net[^\s\"'<>\\]*")),
    ("tailnet_host", re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\.ts\.net\b")),
    ("vault_reference", re.compile(r"op://[A-Za-z0-9][A-Za-z0-9 _.-]+/[^\s\"'<>`\\]*")),
    (
        "env_assignment",
        re.compile(
            r"([A-Z0-9_]*(?:API_KEY|ACCESS_KEY|SECRET_KEY|AUTH_TOKEN|TOKEN|PASSWORD)\s*=\s*)"
            r"(?!\[REDACTED_SECRET\])([^\s\"',;]{8,})"
        ),
    ),
)

_ENV_NAME_RE = re.compile(r"(?:TOKEN|KEY|SECRET|PASSWORD|PASS|CREDENTIAL)", re.IGNORECASE)


def collect_literal_secrets(env_files: list[Path], environ: dict[str, str] | None = None) -> list[str]:
    """Load candidate secret literals from env files and matching environment variables into memory."""
    literals: set[str] = set()
    for path in env_files:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            clean_val = val.strip().strip('"').strip("'")
            if len(clean_val) >= 8 and (
                _ENV_NAME_RE.search(key) or clean_val.startswith(("hf_", "sk-", "wc_", "ak_"))
            ):
                literals.add(clean_val)

    env_map = os.environ if environ is None else environ
    for key, val in env_map.items():
        if _ENV_NAME_RE.search(key) and len(val) >= 8:
            literals.add(val)

    return sorted(literals, key=len, reverse=True)


def scrub_text(text: str, literal_secrets: list[str] | None = None) -> tuple[str, int]:
    """Replace detected secret tokens, Tailnet URLs, and literal secret values with redaction markers."""
    count = 0
    cleaned = text

    for literal in literal_secrets or ():
        for needle in (literal, json.dumps(literal)[1:-1]):
            if needle and needle in cleaned:
                hits = cleaned.count(needle)
                cleaned = cleaned.replace(needle, "[REDACTED_SECRET]")
                count += hits

    for name, pattern in _SECRET_PATTERNS:
        if name == "env_assignment":
            cleaned, n = pattern.subn(r"\1[REDACTED_SECRET]", cleaned)
        else:
            cleaned, n = pattern.subn("[REDACTED_SECRET]", cleaned)
        count += n

    return cleaned, count


def audit_clean_text(text: str, literal_secrets: list[str] | None = None) -> list[str]:
    """Return any secret pattern names or literal markers still matching after redaction."""
    findings: list[str] = []
    for literal in literal_secrets or ():
        if literal in text:
            findings.append("literal_secret")
            break
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(name)
    return findings


def export_trajectories(
    *,
    sources: list[tuple[str, Path]],
    out_dir: Path,
    archive_path: Path,
    env_files: list[Path] | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Scrub, self-audit, write, and compress session transcript JSONL files."""
    if not sources:
        raise ValueError("At least one transcript source is required.")
    literals = collect_literal_secrets(env_files or [], environ=environ)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    total_redactions = 0

    for label, src_path in sources:
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing transcript source: {src_path}")
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        cleaned, redactions = scrub_text(raw, literals)
        remaining = audit_clean_text(cleaned, literals)
        if remaining:
            raise RuntimeError(f"Post-redaction audit failed for {label}: {remaining}")
        dest = out_dir / f"{label}.jsonl"
        dest.write_text(cleaned, encoding="utf-8")
        written.append(dest.name)
        total_redactions += redactions

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for name in sorted(written):
            tar.add(out_dir / name, arcname=f"trajectories/{name}")

    summary = {
        "files_exported": len(written),
        "filenames": sorted(written),
        "redactions_applied": total_redactions,
        "archive_path": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "audit_passed": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def discover_subagent_logs(conversation_dir: Path, max_logs: int = 8) -> list[tuple[str, Path]]:
    """Locate compact subagent transcript.jsonl files referenced in the main log directory."""
    brain_root = conversation_dir.parent
    main_log = conversation_dir / ".system_generated" / "logs" / "transcript.jsonl"
    if not main_log.is_file():
        return []
    text = main_log.read_text(encoding="utf-8", errors="replace")
    sub_ids = sorted(set(re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text)))
    found: list[tuple[str, Path]] = []
    for cid in sub_ids:
        if cid == conversation_dir.name:
            continue
        candidate = brain_root / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if candidate.is_file():
            found.append((f"subagent_{cid[:8]}", candidate))
        if len(found) >= max_logs:
            break
    return found


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for secret-scrubbed trajectory export."""
    p = argparse.ArgumentParser(description="Export and scrub Halo coding-agent trajectories.")
    p.add_argument("--conversation-dir", required=True, help="Path to main conversation artifact directory.")
    p.add_argument("--out-dir", required=True, help="Directory to write scrubbed JSONL transcripts.")
    p.add_argument("--archive", required=True, help="Output .tar.gz archive path.")
    p.add_argument("--env-file", action="append", default=[], help="Optional .env file whose values are redacted.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Export main and subagent transcripts after scrubbing secrets and self-auditing."""
    args = parse_args(argv)
    conv_dir = Path(args.conversation_dir)
    main_log = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
    sources: list[tuple[str, Path]] = [("main_session", main_log)]
    sources.extend(discover_subagent_logs(conv_dir))
    summary = export_trajectories(
        sources=sources,
        out_dir=Path(args.out_dir),
        archive_path=Path(args.archive),
        env_files=[Path(p) for p in args.env_file],
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
