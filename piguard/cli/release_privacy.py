"""Audit participant-added Git history and nested archives. Output contains counts only."""
import argparse
import collections
import gzip
import io
import json
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

LIMIT = 64 * 1024 * 1024
PATTERNS = {
    "workstation_path": rb"(?:/Users/|/home/)[a-zA-Z][\w.-]+/",
    "vault_reference": rb"op://[A-Za-z0-9][A-Za-z0-9 _.-]+/",
    "tailnet_address": rb"\b[a-zA-Z0-9][\w.-]*\.ts\.net\b",
    "private_ip": rb"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b",
    "email": rb"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+\b",
    "credential": rb"(?:\bhf_[A-Za-z0-9]{28,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bsk-[A-Za-z0-9_-]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)",
}


def inspect_content(name, data, *, markers=(), depth=0, remaining=None):
    """Read members in memory. An unauditable format or link blocks the release."""
    counts = collections.Counter()
    if remaining is None:
        remaining = [LIMIT]
    remaining[0] -= len(data)
    if depth > 7 or remaining[0] < 0:
        return {"inspection_limit": 1}

    def check_member_name(label):
        encoded = label.encode("utf-8", errors="replace")
        for key, pattern in PATTERNS.items():
            counts["member_name_" + key] += len(re.findall(pattern, encoded))
        counts["member_name_marker"] += sum(encoded.count(marker) for marker in markers)
        if label.startswith("/") or ".." in Path(label).parts:
            counts["private_member_name"] += 1

    def member(label, blob):
        counts.update(inspect_content(label, blob, markers=markers, depth=depth + 1, remaining=remaining))

    try:
        if data.startswith(b"PK\x03\x04"):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for spec in archive.infolist():
                    check_member_name(spec.filename)
                    if spec.is_dir():
                        continue
                    if spec.file_size > remaining[0] or len(archive.filelist) > 4096:
                        return {"inspection_limit": 1}
                    member(spec.filename, archive.read(spec))
            return +counts
        if data.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as archive:
                member(name.removesuffix(".gz"), archive.read(max(0, remaining[0]) + 1))
            return +counts
        if data[257:262] == b"ustar" or name.endswith((".tar", ".tgz")):
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                for entry in archive:
                    check_member_name(entry.name)
                    if entry.isdir():
                        continue
                    if not entry.isfile() or entry.size > remaining[0]:
                        return {"unsupported_archive_member": 1}
                    member(entry.name, archive.extractfile(entry).read())
            return +counts
        if name.endswith((".gz", ".zip", ".bz2", ".xz", ".zst", ".7z", ".rar")):
            return {"uninspected_archive": 1}
    except (OSError, EOFError, ValueError, tarfile.TarError, zipfile.BadZipFile):
        return {"malformed_archive": 1}
    for key, pattern in PATTERNS.items():
        counts[key] += len(re.findall(pattern, data))
    counts["marker"] += sum(data.count(marker) for marker in markers)
    return +counts


def audit_history(repo, base, candidate, *, markers=(), forbidden=()):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", base, candidate], check=True)
    introduced = git("rev-list", "--objects", candidate, "^" + base).decode().splitlines()
    all_ids = {row.split(" ", 1)[0] for row in git("rev-list", "--objects", candidate).decode().splitlines()}
    counts = collections.Counter()
    blobs = 0
    byte_count = 0
    for row in introduced:
        oid, _, path = row.partition(" ")
        if git("cat-file", "-t", oid).strip() != b"blob":
            continue
        data = git("cat-file", "blob", oid)
        blobs += 1
        byte_count += len(data)
        if len(data) > 10_000_000:
            counts["file_over_limit"] += 1
        if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            match = re.search(rb"^oid sha256:([a-f0-9]{64})$", data, re.M)
            if not match:
                counts["unresolved_lfs"] += 1
                continue
            obj = match[1].decode()
            folder = Path(git("rev-parse","--path-format=absolute","--git-common-dir").decode().strip())
            target = folder / "lfs/objects" / obj[:2] / obj[2:4] / obj
            if not target.is_file() or target.stat().st_size > LIMIT:
                counts["unresolved_lfs"] += 1
                continue
            data = target.read_bytes()
        counts.update(inspect_content(path, data, markers=markers))
    counts["excluded_blob_reachable"] += len(all_ids.intersection(forbidden))
    if byte_count > 100_000_000:
        counts["cumulative_size"] += 1
    return {"participant_history_blobs": blobs, "participant_bytes": byte_count, "findings": dict(+counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--exclude-object", action="append", default=[])
    args = parser.parse_args()
    result = audit_history(Path.cwd(), args.base, args.candidate, forbidden=args.exclude_object)
    print(json.dumps(result, indent=2))
    return bool(result["findings"])


if __name__ == "__main__":
    raise SystemExit(main())
