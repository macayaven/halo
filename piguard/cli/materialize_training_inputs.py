#!/usr/bin/env python3
"""Recreate PiGuard's frozen local training inputs from immutable Hub snapshots."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from dataclasses import dataclass


HUB = "https://huggingface.co"
DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "configs/training-inputs.lock.json"
PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TrainingInput:
    repo: str
    revision: str
    source: str
    output: str
    rows: int
    source_sha256: str
    output_sha256: str
    ordered_sha256: str | None
    drop_null_fields: frozenset[tuple[str, ...]]
    field_orders: dict[tuple[str, ...], tuple[str, ...]]
    ensure_ascii: bool


def repo_path(value):
    if not isinstance(value, str) or not all(PART.fullmatch(part) for part in value.split("/")):
        raise ValueError("Lock paths must use safe relative path components.")
    return value


def field_path(value):
    if not isinstance(value, list) or not all(
        isinstance(part, str) and (part == "*" or PART.fullmatch(part)) for part in value
    ):
        raise ValueError("Invalid Arrow field path in lock.")
    return tuple(value)


def checked_hash(entry, key, pattern):
    value = entry.get(key)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"Invalid {key} in lock.")
    return value


def parse_lock(document):
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError("Expected a version 1 training lock.")
    entries = document.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The training lock has no inputs.")
    seen = set()
    inputs = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each training input must be an object.")
        repo = repo_path(entry.get("repo"))
        source = repo_path(entry.get("source"))
        output = repo_path(entry.get("output"))
        if len(repo.split("/")) != 2 or not output.endswith(".jsonl"):
            raise ValueError("Expected a Hub dataset ID and relative JSONL output.")
        if output.casefold() in seen:
            raise ValueError("Duplicate output in the training lock.")
        seen.add(output.casefold())

        rows = entry.get("rows")
        restoration = entry.get("restore", {})
        if type(rows) is not int or rows < 1 or not isinstance(restoration, dict):
            raise ValueError("Invalid input row count or restoration settings.")
        if not source.endswith((".jsonl", ".parquet")) or (source.endswith(".jsonl") and restoration):
            raise ValueError("Expected JSONL or Parquet with applicable restoration settings.")
        ordered = (
            checked_hash(entry, "ordered_sha256", SHA256)
            if source.endswith(".parquet") or "ordered_sha256" in entry
            else None
        )
        drop = restoration.get("drop_null_fields", [])
        orders = restoration.get("field_orders", [])
        ascii_mode = restoration.get("ensure_ascii", True)
        if not isinstance(drop, list) or not isinstance(orders, list) or type(ascii_mode) is not bool:
            raise ValueError("Invalid Arrow restoration settings.")
        field_orders = {}
        for rule in orders:
            if not isinstance(rule, dict):
                raise ValueError("Invalid Arrow field order rule.")
            path = field_path(rule.get("path"))
            keys = field_path(rule.get("keys"))
            if path in field_orders or not keys or len(set(keys)) != len(keys) or "*" in keys:
                raise ValueError("Invalid or duplicate Arrow field order rule.")
            field_orders[path] = keys
        drop_paths = frozenset(field_path(path) for path in drop)
        if any(not path or path[-1] == "*" for path in drop_paths):
            raise ValueError("Only named null fields may be removed.")
        inputs.append(TrainingInput(
            repo=repo, revision=checked_hash(entry, "revision", REVISION), source=source, output=output, rows=rows,
            source_sha256=checked_hash(entry, "source_sha256", SHA256),
            output_sha256=checked_hash(entry, "output_sha256", SHA256), ordered_sha256=ordered,
            drop_null_fields=drop_paths, field_orders=field_orders, ensure_ascii=ascii_mode,
        ))
    return inputs


def restore_row(value, drop_null_fields, field_orders, path=()):
    if isinstance(value, dict):
        result = {
            key: restore_row(item, drop_null_fields, field_orders, (*path, key))
            for key, item in value.items()
            if item is not None or (*path, key) not in drop_null_fields
        }
        order = field_orders.get(path)
        if order:
            first = {key: result.pop(key) for key in order if key in result}
            return first | result
        return result
    if isinstance(value, list):
        return [restore_row(item, drop_null_fields, field_orders, (*path, "*")) for item in value]
    return value


def canonical_line(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def download_input(item, cache):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    args = {
        "repo_id": item.repo, "repo_type": "dataset", "revision": item.revision, "filename": item.source,
        "cache_dir": cache, "endpoint": HUB,
    }

    # Native Hub auth reads the process environment or the local signed-in profile.
    # A rejected credential should not prevent a public snapshot from being read anonymously.
    try:
        return Path(hf_hub_download(**args))
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", None)
        if status not in {401, 403, 404}:
            raise
        return Path(hf_hub_download(**args, token=False))


def parquet_lines(source, item):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise RuntimeError("Install pyarrow to restore the Parquet-backed training inputs.") from None

    for batch in pq.ParquetFile(source).iter_batches(batch_size=64):
        for record in batch.to_pylist():
            row = restore_row(record, item.drop_null_fields, item.field_orders)
            yield (json.dumps(row, ensure_ascii=item.ensure_ascii, allow_nan=False) + "\n").encode()


def copy_verified(source, target, item):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item.source_sha256:
            raise ValueError(f"Source SHA-256 mismatch for {item.output}.")
        stream.seek(0)
        lines = parquet_lines(source, item) if item.source.endswith(".parquet") else stream
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        file_digest = hashlib.sha256()
        ordered_digest = hashlib.sha256()
        count = 0
        with os.fdopen(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as file:
            for line in lines:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"Expected JSON records for {item.output}.")
                    count += 1
                    if item.ordered_sha256:
                        ordered_digest.update(canonical_line(row))
                file_digest.update(line)
                file.write(line)
        if file_digest.hexdigest() != item.output_sha256:
            raise ValueError(f"Archived JSONL SHA-256 mismatch for {item.output}.")
        if count != item.rows or (item.ordered_sha256 and ordered_digest.hexdigest() != item.ordered_sha256):
            raise ValueError(f"Row count or ordered record digest mismatch for {item.output}.")


def ensure_local_destination(output):
    if not output.name:
        raise ValueError("Use a new local directory for the training inputs.")
    output = output.expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError("Choose a new output directory.")
    parent = output.parent.resolve(strict=True)
    library = Path.home() / "Library"
    cloud_roots = [library / "Mobile Documents", *(library / "CloudStorage").glob("GoogleDrive-*")]
    if any(parent.is_relative_to(path.resolve()) for path in cloud_roots):
        raise ValueError("Use local storage outside iCloud Drive and Google Drive.")
    return parent / output.name


def materialize(inputs, output):
    output = ensure_local_destination(output)
    with tempfile.TemporaryDirectory(prefix=".piguard-inputs-", dir=output.parent) as tmp:
        work = Path(tmp)
        staged = work / "inputs"
        for item in inputs:
            try:
                source = download_input(item, work / "cache")
            except Exception:
                raise RuntimeError(
                    f"Cannot download the pinned source for {item.output}. Check Hub access for this dataset."
                ) from None
            copy_verified(source, staged / PurePosixPath(item.output), item)
        # Reserve the caller's new path exclusively, after every input has passed verification.
        output.mkdir(mode=0o700)
        for folder in staged.iterdir():
            folder.rename(output / folder.name)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path, required=True, help="New local directory to use as A for training.")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK, help="Portable training lock JSON (default: next to this script).")
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    logging.disable(logging.CRITICAL)
    try:
        entries = parse_lock(json.loads(args.lock.read_bytes()))
        output = materialize(entries, args.output_dir)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Training inputs could not be materialized. {error}\n")
    except OSError:
        parser.exit(1, "Training inputs could not be materialized. Check the lock and use a new writable local directory.\n")
    except Exception:
        parser.exit(1, "Training inputs could not be materialized. Check local Python dependencies.\n")
    print(f"Verified {len(entries)} pinned training files with {sum(item.rows for item in entries):,} rows.")
    print(f"Use this directory as A in the training recipe: {output}")


if __name__ == "__main__":
    main()
