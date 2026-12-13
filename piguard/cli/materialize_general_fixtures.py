"""Rebuild the frozen General fixtures from immutable publisher data."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

from piguard.cli.generate_open_tool_use import generate_open_tool_use_bytes

LOCK = Path(__file__).resolve().parents[1] / "configs" / "general-public-input-lock.json"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
TOOL_USE = "tool_use_100.jsonl"
OPEN_TOOL_GENERATOR = "piguard.cli.generate_open_tool_use"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def project(row: dict, keys: tuple[str, ...]) -> dict:
    return {key: row[key] for key in keys}


def ordered_subset(rows: list[dict], ids: list[int], key: str) -> list[dict]:
    by_id = {row[key]: row for row in rows}
    if len(by_id) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate identifiers for {key}")
    return [by_id[value] for value in ids]


def build(name: str, raw: bytes, entry: dict) -> bytes:
    if digest(raw) != entry["source_sha256"]:
        raise ValueError(f"Pinned upstream fingerprint mismatch for {name}")
    if name == "humaneval.jsonl":
        keys = ("task_id", "prompt", "test", "entry_point")
        rows = [project(row, keys) for row in jsonl(gzip.decompress(raw))]
    elif name == "mbpp_sanitized.jsonl":
        keys = ("task_id", "prompt", "test_imports", "test_list")
        rows = [project(row, keys) for row in ordered_subset(json.loads(raw), entry["ordered_ids"], "task_id")]
    elif name == "gsm8k_test.jsonl":
        rows = [
            {"idx": idx, **project(row, ("question", "answer")),
             "gold": row["answer"].rsplit("####", 1)[1].strip().replace(",", "")}
            for idx, row in enumerate(jsonl(raw))
        ]
    elif name == "ifeval_det.jsonl":
        keys = ("key", "prompt", "instruction_id_list", "kwargs")
        rows = [project(row, keys) for row in ordered_subset(jsonl(raw), entry["ordered_ids"], "key")]
    elif name == "mmlu_400.jsonl":
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise RuntimeError("MMLU materialization requires PyArrow") from exc
        source = parquet.read_table(io.BytesIO(raw)).to_pylist()
        rows = []
        for row_id in entry["ordered_ids"]:
            record = source[int(row_id.removeprefix("mmlu_"))]
            rows.append({"id": row_id, **project(record, ("subject", "question", "choices")),
                         "gold_letter": "ABCD"[record["answer"]]})
    else:
        raise ValueError(f"No public materializer for {name}")
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")


def get_source(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as reply:
        raw = reply.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Pinned upstream object exceeded the download limit")
    return raw


def check(name: str, contents: bytes, entry: dict) -> None:
    if digest(contents) != entry["sha256"] or len(jsonl(contents)) != entry["rows"]:
        raise ValueError(f"Frozen fixture fingerprint or row count mismatch for {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool-use-local", type=Path, help="Authorized private original. Never downloaded by this script.")
    parser.add_argument("--verify-only", action="store_true", help="Check a directory without downloading or writing fixture data.")
    args = parser.parse_args(argv)
    entries = json.loads(LOCK.read_bytes())["fixtures"]
    verified = {}
    withheld = {}
    staged = {}
    for name, entry in entries.items():
        path = args.output / name
        if args.verify_only and path.is_file():
            contents = path.read_bytes()
        elif args.verify_only:
            withheld[name] = entry.get("gap", "Verified fixture is missing from this directory")
            continue
        elif name == TOOL_USE and args.tool_use_local is not None:
            contents = args.tool_use_local.read_bytes()
        elif name == TOOL_USE and entry.get("generator") == OPEN_TOOL_GENERATOR:
            contents = generate_open_tool_use_bytes(seed=int(entry.get("generator_seed", 42)))
        elif name == TOOL_USE:
            withheld[name] = entry.get("gap", "Missing public generator or --tool-use-local path")
            continue
        else:
            contents = build(name, get_source(entry["source"]), entry)
        check(name, contents, entry)
        if not args.verify_only:
            if path.exists() and path.read_bytes() != contents:
                raise ValueError(f"Output has different existing bytes for {name}")
            staged[name] = contents
        verified[name] = entry["rows"]
    if staged:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, contents in staged.items():
        path = args.output / name
        if not path.exists():
            with path.open("xb") as output:
                output.write(contents)
    print(json.dumps({"verified": verified, "verified_items": sum(verified.values()), "withheld": withheld,
                      "status": "incomplete" if withheld else "complete"}, sort_keys=True))
    return 2 if withheld else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Fixture materialization failed: {exc}")
