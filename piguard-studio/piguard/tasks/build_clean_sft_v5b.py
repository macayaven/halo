"""Filter and canonicalize multi-turn PiGuard SFT trajectories into a clean, zero-noise v5b corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA, _load_jsonl
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    handle_read_pinout_spec,
    handle_run_bench_test,
)

_FALLBACK_REASONING = (
    "I have reviewed the pinout specification, device bindings, and safety constraints. "
    "Let me implement the cooperative safety-compliant controller and verify it on the visible bench scenarios first."
)
_RETRY_HINT_TERMS = ("previous", "earlier error", "still failing", "failed")
_MAX_REASONING_CHARS = 12000


def _tool_calls_of(msg: dict[str, Any]) -> list[dict[str, Any]]:
    calls = msg.get("tool_calls")
    return calls if isinstance(calls, list) else []


def _extract_code_from_call(msg: dict[str, Any]) -> str | None:
    calls = _tool_calls_of(msg)
    if len(calls) != 1:
        return None
    fn = calls[0].get("function") or {}
    raw_args = fn.get("arguments", "{}")
    try:
        parsed = raw_args if isinstance(raw_args, dict) else json.loads(str(raw_args))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    code = parsed.get("code")
    return code if isinstance(code, str) and code.strip() else None


def is_clean_organic_trajectory(messages: list[dict[str, Any]]) -> bool:
    """Return True iff every assistant turn calls 1 tool cleanly with read_pinout -> 1-2 test -> 1 submit."""
    if not messages:
        return False
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not asst_msgs:
        return False
    if any(len(_tool_calls_of(m)) != 1 for m in asst_msgs):
        return False

    tool_names = [str(_tool_calls_of(m)[0].get("function", {}).get("name", "")) for m in asst_msgs]
    if not tool_names or tool_names[0] != "read_pinout_spec":
        return False
    test_count = tool_names.count("run_bench_test")
    sub_count = tool_names.count("submit_controller")
    if test_count not in (1, 2) or sub_count != 1:
        return False
    if messages[-1].get("role") != "assistant" or tool_names[-1] != "submit_controller":
        return False
    if sum(1 for m in messages if m.get("role") == "user") != 1:
        return False
    for msg in messages:
        if msg.get("role") == "tool":
            content = str(msg.get("content") or "")
            if "Error parsing JSON" in content or "Error: unknown tool" in content:
                return False
    return True


def _count_test_calls(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "assistant"
        and len(_tool_calls_of(m)) == 1
        and _tool_calls_of(m)[0].get("function", {}).get("name") == "run_bench_test"
    )


def _winning_code_and_sha(messages: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        calls = _tool_calls_of(msg)
        if len(calls) == 1 and calls[0].get("function", {}).get("name") == "submit_controller":
            code = _extract_code_from_call(msg)
            if code:
                return code, hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
    return None, None


def _select_clean_reasoning(messages: list[dict[str, Any]], winning_code: str) -> str:
    target = winning_code.strip()
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        calls = _tool_calls_of(msg)
        if len(calls) != 1 or calls[0].get("function", {}).get("name") != "run_bench_test":
            continue
        code = _extract_code_from_call(msg)
        if code is None or code.strip() != target:
            continue
        content = str(msg.get("content") or "").strip()
        lowered = content.lower()
        if len(content) >= 40 and not any(term in lowered for term in _RETRY_HINT_TERMS):
            return content[:_MAX_REASONING_CHARS]
    return _FALLBACK_REASONING


def canonicalize_winning_trajectory(
    row: dict[str, Any],
    task_row: dict[str, Any],
    wall_timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    """Convert a messy winning trajectory into a verified 7-message 3-turn canonical conversation."""
    winning_code, _ = _winning_code_and_sha(row.get("messages") or [])
    if not winning_code:
        return None

    payload = PiGuardTaskPayload.from_answer(task_row["answer"])
    pinout_obs = handle_read_pinout_spec(payload, {})
    pass_bench_obs = handle_run_bench_test(winning_code, payload, {}, evaluate_controller, wall_timeout_s)
    if "FAIL" in pass_bench_obs or "integrity_errors" in pass_bench_obs or "execution_error" in pass_bench_obs:
        return None

    reasoning = _select_clean_reasoning(row.get("messages") or [], winning_code)
    clean_messages: list[dict[str, Any]] = [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
        {"role": "user", "content": str(task_row["prompt"])},
        {
            "role": "assistant",
            "content": "Let me inspect the hardware pinout, safety limits, and visible smoke scenarios first.",
            "tool_calls": [
                {
                    "id": "call_pinout_0",
                    "type": "function",
                    "function": {"name": "read_pinout_spec", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_pinout_0",
            "name": "read_pinout_spec",
            "content": pinout_obs,
        },
        {
            "role": "assistant",
            "content": reasoning,
            "tool_calls": [
                {
                    "id": "call_test_1",
                    "type": "function",
                    "function": {"name": "run_bench_test", "arguments": json.dumps({"code": winning_code})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_test_1",
            "name": "run_bench_test",
            "content": pass_bench_obs,
        },
        {
            "role": "assistant",
            "content": "Visible bench verification passed with zero safety violations. Submitting the verified controller.",
            "tool_calls": [
                {
                    "id": "call_submit_2",
                    "type": "function",
                    "function": {"name": "submit_controller", "arguments": json.dumps({"code": winning_code})},
                }
            ],
        },
    ]
    return {
        "id": str(row["id"]),
        "tier": str(row.get("tier", payload.tier)),
        "messages": clean_messages,
        "tools": OPENAI_TOOLS_SCHEMA,
    }


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "tier": str(row["tier"]),
        "messages": row["messages"],
        "tools": row.get("tools") or OPENAI_TOOLS_SCHEMA,
    }


def build_clean_sft_v5b_dataset(
    *,
    hard_task_rows: list[dict[str, Any]],
    hard_source_batches: list[tuple[str, list[dict[str, Any]]]],
    v1_sft_rows: list[dict[str, Any]],
    v1_count: int,
    hard_test_ids: set[str],
    v1_test_ids: set[str],
    workers: int = 8,
    wall_timeout_s: float = 15.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter organic traces, canonicalize messy wins, deduplicate, audit, and mix with balanced v1."""
    task_by_id = {str(r["id"]): r for r in hard_task_rows}

    prepared_hard: list[tuple[str, dict[str, Any], bool]] = []
    source_stats: dict[str, dict[str, int]] = {}
    for src_name, rows in hard_source_batches:
        stats = {"input": len(rows), "organic": 0, "canonicalized": 0, "dropped": 0}
        to_canon: list[tuple[int, dict[str, Any]]] = []
        slot_results: list[tuple[dict[str, Any], bool] | None] = [None] * len(rows)

        for idx, row in enumerate(rows):
            if is_clean_organic_trajectory(row.get("messages") or []):
                stats["organic"] += 1
                slot_results[idx] = (_normalize_row(row), True)
            else:
                to_canon.append((idx, row))

        if to_canon:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [
                    (
                        idx,
                        pool.submit(
                            canonicalize_winning_trajectory,
                            row,
                            task_by_id[str(row["id"])],
                            wall_timeout_s,
                        ),
                    )
                    for idx, row in to_canon
                    if str(row["id"]) in task_by_id
                ]
                dropped_missing = len(to_canon) - len(futs)
                stats["dropped"] += dropped_missing
                for idx, fut in futs:
                    canon = fut.result()
                    if canon is None:
                        stats["dropped"] += 1
                    else:
                        stats["canonicalized"] += 1
                        slot_results[idx] = (_normalize_row(canon), False)

        for entry in slot_results:
            if entry is not None:
                prepared_hard.append((src_name, entry[0], entry[1]))
        source_stats[src_name] = stats

    # Deduplicate by (id, code_sha); keep up to 2 per id only if one is an organic 2-test self-correction.
    by_id_kept: dict[str, list[tuple[str, bool, dict[str, Any]]]] = defaultdict(list)
    kept_by_source: Counter[str] = Counter()
    for src_name, row, is_organic in prepared_hard:
        tid = row["id"]
        _, code_sha = _winning_code_and_sha(row["messages"])
        if not code_sha:
            continue
        existing = by_id_kept[tid]
        if any(sha == code_sha for sha, _, _ in existing):
            continue
        is_organic_2test = bool(is_organic and _count_test_calls(row["messages"]) == 2)
        if len(existing) == 0 or (len(existing) == 1 and (existing[0][1] or is_organic_2test)):
            existing.append((code_sha, is_organic_2test, row))
            kept_by_source[src_name] += 1

    hard_kept = [item[2] for items in by_id_kept.values() for item in items]

    # Sample balanced clean organic v1 trajectories.
    clean_v1 = [_normalize_row(r) for r in v1_sft_rows if is_clean_organic_trajectory(r.get("messages") or [])]
    v1_by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean_v1:
        v1_by_tier[r["tier"]].append(r)

    rng_v1 = random.Random(42)
    v1_tiers = sorted(v1_by_tier)
    v1_sampled: list[dict[str, Any]] = []
    if v1_tiers and v1_count > 0:
        per_tier = v1_count // len(v1_tiers)
        rem = v1_count % len(v1_tiers)
        for idx, tier in enumerate(v1_tiers):
            pool_rows = list(v1_by_tier[tier])
            rng_v1.shuffle(pool_rows)
            take = min(len(pool_rows), per_tier + (1 if idx < rem else 0))
            v1_sampled.extend(pool_rows[:take])

    all_rows = hard_kept + v1_sampled
    random.Random(2027).shuffle(all_rows)

    # Mandatory Hygiene Audit on every emitted row.
    overlap_ids = [r["id"] for r in all_rows if r["id"] in hard_test_ids or r["id"] in v1_test_ids]
    ood_tiers = [r["tier"] for r in all_rows if r["tier"] in ("hard_ood_airlock", "tier6_ood")]
    assert not overlap_ids, f"Test ID overlap detected: {overlap_ids[:5]}"
    assert not ood_tiers, f"OOD tier leaked into train: {ood_tiers[:5]}"
    for r in all_rows:
        assert set(r.keys()) == {"id", "tier", "messages", "tools"}
        assert is_clean_organic_trajectory(r["messages"]), f"Non-clean row leaked: {r['id']}"

    organic_2test_count = sum(1 for r in hard_kept if _count_test_calls(r["messages"]) == 2)
    report = {
        "total_rows": len(all_rows),
        "hard_rows": len(hard_kept),
        "hard_organic_2test_rows": organic_2test_count,
        "v1_clean_available": len(clean_v1),
        "v1_rows": len(v1_sampled),
        "kept_by_source": dict(kept_by_source),
        "source_stats": source_stats,
        "tier_counts": dict(sorted(Counter(r["tier"] for r in all_rows).items())),
        "no_tool_assistant_turns": 0,
        "test_overlap_count": 0,
        "ood_tier_count": 0,
    }
    return all_rows, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for clean SFT v5b builder."""
    p = argparse.ArgumentParser(description="Build canonicalized clean SFT v5b training dataset.")
    p.add_argument(
        "--hard-tasks",
        default="artifacts/piguard_data_hard_v5/train.jsonl",
        help="Expanded Hard train.jsonl containing task answers for verification.",
    )
    p.add_argument(
        "--hard-sources",
        nargs="+",
        default=[
            "artifacts/piguard_data_hard/sft_hard_train.jsonl",
            "artifacts/piguard_data_hard_v5/sft_v5_120b_new.jsonl",
            "artifacts/piguard_data_hard_v5/sft_v5_expert_v4.jsonl",
        ],
        help="Hard trajectory JSONL files in priority order.",
    )
    p.add_argument(
        "--v1-sft",
        default="artifacts/piguard_data/sft_train.jsonl",
        help="v1 SFT trajectory JSONL.",
    )
    p.add_argument("--v1-count", type=int, default=300, help="Target balanced v1 retention trajectories.")
    p.add_argument(
        "--hard-test",
        default="artifacts/piguard_data_hard/test.jsonl",
        help="Frozen Hard test.jsonl for zero-overlap audit.",
    )
    p.add_argument(
        "--v1-test",
        default="artifacts/piguard_data/test.jsonl",
        help="Frozen v1 test.jsonl for zero-overlap audit.",
    )
    p.add_argument(
        "--output",
        default="artifacts/piguard_data_hard_v5/sft_v5b_train.jsonl",
        help="Output clean SFT v5b JSONL path.",
    )
    p.add_argument(
        "--report",
        default="artifacts/piguard_data_hard_v5/sft_v5b_report.json",
        help="Output JSON audit report path.",
    )
    p.add_argument("--workers", type=int, default=8, help="Concurrent canonicalization verification workers.")
    p.add_argument("--wall-timeout-s", type=float, default=15.0, help="VirtualPiBench wall timeout (s).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Assemble, canonicalize, audit, and write clean SFT v5b JSONL and report."""
    args = parse_args(argv)
    hard_tasks = _load_jsonl(Path(args.hard_tasks))
    hard_sources = [(Path(p).name, _load_jsonl(Path(p))) for p in args.hard_sources]
    v1_rows = _load_jsonl(Path(args.v1_sft))
    hard_test_ids = {str(r["id"]) for r in _load_jsonl(Path(args.hard_test))}
    v1_test_ids = {str(r["id"]) for r in _load_jsonl(Path(args.v1_test))}

    rows, report = build_clean_sft_v5b_dataset(
        hard_task_rows=hard_tasks,
        hard_source_batches=hard_sources,
        v1_sft_rows=v1_rows,
        v1_count=args.v1_count,
        hard_test_ids=hard_test_ids,
        v1_test_ids=v1_test_ids,
        workers=args.workers,
        wall_timeout_s=args.wall_timeout_s,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
