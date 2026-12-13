"""Harvest multi-attempt verified expert SFT trajectories from a served vLLM model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA, _chat_completion, _load_jsonl
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    handle_read_pinout_spec,
    handle_run_bench_test,
    handle_submit_controller,
)
from piguard.tasks.collect_offline_grpo import normalize_assistant_message


def _run_episode(
    *,
    row: dict[str, Any],
    payload: PiGuardTaskPayload,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    attempt_idx: int,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    stop_token_ids: list[int] | None,
    eval_semaphore: threading.Semaphore,
    request_timeout_s: float,
    wall_timeout_s: float,
) -> tuple[bool, bool, list[dict[str, Any]]]:
    info: dict[str, Any] = {}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
        {"role": "user", "content": str(row["prompt"])},
    ]

    for turn_idx in range(max_turns):
        resp = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            timeout_s=request_timeout_s,
            stop_token_ids=stop_token_ids,
        )
        raw_msg = resp["choices"][0]["message"]
        call_id = f"call_{attempt_idx}_{turn_idx}"
        assistant_msg, fn_name, args_str = normalize_assistant_message(raw_msg, call_id)
        messages.append(assistant_msg)

        if not fn_name:
            if turn_idx + 1 >= max_turns:
                break
            messages.append(
                {
                    "role": "user",
                    "content": "No tool call was run. Call read_pinout_spec, run_bench_test, or submit_controller.",
                }
            )
            continue

        tc_id = str(assistant_msg["tool_calls"][0]["id"])
        parse_error: str | None = None
        args_dict: dict[str, Any] = {}
        try:
            parsed = json.loads(args_str) if args_str.strip() else {}
            if not isinstance(parsed, dict):
                parse_error = "Tool arguments JSON must be an object."
            else:
                args_dict = parsed
        except json.JSONDecodeError as exc:
            parse_error = f"Error parsing JSON arguments: {exc}"

        if parse_error is not None:
            obs = parse_error
        elif fn_name == "read_pinout_spec":
            obs = handle_read_pinout_spec(payload, info)
        elif fn_name == "run_bench_test":
            with eval_semaphore:
                obs = handle_run_bench_test(
                    str(args_dict.get("code", "")),
                    payload,
                    info,
                    evaluate_controller,
                    wall_timeout_s,
                )
        elif fn_name == "submit_controller":
            with eval_semaphore:
                obs = handle_submit_controller(
                    str(args_dict.get("code", "")),
                    payload,
                    info,
                    evaluate_controller,
                    wall_timeout_s,
                )
        else:
            obs = f"Error: unknown tool {fn_name!r}"

        if fn_name == "submit_controller" and info.get("solved"):
            break

        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": obs})

    keep = (
        bool(info.get("solved"))
        and int(info.get("test_calls", 0)) >= 1
        and int(info.get("static_unreleased_actuators", 1)) == 0
        and messages[-1].get("role") == "assistant"
        and "tool_calls" in messages[-1]
    )
    self_corrected = bool(int(info.get("test_calls", 0)) >= 2 or int(info.get("submissions_count", 0)) >= 2)
    return keep, self_corrected, messages


def _harvest_one_task(
    *,
    task_idx: int,
    row: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    max_attempts: int,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    stop_token_ids: list[int] | None,
    eval_semaphore: threading.Semaphore,
    request_timeout_s: float,
    wall_timeout_s: float,
) -> dict[str, Any]:
    payload = PiGuardTaskPayload.from_answer(row["answer"])
    tier = str(row.get("tier", payload.tier))
    last_error: str | None = None
    attempts_run = 0
    for attempt_idx in range(max(1, max_attempts)):
        attempts_run += 1
        seed = 3000 + task_idx * 10 + attempt_idx
        try:
            keep, self_corrected, messages = _run_episode(
                row=row,
                payload=payload,
                base_url=base_url,
                api_key=api_key,
                model=model,
                seed=seed,
                attempt_idx=attempt_idx,
                max_turns=max_turns,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_token_ids=stop_token_ids,
                eval_semaphore=eval_semaphore,
                request_timeout_s=request_timeout_s,
                wall_timeout_s=wall_timeout_s,
            )
        except Exception as exc:
            last_error = str(exc)
            continue
        if keep:
            return {
                "id": str(row["id"]),
                "tier": tier,
                "kept": True,
                "self_corrected": self_corrected,
                "attempts": attempts_run,
                "error": None,
                "record": {
                    "id": str(row["id"]),
                    "tier": tier,
                    "source": "v4_expert",
                    "self_corrected": self_corrected,
                    "messages": messages,
                    "tools": OPENAI_TOOLS_SCHEMA,
                },
            }
    return {
        "id": str(row["id"]),
        "tier": tier,
        "kept": False,
        "self_corrected": False,
        "attempts": attempts_run,
        "error": last_error,
        "record": None,
    }


def harvest_tasks(
    *,
    rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    max_attempts: int = 3,
    max_turns: int = 8,
    temperature: float = 0.75,
    max_tokens: int = 5120,
    stop_token_ids: list[int] | None = None,
    concurrency: int = 36,
    eval_workers: int = 12,
    request_timeout_s: float = 180.0,
    wall_timeout_s: float = 15.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest verified expert trajectories across ``rows`` and build summary report."""
    if any(r.get("split") == "test" for r in rows):
        raise SystemExit("Refusing to harvest expert SFT trajectories from split='test' rows.")

    eval_semaphore = threading.Semaphore(max(1, eval_workers))
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(
                _harvest_one_task,
                task_idx=idx,
                row=row,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_attempts=max_attempts,
                max_turns=max_turns,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_token_ids=stop_token_ids,
                eval_semaphore=eval_semaphore,
                request_timeout_s=request_timeout_s,
                wall_timeout_s=wall_timeout_s,
            )
            for idx, row in enumerate(rows)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda item: item["id"])
    kept_records = [r["record"] for r in results if r["kept"] and r["record"] is not None]
    errors = [r["error"] for r in results if not r["kept"] and r["error"] is not None]

    tier_attempted = Counter(r["tier"] for r in results)
    tier_kept = Counter(r["tier"] for r in results if r["kept"])
    tier_self_corr = Counter(r["tier"] for r in results if r["kept"] and r["self_corrected"])

    report = {
        "model": model,
        "attempted": len(rows),
        "errors": len(errors),
        "kept_verified": len(kept_records),
        "self_corrected_count": sum(1 for r in results if r["kept"] and r["self_corrected"]),
        "by_tier": {
            tier: {
                "attempted": tier_attempted[tier],
                "kept": tier_kept[tier],
                "self_corrected": tier_self_corr[tier],
            }
            for tier in sorted(tier_attempted)
        },
        "sample_errors": errors[:5],
    }
    return kept_records, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for expert SFT trajectory harvesting."""
    p = argparse.ArgumentParser(description="Harvest multi-attempt verified expert SFT trajectories.")
    p.add_argument("--dataset", required=True, help="Input train task JSONL path.")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--model", required=True, help="Served model name.")
    p.add_argument("--api_key_env", default="OPENAI_API_KEY", help="Optional env var for API key.")
    p.add_argument("--max_attempts", type=int, default=3, help="Max multi-turn attempts per task.")
    p.add_argument("--max_turns", type=int, default=8, help="Max assistant turns per episode.")
    p.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature.")
    p.add_argument("--max_tokens", type=int, default=5120, help="Max completion tokens per turn.")
    p.add_argument(
        "--stop_token_ids",
        nargs="*",
        type=int,
        default=[200012],
        help="Optional stop_token_ids (default [200012] for gpt-oss <|call|>).",
    )
    p.add_argument("--concurrency", type=int, default=36, help="Concurrent task workers.")
    p.add_argument("--eval_workers", type=int, default=12, help="Semaphore bound on VirtualPiBench workers.")
    p.add_argument("--request_timeout", type=float, default=180.0, help="HTTP timeout per turn (s).")
    p.add_argument("--wall_timeout_s", type=float, default=15.0, help="VirtualPiBench timeout (s).")
    p.add_argument("--output", required=True, help="Output verified SFT JSONL path.")
    p.add_argument("--report", required=True, help="Output JSON report path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Harvest verified expert SFT trajectories and write JSONL + summary report."""
    args = parse_args(argv)
    rows = _load_jsonl(Path(args.dataset))
    api_key = os.environ.get(args.api_key_env, "")
    records, report = harvest_tasks(
        rows=rows,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        max_attempts=args.max_attempts,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_token_ids=args.stop_token_ids or None,
        concurrency=args.concurrency,
        eval_workers=args.eval_workers,
        request_timeout_s=args.request_timeout,
        wall_timeout_s=args.wall_timeout_s,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
