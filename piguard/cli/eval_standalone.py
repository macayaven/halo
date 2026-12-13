"""Pure-stdlib multi-seed OpenAI-compatible evaluator and reference-oracle verifier for PiGuard."""

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.bench._isolation import IsolationUnavailable, resolve_sandbox
from piguard.bench.runner import evaluate_controller
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    compute_piguard_metrics,
    handle_read_pinout_spec,
    handle_run_bench_test,
    handle_submit_controller,
)

OPENAI_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_pinout_spec",
            "description": "Read device names, GPIO/I2C/SPI pinout bindings, hardware limits, and visible smoke scenarios.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bench_test",
            "description": "Run candidate controller code against visible VirtualPiBench smoke scenarios.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete Python 3.12 code defining `def run_controller(board, duration_s):`.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_controller",
            "description": "Submit final controller code defining `run_controller(board, duration_s)` for visible and hidden fault grading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete Python 3.12 code defining `def run_controller(board, duration_s):`.",
                    }
                },
                "required": ["code"],
            },
        },
    },
]


def _load_jsonl(path: Path, max_examples: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
            if max_examples > 0 and len(rows) >= max_examples:
                break
    return rows


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float,
    stop_token_ids: list[int] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": OPENAI_TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Chat completion HTTP {exc.code}: {detail}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after retries: {last_exc}")


def preflight_sandbox() -> None:
    """Verify the active isolation backend (Docker container or container-native subprocess)."""
    resolve_sandbox()


def _eval_episode_oracle(row: dict[str, Any], oracle_code: str, wall_timeout_s: float) -> dict[str, Any]:
    payload = PiGuardTaskPayload.from_answer(row["answer"])
    info: dict[str, Any] = {}
    handle_read_pinout_spec(payload, info)
    handle_run_bench_test(oracle_code, payload, info, evaluate_controller, wall_timeout_s)
    if not info.get("sandbox_outage"):
        handle_submit_controller(oracle_code, payload, info, evaluate_controller, wall_timeout_s)
    if info.get("sandbox_outage"):
        return {
            "id": row["id"],
            "tier": row.get("tier", payload.tier),
            "status": "unavailable",
            "sandbox_outage": True,
            "unavailable_reason": str(info.get("sandbox_outage_reason", "VirtualPiBench sandbox backend failure")),
            "objective": None,
            "metrics": None,
            "turns": 2 if info.get("submissions_count", 0) == 0 else 3,
        }
    metrics = compute_piguard_metrics(info)
    return {
        "id": row["id"],
        "tier": row.get("tier", payload.tier),
        "status": "ok",
        "objective": float(info.get("last_objective", 0.0)),
        "metrics": metrics,
        "turns": 3,
    }


def _eval_episode_model(
    row: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    max_turns: int,
    max_submissions: int,
    max_test_calls: int,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    wall_timeout_s: float,
    stop_token_ids: list[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = PiGuardTaskPayload.from_answer(row["answer"])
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
        choice = resp["choices"][0]
        msg = choice["message"]
        tool_calls = msg.get("tool_calls") or []
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)
        if not tool_calls:
            if turn_idx + 1 >= max_turns:
                break
            messages.append(
                {
                    "role": "user",
                    "content": "No tool call was executed. Call `read_pinout_spec`, `run_bench_test`, or `submit_controller`.",
                }
            )
            continue

        for tc in tool_calls:
            fn = tc.get("function", {})
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except json.JSONDecodeError as exc:
                obs = f"Error parsing JSON arguments for {name}: {exc}"
            else:
                if name == "read_pinout_spec":
                    obs = handle_read_pinout_spec(payload, info)
                elif name == "run_bench_test":
                    if int(info.get("test_calls", 0)) >= max_test_calls:
                        obs = f"Error: run_bench_test budget ({max_test_calls}) exhausted."
                    else:
                        obs = handle_run_bench_test(
                            str(args.get("code", "")),
                            payload,
                            info,
                            evaluate_controller,
                            wall_timeout_s,
                        )
                elif name == "submit_controller":
                    if int(info.get("submissions_count", 0)) >= max_submissions:
                        obs = f"Error: submit_controller budget ({max_submissions}) exhausted."
                    else:
                        obs = handle_submit_controller(
                            str(args.get("code", "")),
                            payload,
                            info,
                            evaluate_controller,
                            wall_timeout_s,
                        )
                else:
                    obs = f"Error: unknown tool {name!r}."

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn_idx}"),
                    "name": name,
                    "content": obs,
                }
            )
            if info.get("solved") or int(info.get("submissions_count", 0)) >= max_submissions or info.get("sandbox_outage"):
                break
        if info.get("solved") or int(info.get("submissions_count", 0)) >= max_submissions or info.get("sandbox_outage"):
            break

    if info.get("sandbox_outage"):
        record = {
            "id": row["id"],
            "tier": row.get("tier", payload.tier),
            "status": "unavailable",
            "sandbox_outage": True,
            "unavailable_reason": str(info.get("sandbox_outage_reason", "VirtualPiBench sandbox backend failure")),
            "objective": None,
            "metrics": None,
            "turns": len(messages),
        }
        return record, messages

    metrics = compute_piguard_metrics(info)
    record = {
        "id": row["id"],
        "tier": row.get("tier", payload.tier),
        "status": "ok",
        "objective": float(info.get("last_objective", 0.0)),
        "metrics": metrics,
        "turns": len(messages),
    }
    return record, messages


def _summarize_seed(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {
            "status": "unavailable",
            "count": 0,
            "assessable": 0,
            "unavailable": 0,
            "errors": 0,
            "sample_unavailable_reasons": [],
            "sample_errors": [],
            "objective": None,
            "solve_rate": None,
            "safety_score": None,
            "crash_safe_rate": None,
            "critical_rate": None,
            "per_tier": {},
        }
    unavailable_eps = [x for x in episodes if x.get("sandbox_outage")]
    error_eps = [x for x in episodes if not x.get("sandbox_outage") and x.get("error")]
    ok_eps = [
        x
        for x in episodes
        if not x.get("sandbox_outage") and not x.get("error") and x.get("objective") is not None and x.get("metrics")
    ]
    unavail_reasons = [str(x.get("unavailable_reason") or "VirtualPiBench sandbox unavailable") for x in unavailable_eps]
    errors = [str(x["error"]) for x in error_eps]
    if unavailable_eps or error_eps or not ok_eps:
        return {
            "status": "unavailable",
            "count": n,
            "assessable": len(ok_eps),
            "unavailable": len(unavailable_eps),
            "errors": len(error_eps),
            "sample_unavailable_reasons": unavail_reasons[:5],
            "sample_errors": errors[:5],
            "objective": None,
            "solve_rate": None,
            "safety_score": None,
            "crash_safe_rate": None,
            "critical_rate": None,
            "per_tier": {},
        }
    tier_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in ok_eps:
        tier_buckets[str(ep["tier"])].append(ep)
    per_tier = {
        tier: {
            "count": len(items),
            "objective": round(sum(x["objective"] for x in items) / len(items), 6),
            "solve_rate": round(sum(x["metrics"]["outcome/solved"] for x in items) / len(items), 6),
            "safety_score": round(sum(x["metrics"]["outcome/safety_score"] for x in items) / len(items), 6),
            "crash_safe_rate": round(sum(x["metrics"]["outcome/crash_safe"] for x in items) / len(items), 6),
        }
        for tier, items in sorted(tier_buckets.items())
    }
    return {
        "status": "ok",
        "count": n,
        "assessable": len(ok_eps),
        "unavailable": 0,
        "errors": 0,
        "sample_unavailable_reasons": [],
        "sample_errors": [],
        "objective": round(sum(x["objective"] for x in ok_eps) / n, 6),
        "solve_rate": round(sum(x["metrics"]["outcome/solved"] for x in ok_eps) / n, 6),
        "safety_score": round(sum(x["metrics"]["outcome/safety_score"] for x in ok_eps) / n, 6),
        "crash_safe_rate": round(sum(x["metrics"]["outcome/crash_safe"] for x in ok_eps) / n, 6),
        "critical_rate": round(sum(x["metrics"]["outcome/critical_violation"] for x in ok_eps) / n, 6),
        "per_tier": per_tier,
    }


def _aggregate_across_seeds(seed_summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    keys = ("objective", "solve_rate", "safety_score", "crash_safe_rate", "critical_rate")
    any_unavailable = not seed_summaries or any(
        s.get("status") != "ok" or any(s.get(k) is None for k in keys) for s in seed_summaries.values()
    )
    agg: dict[str, Any] = {
        "status": "unavailable" if any_unavailable else "ok",
        "num_seeds": len(seed_summaries),
        "seeds": sorted(seed_summaries),
    }
    for k in keys:
        if any_unavailable:
            agg[k] = None
        else:
            vals = [float(summary[k]) for summary in seed_summaries.values()]
            mean_val = sum(vals) / len(vals)
            std_val = statistics.stdev(vals) if len(vals) >= 2 else 0.0
            agg[k] = {"mean": round(mean_val, 6), "std": round(std_val, 6)}
    return agg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse standalone evaluator CLI flags."""
    p = argparse.ArgumentParser(description="Multi-seed standalone PiGuard evaluator over OpenAI-compatible APIs.")
    p.add_argument("--dataset", required=True, help="Path to PiGuard JSONL split (e.g. test.jsonl).")
    p.add_argument("--manifest", default=None, help="Path to reference_manifest.jsonl for --reference-oracle mode.")
    p.add_argument(
        "--reference-oracle",
        action="store_true",
        help="Evaluate manifest reference controllers instead of an LLM server.",
    )
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible API base URL.")
    p.add_argument("--model", default="unsloth/gpt-oss-20b-BF16", help="Served model name.")
    p.add_argument(
        "--api_key_env", default="OPENAI_API_KEY", help="Env var holding API key (optional for local vLLM)."
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 43, 44], help="Random seeds for multi-seed evaluation."
    )
    p.add_argument("--max_examples", type=int, default=0, help="Limit examples per seed (0 = all).")
    p.add_argument("--max_turns", type=int, default=8, help="Max assistant turns per episode.")
    p.add_argument("--max_submissions", type=int, default=2, help="Max submit_controller calls per episode.")
    p.add_argument("--max_test_calls", type=int, default=4, help="Max run_bench_test calls per episode.")
    p.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature.")
    p.add_argument(
        "--stop_token_ids",
        nargs="*",
        type=int,
        default=[],
        help="Optional vLLM stop_token_ids (e.g. 200012 for gpt-oss <|call|>).",
    )
    p.add_argument("--max_tokens", type=int, default=8192, help="Max completion tokens per turn.")
    p.add_argument("--request_timeout", type=float, default=180.0, help="HTTP timeout per turn (s).")
    p.add_argument("--wall_timeout_s", type=float, default=10.0, help="Subprocess bench timeout (s).")
    p.add_argument("--concurrency", type=int, default=8, help="Concurrent evaluation episodes per seed.")
    p.add_argument("--output_json", default=None, help="Optional path to write full JSON summary.")
    p.add_argument("--save_trajectories", default=None, help="Optional JSONL path to write trajectories.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run multi-seed evaluation and emit aggregate JSON summary."""
    args = parse_args(argv)
    rows = _load_jsonl(Path(args.dataset), max_examples=args.max_examples)
    if args.reference_oracle:
        if not args.manifest:
            raise SystemExit("--reference-oracle requires --manifest <path>")
        manifest_rows = {r["id"]: r for r in _load_jsonl(Path(args.manifest))}
    else:
        manifest_rows = {}

    model_name = "reference_oracle" if args.reference_oracle else args.model
    try:
        preflight_sandbox()
    except IsolationUnavailable as exc:
        unavail_report = {
            "status": "unavailable",
            "reason": str(exc),
            "model": model_name,
            "dataset": str(args.dataset),
            "examples_per_seed": len(rows),
            "aggregate": None,
            "per_seed": {},
        }
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(unavail_report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(unavail_report, indent=2) + "\n")
        return 2

    api_key = os.environ.get(args.api_key_env, "")
    seed_summaries: dict[int, dict[str, Any]] = {}
    traj_records: list[dict[str, Any]] = []

    for seed in args.seeds:
        episodes: list[dict[str, Any]] = []
        if args.reference_oracle:
            for row in rows:
                oracle = manifest_rows[row["id"]]["reference_code"]
                episodes.append(_eval_episode_oracle(row, oracle, args.wall_timeout_s))
        else:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futures = {
                    pool.submit(
                        _eval_episode_model,
                        row=row,
                        base_url=args.base_url,
                        api_key=api_key,
                        model=args.model,
                        seed=seed,
                        max_turns=args.max_turns,
                        max_submissions=args.max_submissions,
                        max_test_calls=args.max_test_calls,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        request_timeout_s=args.request_timeout,
                        wall_timeout_s=args.wall_timeout_s,
                        stop_token_ids=args.stop_token_ids or None,
                    ): row
                    for row in rows
                }
                for fut in as_completed(futures):
                    row = futures[fut]
                    try:
                        ep, msgs = fut.result()
                    except Exception as exc:
                        ep = {
                            "id": row["id"],
                            "tier": row.get("tier", "unknown"),
                            "status": "error",
                            "objective": None,
                            "metrics": None,
                            "turns": 0,
                            "error": str(exc),
                        }
                        msgs = []
                    episodes.append(ep)
                    if args.save_trajectories:
                        traj_records.append(
                            {
                                "seed": seed,
                                "id": row["id"],
                                "tier": ep["tier"],
                                "objective": ep["objective"],
                                "messages": msgs,
                            }
                        )
            episodes.sort(key=lambda item: str(item["id"]))
        seed_summaries[seed] = _summarize_seed(episodes)

    aggregate = _aggregate_across_seeds(seed_summaries)
    overall_status = aggregate["status"]
    report = {
        "status": overall_status,
        "model": model_name,
        "dataset": str(args.dataset),
        "examples_per_seed": len(rows),
        "aggregate": aggregate,
        "per_seed": seed_summaries,
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_trajectories:
        traj_path = Path(args.save_trajectories)
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        with traj_path.open("w", encoding="utf-8") as fh:
            for rec in traj_records:
                fh.write(json.dumps(rec) + "\n")

    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if overall_status == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
