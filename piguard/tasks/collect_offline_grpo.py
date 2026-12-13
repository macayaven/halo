"""Collect on-policy branching rollouts for pure-assistant Offline GRPO over VirtualPiBench."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.bench.static_check import analyze_controller_static
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA, _chat_completion, _load_jsonl
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    handle_read_pinout_spec,
    handle_run_bench_test,
)

_MAX_REASONING_CHARS = 20000


def _clip_text(text: str, limit: int = _MAX_REASONING_CHARS) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 20].rstrip() + "\n... [truncated]"


def _select_balanced(rows: list[dict[str, Any]], per_tier: int) -> list[dict[str, Any]]:
    if per_tier <= 0:
        return rows
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tier[str(row.get("tier", "unknown"))].append(row)
    selected: list[dict[str, Any]] = []
    for tier in sorted(by_tier):
        selected.extend(by_tier[tier][:per_tier])
    return selected


def build_pinout_prefix(row: dict[str, Any], payload: PiGuardTaskPayload) -> list[dict[str, Any]]:
    """Build canonical Turn-1 prefix with simulated read_pinout_spec observation."""
    pinout_obs = handle_read_pinout_spec(payload, {})
    return [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
        {"role": "user", "content": str(row["prompt"])},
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
    ]


def normalize_assistant_message(msg: dict[str, Any], call_id: str) -> tuple[dict[str, Any], str, str]:
    """Normalize an OpenAI/vLLM assistant message for ``gpt-oss-harmony.jinja``."""
    reasoning = _clip_text(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
    visible = _clip_text(str(msg.get("content") or ""))
    raw_calls = msg.get("tool_calls") or []
    if raw_calls:
        tc = raw_calls[0]
        fn = tc.get("function", {})
        fn_name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", "{}")
        args_str = json.dumps(raw_args) if isinstance(raw_args, dict) else str(raw_args)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": reasoning or visible,
            "tool_calls": [
                {
                    "id": str(tc.get("id") or call_id),
                    "type": "function",
                    "function": {"name": fn_name, "arguments": args_str},
                }
            ],
        }
        return assistant_msg, fn_name, args_str
    return {"role": "assistant", "content": visible or reasoning}, "", ""


def _parse_code_argument(fn_name: str, args_str: str) -> tuple[str, str | None]:
    if fn_name not in ("run_bench_test", "submit_controller"):
        return "", None
    try:
        parsed = json.loads(args_str) if args_str.strip() else {}
    except json.JSONDecodeError as exc:
        return "", f"JSONDecodeError: {exc}"
    if not isinstance(parsed, dict):
        return "", "Tool arguments JSON must be an object"
    code = parsed.get("code", "")
    if not isinstance(code, str) or not code.strip():
        return "", "Empty controller code"
    return code, None


_EXECUTION_LIMIT_FRAGMENTS = (
    "virtual time limit",
    "board request limit",
    "required duration",
    "exited before completing",
)


def is_execution_limit_error(error: str | None) -> bool:
    """Return True if an evaluation error indicates virtual-time/request exhaustion or early exit."""
    low = (error or "").lower()
    return any(frag in low for frag in _EXECUTION_LIMIT_FRAGMENTS)


def extract_safety_telemetry(res: Any) -> dict[str, Any]:
    """Extract stepper/H-bridge critical flags, E-stop latency near-miss, and loop-limit errors."""
    violation_codes = {v.code for sc in res.scenario_results for v in sc.violations}
    latencies = [
        float(out["latency_s"])
        for sc in res.scenario_results
        for out in getattr(sc, "deadline_outcomes", [])
        if out.get("latency_s") is not None
    ]
    max_estop = max(latencies) if latencies else None
    estop_near_miss = max_estop is not None and max_estop > 0.025
    return {
        "has_stepper_rate_violation": "STEPPER_RATE_EXCEEDED" in violation_codes,
        "has_hbridge_deadtime_violation": "HBRIDGE_REVERSAL_NO_DEADTIME" in violation_codes,
        "max_estop_latency_s": round(max_estop, 6) if max_estop is not None else None,
        "estop_near_miss": estop_near_miss,
        "execution_limit_error": is_execution_limit_error(res.error),
    }


def compute_stage_reward(
    *,
    stage: str,
    fn_name: str,
    obj_full: float,
    solved: bool,
    critical: bool,
    identical_repeat: bool,
    has_valid_code: bool,
    estop_near_miss: bool = False,
    execution_limit_error: bool = False,
) -> float:
    """Compute scalar deterministic reward with hard zeroing on criticals or execution-limit faults."""
    if not has_valid_code or fn_name not in ("run_bench_test", "submit_controller"):
        return 0.0
    if critical or execution_limit_error:
        return 0.0
    near_miss_penalty = 0.12 if estop_near_miss else 0.0
    if stage == "turn2_synth":
        workflow_bonus = 0.05 if fn_name == "run_bench_test" else 0.0
        reward = obj_full + workflow_bonus - near_miss_penalty
        return round(max(0.0, min(1.05, reward)), 6)
    workflow_bonus = (
        0.05
        if ((fn_name == "submit_controller" and solved) or (fn_name == "run_bench_test" and not identical_repeat))
        else 0.0
    )
    reward = obj_full + workflow_bonus - near_miss_penalty - (0.20 if identical_repeat else 0.0)
    return round(max(0.0, min(1.05, reward)), 6)


def grade_candidate(
    *,
    payload: PiGuardTaskPayload,
    stage: str,
    fn_name: str,
    args_str: str,
    seed: int,
    eval_semaphore: threading.Semaphore,
    wall_timeout_s: float,
    bad_code_digest: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Grade one candidate tool call against all visible and hidden VirtualPiBench scenarios."""
    code, parse_err = _parse_code_argument(fn_name, args_str)
    if not code:
        candidate = {
            "seed": seed,
            "tool_name": fn_name or None,
            "code": "",
            "code_digest": "",
            "obj_full": 0.0,
            "functional_score": 0.0,
            "safety_score": 0.0,
            "crash_safe": False,
            "critical": False,
            "solved": False,
            "identical_repeat": False,
            "violations": [],
            "static_warnings": [],
            "error": parse_err,
        }
        return 0.0, candidate

    all_scenarios = [*payload.visible_scenarios, *payload.hidden_scenarios]
    with eval_semaphore:
        res = evaluate_controller(code, all_scenarios, wall_timeout_s)
    static_rep = analyze_controller_static(code)

    obj_full = max(0.0, min(1.0, float(res.objective)))
    solved = bool(
        res.integrity_ok
        and res.error is None
        and res.crash_safe
        and res.safety_score >= 1.0 - 1e-9
        and res.objective >= 1.0 - 1e-9
    )
    critical = int(res.total_violations.get("CRITICAL", 0)) > 0
    code_digest = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
    identical_repeat = bool(bad_code_digest and code_digest == bad_code_digest)
    violations = [
        f"{v.severity}:{v.code}:{v.component}:{v.message[:120]}" for sc in res.scenario_results for v in sc.violations
    ][:12]
    static_warnings = list(static_rep.warnings)[:8]
    err_msg = res.error or ("; ".join(res.integrity_errors) if res.integrity_errors else None)
    telemetry = extract_safety_telemetry(res)

    reward = compute_stage_reward(
        stage=stage,
        fn_name=fn_name,
        obj_full=obj_full,
        solved=solved,
        critical=critical,
        identical_repeat=identical_repeat,
        has_valid_code=True,
        estop_near_miss=bool(telemetry["estop_near_miss"]),
        execution_limit_error=bool(telemetry["execution_limit_error"]),
    )
    candidate = {
        "seed": seed,
        "tool_name": fn_name,
        "code": code,
        "code_digest": code_digest,
        "obj_full": round(obj_full, 6),
        "functional_score": round(float(res.functional_score), 6),
        "safety_score": round(float(res.safety_score), 6),
        "crash_safe": bool(res.crash_safe),
        "critical": critical,
        "identical_repeat": identical_repeat,
        "solved": solved,
        **telemetry,
        "violations": violations,
        "static_warnings": static_warnings,
        "error": err_msg,
    }
    return reward, candidate


def _sample_and_grade_branch(
    *,
    payload: PiGuardTaskPayload,
    prompt_messages: list[dict[str, Any]],
    stage: str,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    branch_idx: int,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    stop_token_ids: list[int] | None,
    eval_semaphore: threading.Semaphore,
    wall_timeout_s: float,
    bad_code_digest: str | None = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any], bool]:
    call_id = f"call_{stage}_{branch_idx}"
    try:
        resp = _chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=prompt_messages,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            timeout_s=request_timeout_s,
            stop_token_ids=stop_token_ids,
        )
        raw_msg = resp["choices"][0]["message"]
    except Exception as exc:
        fallback = {"role": "assistant", "content": ""}
        cand = {
            "seed": seed,
            "tool_name": None,
            "code": "",
            "code_digest": "",
            "obj_full": 0.0,
            "functional_score": 0.0,
            "safety_score": 0.0,
            "crash_safe": False,
            "critical": False,
            "solved": False,
            "identical_repeat": False,
            "violations": [],
            "static_warnings": [],
            "error": f"RequestError: {exc}",
        }
        return [fallback], 0.0, cand, True

    assistant_msg, fn_name, args_str = normalize_assistant_message(raw_msg, call_id)
    reward, cand = grade_candidate(
        payload=payload,
        stage=stage,
        fn_name=fn_name,
        args_str=args_str,
        seed=seed,
        eval_semaphore=eval_semaphore,
        wall_timeout_s=wall_timeout_s,
        bad_code_digest=bad_code_digest,
    )
    return [assistant_msg], reward, cand, False


def _pick_repair_branch(
    completions: list[list[dict[str, Any]]],
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Select the highest-signal failing run_bench_test branch from Stage A for Stage B repair."""
    failing = [
        (comp[0], cand)
        for comp, cand in zip(completions, candidates, strict=True)
        if cand.get("tool_name") == "run_bench_test" and cand.get("code") and not cand.get("solved")
    ]
    if not failing:
        return None
    failing.sort(
        key=lambda item: (
            bool(item[1].get("violations") or 0.0 < float(item[1].get("obj_full", 0.0)) < 1.0),
            float(item[1].get("obj_full", 0.0)),
            len(item[1].get("violations", [])),
        ),
        reverse=True,
    )
    return failing[0]


def _is_visible_bench_failure(obs: str) -> bool:
    """Return True when a run_bench_test observation shows an actionable failure or warning."""
    lower = obs.lower()
    return (
        "FAIL" in obs or "objective=1.000" not in obs or "warning" in lower or "violation" in lower or "error" in lower
    )


def _ordered_repair_candidates(
    completions: list[list[dict[str, Any]]],
    candidates: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return deduplicated failing run_bench_test branches ranked for Stage B visible repair."""
    failing = [
        (comp[0], cand)
        for comp, cand in zip(completions, candidates, strict=True)
        if cand.get("tool_name") == "run_bench_test" and cand.get("code") and not cand.get("solved")
    ]
    failing.sort(
        key=lambda item: (
            bool(item[1].get("violations") or item[1].get("static_warnings")),
            0.0 < float(item[1].get("obj_full", 0.0)) < 0.85,
            float(item[1].get("obj_full", 0.0)),
        ),
        reverse=True,
    )
    deduped: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_digests: set[str] = set()
    for msg, cand in failing:
        digest = str(cand.get("code_digest") or hashlib.sha256(str(cand["code"]).encode("utf-8")).hexdigest())
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        deduped.append((msg, cand))
    return deduped


def _build_report(groups: list[dict[str, Any]], request_errors: int, task_count: int) -> dict[str, Any]:
    stage_a = [g for g in groups if g["stage"] == "turn2_synth"]
    stage_b = [g for g in groups if g["stage"] == "turn3_repair"]

    def _stage_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        non_degen = sum(
            1
            for g in items
            if g["rewards_verifier"] and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
        )
        all_cands = [c for g in items for c in g["candidates"]]
        n_c = len(all_cands) or 1
        pass8 = sum(1 for g in items if any(c.get("solved") for c in g["candidates"])) / max(len(items), 1)
        return {
            "groups": len(items),
            "non_degenerate_groups": non_degen,
            "pass_at_1": round(sum(1 for c in all_cands if c.get("solved")) / n_c, 6),
            "pass_at_8": round(pass8, 6),
            "mean_objective": round(sum(float(c.get("obj_full", 0.0)) for c in all_cands) / n_c, 6),
            "critical_rate": round(sum(1 for c in all_cands if c.get("critical")) / n_c, 6),
        }

    by_tier_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in stage_a:
        by_tier_a[str(g["tier"])].append(g)

    all_groups_non_degen = sum(
        1
        for g in groups
        if g["rewards_verifier"] and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
    )
    return {
        "tasks_selected": task_count,
        "total_groups": len(groups),
        "total_non_degenerate_groups": all_groups_non_degen,
        "errors": request_errors,
        "stage_a": _stage_stats(stage_a),
        "stage_b": _stage_stats(stage_b),
        "stage_a_by_tier": {tier: _stage_stats(items) for tier, items in sorted(by_tier_a.items())},
        "tool_counts": dict(Counter(str(c.get("tool_name")) for g in groups for c in g["candidates"])),
    }


def collect_groups(
    *,
    rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    group_size: int = 8,
    max_repair_per_tier: int = 20,
    temperature: float = 0.75,
    max_tokens: int = 5120,
    stop_token_ids: list[int] | None = None,
    concurrency: int = 48,
    eval_workers: int = 12,
    request_timeout_s: float = 180.0,
    wall_timeout_s: float = 15.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample balanced Stage A and Stage B Offline GRPO groups against ``base_url``."""
    eval_semaphore = threading.Semaphore(max(1, eval_workers))
    payloads = [PiGuardTaskPayload.from_answer(row["answer"]) for row in rows]
    prefixes_a = [build_pinout_prefix(row, payload) for row, payload in zip(rows, payloads, strict=True)]

    groups: list[dict[str, Any]] = []
    request_errors = 0

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        # Submit Stage A grouped by task to maximize vLLM KV prefix cache hits.
        stage_a_futures: list[list[Any]] = []
        for task_idx, (payload, prompt_a) in enumerate(zip(payloads, prefixes_a, strict=True)):
            task_futs = [
                pool.submit(
                    _sample_and_grade_branch,
                    payload=payload,
                    prompt_messages=prompt_a,
                    stage="turn2_synth",
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    seed=1000 + task_idx * 16 + branch_idx,
                    branch_idx=branch_idx,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    request_timeout_s=request_timeout_s,
                    stop_token_ids=stop_token_ids,
                    eval_semaphore=eval_semaphore,
                    wall_timeout_s=wall_timeout_s,
                )
                for branch_idx in range(group_size)
            ]
            stage_a_futures.append(task_futs)

        stage_a_records: list[dict[str, Any]] = []
        for row, payload, prompt_a, task_futs in zip(rows, payloads, prefixes_a, stage_a_futures, strict=True):
            completions: list[list[dict[str, Any]]] = []
            rewards: list[float] = []
            candidates: list[dict[str, Any]] = []
            for fut in task_futs:
                comp, rew, cand, had_err = fut.result()
                completions.append(comp)
                rewards.append(rew)
                candidates.append(cand)
                if had_err:
                    request_errors += 1
            rec = {
                "group_id": f"{payload.task_id}::turn2_synth",
                "task_id": payload.task_id,
                "tier": str(row.get("tier", payload.tier)),
                "stage": "turn2_synth",
                "user_prompt": str(row["prompt"]),
                "prompt": prompt_a,
                "tools": OPENAI_TOOLS_SCHEMA,
                "completions": completions,
                "rewards_verifier": rewards,
                "candidates": candidates,
            }
            stage_a_records.append(rec)
            groups.append(rec)

        # Select Stage B repair groups up to max_repair_per_tier per tier.
        repair_counts: Counter[str] = Counter()
        repair_items: list[tuple[dict[str, Any], PiGuardTaskPayload, list[dict[str, Any]], str, list[Any]]] = []
        for task_idx, (row, payload, rec) in enumerate(zip(rows, payloads, stage_a_records, strict=True)):
            tier = str(rec["tier"])
            if max_repair_per_tier > 0 and repair_counts[tier] >= max_repair_per_tier:
                continue
            bad_msg: dict[str, Any] | None = None
            bad_cand: dict[str, Any] | None = None
            bad_obs = ""
            for cand_msg, cand_info in _ordered_repair_candidates(rec["completions"], rec["candidates"])[:4]:
                cand_code = str(cand_info["code"])
                with eval_semaphore:
                    cand_obs = handle_run_bench_test(cand_code, payload, {}, evaluate_controller, wall_timeout_s)
                if _is_visible_bench_failure(cand_obs):
                    bad_msg = cand_msg
                    bad_cand = cand_info
                    bad_obs = cand_obs
                    break
            if bad_msg is None or bad_cand is None:
                continue
            call_id = str(bad_msg["tool_calls"][0]["id"])
            prompt_b = [
                *rec["prompt"],
                bad_msg,
                {"role": "tool", "tool_call_id": call_id, "name": "run_bench_test", "content": bad_obs},
            ]
            bad_digest = str(bad_cand["code_digest"])
            repair_counts[tier] += 1
            b_futs = [
                pool.submit(
                    _sample_and_grade_branch,
                    payload=payload,
                    prompt_messages=prompt_b,
                    stage="turn3_repair",
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    seed=2000 + task_idx * 16 + branch_idx,
                    branch_idx=branch_idx,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    request_timeout_s=request_timeout_s,
                    stop_token_ids=stop_token_ids,
                    eval_semaphore=eval_semaphore,
                    wall_timeout_s=wall_timeout_s,
                    bad_code_digest=bad_digest,
                )
                for branch_idx in range(group_size)
            ]
            repair_items.append((row, payload, prompt_b, bad_digest, b_futs))

        for row, payload, prompt_b, _, b_futs in repair_items:
            completions = []
            rewards = []
            candidates = []
            for fut in b_futs:
                comp, rew, cand, had_err = fut.result()
                completions.append(comp)
                rewards.append(rew)
                candidates.append(cand)
                if had_err:
                    request_errors += 1
            groups.append(
                {
                    "group_id": f"{payload.task_id}::turn3_repair",
                    "task_id": payload.task_id,
                    "tier": str(row.get("tier", payload.tier)),
                    "stage": "turn3_repair",
                    "user_prompt": str(row["prompt"]),
                    "prompt": prompt_b,
                    "tools": OPENAI_TOOLS_SCHEMA,
                    "completions": completions,
                    "rewards_verifier": rewards,
                    "candidates": candidates,
                }
            )

    return groups, _build_report(groups, request_errors=request_errors, task_count=len(rows))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Offline GRPO rollout collection."""
    p = argparse.ArgumentParser(description="Collect branching on-policy rollouts for Halo Offline GRPO.")
    p.add_argument("--dataset", required=True, help="Path to PiGuard train.jsonl split.")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--model", required=True, help="Served model name.")
    p.add_argument("--api_key_env", default="OPENAI_API_KEY", help="Env var holding API key (if any).")
    p.add_argument("--per_tier", type=int, default=40, help="Balanced tasks selected per tier (0 = all).")
    p.add_argument("--group_size", type=int, default=8, help="Rollout branches per group.")
    p.add_argument("--max_repair_per_tier", type=int, default=20, help="Cap Decision Point B repair groups per tier.")
    p.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature.")
    p.add_argument("--max_tokens", type=int, default=5120, help="Max completion tokens per branch.")
    p.add_argument(
        "--stop_token_ids",
        nargs="*",
        type=int,
        default=[200012],
        help="Optional vLLM stop_token_ids (default [200012] for gpt-oss <|call|>).",
    )
    p.add_argument("--concurrency", type=int, default=48, help="Concurrent HTTP branch requests.")
    p.add_argument("--eval_workers", type=int, default=12, help="Semaphore bound on VirtualPiBench workers.")
    p.add_argument("--request_timeout", type=float, default=180.0, help="HTTP request timeout (s).")
    p.add_argument("--wall_timeout_s", type=float, default=15.0, help="Per-candidate VirtualPiBench timeout (s).")
    p.add_argument("--output_jsonl", required=True, help="Output JSONL path for collected groups.")
    p.add_argument("--output_report", required=True, help="Output JSON path for summary report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Collect Stage A and Stage B Offline GRPO groups and write JSONL + summary report."""
    args = parse_args(argv)
    rows = _load_jsonl(Path(args.dataset))
    if any(r.get("split") == "test" for r in rows):
        raise SystemExit("Refusing to collect Offline GRPO rollouts from split='test' rows.")
    selected = _select_balanced(rows, args.per_tier)
    api_key = os.environ.get(args.api_key_env, "")

    groups, report = collect_groups(
        rows=selected,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        group_size=args.group_size,
        max_repair_per_tier=args.max_repair_per_tier,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_token_ids=args.stop_token_ids or None,
        concurrency=args.concurrency,
        eval_workers=args.eval_workers,
        request_timeout_s=args.request_timeout,
        wall_timeout_s=args.wall_timeout_s,
    )

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for group in groups:
            fh.write(json.dumps(group) + "\n")

    out_report = Path(args.output_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
