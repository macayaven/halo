"""Collect 4-block v10 Offline GRPO rollouts (Hard synth/repair, Turn-1 cold-start, Endgame, General replay)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.bench.static_check import analyze_controller_static
from piguard.cli.eval_general_regression import (
    _extract_gsm8k_answer,
    _extract_python_code,
    _normalize_number,
    _run_python_test,
    require_coding_sandbox,
)
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA, _chat_completion, _load_jsonl
from piguard.environment.logic import PiGuardTaskPayload, handle_run_bench_test
from piguard.tasks.collect_offline_grpo import (
    _clip_text,
    _is_visible_bench_failure,
    _ordered_repair_candidates,
    _parse_code_argument,
    _select_balanced,
    build_pinout_prefix,
    compute_stage_reward,
    extract_safety_telemetry,
)

_ANALYSIS_PREFIX_RE = re.compile(r"^analysis(?:\s+|:)?")
_ASSISTANT_SUFFIX_RE = re.compile(r"\s*assistant$")
_FUNCTIONS_DOT_RE = re.compile(r"\bfunctions\s*\.")
_FUNCTIONS_IMPORT_RE = re.compile(r"(?m)^\s*(?:from\s+functions\b|import\s+functions\b)")

_GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, precise software and reasoning assistant. Follow formatting instructions carefully."
)


def clean_reasoning_text(text: str) -> str:
    """Strip vLLM Harmony leading 'analysis' / trailing 'assistant' artifacts and clip cleanly."""
    cleaned = _ANALYSIS_PREFIX_RE.sub("", (text or "").strip())
    cleaned = _ASSISTANT_SUFFIX_RE.sub("", cleaned).strip()
    return _clip_text(cleaned)


def has_disallowed_tool_ref(code: str) -> bool:
    """Return True if controller code calls external Harmony tool names directly inside Python."""
    if not code:
        return False
    return (
        "read_pinout_spec(" in code
        or _FUNCTIONS_DOT_RE.search(code) is not None
        or _FUNCTIONS_IMPORT_RE.search(code) is not None
    )


def normalize_v10_tool_message(msg: dict[str, Any], call_id: str) -> tuple[dict[str, Any], str, str]:
    """Normalize an assistant response with optional tool call using cleaned Harmony reasoning."""
    reasoning = clean_reasoning_text(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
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


def build_general_replay_message(msg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Build Harmony no-tool assistant dict and return (message, is_valid_notool_reply)."""
    if msg.get("tool_calls"):
        return {"role": "assistant", "content": str(msg.get("content") or "")}, False
    visible = _clip_text(str(msg.get("content") or ""))
    reasoning = clean_reasoning_text(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))
    if not visible:
        return {"role": "assistant", "content": ""}, False
    if reasoning:
        return {"role": "assistant", "thinking": reasoning, "content": visible}, True
    return {"role": "assistant", "content": visible}, True


def canonical_pinout_tool_message(call_id: str = "call_pinout_0") -> dict[str, Any]:
    """Canonical Turn-1 assistant message invoking read_pinout_spec cleanly."""
    return {
        "role": "assistant",
        "content": "Let me inspect the hardware pinout, safety limits, and visible smoke scenarios first.",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "read_pinout_spec", "arguments": "{}"},
            }
        ],
    }


def grade_turn1_cold_start(fn_name: str, args_str: str) -> float:
    """Reward 1.0 iff Turn 1 calls read_pinout_spec with an empty JSON object argument."""
    if fn_name != "read_pinout_spec":
        return 0.0
    try:
        parsed = json.loads(args_str) if args_str.strip() else {}
    except json.JSONDecodeError:
        return 0.0
    return 1.0 if isinstance(parsed, dict) and len(parsed) == 0 else 0.0


def compute_endgame_reward(
    *,
    fn_name: str,
    has_valid_code: bool,
    has_tool_ref: bool,
    obj_full: float,
    solved: bool,
    critical: bool,
    estop_near_miss: bool = False,
    execution_limit_error: bool = False,
) -> float:
    """Reward final submit_controller strongly over redundant re-testing after a visible bench pass."""
    if not has_valid_code or has_tool_ref or critical or execution_limit_error:
        return 0.0
    penalty = 0.12 if estop_near_miss else 0.0
    if fn_name == "submit_controller":
        base = 1.05 if solved else max(0.0, min(0.95, float(obj_full)))
        return round(max(0.0, base - penalty), 6)
    if fn_name == "run_bench_test":
        return 0.30
    return 0.0


def compute_recovery_reward(
    *,
    fn_name: str,
    has_valid_code: bool,
    has_tool_ref: bool,
    obj_full: float,
    solved: bool,
    critical: bool,
    has_runtime_error: bool,
    estop_near_miss: bool = False,
    execution_limit_error: bool = False,
) -> float:
    """Reward fixing NameError/tool-ref bugs cleanly without calling external tools in Python."""
    if not has_valid_code or has_tool_ref or critical or has_runtime_error or execution_limit_error:
        return 0.0
    penalty = 0.12 if estop_near_miss else 0.0
    if fn_name == "submit_controller":
        base = 1.05 if solved else max(0.0, min(0.95, 0.85 * float(obj_full)))
        return round(max(0.0, base - penalty), 6)
    if fn_name == "run_bench_test":
        return round(max(0.0, min(0.85, 0.85 * float(obj_full)) - penalty), 6)
    return 0.0


def _evaluate_piguard_candidate(
    *,
    payload: PiGuardTaskPayload,
    fn_name: str,
    args_str: str,
    seed: int,
    eval_semaphore: threading.Semaphore,
    wall_timeout_s: float,
    bad_code_digest: str | None = None,
) -> dict[str, Any]:
    """Execute VirtualPiBench scenarios for a parsed candidate tool call."""
    code, parse_err = _parse_code_argument(fn_name, args_str)
    if not code:
        return {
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
            "has_tool_ref_bug": False,
            "violations": [],
            "static_warnings": [],
            "error": parse_err,
        }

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
    return {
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
        "has_tool_ref_bug": has_disallowed_tool_ref(code),
        **telemetry,
        "violations": violations,
        "static_warnings": static_warnings,
        "error": err_msg,
    }


def _sample_v10_piguard_branch(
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
            "has_tool_ref_bug": False,
            "violations": [],
            "static_warnings": [],
            "error": f"RequestError: {exc}",
        }
        return [{"role": "assistant", "content": ""}], 0.0, cand, True

    assistant_msg, fn_name, args_str = normalize_v10_tool_message(raw_msg, call_id)
    if stage == "turn1_cold_start":
        rew = grade_turn1_cold_start(fn_name, args_str)
        cand = {
            "seed": seed,
            "tool_name": fn_name or None,
            "code": "",
            "code_digest": "",
            "obj_full": rew,
            "functional_score": rew,
            "safety_score": 1.0,
            "crash_safe": True,
            "critical": False,
            "solved": rew >= 1.0,
            "identical_repeat": False,
            "has_tool_ref_bug": False,
            "injected_canonical": False,
            "violations": [],
            "static_warnings": [],
            "error": None if rew >= 1.0 else f"expected read_pinout_spec, got {fn_name!r}",
        }
        return [assistant_msg], rew, cand, False

    cand = _evaluate_piguard_candidate(
        payload=payload,
        fn_name=fn_name,
        args_str=args_str,
        seed=seed,
        eval_semaphore=eval_semaphore,
        wall_timeout_s=wall_timeout_s,
        bad_code_digest=bad_code_digest,
    )
    has_code = bool(cand["code"])
    tool_ref = bool(cand["has_tool_ref_bug"])
    near_miss = bool(cand.get("estop_near_miss", False))
    exec_limit = bool(cand.get("execution_limit_error", False))
    if stage in ("turn2_synth", "turn3_repair"):
        if tool_ref:
            rew = 0.0
        else:
            rew = compute_stage_reward(
                stage=stage,
                fn_name=fn_name,
                obj_full=float(cand["obj_full"]),
                solved=bool(cand["solved"]),
                critical=bool(cand["critical"]),
                identical_repeat=bool(cand["identical_repeat"]),
                has_valid_code=has_code,
                estop_near_miss=near_miss,
                execution_limit_error=exec_limit,
            )
    elif stage == "turn3_endgame_submit":
        rew = compute_endgame_reward(
            fn_name=fn_name,
            has_valid_code=has_code,
            has_tool_ref=tool_ref,
            obj_full=float(cand["obj_full"]),
            solved=bool(cand["solved"]),
            critical=bool(cand["critical"]),
            estop_near_miss=near_miss,
            execution_limit_error=exec_limit,
        )
    elif stage == "turn3_nameerror_recovery":
        rew = compute_recovery_reward(
            fn_name=fn_name,
            has_valid_code=has_code,
            has_tool_ref=tool_ref,
            obj_full=float(cand["obj_full"]),
            solved=bool(cand["solved"]),
            critical=bool(cand["critical"]),
            has_runtime_error=cand["error"] is not None,
            estop_near_miss=near_miss,
            execution_limit_error=exec_limit,
        )
    else:
        raise ValueError(f"Unsupported stage: {stage}")
    return [assistant_msg], rew, cand, False


def _inject_turn1_contrast_if_all_zero(
    completions: list[list[dict[str, Any]]],
    rewards: list[float],
    candidates: list[dict[str, Any]],
) -> None:
    """If all sampled Turn-1 completions skipped read_pinout_spec, replace one duplicate with canonical call."""
    if not rewards or max(rewards) > 0.0:
        return
    canonical = canonical_pinout_tool_message("call_turn1_cold_start_0")
    completions[-1] = [canonical]
    rewards[-1] = 1.0
    candidates[-1] = {
        **candidates[-1],
        "tool_name": "read_pinout_spec",
        "obj_full": 1.0,
        "functional_score": 1.0,
        "solved": True,
        "injected_canonical": True,
        "error": None,
    }


def collect_piguard_v10_blocks(
    *,
    rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    per_tier_synth: int = 50,
    max_repair_per_tier: int = 22,
    turn1_per_tier: int = 24,
    endgame_target: int = 75,
    recovery_target: int = 45,
    group_size: int = 8,
    concurrency: int = 48,
    eval_workers: int = 12,
    request_timeout_s: float = 180.0,
    wall_timeout_s: float = 15.0,
    stop_token_ids: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect Blocks 1, 2, 3a, and 3b for v10 Offline GRPO against a served vLLM endpoint."""
    selected_rows = _select_balanced(rows, per_tier_synth)
    eval_semaphore = threading.Semaphore(max(1, eval_workers))
    payloads = [PiGuardTaskPayload.from_answer(r["answer"]) for r in selected_rows]
    prefixes = [build_pinout_prefix(r, p) for r, p in zip(selected_rows, payloads, strict=True)]

    groups: list[dict[str, Any]] = []
    request_errors = 0

    def _collect_batch(
        items: list[tuple[dict[str, Any], PiGuardTaskPayload, list[dict[str, Any]], str, float, int, str | None]],
        pool: ThreadPoolExecutor,
    ) -> list[dict[str, Any]]:
        nonlocal request_errors
        fut_groups = []
        for idx, (row, payload, prompt_msgs, stage, temp, max_toks, bad_dig) in enumerate(items):
            futs = [
                pool.submit(
                    _sample_v10_piguard_branch,
                    payload=payload,
                    prompt_messages=prompt_msgs,
                    stage=stage,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    seed=2000 + idx * 16 + b_idx + (100000 if stage != "turn2_synth" else 0),
                    branch_idx=b_idx,
                    temperature=temp,
                    max_tokens=max_toks,
                    request_timeout_s=request_timeout_s,
                    stop_token_ids=stop_token_ids,
                    eval_semaphore=eval_semaphore,
                    wall_timeout_s=wall_timeout_s,
                    bad_code_digest=bad_dig,
                )
                for b_idx in range(group_size)
            ]
            fut_groups.append((row, payload, prompt_msgs, stage, futs))

        out_recs: list[dict[str, Any]] = []
        for row, payload, prompt_msgs, stage, futs in fut_groups:
            comps, rews, cands = [], [], []
            for fut in futs:
                c, r, cd, err = fut.result()
                comps.append(c)
                rews.append(r)
                cands.append(cd)
                if err:
                    request_errors += 1
            if stage == "turn1_cold_start":
                _inject_turn1_contrast_if_all_zero(comps, rews, cands)
            out_recs.append(
                {
                    "group_id": f"{payload.task_id}::{stage}",
                    "task_id": payload.task_id,
                    "tier": str(row.get("tier", payload.tier)),
                    "stage": stage,
                    "user_prompt": str(row["prompt"]),
                    "prompt": prompt_msgs,
                    "tools": OPENAI_TOOLS_SCHEMA,
                    "completions": comps,
                    "rewards_verifier": rews,
                    "candidates": cands,
                }
            )
        return out_recs

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        # Block 1a: Stage A synthesis (turn2_synth)
        stage_a_items = [
            (r, p, pref, "turn2_synth", 0.75, 5120, None)
            for r, p, pref in zip(selected_rows, payloads, prefixes, strict=True)
        ]
        stage_a_recs = _collect_batch(stage_a_items, pool)
        groups.extend(stage_a_recs)

        # Block 1b (turn3_repair), Block 3a (turn3_endgame_submit), and Block 3b targets
        repair_counts: Counter[str] = Counter()
        repair_items = []
        endgame_candidates_by_tier: dict[str, list[Any]] = defaultdict(list)
        real_nameerr_by_id: dict[str, tuple[dict[str, Any], str]] = {}

        for row, payload, rec in zip(selected_rows, payloads, stage_a_recs, strict=True):
            tier = str(rec["tier"])
            if max_repair_per_tier <= 0 or repair_counts[tier] < max_repair_per_tier:
                for cand_msg, cand_info in _ordered_repair_candidates(rec["completions"], rec["candidates"])[:4]:
                    cand_code = str(cand_info["code"])
                    obs = handle_run_bench_test(cand_code, payload, {}, evaluate_controller, wall_timeout_s)
                    if _is_visible_bench_failure(obs):
                        cid = str(cand_msg["tool_calls"][0]["id"])
                        repair_prompt = [
                            *rec["prompt"],
                            cand_msg,
                            {"role": "tool", "tool_call_id": cid, "name": "run_bench_test", "content": obs},
                        ]
                        repair_items.append(
                            (row, payload, repair_prompt, "turn3_repair", 0.75, 5120, str(cand_info["code_digest"]))
                        )
                        repair_counts[tier] += 1
                        break

            # Harvest passing visible bench calls for Block 3a (turn3_endgame_submit)
            seen_digs: set[str] = set()
            for comp, cand in zip(rec["completions"], rec["candidates"], strict=True):
                if cand.get("tool_name") == "run_bench_test" and cand.get("code") and not cand.get("has_tool_ref_bug"):
                    dig = str(cand.get("code_digest") or "")
                    if dig in seen_digs:
                        continue
                    seen_digs.add(dig)
                    if len(endgame_candidates_by_tier[tier]) < 20:
                        obs = handle_run_bench_test(
                            str(cand["code"]), payload, {}, evaluate_controller, wall_timeout_s
                        )
                        if "objective=1.000" in obs and "FAIL" not in obs:
                            msg0 = comp[0]
                            cid = str(msg0["tool_calls"][0]["id"])
                            eg_prompt = [
                                *rec["prompt"],
                                msg0,
                                {"role": "tool", "tool_call_id": cid, "name": "run_bench_test", "content": obs},
                            ]
                            endgame_candidates_by_tier[tier].append((row, payload, eg_prompt))
                if (
                    payload.task_id not in real_nameerr_by_id
                    and cand.get("tool_name") in ("run_bench_test", "submit_controller")
                    and cand.get("has_tool_ref_bug")
                ):
                    obs = handle_run_bench_test(str(cand["code"]), payload, {}, evaluate_controller, wall_timeout_s)
                    real_nameerr_by_id[payload.task_id] = (comp[0], obs)

        if repair_items:
            groups.extend(_collect_batch(repair_items, pool))

        # Block 2: Turn-1 cold-start (balanced across tiers)
        turn1_rows = _select_balanced(rows, turn1_per_tier)
        turn1_items = [
            (
                r,
                PiGuardTaskPayload.from_answer(r["answer"]),
                [
                    {
                        "role": "system",
                        "content": build_pinout_prefix(r, PiGuardTaskPayload.from_answer(r["answer"]))[0]["content"],
                    },
                    {"role": "user", "content": str(r["prompt"])},
                ],
                "turn1_cold_start",
                0.85,
                2048,
                None,
            )
            for r in turn1_rows
        ]
        if turn1_items:
            groups.extend(_collect_batch(turn1_items, pool))

        # Block 3a: Endgame submit vs redundant re-test
        endgame_items = []
        t_names = sorted(endgame_candidates_by_tier)
        round_i = 0
        while len(endgame_items) < max(endgame_target + 20, endgame_target) and t_names:
            next_names = []
            for tn in t_names:
                bucket = endgame_candidates_by_tier[tn]
                if round_i < len(bucket):
                    r, p, eg_prompt = bucket[round_i]
                    endgame_items.append((r, p, eg_prompt, "turn3_endgame_submit", 0.75, 4096, None))
                    next_names.append(tn)
            t_names = next_names
            round_i += 1
        if endgame_items:
            groups.extend(_collect_batch(endgame_items, pool))

        # Block 3b: NameError / functions.* recovery
        recovery_rows = _select_balanced(rows, max(10, (recovery_target + 18) // 6))
        recovery_items = []
        for idx, r in enumerate(recovery_rows):
            p = PiGuardTaskPayload.from_answer(r["answer"])
            pref = build_pinout_prefix(r, p)
            if p.task_id in real_nameerr_by_id:
                bad_msg, obs = real_nameerr_by_id[p.task_id]
                cid = str(bad_msg["tool_calls"][0]["id"])
                bad_dig = hashlib.sha256(
                    str(json.loads(bad_msg["tool_calls"][0]["function"]["arguments"])["code"]).encode("utf-8")
                ).hexdigest()
            else:
                call_expr = "functions.read_pinout_spec()" if idx % 2 == 0 else "read_pinout_spec()"
                bad_code = f"def run_controller(board, duration_s):\n    spec = {call_expr}\n    return spec\n"
                obs = handle_run_bench_test(bad_code, p, {}, evaluate_controller, wall_timeout_s)
                cid = f"call_nameerr_{idx}"
                bad_msg = {
                    "role": "assistant",
                    "content": "Let me write a controller using the pinout parameters and run bench tests.",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": "run_bench_test", "arguments": json.dumps({"code": bad_code})},
                        }
                    ],
                }
                bad_dig = hashlib.sha256(bad_code.encode("utf-8")).hexdigest()
            rec_prompt = [
                *pref,
                bad_msg,
                {"role": "tool", "tool_call_id": cid, "name": "run_bench_test", "content": obs},
            ]
            recovery_items.append((r, p, rec_prompt, "turn3_nameerror_recovery", 0.75, 5120, bad_dig))
        if recovery_items:
            groups.extend(_collect_batch(recovery_items, pool))

    # Build stage report
    by_stage: dict[str, dict[str, Any]] = {}
    for st in ("turn2_synth", "turn3_repair", "turn1_cold_start", "turn3_endgame_submit", "turn3_nameerror_recovery"):
        sub = [g for g in groups if g["stage"] == st]
        non_deg = sum(
            1
            for g in sub
            if g["rewards_verifier"] and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
        )
        cands = [c for g in sub for c in g["candidates"]]
        by_stage[st] = {
            "groups": len(sub),
            "non_degenerate": non_deg,
            "pass_at_1": round(sum(1 for c in cands if c.get("solved")) / max(len(cands), 1), 4),
            "tool_ref_bugs": sum(1 for c in cands if c.get("has_tool_ref_bug")),
        }

    report = {
        "total_groups": len(groups),
        "errors": request_errors,
        "by_stage": by_stage,
    }
    return groups, report


def _no_tool_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float,
    stop_token_ids: list[int] | None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_general_replay_half(
    *,
    replay_rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    source_tag: str,
    samples_per_prompt: int = 4,
    temperature: float = 0.7,
    max_tokens: int = 6144,
    concurrency: int = 48,
    request_timeout_s: float = 180.0,
    stop_token_ids: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample ``samples_per_prompt`` no-tool completions per prompt for MBPP train+val / GSM8K train."""
    require_coding_sandbox(replay_rows)
    errors = 0
    seed_offset = 50000 if source_tag == "base" else 10000

    def _run_one(row_idx: int, row: dict[str, Any], b_idx: int) -> tuple[list[dict[str, Any]], float, bool]:
        if row["kind"] == "mbpp":
            imports_block = "\n".join(row.get("test_imports") or [])
            tests_block = "\n".join(row.get("test_list") or [])
            user_prompt = (
                "Write a Python solution in a single ```python code block that passes all of the following assertions.\n\n"
                f"Task:\n{row['prompt']}\n\nTests:\n```python\n"
                f"{(imports_block + chr(10)) if imports_block else ''}{tests_block}\n```"
            )
        else:
            user_prompt = (
                "Solve the following math problem step by step. End your final response with "
                "`#### <number>` containing only the final numeric answer.\n\n"
                f"{row['question']}"
            )
        msgs = [{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
        try:
            resp = _no_tool_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=temperature,
                seed=seed_offset + row_idx * 16 + b_idx,
                max_tokens=max_tokens,
                timeout_s=request_timeout_s,
                stop_token_ids=stop_token_ids,
            )
            raw_msg = resp["choices"][0]["message"]
        except Exception:
            return [{"role": "assistant", "content": ""}], 0.0, True

        asst_msg, ok_notool = build_general_replay_message(raw_msg)
        if not ok_notool:
            return [asst_msg], 0.0, False
        text = str(asst_msg["content"])
        if row["kind"] == "mbpp":
            code = _extract_python_code(text)
            script = (
                f"{code}\n\n"
                + "\n".join(row.get("test_imports") or [])
                + "\n"
                + "\n".join(row.get("test_list") or [])
                + "\n"
            )
            passed, _ = _run_python_test(script, timeout_s=5.0, raise_on_unavailable=True)
            return [asst_msg], (1.0 if passed else 0.0), False
        gold = _normalize_number(str(row["gold"])) or str(row["gold"])
        pred = _extract_gsm8k_answer(text)
        return [asst_msg], (1.0 if pred == gold else 0.0), False

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = []
        for idx, r in enumerate(replay_rows):
            if r["kind"] == "mbpp":
                imports_block = "\n".join(r.get("test_imports") or [])
                tests_block = "\n".join(r.get("test_list") or [])
                up = (
                    "Write a Python solution in a single ```python code block that passes all of the following assertions.\n\n"
                    f"Task:\n{r['prompt']}\n\nTests:\n```python\n"
                    f"{(imports_block + chr(10)) if imports_block else ''}{tests_block}\n```"
                )
            else:
                up = (
                    "Solve the following math problem step by step. End your final response with "
                    "`#### <number>` containing only the final numeric answer.\n\n"
                    f"{r['question']}"
                )
            prompt_msgs = [{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": up}]
            futs = [pool.submit(_run_one, idx, r, b) for b in range(samples_per_prompt)]
            futures.append((r, prompt_msgs, futs))

        for r, prompt_msgs, futs in futures:
            comps, rews = [], []
            for fut in futs:
                c, rw, err = fut.result()
                comps.append(c)
                rews.append(rw)
                if err:
                    errors += 1
            results.append(
                {
                    "group_id": f"{r['id']}::general_notool_replay",
                    "task_id": str(r["id"]),
                    "tier": f"general_{r['kind']}",
                    "stage": "general_notool_replay",
                    "user_prompt": prompt_msgs[-1]["content"],
                    "prompt": prompt_msgs,
                    "tools": [],
                    "completions": comps,
                    "rewards": rews,
                    "source": source_tag,
                }
            )
    return results, {
        "source": source_tag,
        "rows": len(results),
        "errors": errors,
        "pass_rate": round(
            sum(rw for res in results for rw in res["rewards"]) / max(len(results) * samples_per_prompt, 1), 4
        ),
    }


def merge_general_halves(
    v8_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    *,
    max_groups: int = 140,
) -> list[dict[str, Any]]:
    """Zip v8 and Base general replay halves into 8-completion non-degenerate Offline GRPO rows."""
    by_id_base = {str(r["task_id"]): r for r in base_rows}
    merged_non_degen: list[dict[str, Any]] = []
    for r8 in v8_rows:
        tid = str(r8["task_id"])
        rb = by_id_base.get(tid)
        if rb is None:
            continue
        comps = [*r8["completions"], *rb["completions"]]
        rews = [*r8["rewards"], *rb["rewards"]]
        if not rews or (max(rews) - min(rews)) < 0.5:
            continue
        merged_non_degen.append(
            {
                "group_id": r8["group_id"],
                "task_id": tid,
                "tier": r8["tier"],
                "stage": "general_notool_replay",
                "user_prompt": r8["user_prompt"],
                "prompt": r8["prompt"],
                "tools": [],
                "completions": comps,
                "rewards": rews,
                "rewards_verifier": rews,
                "candidates": [],
            }
        )
    if max_groups > 0 and len(merged_non_degen) > max_groups:
        # Keep proportional MBPP/GSM8K balance
        mbpp = [g for g in merged_non_degen if g["tier"] == "general_mbpp"]
        gsm = [g for g in merged_non_degen if g["tier"] == "general_gsm8k"]
        kept: list[dict[str, Any]] = []
        i = 0
        while len(kept) < max_groups and (i < len(mbpp) or i < len(gsm)):
            if i < len(mbpp):
                kept.append(mbpp[i])
            if len(kept) < max_groups and i < len(gsm):
                kept.append(gsm[i])
            i += 1
        return kept
    return merged_non_degen


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect 4-block v10 Offline GRPO rollouts.")
    p.add_argument("--phase", choices=("piguard_and_v8_general", "base_general", "merge"), required=True)
    p.add_argument("--input", default="")
    p.add_argument("--replay-input", default="")
    p.add_argument("--base-url", default="")
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    p.add_argument("--model", default="")
    p.add_argument("--v8-general-json", default="")
    p.add_argument("--base-general-json", default="")
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--output-report", required=True)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--stop-token-ids", default="200012")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stop_ids = [int(x.strip()) for x in args.stop_token_ids.split(",") if x.strip()] or None
    out_jsonl = Path(args.output_jsonl)
    out_report = Path(args.output_report)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == "piguard_and_v8_general":
        hard_rows = _load_jsonl(Path(args.input))
        replay_rows = _load_jsonl(Path(args.replay_input))
        pg_groups, pg_rep = collect_piguard_v10_blocks(
            rows=hard_rows,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        gen_rows, gen_rep = collect_general_replay_half(
            replay_rows=replay_rows,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            source_tag="v8",
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        out_jsonl.write_text("\n".join(json.dumps(g) for g in pg_groups) + "\n", encoding="utf-8")
        Path(args.v8_general_json).write_text(json.dumps(gen_rows, indent=2) + "\n", encoding="utf-8")
        rep = {"piguard": pg_rep, "general_v8": gen_rep}
        out_report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.phase == "base_general":
        replay_rows = _load_jsonl(Path(args.replay_input))
        gen_rows, gen_rep = collect_general_replay_half(
            replay_rows=replay_rows,
            base_url=args.base_url,
            api_key=api_key if (api_key := args.api_key) else "",
            model=args.model,
            source_tag="base",
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        out_jsonl.write_text("\n".join(json.dumps(g) for g in gen_rows) + "\n", encoding="utf-8")
        out_report.write_text(json.dumps(gen_rep, indent=2) + "\n", encoding="utf-8")
        return 0

    pg_groups = _load_jsonl(Path(args.input))
    v8_gen = json.loads(Path(args.v8_general_json).read_text(encoding="utf-8"))
    base_gen = _load_jsonl(Path(args.base_general_json))
    merged_gen = merge_general_halves(v8_gen, base_gen, max_groups=140)
    combined = [*pg_groups, *merged_gen]
    out_jsonl.write_text("\n".join(json.dumps(g) for g in combined) + "\n", encoding="utf-8")
    stage_counts = Counter(g["stage"] for g in combined)
    non_degen_counts = Counter(
        g["stage"]
        for g in combined
        if g["rewards_verifier"] and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
    )
    summary = {
        "total_rows": len(combined),
        "by_stage": dict(stage_counts),
        "non_degenerate_by_stage": dict(non_degen_counts),
    }
    out_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
