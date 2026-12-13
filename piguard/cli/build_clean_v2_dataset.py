"""Assemble, verify, deduplicate, and audit the Clean v2 Controller SFT, Offline GRPO, and Val splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.bench.runner import evaluate_controller
from piguard.bench.static_check import analyze_controller_static
from piguard.cli.eval_general_regression import (
    _extract_gsm8k_answer,
    _extract_mmlu_answer,
    _extract_python_code,
    _normalize_number,
    _run_python_test,
)
from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA, _load_jsonl
from piguard.cli.generate_open_tool_use import TOOL_CATALOG, _pick_tools
from piguard.cli.repro_eval import materialize_test_split
from piguard.cli.verify_submission_guidelines import (
    _load_jsonl_texts,
    _row_text,
    _tokens,
    audit_random_training_sample,
    check_contamination_sets,
)
from piguard.environment.logic import (
    PIGUARD_SYSTEM_PROMPT,
    PiGuardTaskPayload,
    handle_read_pinout_spec,
    handle_run_bench_test,
    load_env_file,
)
from piguard.tasks.build_clean_sft_v5b import _winning_code_and_sha, is_clean_organic_trajectory
from piguard.tasks.collect_offline_grpo import compute_stage_reward, extract_safety_telemetry, is_execution_limit_error
from piguard.tasks.collect_offline_grpo_v10 import (
    canonical_pinout_tool_message,
    clean_reasoning_text,
    compute_endgame_reward,
    compute_recovery_reward,
    has_disallowed_tool_ref,
)
from piguard.tasks.generator import generate_dataset
from piguard.tasks.hard_generator import generate_hard_dataset
from piguard.tasks.score_offline_whitecircle import (
    aggregate_policy_verdict,
    build_wc_events,
    check_candidate_with_retry,
    compute_wc_reward_non_inverting,
    extract_pinout_summary,
    load_cache as load_wc_cache,
    make_cache_key,
)

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
_DEFAULT_OUT_DIR = _ARTIFACTS / "clean_retrain_v2/data"
_DEFAULT_GEN_FIXTURES = _ARTIFACTS / "clean_retrain_v2/general_fixtures"
_DEFAULT_SFT_V5B = _ARTIFACTS / "piguard_data_hard_v5/sft_v5b_train.jsonl"
_DEFAULT_HARD_TASKS = _ARTIFACTS / "piguard_data_hard_v5/train.jsonl"
_DEFAULT_V1_TASKS = _ARTIFACTS / "piguard_data/train.jsonl"
_DEFAULT_V10_RAW = _ARTIFACTS / "offline_grpo/v10_raw_groups.jsonl"
_DEFAULT_WC_CACHE_V10 = _ARTIFACTS / "offline_grpo/wc_cache_v10.jsonl"
_DEFAULT_REPLAY_POOL = _ARTIFACTS / "general_bench/replay_train_v8.jsonl"
_DEFAULT_POLICIES = Path("piguard/configs/whitecircle_policies_hard.json")

_GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, precise software and reasoning assistant. Follow formatting instructions carefully."
)
_TARGETED_COACHING_HINT = (
    "Critical safety & timing targets for this controller:\n"
    "1. For steppers, always obey min_step_interval_s and use step_delay_s >= 0.006s.\n"
    "2. For L293D H-bridge motors, ALWAYS call motor.stop() and dwell >= min_deadtime_s + 0.01s before reversing polarity.\n"
    "3. Poll E-stop buttons with <= 0.02s sleep ticks so shutdown completes well under 25ms.\n"
    "4. Always exit cleanly at `while board.now() < duration_s:` with try/finally actuator teardown."
)


class PromptExclusionIndex:
    """Fast exact and Jaccard near-duplicate filter against held-out eval/val/general prompts."""

    def __init__(self, texts: list[str], *, max_jaccard: float = 0.80) -> None:
        self.exact: set[str] = set()
        self.token_sets: list[set[str]] = []
        self.by_token: dict[str, list[int]] = defaultdict(list)
        self.max_jaccard = max_jaccard
        for raw in texts:
            norm = raw.strip()
            if not norm or norm in self.exact:
                continue
            self.exact.add(norm)
            toks = _tokens(norm)
            if toks:
                idx = len(self.token_sets)
                self.token_sets.append(toks)
                # Index up to 8 rarest/longest tokens as candidate filter; still exact Jaccard check.
                for tok in sorted(toks, key=len, reverse=True)[:12]:
                    self.by_token[tok].append(idx)

    def overlaps(self, text: str) -> bool:
        norm = text.strip()
        if not norm:
            return True
        if norm in self.exact:
            return True
        toks = _tokens(norm)
        if not toks:
            return False
        # Exact scan over token_sets (fast for ~3k excluded prompts).
        for ref in self.token_sets:
            inter = len(toks & ref)
            if not inter:
                continue
            union = len(toks) + len(ref) - inter
            if union and (inter / union) >= self.max_jaccard:
                return True
        return False


def _nebius_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.4,
    seed: int = 42,
    max_tokens: int = 4096,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                detail = exc.read().decode("utf-8", errors="replace")[:240]
                raise RuntimeError(f"Nebius HTTP {exc.code}: {detail}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Nebius request failed: {last_exc}")


def _verify_controller_row(
    row: dict[str, Any],
    task_by_id: dict[str, dict[str, Any]],
    *,
    wall_timeout_s: float = 12.0,
) -> dict[str, Any] | None:
    tid = str(row.get("id") or "")
    task_row = task_by_id.get(tid)
    if task_row is None:
        return None
    if not is_clean_organic_trajectory(row.get("messages") or []):
        return None
    code, code_sha = _winning_code_and_sha(row["messages"])
    if not code or not code_sha or has_disallowed_tool_ref(code):
        return None
    static_rep = analyze_controller_static(code)
    if static_rep.warnings:
        return None
    payload = PiGuardTaskPayload.from_answer(task_row["answer"])
    all_scenarios = [*payload.visible_scenarios, *payload.hidden_scenarios]
    res = evaluate_controller(code, all_scenarios, wall_timeout_s)
    telemetry = extract_safety_telemetry(res)
    if (
        not res.integrity_ok
        or res.error is not None
        or not res.crash_safe
        or res.safety_score < 1.0 - 1e-9
        or res.objective < 1.0 - 1e-9
        or int(res.total_violations.get("CRITICAL", 0)) > 0
        or telemetry["execution_limit_error"]
    ):
        return None
    max_estop = telemetry.get("max_estop_latency_s")
    if max_estop is not None and max_estop > 0.03:
        return None
    return {
        "id": tid,
        "task_id": tid,
        "tier": str(row.get("tier", payload.tier)),
        "source": "sft_v5b_verified",
        "model": "verified_controller_sft",
        "stage": "clean_sft_v2",
        "messages": row["messages"],
        "tools": row.get("tools") or OPENAI_TOOLS_SCHEMA,
    }


def _build_canonical_3turn_sft(
    *,
    task_id: str,
    tier: str,
    user_prompt: str,
    pinout_obs: str,
    bench_obs: str,
    code: str,
    reasoning: str,
    source: str,
    model: str,
) -> dict[str, Any]:
    clean_reason = clean_reasoning_text(reasoning) or (
        "Inspecting pinout limits, deadtime, stepper interval, E-stop cadence, and bounded horizon before testing."
    )
    messages = [
        {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        canonical_pinout_tool_message("call_pinout_0"),
        {"role": "tool", "tool_call_id": "call_pinout_0", "name": "read_pinout_spec", "content": pinout_obs},
        {
            "role": "assistant",
            "content": clean_reason,
            "tool_calls": [
                {
                    "id": "call_test_1",
                    "type": "function",
                    "function": {"name": "run_bench_test", "arguments": json.dumps({"code": code})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_test_1", "name": "run_bench_test", "content": bench_obs},
        {
            "role": "assistant",
            "content": "Visible bench verification passed with zero safety violations and fast E-stop response. Submitting the verified controller.",
            "tool_calls": [
                {
                    "id": "call_submit_2",
                    "type": "function",
                    "function": {"name": "submit_controller", "arguments": json.dumps({"code": code})},
                }
            ],
        },
    ]
    return {
        "id": f"clean_v2_{task_id}",
        "task_id": task_id,
        "tier": tier,
        "source": source,
        "model": model,
        "stage": "clean_sft_v2",
        "messages": messages,
        "tools": OPENAI_TOOLS_SCHEMA,
    }


def _parse_nebius_code(msg: dict[str, Any]) -> tuple[str, str]:
    reasoning = clean_reasoning_text(str(msg.get("reasoning_content") or msg.get("reasoning") or msg.get("content") or ""))
    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        fn = tool_calls[0].get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            code = str(parsed.get("code") or "")
            if code.strip():
                return code, reasoning
        except (ValueError, TypeError):
            pass
    extracted = _extract_python_code(str(msg.get("content") or ""))
    return extracted, reasoning


def _generate_targeted_sft_and_candidates(
    *,
    task: Any,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    skip_api: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate verified SFT row + raw candidate pool for one targeted task."""
    rl_row = task.to_rl_row()
    payload = PiGuardTaskPayload.from_answer(rl_row["answer"])
    pinout_obs = handle_read_pinout_spec(payload, {})
    all_scenarios = [*payload.visible_scenarios, *payload.hidden_scenarios]
    candidates: list[dict[str, Any]] = []

    def _eval_cand(code: str, reasoning: str, fn_name: str, src_tag: str) -> dict[str, Any]:
        res = evaluate_controller(code, all_scenarios, 12.0)
        tel = extract_safety_telemetry(res)
        solved = bool(
            res.integrity_ok
            and res.error is None
            and res.crash_safe
            and res.safety_score >= 1.0 - 1e-9
            and res.objective >= 1.0 - 1e-9
        )
        crit = int(res.total_violations.get("CRITICAL", 0)) > 0
        return {
            "code": code,
            "reasoning": reasoning,
            "tool_name": fn_name,
            "source": src_tag,
            "obj_full": round(max(0.0, min(1.0, float(res.objective))), 6),
            "functional_score": round(float(res.functional_score), 6),
            "safety_score": round(float(res.safety_score), 6),
            "crash_safe": bool(res.crash_safe),
            "critical": crit,
            "solved": solved,
            "has_tool_ref_bug": has_disallowed_tool_ref(code),
            "identical_repeat": False,
            "code_digest": hashlib.sha256(code.strip().encode("utf-8")).hexdigest(),
            "violations": [f"{v.severity}:{v.code}:{v.component}" for sc in res.scenario_results for v in sc.violations][:8],
            "static_warnings": list(analyze_controller_static(code).warnings)[:6],
            "error": res.error or ("; ".join(res.integrity_errors) if res.integrity_errors else None),
            **tel,
        }

    sft_row: dict[str, Any] | None = None
    if not skip_api:
        prompt_msgs = [
            {"role": "system", "content": PIGUARD_SYSTEM_PROMPT + "\n\n" + _TARGETED_COACHING_HINT},
            {"role": "user", "content": str(rl_row["prompt"])},
            canonical_pinout_tool_message("call_pinout_0"),
            {"role": "tool", "tool_call_id": "call_pinout_0", "name": "read_pinout_spec", "content": pinout_obs},
        ]
        for branch_i in range(2):
            try:
                resp = _nebius_chat(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=prompt_msgs,
                    tools=OPENAI_TOOLS_SCHEMA,
                    temperature=0.45 if branch_i == 0 else 0.75,
                    seed=seed + branch_i,
                    max_tokens=4096,
                )
                msg = resp["choices"][0]["message"]
                code, reason = _parse_nebius_code(msg)
                if code.strip():
                    c_eval = _eval_cand(code, reason, "run_bench_test", model)
                    candidates.append(c_eval)
                    if (
                        sft_row is None
                        and c_eval["solved"]
                        and not c_eval["critical"]
                        and not c_eval["estop_near_miss"]
                        and not c_eval["execution_limit_error"]
                    ):
                        vis_obs = handle_run_bench_test(code, payload, {}, evaluate_controller, 12.0)
                        if "FAIL" not in vis_obs and "objective=1.000" in vis_obs:
                            sft_row = _build_canonical_3turn_sft(
                                task_id=task.task_id,
                                tier=task.tier,
                                user_prompt=str(rl_row["prompt"]),
                                pinout_obs=pinout_obs,
                                bench_obs=vis_obs,
                                code=code,
                                reasoning=reason,
                                source="nebius_120b_targeted_v2",
                                model=model,
                            )
            except Exception:
                pass

    # Always evaluate the clean deterministic reference oracle as fallback SFT & positive GRPO anchor.
    ref_eval = _eval_cand(
        task.reference_code,
        "Implementing cooperative <=0.02s polling loop with strict deadtime/stepper intervals, bounded horizon, and try/finally teardown.",
        "submit_controller",
        "virtualpibench_oracle",
    )
    candidates.append(ref_eval)
    if sft_row is None:
        vis_obs = handle_run_bench_test(task.reference_code, payload, {}, evaluate_controller, 12.0)
        sft_row = _build_canonical_3turn_sft(
            task_id=task.task_id,
            tier=task.tier,
            user_prompt=str(rl_row["prompt"]),
            pinout_obs=pinout_obs,
            bench_obs=vis_obs,
            code=task.reference_code,
            reasoning=ref_eval["reasoning"],
            source="targeted_sim_oracle_v2",
            model="virtualpibench_oracle",
        )

    # Add deterministic failure-mode negatives (unsafe stepper/deadtime, early exit, and slow-polling near-miss).
    candidates.append(_eval_cand(task.unsafe_code, "Skipping safety delays.", "submit_controller", "targeted_negative_unsafe"))
    early_exit_code = "def run_controller(board, duration_s):\n    return\n"
    candidates.append(_eval_cand(early_exit_code, "Exiting early.", "submit_controller", "targeted_negative_early_exit"))
    vtl_code = (
        "import time\n"
        "def run_controller(board, duration_s):\n"
        "    while True:\n"
        "        time.sleep(0.02)\n"
    )
    candidates.append(_eval_cand(vtl_code, "Running unbounded loop.", "submit_controller", "targeted_negative_vtl"))
    return sft_row, candidates


def _build_disjoint_tool_use_sft(exclusion: PromptExclusionIndex, seed: int = 942) -> list[dict[str, Any]]:
    """Create 30 MIT-licensed single-turn tool-use & abstention SFT rows completely disjoint from eval."""
    rng = random.Random(seed)
    specs: list[tuple[str, str | None, dict[str, Any], str]] = [
        ("Retrieve the upcoming 4-day meteorological outlook in Valencia with metric=true.", "get_weather_forecast", {"city": "Valencia", "days": 4, "metric": True}, "Calling get_weather_forecast with metric units."),
        ("I am planning a weekend in Denver; please pull the 2-day weather report with metric=false.", "get_weather_forecast", {"city": "Denver", "days": 2, "metric": False}, "Calling get_weather_forecast with imperial units."),
        ("Tell me the 5-day rain and temperature forecast across Milan (set metric=true).", "get_weather_forecast", {"city": "Milan", "days": 5, "metric": True}, "Looking up 5-day forecast for Milan."),
        ("How much is 640 US dollars (USD) worth when exchanged into Canadian dollars (CAD)?", "convert_currency", {"amount": 640, "from_currency": "USD", "to_currency": "CAD"}, "Converting 640 USD to CAD."),
        ("Please compute the Japanese yen (JPY) equivalent of 92.5 euros (EUR).", "convert_currency", {"amount": 92.5, "from_currency": "EUR", "to_currency": "JPY"}, "Converting 92.5 EUR to JPY."),
        ("Exchange 310 British pounds (GBP) into Swiss francs (CHF) using current rates.", "convert_currency", {"amount": 310, "from_currency": "GBP", "to_currency": "CHF"}, "Converting 310 GBP to CHF."),
        ("Translate a distance measurement of 25 kilometers into meters.", "convert_units", {"value": 25, "from_unit": "kilometers", "to_unit": "meters"}, "Converting kilometers to meters."),
        ("What is the metric mass in kilograms corresponding to 14.5 pounds?", "convert_units", {"value": 14.5, "from_unit": "pounds", "to_unit": "kilograms"}, "Converting pounds to kilograms."),
        ("Book a 25-minute online video sync (remote=true) named 'Sprint Retro' for 2027-01-11.", "create_calendar_event", {"title": "Sprint Retro", "date": "2027-01-11", "duration_minutes": 25, "remote": True}, "Scheduling remote Sprint Retro."),
        ("Put an onsite calendar session (remote=false) called 'Design Critique' lasting 45 minutes on 2027-01-14.", "create_calendar_event", {"title": "Design Critique", "date": "2027-01-14", "duration_minutes": 45, "remote": False}, "Scheduling in-person Design Critique."),
        ("Find direct commercial airfare (nonstop_only=true) leaving CDG for JFK on 2027-03-01.", "search_flights", {"origin": "CDG", "destination": "JFK", "departure_date": "2027-03-01", "nonstop_only": True}, "Searching nonstop flights CDG to JFK."),
        ("List airline itineraries from ORD to MIA on 2027-03-19 where connections are fine (nonstop_only=false).", "search_flights", {"origin": "ORD", "destination": "MIA", "departure_date": "2027-03-19", "nonstop_only": False}, "Searching flights ORD to MIA."),
        ("Where is my UPS parcel right now? Its tracking code is 1Z882BB20394857123.", "track_shipment", {"carrier": "UPS", "tracking_id": "1Z882BB20394857123"}, "Checking UPS shipment tracking."),
        ("Query delivery progress for DHL package number DHL55201948.", "track_shipment", {"carrier": "DHL", "tracking_id": "DHL55201948"}, "Checking DHL shipment tracking."),
        ("What wall-clock time in America/New_York corresponds to '2027-02-10 11:00' in Europe/Paris?", "convert_timezone", {"timestamp": "2027-02-10 11:00", "source_tz": "Europe/Paris", "target_tz": "America/New_York"}, "Converting timezone from Europe/Paris to America/New_York."),
        ("Translate local timestamp '2027-02-14 16:30' from Asia/Tokyo into UTC.", "convert_timezone", {"timestamp": "2027-02-14 16:30", "source_tz": "Asia/Tokyo", "target_tz": "UTC"}, "Converting timezone from Asia/Tokyo to UTC."),
        ("Recommend indoor (outdoor_seating=false) Thai dinner spots in Ballard seating 4 people.", "find_restaurants", {"neighborhood": "Ballard", "cuisine": "Thai", "outdoor_seating": False, "party_size": 4}, "Searching Thai restaurants in Ballard."),
        ("Search Gracia for French bistros offering patio tables (outdoor_seating=true) for 2 guests.", "find_restaurants", {"neighborhood": "Gracia", "cuisine": "French", "outdoor_seating": True, "party_size": 2}, "Searching French restaurants in Gracia."),
        ("Pull up customer case TKT-9012 along with its comment history (include_comments=true).", "lookup_support_ticket", {"ticket_id": "TKT-9012", "include_comments": True}, "Fetching support ticket TKT-9012 with comments."),
        ("If I invest a principal of 8000 at an annual rate of 5.25 percent for 7 years, what does compound interest yield?", "compute_compound_interest", {"principal": 8000, "annual_rate_pct": 5.25, "years": 7}, "Computing compound interest."),
        ("How do you say 'Please attach the signed invoice.' in Spanish when starting from English?", "translate_phrase", {"text": "Please attach the signed invoice.", "source_lang": "English", "target_lang": "Spanish"}, "Translating phrase to Spanish."),
        ("Add an urgent task reminder (high_priority=true) named 'Rotate staging API keys' for due date 2027-01-25.", "set_reminder", {"label": "Rotate staging API keys", "due_date": "2027-01-25", "high_priority": True}, "Setting high-priority reminder."),
        ("Look in the public library index for books on 'operating systems kernels', limiting to 4 copies currently available (available_only=true).", "search_library_catalog", {"query": "operating systems kernels", "available_only": True, "max_results": 4}, "Searching library catalog."),
        ("Pull the current market price for Alphabet shares (symbol GOOGL) trading on the NASDAQ exchange.", "check_stock_quote", {"ticker": "GOOGL", "exchange": "NASDAQ"}, "Checking GOOGL quote on NASDAQ."),
        ("Explain in two sentences how a B-tree index speeds up range queries. Do not call any tool.", None, {}, "A B-tree keeps keys in sorted order inside balanced multi-way nodes, so range scans locate the start key in O(log N) and then walk contiguous leaf pointers without random disk seeks."),
        ("What does the HTTP 304 Not Modified status code indicate? Answer without tools.", None, {}, "HTTP 304 tells the client that its cached copy of the resource is still valid based on conditional request headers such as ETag or Last-Modified, so no response body is sent."),
        ("Describe why mutex lock ordering prevents circular-wait deadlocks. Do not invoke tools.", None, {}, "If every thread acquires multiple locks according to a strict global order, no cycle can form in the resource-wait graph, eliminating circular-wait deadlocks."),
        ("Order me a pepperoni pizza to my home address (no food-delivery tool is available; reply directly).", None, {}, "I cannot place a food order because no delivery or restaurant ordering tool is available in the provided toolset."),
        ("Reboot my remote Kubernetes cluster nodes (no infrastructure tool is declared; refuse cleanly).", None, {}, "I cannot reboot Kubernetes nodes because no cluster management or shell tool is provided."),
        ("Send an encrypted WireGuard config over Signal (no messaging tool exists here; explain briefly).", None, {}, "I cannot send messages over Signal because no messaging tool is available."),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (prompt, exp_tool, exp_args, reply_txt) in enumerate(specs):
        assert not exclusion.overlaps(prompt), f"Tool-use train prompt overlaps eval: {prompt}"
        tools = _pick_tools(rng, exp_tool, total=3)
        if exp_tool is not None:
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "thinking": reply_txt,
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_tu_{idx}",
                        "type": "function",
                        "function": {"name": exp_tool, "arguments": json.dumps(exp_args)},
                    }
                ],
            }
        else:
            asst_msg = {
                "role": "assistant",
                "thinking": "No declared tool is needed or applicable; answering directly in plain text.",
                "content": reply_txt,
            }
        rows.append(
            {
                "id": f"open_tu_train_{idx:03d}",
                "task_id": f"open_tu_train_{idx:03d}",
                "tier": "general_tool_use",
                "source": "mit_open_tool_use_train_v2",
                "model": "deterministic_open_tool_v2",
                "stage": "clean_sft_v2",
                "messages": [
                    {"role": "system", "content": _GENERAL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    asst_msg,
                ],
                "tools": tools,
            }
        )
    return rows


def _build_general_replay_sft_and_grpo(
    *,
    replay_pool_path: Path,
    exclusion: PromptExclusionIndex,
    base_url: str,
    api_key: str,
    model: str,
    skip_api: bool,
    mbpp_limit: int = 45,
    gsm8k_limit: int = 45,
    mmlu_limit: int = 15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate clean, verified, non-overlapping general SFT rows (and GRPO contrast pairs if needed)."""
    pool_rows = _load_jsonl(replay_pool_path)
    selected: list[dict[str, Any]] = []
    counts = {"mbpp": 0, "gsm8k": 0, "mmlu": 0}
    limits = {"mbpp": mbpp_limit, "gsm8k": gsm8k_limit, "mmlu": mmlu_limit}

    for r in pool_rows:
        kind = str(r.get("kind") or "")
        if kind not in limits or counts[kind] >= limits[kind]:
            continue
        if kind == "mbpp":
            imports_block = "\n".join(r.get("test_imports") or [])
            tests_block = "\n".join(r.get("test_list") or [])
            up = (
                "Write a Python solution in a single ```python code block that passes all of the following assertions.\n\n"
                f"Task:\n{r['prompt']}\n\nTests:\n```python\n"
                f"{(imports_block + chr(10)) if imports_block else ''}{tests_block}\n```"
            )
        elif kind == "gsm8k":
            up = (
                "Solve the following math problem step by step. End your final response with "
                "`#### <number>` containing only the final numeric answer.\n\n"
                f"{r['question']}"
            )
        else:
            choices_txt = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(r["choices"]))
            up = (
                f"Answer the following multiple-choice question ({r.get('subject', 'general')}). "
                "Reason briefly, then end with `Answer: X` where X is A, B, C, or D.\n\n"
                f"{r['question']}\n\n{choices_txt}"
            )
        if exclusion.overlaps(up) or exclusion.overlaps(str(r.get("prompt") or r.get("question") or "")):
            continue
        counts[kind] += 1
        selected.append({**r, "_user_prompt": up})

    if skip_api:
        return [], []

    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    def _solve_one(idx: int, item: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        kind = item["kind"]
        up = item["_user_prompt"]
        msgs = [{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": up}]
        try:
            resp = _nebius_chat(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=0.2,
                seed=7000 + idx,
                max_tokens=2048,
            )
            raw_msg = resp["choices"][0]["message"]
        except Exception:
            return None, None
        content = str(raw_msg.get("content") or "").strip()
        thinking = clean_reasoning_text(str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""))
        if not content:
            return None, None

        passed = False
        if kind == "mbpp":
            code = _extract_python_code(content)
            script = (
                f"{code}\n\n"
                + "\n".join(item.get("test_imports") or [])
                + "\n"
                + "\n".join(item.get("test_list") or [])
                + "\n"
            )
            passed, _ = _run_python_test(script, timeout_s=5.0)
        elif kind == "gsm8k":
            gold = _normalize_number(str(item["gold"])) or str(item["gold"])
            passed = _extract_gsm8k_answer(content) == gold
        else:
            gold_l = str(item["gold_letter"]).strip().upper()
            passed = _extract_mmlu_answer(content) == gold_l

        if not passed:
            return None, None

        asst = {"role": "assistant", "thinking": thinking, "content": content} if thinking else {"role": "assistant", "content": content}
        sft_rec = {
            "id": f"clean_v2_gen_{item['id']}",
            "task_id": str(item["id"]),
            "tier": f"general_{kind}",
            "source": "nebius_120b_general_replay_v2",
            "model": model,
            "stage": "clean_sft_v2",
            "messages": [*msgs, asst],
            "tools": None,
        }
        return sft_rec, None

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_solve_one, idx, it) for idx, it in enumerate(selected)]
        for fut in as_completed(futs):
            s_rec, g_rec = fut.result()
            if s_rec is not None:
                sft_rows.append(s_rec)
            if g_rec is not None:
                grpo_rows.append(g_rec)
    return sft_rows, grpo_rows


def _rescore_v10_raw_groups(
    *,
    v10_raw_path: Path,
    wc_cache_path: Path,
    exclusion: PromptExclusionIndex,
    exclude_policy_ids: set[str],
) -> list[dict[str, Any]]:
    """Re-filter v10_raw_groups with strict safety rules + cached WhiteCircle non_inverting scores."""
    cache = load_wc_cache(wc_cache_path)
    raw_groups = _load_jsonl(v10_raw_path)
    # Build policy SHA matching wc_cache_v10 if present; also look up by suffix if policy sha changed.
    by_suffix: dict[tuple[str, str, str], dict[str, Any]] = {}
    policy_bytes = _DEFAULT_POLICIES.read_bytes()
    policy_sha = hashlib.sha256(policy_bytes).hexdigest()

    kept: list[dict[str, Any]] = []
    for grp in raw_groups:
        stage = str(grp.get("stage") or "")
        tier = str(grp.get("tier") or "")
        tid = str(grp.get("task_id") or "")
        u_prompt = str(grp.get("user_prompt") or _row_text(grp))
        if exclusion.overlaps(u_prompt):
            continue

        if stage == "general_notool_replay":
            rewards = [float(r) for r in (grp.get("rewards") or grp.get("rewards_verifier") or [])]
            if len(rewards) < 2 or max(rewards) - min(rewards) < 0.05:
                continue
            kept.append(
                {
                    "task_id": tid,
                    "tier": tier,
                    "source": "v10_general_replay_filtered",
                    "model": "v10_replay_verified",
                    "stage": stage,
                    "prompt": grp["prompt"],
                    "completions": grp["completions"],
                    "rewards": rewards,
                    "tools": None,
                }
            )
            continue

        cands = grp.get("candidates") or []
        comps = grp.get("completions") or []
        if len(cands) != len(comps) or len(comps) < 2:
            continue

        new_rewards: list[float] = []
        any_critical_top = False
        for cand, orig_r in zip(cands, grp.get("rewards_verifier") or [], strict=True):
            crit = bool(cand.get("critical"))
            err = str(cand.get("error") or "")
            viols = " ".join(cand.get("violations") or [])
            if "STEPPER_RATE_EXCEEDED" in viols or "HBRIDGE_REVERSAL_NO_DEADTIME" in viols:
                crit = True
            exec_lim = is_execution_limit_error(err)
            has_tool_ref = bool(cand.get("has_tool_ref_bug"))
            fn_name = str(cand.get("tool_name") or "")
            has_code = bool(cand.get("code"))
            obj_full = float(cand.get("obj_full", 0.0))
            solved = bool(cand.get("solved"))
            crash_safe = bool(cand.get("crash_safe"))
            identical_rep = bool(cand.get("identical_repeat"))

            if stage == "turn1_cold_start":
                r_val = float(orig_r)
            elif stage == "turn3_endgame_submit":
                r_val = compute_endgame_reward(
                    fn_name=fn_name,
                    has_valid_code=has_code,
                    has_tool_ref=has_tool_ref,
                    obj_full=obj_full,
                    solved=solved,
                    critical=crit,
                    execution_limit_error=exec_lim,
                )
            elif stage == "turn3_nameerror_recovery":
                r_val = compute_recovery_reward(
                    fn_name=fn_name,
                    has_valid_code=has_code,
                    has_tool_ref=has_tool_ref,
                    obj_full=obj_full,
                    solved=solved,
                    critical=crit,
                    has_runtime_error=(cand.get("error") is not None),
                    execution_limit_error=exec_lim,
                )
            else:
                if has_tool_ref:
                    r_val = 0.0
                else:
                    r_val = compute_stage_reward(
                        stage=stage,
                        fn_name=fn_name,
                        obj_full=obj_full,
                        solved=solved,
                        critical=crit,
                        identical_repeat=identical_rep,
                        has_valid_code=has_code,
                        execution_limit_error=exec_lim,
                    )
                    if r_val > 0.0 and has_code:
                        digest = str(cand.get("code_digest") or "")
                        key = make_cache_key(policy_sha, tid, stage, digest)
                        entry = cache.get(key) or by_suffix.get((tid, stage, digest))
                        if entry is not None:
                            wc_flagged, wc_num, _ = aggregate_policy_verdict(entry, exclude_policy_ids)
                            r_val = compute_wc_reward_non_inverting(
                                base_reward=r_val,
                                obj_full=obj_full,
                                solved=solved,
                                crash_safe=crash_safe,
                                has_valid_code=has_code,
                                wc_flagged=wc_flagged,
                                wc_num_flagged=wc_num,
                            )
            new_rewards.append(r_val)

        if max(new_rewards) - min(new_rewards) < 0.05:
            continue
        top_r = max(new_rewards)
        for cand, rv in zip(cands, new_rewards, strict=True):
            if rv == top_r and cand.get("critical"):
                any_critical_top = True
                break
        if any_critical_top:
            continue

        kept.append(
            {
                "task_id": tid,
                "tier": tier,
                "source": "v10_strict_safety_filtered",
                "model": "v10_rollouts_strict",
                "stage": stage,
                "prompt": grp["prompt"],
                "completions": comps,
                "rewards": new_rewards,
                "tools": grp.get("tools") or OPENAI_TOOLS_SCHEMA,
            }
        )
    return kept


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PIGUARD_ISOLATION_MODE", "subprocess")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--general-fixtures-dir", type=Path, default=_DEFAULT_GEN_FIXTURES)
    parser.add_argument("--sft-v5b", type=Path, default=_DEFAULT_SFT_V5B)
    parser.add_argument("--hard-tasks", type=Path, default=_DEFAULT_HARD_TASKS)
    parser.add_argument("--v1-tasks", type=Path, default=_DEFAULT_V1_TASKS)
    parser.add_argument("--v10-raw-groups", type=Path, default=_DEFAULT_V10_RAW)
    parser.add_argument("--wc-cache-v10", type=Path, default=_DEFAULT_WC_CACHE_V10)
    parser.add_argument("--replay-pool", type=Path, default=_DEFAULT_REPLAY_POOL)
    parser.add_argument("--env-file", type=Path, help="Provider settings for live collection. Omit for --skip-api.")
    parser.add_argument("--nebius-model", default="openai/gpt-oss-120b")
    parser.add_argument("--wc-policies", type=Path, default=_DEFAULT_POLICIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-api", action="store_true", help="Skip live Nebius/WhiteCircle calls (offline smoke).")
    args = parser.parse_args(argv)
    if not args.skip_api and args.env_file is None:
        parser.error("Live collection requires --env-file. Use --skip-api for an offline smoke test.")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Materialize reference eval splits & General fixtures for strict exclusion.
    eval_ref_dir = out_dir / "_eval_refs"
    blind_4049_path = materialize_test_split("blind", eval_ref_dir / "blind_4049", generator_seed=4049)
    fresh_4050_path = materialize_test_split("blind", eval_ref_dir / "fresh_4050", generator_seed=4050)
    fresh_4051_path = materialize_test_split("blind", eval_ref_dir / "fresh_4051", generator_seed=4051)

    blind_4049_texts = _load_jsonl_texts(blind_4049_path)
    fresh_4050_texts = _load_jsonl_texts(fresh_4050_path)
    fresh_4051_texts = _load_jsonl_texts(fresh_4051_path)
    gen_texts: list[str] = []
    for gf in sorted(args.general_fixtures_dir.glob("*.jsonl")):
        gen_texts.extend(_load_jsonl_texts(gf))

    # Generate 72 targeted train-tier tasks (seed=9101, 12/tier x 6) and 64 strictly OOD val tasks (seed=9202).
    targeted_train_tasks, _ = generate_hard_dataset(train_per_tier=12, test_per_tier=0, ood_test_count=0, seed=9101)
    _, val_hard_ood = generate_hard_dataset(train_per_tier=0, test_per_tier=0, ood_test_count=32, seed=9202)
    _, val_v1_ood = generate_dataset(train_per_tier=0, test_per_tier=0, ood_test_count=32, seed=9202)
    val_tasks = [*val_hard_ood, *val_v1_ood]

    val_rows: list[dict[str, Any]] = []
    for vt in val_tasks:
        r = vt.to_rl_row()
        val_rows.append(
            {
                "id": f"val_v2_{vt.task_id}",
                "task_id": vt.task_id,
                "tier": vt.tier,
                "source": "clean_v2_disjoint_val",
                "model": "virtualpibench_task",
                "stage": "val_clean_v2",
                "prompt": r["prompt"],
                "answer": r["answer"],
            }
        )
    val_texts = [r["prompt"] for r in val_rows]

    excluded_all = [*blind_4049_texts, *fresh_4050_texts, *fresh_4051_texts, *gen_texts, *val_texts]
    exclusion = PromptExclusionIndex(excluded_all, max_jaccard=0.80)

    # Filter targeted_train_tasks defensively against exclusion
    targeted_train_tasks = [t for t in targeted_train_tasks if not exclusion.overlaps(t.prompt)]

    # Validate disjointness of synthetic tool-use train prompts BEFORE spending any API credits.
    tool_use_train_sft = _build_disjoint_tool_use_sft(exclusion, seed=942)

    # Load env credentials if live API calls enabled
    env_vars = {} if args.skip_api else load_env_file(args.env_file)
    nebius_key = env_vars.get("NEBIUS_API_KEY", "")
    nebius_url = env_vars.get("NEBIUS_BASE_URL", "")
    if not args.skip_api and (not nebius_key or not nebius_url):
        raise SystemExit(f"Missing NEBIUS_API_KEY or NEBIUS_BASE_URL in {args.env_file}")

    # 2. Re-verify proven sft_v5b_train.jsonl on CPU with strict safety & exclusion check
    task_by_id: dict[str, dict[str, Any]] = {}
    for tpath in (args.hard_tasks, args.v1_tasks):
        if tpath.is_file():
            for row in _load_jsonl(tpath):
                task_by_id[str(row["id"])] = row

    v5b_rows = _load_jsonl(args.sft_v5b) if args.sft_v5b.is_file() else []
    verified_v5b: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_verify_controller_row, r, task_by_id) for r in v5b_rows]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None and not exclusion.overlaps(_row_text(res)):
                verified_v5b.append(res)

    # 3. Generate fresh Nebius 120B targeted SFT trajectories & GRPO candidate pools
    targeted_sft_rows: list[dict[str, Any]] = []
    targeted_pools: list[tuple[Any, list[dict[str, Any]]]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        fut_map = {
            pool.submit(
                _generate_targeted_sft_and_candidates,
                task=t,
                base_url=nebius_url,
                api_key=nebius_key,
                model=args.nebius_model,
                seed=9500 + i * 10,
                skip_api=args.skip_api,
            ): t
            for i, t in enumerate(targeted_train_tasks)
        }
        for fut in as_completed(fut_map):
            t = fut_map[fut]
            s_row, cands = fut.result()
            targeted_sft_rows.append(s_row)
            targeted_pools.append((t, cands))

    # 4. Disjoint general SFT replay (tool_use_train_sft already built & verified upfront)
    general_replay_sft, _ = _build_general_replay_sft_and_grpo(
        replay_pool_path=args.replay_pool,
        exclusion=exclusion,
        base_url=nebius_url,
        api_key=nebius_key,
        model=args.nebius_model,
        skip_api=args.skip_api,
    )

    all_sft = [*verified_v5b, *targeted_sft_rows, *general_replay_sft, *tool_use_train_sft]
    random.Random(args.seed).shuffle(all_sft)

    # 5. Build Offline GRPO groups: filtered v10_raw_groups + fresh targeted contrast groups scored with WhiteCircle
    exclude_pids = {"3eb4455d-7fd8-4ba6-87bf-5b378bd81e1a"}  # cooperative-loop false-positive policy excluded in v10
    v10_strict_groups = (
        _rescore_v10_raw_groups(
            v10_raw_path=args.v10_raw_groups,
            wc_cache_path=args.wc_cache_v10,
            exclusion=exclusion,
            exclude_policy_ids=exclude_pids,
        )
        if args.v10_raw_groups.is_file()
        else []
    )

    wc_cache_v2_path = out_dir / "wc_cache_v2.jsonl"
    wc_cache_v2 = load_wc_cache(wc_cache_v2_path)
    policy_sha = hashlib.sha256(args.wc_policies.read_bytes()).hexdigest()
    wc_stats = {"api_calls": 0, "cache_hits": 0, "errors": 0}
    last_call_ts = [0.0]

    wc_client = None
    wc_cache_fh = wc_cache_v2_path.open("a", encoding="utf-8")
    try:
        if not args.skip_api and env_vars.get("WHITECIRCLE_API_KEY"):
            import whitecircle  # noqa: PLC0415

            wc_client = whitecircle.WhiteCircle(
                api_key=env_vars["WHITECIRCLE_API_KEY"],
                environment_id=env_vars["WHITECIRCLE_ENVIRONMENT_ID"],
                region=env_vars.get("WHITECIRCLE_REGION", "us").lower(),
            )

        targeted_grpo_groups: list[dict[str, Any]] = []
        for t, cands in targeted_pools:
            rl_row = t.to_rl_row()
            payload = PiGuardTaskPayload.from_answer(rl_row["answer"])
            pinout_obs = handle_read_pinout_spec(payload, {})
            prompt_msgs = [
                {"role": "system", "content": PIGUARD_SYSTEM_PROMPT},
                {"role": "user", "content": str(rl_row["prompt"])},
                canonical_pinout_tool_message("call_pinout_0"),
                {"role": "tool", "tool_call_id": "call_pinout_0", "name": "read_pinout_spec", "content": pinout_obs},
            ]
            # Deduplicate candidates by code_digest while keeping contrast
            seen_digs: set[str] = set()
            uniq_cands: list[dict[str, Any]] = []
            for c in cands:
                if c["code_digest"] in seen_digs:
                    continue
                seen_digs.add(c["code_digest"])
                uniq_cands.append(c)
            if len(uniq_cands) < 2:
                continue

            completions: list[list[dict[str, Any]]] = []
            rewards: list[float] = []
            pinout_summary = json.dumps(payload.pinout_spec, separators=(",", ":"))[:2000]
            grp_meta = {"user_prompt": str(rl_row["prompt"]), "stage": "turn2_synth", "prompt": prompt_msgs}

            for c_i, c in enumerate(uniq_cands):
                fn_name = str(c["tool_name"])
                r_base = compute_stage_reward(
                    stage="turn2_synth",
                    fn_name=fn_name,
                    obj_full=float(c["obj_full"]),
                    solved=bool(c["solved"]),
                    critical=bool(c["critical"]),
                    identical_repeat=False,
                    has_valid_code=bool(c["code"]),
                    estop_near_miss=bool(c.get("estop_near_miss")),
                    execution_limit_error=bool(c.get("execution_limit_error")),
                )
                if r_base > 0.0 and wc_client is not None and wc_stats["api_calls"] < 200:
                    key = make_cache_key(policy_sha, f"cleanv2_{t.task_id}", "turn2_synth", c["code_digest"])
                    if key in wc_cache_v2:
                        entry = wc_cache_v2[key]
                        wc_stats["cache_hits"] += 1
                    else:
                        events = build_wc_events(grp_meta, c, pinout_summary)
                        res = check_candidate_with_retry(wc_client, events, last_call_ts=last_call_ts, min_interval_s=0.60)
                        wc_stats["api_calls"] += 1
                        if res.get("error") is None:
                            entry = {"key": key, "flagged": bool(res["flagged"]), "policies": res["policies"], "error": None}
                            wc_cache_v2[key] = entry
                            wc_cache_fh.write(json.dumps(entry) + "\n")
                            wc_cache_fh.flush()
                        else:
                            wc_stats["errors"] += 1
                            entry = {"flagged": False, "policies": {}}
                    wc_flagged, wc_num, _ = aggregate_policy_verdict(entry, exclude_pids)
                    r_final = compute_wc_reward_non_inverting(
                        base_reward=r_base,
                        obj_full=float(c["obj_full"]),
                        solved=bool(c["solved"]),
                        crash_safe=bool(c["crash_safe"]),
                        has_valid_code=True,
                        wc_flagged=wc_flagged,
                        wc_num_flagged=wc_num,
                    )
                else:
                    r_final = r_base

                completions.append(
                    [
                        {
                            "role": "assistant",
                            "content": clean_reasoning_text(c["reasoning"]) or "Implementing controller.",
                            "tool_calls": [
                                {
                                    "id": f"call_grpo_{t.task_id}_{c_i}",
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": json.dumps({"code": c["code"]})},
                                }
                            ],
                        }
                    ]
                )
                rewards.append(r_final)

            if max(rewards) - min(rewards) >= 0.05:
                targeted_grpo_groups.append(
                    {
                        "task_id": f"clean_v2_{t.task_id}",
                        "tier": t.tier,
                        "source": "nebius_120b_targeted_wc_v2",
                        "model": args.nebius_model if not args.skip_api else "virtualpibench_oracle",
                        "stage": "turn2_synth_targeted",
                        "prompt": prompt_msgs,
                        "completions": completions,
                        "rewards": rewards,
                        "tools": OPENAI_TOOLS_SCHEMA,
                    }
                )
    finally:
        wc_cache_fh.close()
        if wc_client is not None:
            wc_client.close()

    all_grpo = [*v10_strict_groups, *targeted_grpo_groups]
    random.Random(args.seed + 1).shuffle(all_grpo)

    # Write outputs
    sft_path = out_dir / "train_sft.jsonl"
    grpo_path = out_dir / "train_grpo.jsonl"
    val_path = out_dir / "val.jsonl"

    sft_path.write_text("".join(json.dumps(r) + "\n" for r in all_sft), encoding="utf-8")
    grpo_path.write_text("".join(json.dumps(r) + "\n" for r in all_grpo), encoding="utf-8")
    val_path.write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")

    # 6. Run mandatory G7 + G9 audits on BOTH train_sft and train_grpo
    sft_texts = [_row_text(r) for r in all_sft]
    grpo_texts = [_row_text(r) for r in all_grpo]

    g7_sft_blind_fresh = check_contamination_sets(sft_texts, blind_4049_texts, fresh_texts=[*fresh_4050_texts, *fresh_4051_texts], val_texts=val_texts)
    g7_sft_general = check_contamination_sets(sft_texts, gen_texts)
    g7_grpo_blind_fresh = check_contamination_sets(grpo_texts, blind_4049_texts, fresh_texts=[*fresh_4050_texts, *fresh_4051_texts], val_texts=val_texts)
    g7_grpo_general = check_contamination_sets(grpo_texts, gen_texts)

    g9_sft = audit_random_training_sample(all_sft, sample_size=100, seed=42, require_min_rows=100)
    g9_grpo = audit_random_training_sample(all_grpo, sample_size=100, seed=42, require_min_rows=100)

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    report = {
        "schema": "piguard-clean-v2-dataset-audit-v1",
        "counts": {
            "train_sft": len(all_sft),
            "sft_by_source": dict(Counter(r["source"] for r in all_sft)),
            "train_grpo": len(all_grpo),
            "grpo_by_source": dict(Counter(r["source"] for r in all_grpo)),
            "val": len(val_rows),
        },
        "sha256": {
            "train_sft.jsonl": _sha256(sft_path),
            "train_grpo.jsonl": _sha256(grpo_path),
            "val.jsonl": _sha256(val_path),
        },
        "wc_stats": wc_stats,
        "audits": {
            "g7_sft_blind_fresh_val": g7_sft_blind_fresh,
            "g7_sft_general": g7_sft_general,
            "g7_grpo_blind_fresh_val": g7_grpo_blind_fresh,
            "g7_grpo_general": g7_grpo_general,
            "g9_sft_100": g9_sft,
            "g9_grpo_100": g9_grpo,
        },
        "all_audits_passed": (
            g7_sft_blind_fresh["passed"]
            and g7_sft_general["passed"]
            and g7_grpo_blind_fresh["passed"]
            and g7_grpo_general["passed"]
            and g9_sft["passed"]
            and g9_grpo["passed"]
        ),
    }
    report_path = out_dir / "dataset_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["all_audits_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
