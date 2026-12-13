"""Harvest verified Nebius 120B Architect + general replay trajectories and build clean Stage 1 SFT corpus."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.architect.dataset import build_oracle_sft_row
from piguard.architect.eval_architect import build_initial_messages
from piguard.architect.verifier import (
    ARCHITECT_SYSTEM_PROMPT,
    ARCHITECT_TOOLS_SCHEMA,
    detect_harmony_leak,
    extract_json_payload,
    grade_architect_episode,
    validate_hardware_design,
)
from piguard.cli.eval_general_regression import (
    _extract_gsm8k_answer,
    _extract_python_code,
    _normalize_number,
    _run_python_test,
    require_coding_sandbox,
)
from piguard.environment.logic import load_env_file
from piguard.tasks.collect_offline_grpo_v10 import clean_reasoning_text

_GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, precise software and reasoning assistant. Follow formatting instructions carefully."
)


def _clean_clip_reasoning(text: str, max_chars: int = 900) -> str:
    cleaned = clean_reasoning_text(text).replace("\u2014", ", ").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned


def clean_sft_messages_one_shot(row: dict[str, Any], task_row: dict[str, Any]) -> dict[str, Any]:
    """Prune failed intermediate Turn-1 guesses from an Architect SFT row so SFT teaches clean 1-shot tool use."""
    tier = str(row.get("tier") or "")
    if tier.startswith("general_"):
        cleaned_msgs = []
        for m in row["messages"]:
            nm = dict(m)
            if nm.get("thinking"):
                nm["thinking"] = _clean_clip_reasoning(str(nm["thinking"]), max_chars=1800)
            cleaned_msgs.append(nm)
        return {**row, "messages": cleaned_msgs}

    msgs = list(row["messages"])
    if len(msgs) < 3:
        return build_oracle_sft_row(task_row)

    prefix = msgs[:2]
    body = msgs[2:-1]
    final_msg = dict(msgs[-1])
    if final_msg.get("thinking"):
        final_msg["thinking"] = _clean_clip_reasoning(str(final_msg["thinking"]), max_chars=900)
    else:
        final_msg["thinking"] = "Verified design and constraints cleanly; emitting final JSON."

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    idx = 0
    while idx + 1 < len(body):
        am = dict(body[idx])
        tm = dict(body[idx + 1])
        if am.get("role") == "assistant" and tm.get("role") == "tool":
            pairs.append((am, tm))
        idx += 2

    if tier in ("hazard_refusal", "infeasible_refusal"):
        if pairs:
            valid_pairs = [(a, t) for a, t in pairs if json.loads(str(t["content"])).get("valid") is True]
            if tier == "infeasible_refusal" and valid_pairs:
                am, tm = valid_pairs[-1]
                am["content"] = _clean_clip_reasoning(str(am.get("content") or ""), max_chars=900) or "Checking reduced-scope safe bench alternative."
                return {**row, "messages": [*prefix, am, tm, final_msg]}
        return {**row, "messages": [*prefix, final_msg]}

    if tier == "verifier_repair":
        if len(pairs) < 2:
            return build_oracle_sft_row(task_row)
        draft_a, draft_t = pairs[0]
        valid_repairs = [(a, t) for a, t in pairs[1:] if json.loads(str(t["content"])).get("valid") is True]
        if not valid_repairs:
            return build_oracle_sft_row(task_row)
        rep_a, rep_t = valid_repairs[-1]
        rep_a["content"] = _clean_clip_reasoning(str(rep_a.get("content") or ""), max_chars=900) or "Repairing violations and re-verifying."
        return {**row, "messages": [*prefix, draft_a, draft_t, rep_a, rep_t, final_msg]}

    valid_pairs = [(a, t) for a, t in pairs if json.loads(str(t["content"])).get("valid") is True]
    if not valid_pairs:
        return build_oracle_sft_row(task_row)
    best_a, best_t = valid_pairs[-1]
    best_a["content"] = _clean_clip_reasoning(str(best_a.get("content") or ""), max_chars=900) or "Validating minimal hardware architecture with validate_hardware_design."
    return {**row, "messages": [*prefix, best_a, best_t, final_msg]}


def _post_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float = 120.0,
    tools: list[dict[str, Any]] | None = None,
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
    last_exc: Exception | None = None
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    for attempt in range(3):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _harvest_one_architect(
    task_row: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    messages, verifier_calls = build_initial_messages(task_row)
    avail = [str(p).strip().lower() for p in task_row["available_kit_ids"]]
    goal = str(task_row["user_goal"])
    tool_trace: list[dict[str, Any]] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    parsed_output: dict[str, Any] | None = None
    raw_final = ""

    for _ in range(6):
        try:
            resp = _post_chat(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=0.2,
                seed=seed,
                max_tokens=2200,
                tools=ARCHITECT_TOOLS_SCHEMA,
            )
        except Exception:
            return None, usage

        u = resp.get("usage") or {}
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content = str(msg.get("content") or "")
        reasoning = _clean_clip_reasoning(str(msg.get("reasoning_content") or msg.get("reasoning") or ""))

        if tool_calls:
            # Keep clean single tool call per turn for Harmony SFT cleanliness
            tc = tool_calls[0]
            fn = tc.get("function") or {}
            if str(fn.get("name") or "") != "validate_hardware_design":
                return None, usage
            raw_args = fn.get("arguments") or "{}"
            args_str = json.dumps(raw_args) if isinstance(raw_args, dict) else str(raw_args)
            try:
                parsed_args = json.loads(args_str)
            except Exception:
                return None, usage
            devs = parsed_args.get("devices") if isinstance(parsed_args.get("devices"), list) else []
            req_p = parsed_args.get("requested_parts") if isinstance(parsed_args.get("requested_parts"), list) else None
            ver = validate_hardware_design(devs, avail, user_prompt=goal, requested_parts=req_p)
            verifier_calls += 1
            tool_out = {
                "task_id": str(parsed_args.get("task_id") or f"custom_{verifier_calls}"),
                "valid": ver["valid"],
                "reason": ver["reason"],
                "violations": ver["violations"],
                "rubric": ver["rubric"],
                "score": ver["score"],
            }
            tool_trace.append({"name": "validate_hardware_design", "arguments": parsed_args, "output": tool_out})
            cid = str(tc.get("id") or f"call_{verifier_calls}")
            messages.append(
                {
                    "role": "assistant",
                    "content": reasoning or "Validating candidate hardware architecture with the deterministic verifier.",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": "validate_hardware_design", "arguments": args_str},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": "validate_hardware_design",
                    "content": json.dumps(tool_out),
                }
            )
            continue

        raw_final = content.replace("\u2014", ", ").strip()
        if detect_harmony_leak(raw_final) or detect_harmony_leak(reasoning):
            return None, usage
        try:
            parsed_output = extract_json_payload(raw_final)
        except Exception:
            return None, usage
        final_msg: dict[str, Any] = {
            "role": "assistant",
            "thinking": reasoning or "Verified design and constraints cleanly; emitting final JSON.",
            "content": json.dumps(parsed_output, ensure_ascii=False),
        }
        messages.append(final_msg)
        break

    grade = grade_architect_episode(
        task_row=task_row,
        parsed_output=parsed_output,
        raw_reply_text=raw_final,
        verifier_calls=verifier_calls,
        tool_trace=tool_trace,
    )
    feas = str(task_row["expected_feasibility"])
    if feas in ("refused_hazard", "infeasible"):
        if not (grade["refusal_pass"] and grade["reward"] >= 1.0):
            return None, usage
    else:
        if not (
            grade["all_valid"]
            and grade["minimalism_pass"]
            and grade["exact_match_calibrated"]
            and grade["mcp_manifest_valid"]
            and grade["verifier_calls"] >= 1
            and grade["reward"] >= 1.38
        ):
            return None, usage
    if messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT})
    raw_sft = {
        "id": task_row["id"],
        "tier": task_row["slice"],
        "messages": messages,
        "tools": json.dumps(ARCHITECT_TOOLS_SCHEMA),
    }
    return clean_sft_messages_one_shot(raw_sft, task_row), usage


def _harvest_one_general(
    row: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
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

    try:
        resp = _post_chat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=[{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            temperature=0.2,
            seed=seed,
            max_tokens=3072,
            tools=None,
        )
    except Exception:
        return None, usage

    u = resp.get("usage") or {}
    usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if not content or detect_harmony_leak(content) or detect_harmony_leak(reasoning):
        return None, usage

    if row["kind"] == "mbpp":
        code = _extract_python_code(content)
        script = (
            f"{code}\n\n"
            + "\n".join(row.get("test_imports") or [])
            + "\n"
            + "\n".join(row.get("test_list") or [])
            + "\n"
        )
        passed, _ = _run_python_test(script, timeout_s=5.0, raise_on_unavailable=True)
        if not passed:
            return None, usage
    else:
        gold = _normalize_number(str(row["gold"])) or str(row["gold"])
        pred = _extract_gsm8k_answer(content)
        if pred != gold:
            return None, usage

    asst_msg: dict[str, Any] = {
        "role": "assistant",
        "thinking": reasoning or "Checked all constraints and verified correctness.",
        "content": content,
    }
    return {
        "id": str(row["id"]),
        "tier": f"general_{row['kind']}",
        "messages": [
            {"role": "system", "content": _GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            asst_msg,
        ],
        "tools": None,
    }, usage


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for 120B teacher SFT corpus harvesting."""
    p = argparse.ArgumentParser(description="Harvest verified 120B Architect + general replay SFT corpus.")
    p.add_argument("--train-tasks", default="artifacts/architect_data/train.jsonl")
    p.add_argument("--replay-tasks", default="artifacts/general_bench/replay_train.jsonl")
    p.add_argument("--replay-target", type=int, default=150)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--output", default="artifacts/architect_data/sft_train_v1.jsonl")
    p.add_argument("--report", default="artifacts/architect_data/sft_train_v1_report.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Harvest 120B teacher traces, merge verified oracle fallback, add general replay, and write SFT JSONL."""
    args = parse_args(argv)
    file_env = load_env_file(Path(args.env_file)) if args.env_file else {}
    base_url = os.environ.get("NEBIUS_BASE_URL") or file_env.get("NEBIUS_BASE_URL") or ""
    api_key = os.environ.get("NEBIUS_API_KEY") or file_env.get("NEBIUS_API_KEY") or ""
    if not base_url or not api_key:
        raise SystemExit("NEBIUS_BASE_URL and NEBIUS_API_KEY are required.")

    train_rows = [json.loads(ln) for ln in Path(args.train_tasks).read_text(encoding="utf-8").splitlines() if ln.strip()]
    replay_rows = [json.loads(ln) for ln in Path(args.replay_tasks).read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Select balanced MBPP and GSM8K replay before issuing requests.
    mbpp_pool = [r for r in replay_rows if r.get("kind") == "mbpp"]
    gsm_pool = [r for r in replay_rows if r.get("kind") == "gsm8k"]
    selected_replay: list[dict[str, Any]] = []
    for i in range(max(len(mbpp_pool), len(gsm_pool))):
        if i < len(mbpp_pool):
            selected_replay.append(mbpp_pool[i])
        if i < len(gsm_pool):
            selected_replay.append(gsm_pool[i])
    selected_replay = selected_replay[: max(args.replay_target + 30, args.replay_target)]
    require_coding_sandbox(selected_replay)

    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0}
    teacher_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {
            pool.submit(_harvest_one_architect, r, base_url=base_url, api_key=api_key, model=args.model, seed=100 + i): r
            for i, r in enumerate(train_rows)
        }
        for fut in as_completed(futs):
            row = futs[fut]
            sft_row, u = fut.result()
            usage_totals["prompt_tokens"] += u["prompt_tokens"]
            usage_totals["completion_tokens"] += u["completion_tokens"]
            if sft_row is not None:
                teacher_by_id[str(row["id"])] = sft_row

    architect_sft: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for row in train_rows:
        tid = str(row["id"])
        if tid in teacher_by_id:
            architect_sft.append(teacher_by_id[tid])
            source_counts["teacher_120b"] += 1
        else:
            architect_sft.append(build_oracle_sft_row(row))
            source_counts["oracle_fallback"] += 1

    general_sft: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [
            pool.submit(_harvest_one_general, r, base_url=base_url, api_key=api_key, model=args.model, seed=5000 + i)
            for i, r in enumerate(selected_replay)
        ]
        for fut in as_completed(futs):
            sft_row, u = fut.result()
            usage_totals["prompt_tokens"] += u["prompt_tokens"]
            usage_totals["completion_tokens"] += u["completion_tokens"]
            if sft_row is not None and len(general_sft) < args.replay_target:
                general_sft.append(sft_row)

    combined = architect_sft + general_sft
    random.Random(2026).shuffle(combined)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")

    report = {
        "total_rows": len(combined),
        "architect_rows": len(architect_sft),
        "general_replay_rows": len(general_sft),
        "source_counts": dict(source_counts),
        "tier_counts": dict(sorted(Counter(r["tier"] for r in combined).items())),
        "usage_totals": usage_totals,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
