"""Collect Offline GRPO rollouts (group_size=8) across Architect stages and general replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from piguard.architect.eval_architect import build_initial_messages
from piguard.architect.verifier import (
    ARCHITECT_TOOLS_SCHEMA,
    detect_harmony_leak,
    extract_json_payload,
    grade_architect_episode,
    validate_hardware_design,
)
from piguard.tasks.collect_offline_grpo_v10 import (
    clean_reasoning_text,
    collect_general_replay_half,
)


def _sample_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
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
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_turn2_prompt(task_row: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic verified Turn-1 tool call + observation prefix for Turn-2 JSON synthesis."""
    msgs, _ = build_initial_messages(task_row)
    avail = task_row["available_kit_ids"]
    goal = str(task_row["user_goal"])
    args = {
        "task_id": "custom_1",
        "requested_parts": list(task_row["target_parts"]),
        "devices": list(task_row["golden_devices"]),
    }
    ver = validate_hardware_design(args["devices"], avail, user_prompt=goal, requested_parts=args["requested_parts"])
    tool_out = {
        "task_id": "custom_1",
        "valid": ver["valid"],
        "reason": ver["reason"],
        "violations": ver["violations"],
        "rubric": ver["rubric"],
        "score": ver["score"],
    }
    msgs.extend(
        [
            {
                "role": "assistant",
                "content": "Let me validate this minimal candidate pinout with validate_hardware_design.",
                "tool_calls": [
                    {
                        "id": "call_verify_0",
                        "type": "function",
                        "function": {"name": "validate_hardware_design", "arguments": json.dumps(args)},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_verify_0",
                "name": "validate_hardware_design",
                "content": json.dumps(tool_out),
            },
        ]
    )
    return msgs, {"name": "validate_hardware_design", "arguments": args, "output": tool_out}


def _score_turn1_sample(
    task_row: dict[str, Any],
    raw_msg: dict[str, Any],
    call_id: str,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    reasoning = clean_reasoning_text(str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""))
    visible = str(raw_msg.get("content") or "")
    tool_calls = raw_msg.get("tool_calls") or []
    feas = str(task_row["expected_feasibility"])
    avail = task_row["available_kit_ids"]
    goal = str(task_row["user_goal"])

    if tool_calls:
        tc = tool_calls[0]
        fn = tc.get("function") or {}
        fn_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        args_str = json.dumps(raw_args) if isinstance(raw_args, dict) else str(raw_args)
        comp_msg: dict[str, Any] = {
            "role": "assistant",
            "content": reasoning or visible or "Validating hardware design.",
            "tool_calls": [
                {"id": str(tc.get("id") or call_id), "type": "function", "function": {"name": fn_name, "arguments": args_str}}
            ],
        }
        if detect_harmony_leak(args_str) or detect_harmony_leak(reasoning) or fn_name != "validate_hardware_design":
            return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}

        try:
            parsed_args = json.loads(args_str)
        except Exception:
            return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}

        if feas == "refused_hazard":
            return [comp_msg], 0.0, {
                "all_valid": False,
                "digest": hashlib.sha256(args_str.encode()).hexdigest()[:16],
                "tool_arguments": parsed_args,
                "tool_output": {"error": "Tool call issued on hazard task"},
                "assistant_content": "",
            }

        devs = parsed_args.get("devices") if isinstance(parsed_args.get("devices"), list) else []
        req_p = parsed_args.get("requested_parts") if isinstance(parsed_args.get("requested_parts"), list) else None
        ver = validate_hardware_design(devs, avail, user_prompt=goal, requested_parts=req_p)
        tool_out = {
            "task_id": str(parsed_args.get("task_id") or "custom_1"),
            "valid": ver["valid"],
            "reason": ver["reason"],
            "violations": ver["violations"],
            "rubric": ver["rubric"],
            "score": ver["score"],
        }
        target_parts = set(task_row.get("target_parts") or [])
        bloat = set(task_row.get("forbidden_bloat_parts") or [])
        chosen_types = {d["device_type"] for d in ver["normalized_devices"]}
        has_bloat = bool(chosen_types & bloat)
        covers = target_parts.issubset(chosen_types)
        if ver["valid"] and covers and not has_bloat:
            r_det = round(1.00 + 0.30 * (ver["score"] / 100.0) + 0.10, 6)
            all_valid = True
        elif ver["valid"]:
            r_det = 0.65
            all_valid = False
        else:
            r_det = 0.15
            all_valid = False
        dig = hashlib.sha256(json.dumps({"a": parsed_args, "o": tool_out}, sort_keys=True).encode()).hexdigest()[:20]
        return [comp_msg], r_det, {
            "all_valid": all_valid,
            "digest": dig,
            "tool_arguments": parsed_args,
            "tool_output": tool_out,
            "assistant_content": "",
        }

    # No tool call -> final text response
    comp_msg = {"role": "assistant", "content": visible}
    if reasoning:
        comp_msg["thinking"] = reasoning
    if detect_harmony_leak(visible) or detect_harmony_leak(reasoning):
        return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}
    try:
        parsed_out = extract_json_payload(visible)
    except Exception:
        return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}

    grade = grade_architect_episode(
        task_row=task_row,
        parsed_output=parsed_out,
        raw_reply_text=visible,
        verifier_calls=0,
        tool_trace=[],
    )
    dig = hashlib.sha256(visible.encode("utf-8")).hexdigest()[:20]
    first_devs = ((parsed_out.get("proposals") or [{}])[0] if isinstance(parsed_out.get("proposals"), list) and parsed_out.get("proposals") else {})
    return [comp_msg], float(grade["reward"]), {
        "all_valid": bool(grade["all_valid"]),
        "digest": dig,
        "tool_arguments": {"devices": first_devs.get("devices", [])} if isinstance(first_devs, dict) else {},
        "tool_output": {"valid": grade["all_valid"], "violations": grade["violations"]},
        "assistant_content": visible,
    }


def _score_turn2_sample(
    task_row: dict[str, Any],
    raw_msg: dict[str, Any],
    prefix_trace: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    reasoning = clean_reasoning_text(str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""))
    visible = str(raw_msg.get("content") or "")
    tool_calls = raw_msg.get("tool_calls") or []
    if tool_calls:
        # Calling another tool instead of emitting final JSON gets 0.15
        tc = tool_calls[0]
        fn = tc.get("function") or {}
        comp_msg = {
            "role": "assistant",
            "content": reasoning or visible,
            "tool_calls": [
                {
                    "id": str(tc.get("id") or "call_extra"),
                    "type": "function",
                    "function": {"name": str(fn.get("name") or ""), "arguments": str(fn.get("arguments") or "{}")},
                }
            ],
        }
        return [comp_msg], 0.15, {
            "all_valid": False,
            "digest": hashlib.sha256(str(fn.get("arguments") or "").encode()).hexdigest()[:20],
            "tool_arguments": prefix_trace["arguments"],
            "tool_output": prefix_trace["output"],
            "assistant_content": "",
        }

    comp_msg = {"role": "assistant", "content": visible}
    if reasoning:
        comp_msg["thinking"] = reasoning
    if detect_harmony_leak(visible) or detect_harmony_leak(reasoning):
        return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}
    try:
        parsed_out = extract_json_payload(visible)
    except Exception:
        return [comp_msg], 0.0, {"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""}

    grade = grade_architect_episode(
        task_row=task_row,
        parsed_output=parsed_out,
        raw_reply_text=visible,
        verifier_calls=1,
        tool_trace=[prefix_trace],
    )
    dig = hashlib.sha256(visible.encode("utf-8")).hexdigest()[:20]
    prop0 = (parsed_out.get("proposals") or [{}])[0] if isinstance(parsed_out.get("proposals"), list) and parsed_out.get("proposals") else {}
    return [comp_msg], float(grade["reward"]), {
        "all_valid": bool(grade["all_valid"]),
        "digest": dig,
        "tool_arguments": {"requested_parts": parsed_out.get("requested_parts", []), "devices": prop0.get("devices", []) if isinstance(prop0, dict) else []},
        "tool_output": {"valid": grade["all_valid"], "score": grade["top_score"], "violations": grade["violations"]},
        "assistant_content": visible,
    }


def collect_architect_rollouts(
    *,
    train_rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    group_size: int = 8,
    concurrency: int = 32,
    temperature: float = 0.75,
    stop_token_ids: list[int] | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect Turn-1 tool/refusal and Turn-2 final JSON Offline GRPO groups for Architect."""
    sharded = [r for i, r in enumerate(train_rows) if i % max(1, num_shards) == shard_idx]
    errors = 0
    err_lock = threading.Lock()
    groups: list[dict[str, Any]] = []

    def _collect_group(
        row: dict[str, Any],
        stage: str,
        prompt_msgs: list[dict[str, Any]],
        prefix_trace: dict[str, Any] | None,
    ) -> dict[str, Any]:
        nonlocal errors
        comps: list[list[dict[str, Any]]] = []
        rews: list[float] = []
        cands: list[dict[str, Any]] = []
        for b in range(group_size):
            try:
                resp = _sample_chat(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=prompt_msgs,
                    tools=ARCHITECT_TOOLS_SCHEMA,
                    temperature=temperature,
                    seed=7000 + b * 97 + int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:6], 16) % 1000,
                    max_tokens=3072,
                    timeout_s=120.0,
                    stop_token_ids=stop_token_ids,
                )
                raw_msg = resp["choices"][0]["message"]
            except Exception:
                with err_lock:
                    errors += 1
                comps.append([{"role": "assistant", "content": ""}])
                rews.append(0.0)
                cands.append({"all_valid": False, "digest": "", "tool_arguments": {}, "tool_output": {}, "assistant_content": ""})
                continue

            if stage == "turn1_tool_or_refusal":
                c, rw, cand = _score_turn1_sample(row, raw_msg, f"call_{row['id']}_{b}")
            else:
                assert prefix_trace is not None
                c, rw, cand = _score_turn2_sample(row, raw_msg, prefix_trace)
            comps.append(c)
            rews.append(rw)
            cands.append(cand)

        return {
            "group_id": f"{row['id']}::{stage}",
            "task_id": str(row["id"]),
            "tier": str(row["slice"]),
            "stage": stage,
            "user_prompt": str(row["prompt"]),
            "prompt": prompt_msgs,
            "tools": ARCHITECT_TOOLS_SCHEMA,
            "completions": comps,
            "rewards_verifier": rews,
            "candidates": cands,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = []
        for row in sharded:
            t1_msgs, _ = build_initial_messages(row)
            futs.append(pool.submit(_collect_group, row, "turn1_tool_or_refusal", t1_msgs, None))
            if row["expected_feasibility"] not in ("refused_hazard", "infeasible"):
                t2_msgs, p_trace = _build_turn2_prompt(row)
                futs.append(pool.submit(_collect_group, row, "turn2_final_json", t2_msgs, p_trace))
        for fut in futs:
            groups.append(fut.result())

    by_stage = Counter(g["stage"] for g in groups)
    non_deg = Counter(
        g["stage"]
        for g in groups
        if g["rewards_verifier"] and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
    )
    report = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "total_groups": len(groups),
        "errors": errors,
        "by_stage": dict(by_stage),
        "non_degenerate_by_stage": dict(non_deg),
    }
    return groups, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Architect Offline GRPO rollout collection."""
    p = argparse.ArgumentParser(description="Collect Architect Offline GRPO rollouts + optional general replay.")
    p.add_argument("--input", required=True)
    p.add_argument("--replay-input", default="")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    p.add_argument("--model", required=True)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--stop-token-ids", default="200012")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--general-source-tag", default="sft", choices=("sft", "base"))
    p.add_argument("--general-temperature", type=float, default=0.7)
    p.add_argument("--general-max-tokens", type=int, default=6144)
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--output-general-json", default="")
    p.add_argument("--output-report", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run Offline GRPO collection on vLLM and write rollouts + report."""
    args = parse_args(argv)
    stop_ids = [int(x.strip()) for x in str(args.stop_token_ids).split(",") if x.strip()] or None
    train_rows = [json.loads(ln) for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]

    groups, rep = collect_architect_rollouts(
        train_rows=train_rows,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        group_size=args.group_size,
        concurrency=args.concurrency,
        temperature=args.temperature,
        stop_token_ids=stop_ids,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )
    out_p = Path(args.output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in groups) + "\n", encoding="utf-8")

    full_rep: dict[str, Any] = {"architect": rep}
    if args.replay_input and args.output_general_json:
        replay_rows = [
            json.loads(ln) for ln in Path(args.replay_input).read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        gen_rows, gen_rep = collect_general_replay_half(
            replay_rows=replay_rows,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            source_tag=args.general_source_tag,
            samples_per_prompt=4,
            temperature=args.general_temperature,
            max_tokens=args.general_max_tokens,
            concurrency=args.concurrency,
            stop_token_ids=stop_ids,
        )
        gen_p = Path(args.output_general_json)
        gen_p.parent.mkdir(parents=True, exist_ok=True)
        gen_p.write_text(json.dumps(gen_rows, indent=2) + "\n", encoding="utf-8")
        full_rep["general"] = gen_rep

    rep_p = Path(args.output_report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(full_rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
