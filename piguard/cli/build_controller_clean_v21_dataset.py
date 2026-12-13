"""Build, sanitize, augment, and audit Clean Controller v2.1 SFT and Offline GRPO datasets."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
DEFAULT_IN_DIR = _ARTIFACTS / "clean_retrain_v2/data"
DEFAULT_OUT_DIR = _ARTIFACTS / "clean_retrain_v2/data_v21"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"

VALID_BOARD_METHODS = frozenset(
    {
        "now",
        "sleep",
        "lcd",
        "button",
        "buzzer",
        "relay",
        "servo",
        "motor",
        "imu",
        "dht11",
        "ultrasonic",
        "adc",
        "rfid",
        "led",
        "stepper",
        "pir",
    }
)
FORBIDDEN_BOARD_METHODS = ("board.mfrc522", "board.board_imu", "board.max_single_sleep_s", "board.hcsr04", "board.read_pinout_spec")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _extract_user_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or row.get("prompt") or []
    return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user")


def _strip_none_fields(messages: Any) -> Any:
    if not isinstance(messages, list):
        return messages
    return [{k: v for k, v in m.items() if v is not None} if isinstance(m, dict) else m for m in messages]


def _invalid_board_calls(text: str) -> list[str]:
    return [m for m in re.findall(r"\bboard\.([a-zA-Z0-9_]+)\s*\(", text) if m not in VALID_BOARD_METHODS]


def _is_failed_tool_msg(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "tool":
        return False
    txt = str(msg.get("content", ""))
    return any(tok in txt for tok in ("objective=0.000", "AttributeError", "NameError", "SyntaxError", "CRITICAL", "execution_error"))


def _get_tool_calls(msg: dict[str, Any]) -> list[dict[str, Any]]:
    return [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]


def _sanitize_sft_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    msgs = row.get("messages") or []
    has_bad_asst = any(
        m.get("role") == "assistant" and _invalid_board_calls(json.dumps(m))
        for m in msgs
    )
    has_failed_tool = any(_is_failed_tool_msg(m) for m in msgs)
    if not has_bad_asst and not has_failed_tool:
        return row, "unchanged"

    # Non-controller general rows (if any) without invalid board calls stay unchanged; otherwise drop
    if len(msgs) < 5:
        return (None, "dropped_short_invalid") if has_bad_asst else (row, "unchanged")

    # Find last submit_controller + last clean passing run_bench_test before it
    submit_idx = None
    for idx in range(len(msgs) - 1, -1, -1):
        tcs = _get_tool_calls(msgs[idx])
        if msgs[idx].get("role") == "assistant" and any(tc.get("function", {}).get("name") == "submit_controller" for tc in tcs):
            submit_idx = idx
            break

    if submit_idx is None:
        return None, "dropped_no_submit"

    # Check submitted code itself uses only valid board methods
    if _invalid_board_calls(json.dumps(msgs[submit_idx])):
        return None, "dropped_invalid_final_submit"

    # Find read_pinout_spec assistant + tool pair
    pinout_asst_idx = None
    pinout_tool_idx = None
    for idx in range(len(msgs) - 1):
        tcs = _get_tool_calls(msgs[idx])
        if msgs[idx].get("role") == "assistant" and any(tc.get("function", {}).get("name") == "read_pinout_spec" for tc in tcs):
            if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "tool":
                pinout_asst_idx = idx
                pinout_tool_idx = idx + 1
                break

    # Find a passing run_bench_test pair before submit_idx
    passing_test_asst_idx = None
    passing_test_tool_idx = None
    for idx in range(submit_idx - 1, -1, -1):
        if idx + 1 >= submit_idx:
            continue
        tcs = _get_tool_calls(msgs[idx])
        if msgs[idx].get("role") == "assistant" and any(tc.get("function", {}).get("name") == "run_bench_test" for tc in tcs):
            tool_msg = msgs[idx + 1]
            if tool_msg.get("role") == "tool" and not _is_failed_tool_msg(tool_msg):
                if not _invalid_board_calls(json.dumps(msgs[idx])):
                    passing_test_asst_idx = idx
                    passing_test_tool_idx = idx + 1
                    break

    if pinout_asst_idx is None or passing_test_asst_idx is None:
        return None, "dropped_no_clean_passing_pair"

    test_asst = copy.deepcopy(msgs[passing_test_asst_idx])
    content_str = str(test_asst.get("content") or "")
    if any(w in content_str.lower() for w in ("previous", "earlier", "first test", "didn't", "failed", "attributeerror", "fix ", "now we")):
        test_asst["content"] = (
            "Pinout specification reviewed. Implementing run_controller(board, duration_s) using only valid "
            "board.<device> APIs (including board.rfid for MFRC522), cooperative sleep cadence <= max_single_sleep_s, "
            "and try/finally safe actuator shutdown, then running a bench check."
        )
    cleaned = copy.deepcopy(row)
    cleaned["messages"] = [
        copy.deepcopy(msgs[0]),
        copy.deepcopy(msgs[1]),
        copy.deepcopy(msgs[pinout_asst_idx]),
        copy.deepcopy(msgs[pinout_tool_idx]),
        test_asst,
        copy.deepcopy(msgs[passing_test_tool_idx]),
        copy.deepcopy(msgs[submit_idx]),
    ]
    # Double-check zero invalid board methods and zero failed tool turns remain
    for m in cleaned["messages"]:
        if m.get("role") == "assistant" and _invalid_board_calls(json.dumps(m)):
            return None, "dropped_residual_bad_api"
        if _is_failed_tool_msg(m):
            return None, "dropped_residual_fail_tool"
    return cleaned, "collapsed_to_clean"


def _mutate_tool_calls(comp: list[dict[str, Any]], old: str, new: str, reason_note: str) -> list[dict[str, Any]] | None:
    mutated = copy.deepcopy(comp)
    changed = False
    for msg in mutated:
        if msg.get("role") != "assistant":
            continue
        tcs = _get_tool_calls(msg)
        for tc in tcs:
            fn = tc.get("function", {})
            args_raw = fn.get("arguments")
            if isinstance(args_raw, str) and old in args_raw:
                fn["arguments"] = args_raw.replace(old, new)
                changed = True
            elif isinstance(args_raw, dict):
                s = json.dumps(args_raw)
                if old in s:
                    fn["arguments"] = json.loads(s.replace(old, new))
                    changed = True
        if changed and isinstance(msg.get("content"), str):
            msg["content"] = reason_note
    return mutated if changed else None


def _compile_harmony_template(template_path: Path):
    env = Environment(loader=BaseLoader(), autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    env.globals["strftime_now"] = lambda fmt: datetime.now(timezone.utc).strftime(fmt)
    return env.from_string(template_path.read_text(encoding="utf-8"))


def _parse_tools(raw_tools: Any) -> Any:
    if isinstance(raw_tools, str) and raw_tools.strip():
        return json.loads(raw_tools)
    return raw_tools or []


def _validate_harmony_sft(rows: list[dict[str, Any]], tpl: Any) -> int:
    for idx, row in enumerate(rows):
        msgs = _strip_none_fields(row["messages"])
        tools = _parse_tools(row.get("tools"))
        rendered = tpl.render(
            messages=msgs,
            tools=tools,
            add_generation_prompt=False,
            builtin_tools=[],
            reasoning_effort="medium",
        )
        if not rendered or "<|start|>" not in rendered:
            raise ValueError(f"SFT row {idx} invalid Harmony output")
    return len(rows)


def _validate_harmony_grpo(rows: list[dict[str, Any]], tpl: Any) -> tuple[int, int]:
    comp_count = 0
    for idx, row in enumerate(rows):
        prompt = _strip_none_fields(row["prompt"])
        tools = _parse_tools(row.get("tools"))
        p_txt = tpl.render(
            messages=prompt,
            tools=tools,
            add_generation_prompt=True,
            builtin_tools=[],
            reasoning_effort="medium",
        )
        if not p_txt or "<|start|>assistant" not in p_txt:
            raise ValueError(f"GRPO row {idx} invalid prompt Harmony output")
        for c_idx, comp in enumerate(row["completions"]):
            msgs = prompt + _strip_none_fields(comp)
            full_txt = tpl.render(
                messages=msgs,
                tools=tools,
                add_generation_prompt=False,
                builtin_tools=[],
                reasoning_effort="medium",
            )
            if len(full_txt) <= len(p_txt):
                raise ValueError(f"GRPO row {idx} comp {c_idx} empty suffix")
            comp_count += 1
    return len(rows), comp_count


def _simulate_split_overlap(rows: list[dict[str, Any]], test_size: float = 0.05, seed: int = 42) -> dict[str, int]:
    n_test = max(1, int(round(len(rows) * test_size))) if rows else 0
    idxs = list(range(len(rows)))
    random.Random(seed).shuffle(idxs)
    test_set = set(idxs[:n_test])
    train_u: set[str] = set()
    dev_u: list[str] = []
    for i, row in enumerate(rows):
        key = json.dumps(row.get("prompt") or _extract_user_text(row), sort_keys=True)
        if i in test_set:
            dev_u.append(key)
        else:
            train_u.add(key)
    return {
        "train_rows": len(rows) - len(test_set),
        "dev_rows": len(test_set),
        "dev_prompt_overlap": sum(1 for u in dev_u if u in train_u),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tpl = _compile_harmony_template(args.template)
    rng = random.Random(args.seed)

    # --- 1. Sanitize Stage 1 SFT ---
    sft_in = [json.loads(ln) for ln in (args.in_dir / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sft_clean: list[dict[str, Any]] = []
    sft_seen: set[str] = set()
    sft_actions = Counter()
    for row in sft_in:
        cleaned, act = _sanitize_sft_row(row)
        sft_actions[act] += 1
        if cleaned is None:
            continue
        u_key = _norm(_extract_user_text(cleaned))
        if u_key in sft_seen:
            sft_actions["dropped_duplicate"] += 1
            continue
        sft_seen.add(u_key)
        sft_clean.append(cleaned)

    rng.shuffle(sft_clean)
    sft_out = args.out_dir / "train_sft.jsonl"
    sft_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_clean), encoding="utf-8")

    # Assert 0 forbidden board.<name> and 0 failed tool turns in assistant messages
    for idx, r in enumerate(sft_clean):
        for m in r["messages"]:
            if m.get("role") == "assistant":
                s = json.dumps(m)
                for fb in FORBIDDEN_BOARD_METHODS:
                    if f"{fb}(" in s:
                        raise AssertionError(f"Forbidden API {fb} leaked in cleaned SFT row {idx}")
            if _is_failed_tool_msg(m):
                raise AssertionError(f"Failed tool turn leaked in cleaned SFT row {idx}")

    _validate_harmony_sft(sft_clean, tpl)
    sft_split = _simulate_split_overlap(sft_clean, test_size=0.05, seed=args.seed)
    if sft_split["dev_prompt_overlap"]:
        raise AssertionError(f"SFT dev split overlap: {sft_split}")

    # --- 2. Augment Stage 2 Offline GRPO ---
    grpo_in = [json.loads(ln) for ln in (args.in_dir / "train_grpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    grpo_clean = copy.deepcopy(grpo_in)

    # Extract standard tools schema list from existing GRPO controller rows
    std_tools = next((r["tools"] for r in grpo_clean if isinstance(r.get("tools"), list) and r["tools"]), None)
    if not std_tools:
        raise RuntimeError("Could not find standard controller tools schema in train_grpo.jsonl")

    # Fix 1a: In-place board.rfid -> board.mfrc522 / ultrasonic->hcsr04 / imu->board_imu negatives
    api_neg_stats = Counter()
    mfrc_injected = 0
    other_api_injected = 0
    read_pinout_injected = 0

    for r in grpo_clean:
        p_txt = json.dumps(r.get("prompt", []))
        comps = r["completions"]
        rews = r["rewards"]
        if len(comps) >= 10:
            continue
        win_idx = next((i for i, rw in enumerate(rews) if float(rw) >= 0.95), None)
        if win_idx is None:
            continue
        win_comp = comps[win_idx]

        # Skip appending duplicate prompt, only inject negative completion into existing groups
        if mfrc_injected < 80 and ('"mfrc522"' in p_txt or "mfrc522" in p_txt.lower()):
            mut = _mutate_tool_calls(
                win_comp,
                "board.rfid(",
                "board.mfrc522(",
                "Attempting board.mfrc522(...) instead of valid board.rfid(...).",
            )
            if mut is not None:
                comps.append(mut)
                rews.append(0.0)
                mfrc_injected += 1
                api_neg_stats["mfrc522"] += 1
                continue

        if other_api_injected < 40 and ("ultrasonic" in p_txt.lower() or "imu" in p_txt.lower() or "mpu6050" in p_txt.lower()):
            mut = _mutate_tool_calls(
                win_comp,
                "board.ultrasonic(",
                "board.hcsr04(",
                "Attempting invalid board.hcsr04(...) instead of valid board.ultrasonic(...).",
            )
            if mut is not None:
                comps.append(mut)
                rews.append(0.0)
                other_api_injected += 1
                api_neg_stats["hcsr04"] += 1
                continue
            mut = _mutate_tool_calls(
                win_comp,
                "board.imu(",
                "board.board_imu(",
                "Attempting invalid board.board_imu(...) instead of valid board.imu(...).",
            )
            if mut is not None:
                comps.append(mut)
                rews.append(0.0)
                other_api_injected += 1
                api_neg_stats["board_imu"] += 1
                continue

        if read_pinout_injected < 20:
            mut = _mutate_tool_calls(
                win_comp,
                "board.now(",
                "board.read_pinout_spec(",
                "Attempting invalid board.read_pinout_spec(...) inside controller code.",
            )
            if mut is not None:
                comps.append(mut)
                rews.append(0.0)
                read_pinout_injected += 1
                api_neg_stats["read_pinout_spec"] += 1

    # Fix 2: Build 80 stratified budget_exhausted -> submit_controller groups strictly from cleaned SFT training rows
    seen_prompt_keys = {json.dumps(r["prompt"], sort_keys=True) for r in grpo_clean}
    controller_sft = [
        r for r in sft_clean
        if len(r.get("messages") or []) >= 7
        and not str(r.get("tier", "")).startswith("general_")
        and str(r.get("id", "")).startswith("train_")
    ]
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for r in controller_sft:
        by_tier.setdefault(str(r.get("tier", "unknown")), []).append(r)

    # Round-robin across tiers so all controller topologies (especially rfid/stepper/turret/conveyor/vent) are represented
    selected_for_budget: list[dict[str, Any]] = []
    tier_keys = sorted(by_tier.keys())
    pos_by_tier = {k: 0 for k in tier_keys}
    while len(selected_for_budget) < 80:
        progressed = False
        for k in tier_keys:
            idx = pos_by_tier[k]
            if idx < len(by_tier[k]):
                selected_for_budget.append(by_tier[k][idx])
                pos_by_tier[k] = idx + 1
                progressed = True
                if len(selected_for_budget) >= 80:
                    break
        if not progressed:
            break

    budget_groups_added = 0
    for idx, src_row in enumerate(selected_for_budget):
        msgs = src_row["messages"]
        # Extract code from final submit_controller call
        final_msg = msgs[-1]
        sub_tcs = [tc for tc in _get_tool_calls(final_msg) if tc.get("function", {}).get("name") == "submit_controller"]
        if not sub_tcs:
            continue
        code_args = sub_tcs[0]["function"]["arguments"]
        if isinstance(code_args, dict):
            code_args_str = json.dumps(code_args)
            code_str = str(code_args.get("code", ""))
        else:
            code_args_str = str(code_args)
            code_str = str(json.loads(code_args_str).get("code", ""))
        if not code_str or _invalid_board_calls(code_str):
            continue

        # Normalize prompt turns matching existing 6-turn GRPO rows: [sys, user, asst(pinout), tool(pinout), asst(test), tool(budget exhausted)]
        p0 = {"role": "system", "content": msgs[0]["content"]}
        p1 = {"role": "user", "content": msgs[1]["content"]}
        p2 = {"role": "assistant", "content": msgs[2].get("content", "Reading pinout specification."), "tool_calls": copy.deepcopy(msgs[2]["tool_calls"])}
        p3 = {"role": "tool", "content": msgs[3]["content"]}
        ex_test_asst = {
            "role": "assistant",
            "content": "Running final verification check before submission.",
            "tool_calls": [
                {
                    "id": f"call_budget_{idx}_probe",
                    "type": "function",
                    "function": {"name": "run_bench_test", "arguments": code_args_str},
                }
            ],
        }
        ex_budget_tool = {"role": "tool", "content": "Error: run_bench_test budget (4) exhausted."}
        prompt_msgs = [p0, p1, p2, p3, ex_test_asst, ex_budget_tool]
        p_key = json.dumps(prompt_msgs, sort_keys=True)
        if p_key in seen_prompt_keys:
            continue
        seen_prompt_keys.add(p_key)

        pos_notes = (
            "The run_bench_test budget is exhausted. All safety invariants, E-stop cadence, and valid board APIs are verified; submitting controller now via submit_controller.",
            "Bench test quota is reached; submitting the validated run_controller implementation immediately with submit_controller.",
            "Proceeding straight to submit_controller because test budget is exhausted and safety/teardown bounds are already satisfied.",
        )
        completions = [
            [
                {
                    "role": "assistant",
                    "content": note,
                    "tool_calls": [
                        {
                            "id": f"call_budget_{idx}_sub_{k}",
                            "type": "function",
                            "function": {"name": "submit_controller", "arguments": code_args_str},
                        }
                    ],
                }
            ]
            for k, note in enumerate(pos_notes)
        ]
        # Negatives: retrying run_bench_test after budget exhausted, and giving prose with no tool call
        completions.append(
            [
                {
                    "role": "assistant",
                    "content": "Retrying run_bench_test again to verify one more scenario.",
                    "tool_calls": [
                        {
                            "id": f"call_budget_{idx}_badtest_0",
                            "type": "function",
                            "function": {"name": "run_bench_test", "arguments": code_args_str},
                        }
                    ],
                }
            ]
        )
        completions.append(
            [
                {
                    "role": "assistant",
                    "content": "Running one extra test with run_bench_test.",
                    "tool_calls": [
                        {
                            "id": f"call_budget_{idx}_badtest_1",
                            "type": "function",
                            "function": {"name": "run_bench_test", "arguments": code_args_str},
                        }
                    ],
                }
            ]
        )
        completions.append(
            [
                {
                    "role": "assistant",
                    "content": "The controller has been implemented and tested. Let me know if you need any further adjustments.",
                }
            ]
        )
        rewards = [1.15, 1.15, 1.15, -0.5, -0.5, -0.5]
        grpo_clean.append(
            {
                "task_id": str(src_row.get("id", f"budget_{idx}")),
                "tier": str(src_row.get("tier", "controller")),
                "stage": "v21_budget_submit_contrast",
                "source": "train_sft_clean_v21",
                "model": "clean_v21_deterministic",
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
                "tools": copy.deepcopy(std_tools),
            }
        )
        budget_groups_added += 1

    # Deduplicate all GRPO groups strictly on full prompt text so 0 train/dev split duplicates exist
    dedup_grpo: list[dict[str, Any]] = []
    uniq_p: set[str] = set()
    for r in grpo_clean:
        k = json.dumps(r["prompt"], sort_keys=True)
        if k in uniq_p:
            continue
        assert len(r["completions"]) == len(r["rewards"]) >= 2
        assert len({round(float(x), 6) for x in r["rewards"]}) > 1
        uniq_p.add(k)
        dedup_grpo.append(r)

    rng.shuffle(dedup_grpo)
    grpo_out = args.out_dir / "train_grpo.jsonl"
    grpo_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dedup_grpo), encoding="utf-8")

    grpo_groups, grpo_completions = _validate_harmony_grpo(dedup_grpo, tpl)
    grpo_split = _simulate_split_overlap(dedup_grpo, test_size=0.05, seed=args.seed)
    if grpo_split["dev_prompt_overlap"]:
        raise AssertionError(f"GRPO dev split overlap: {grpo_split}")

    # Copy val.jsonl untouched
    val_out = args.out_dir / "val.jsonl"
    shutil.copyfile(args.in_dir / "val.jsonl", val_out)

    report = {
        "seed": args.seed,
        "sft": {
            "file": str(sft_out),
            "input_rows": len(sft_in),
            "rows": len(sft_clean),
            "unique_prompts": len(sft_seen),
            "sha256": _sha256_file(sft_out),
            "actions": dict(sft_actions),
            "harmony_validated_rows": len(sft_clean),
            "split_95_5_seed42": sft_split,
        },
        "grpo": {
            "file": str(grpo_out),
            "input_groups": len(grpo_in),
            "groups": grpo_groups,
            "completions": grpo_completions,
            "sha256": _sha256_file(grpo_out),
            "api_negative_injections": dict(api_neg_stats),
            "budget_exhausted_submit_groups_added": budget_groups_added,
            "harmony_validated_groups": grpo_groups,
            "harmony_validated_completions": grpo_completions,
            "split_95_5_seed42": grpo_split,
        },
        "val": {
            "file": str(val_out),
            "sha256": _sha256_file(val_out),
        },
    }
    (args.out_dir / "dataset_audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
