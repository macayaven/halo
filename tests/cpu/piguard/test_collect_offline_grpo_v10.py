"""CPU unit tests for 4-block v10 Offline GRPO rollout collector and Harmony/Arrow schema."""

from __future__ import annotations

import json
from pathlib import Path

import jinja2
from datasets import load_dataset

from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA
from piguard.tasks.collect_offline_grpo_v10 import (
    _inject_turn1_contrast_if_all_zero,
    build_general_replay_message,
    canonical_pinout_tool_message,
    clean_reasoning_text,
    compute_endgame_reward,
    compute_recovery_reward,
    grade_turn1_cold_start,
    has_disallowed_tool_ref,
    merge_general_halves,
    normalize_v10_tool_message,
)


def test_clean_reasoning_and_disallowed_tool_ref_checks() -> None:
    assert clean_reasoning_text("analysisFirst check pinout.assistant") == "First check pinout."
    assert clean_reasoning_text("Analysis of slew limits stays intact.") == "Analysis of slew limits stays intact."

    assert has_disallowed_tool_ref("spec = functions.read_pinout_spec()") is True
    assert has_disallowed_tool_ref("spec = read_pinout_spec()") is True
    assert has_disallowed_tool_ref("import functions\n") is True
    assert has_disallowed_tool_ref("def run_controller(board, duration_s):\n    return None\n") is False


def test_v10_reward_functions_and_turn1_contrast_injection() -> None:
    assert grade_turn1_cold_start("read_pinout_spec", "{}") == 1.0
    assert grade_turn1_cold_start("read_pinout_spec", '{"extra": 1}') == 0.0
    assert grade_turn1_cold_start("run_bench_test", '{"code": "x"}') == 0.0

    assert (
        compute_endgame_reward(
            fn_name="submit_controller",
            has_valid_code=True,
            has_tool_ref=False,
            obj_full=1.0,
            solved=True,
            critical=False,
        )
        == 1.05
    )
    assert (
        compute_endgame_reward(
            fn_name="run_bench_test",
            has_valid_code=True,
            has_tool_ref=False,
            obj_full=1.0,
            solved=True,
            critical=False,
        )
        == 0.30
    )
    assert (
        compute_endgame_reward(
            fn_name="submit_controller",
            has_valid_code=True,
            has_tool_ref=True,
            obj_full=1.0,
            solved=True,
            critical=False,
        )
        == 0.0
    )

    assert (
        compute_recovery_reward(
            fn_name="submit_controller",
            has_valid_code=True,
            has_tool_ref=False,
            obj_full=1.0,
            solved=True,
            critical=False,
            has_runtime_error=False,
        )
        == 1.05
    )
    assert (
        compute_recovery_reward(
            fn_name="submit_controller",
            has_valid_code=True,
            has_tool_ref=True,
            obj_full=1.0,
            solved=True,
            critical=False,
            has_runtime_error=False,
        )
        == 0.0
    )

    comps = [[{"role": "assistant", "content": "skip"}]] * 4
    rews = [0.0, 0.0, 0.0, 0.0]
    cands = [{"tool_name": "run_bench_test", "injected_canonical": False} for _ in range(4)]
    _inject_turn1_contrast_if_all_zero(comps, rews, cands)
    assert max(rews) == 1.0 and min(rews) == 0.0
    assert comps[-1][0]["tool_calls"][0]["function"]["name"] == "read_pinout_spec"
    assert cands[-1]["injected_canonical"] is True


def test_normalize_general_merge_and_arrow_harmony_rendering(tmp_path: Path) -> None:
    tool_msg, fn, _ = normalize_v10_tool_message(
        {
            "reasoning_content": "analysisCheck bounds.assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "function": {"name": "read_pinout_spec", "arguments": {}}}],
        },
        "fallback_0",
    )
    assert fn == "read_pinout_spec"
    assert tool_msg["content"] == "Check bounds."

    gen_ok, valid = build_general_replay_message(
        {"reasoning_content": "analysisSolve math.assistant", "content": "#### 42"}
    )
    assert valid is True and gen_ok == {"role": "assistant", "thinking": "Solve math.", "content": "#### 42"}

    _, valid_tc = build_general_replay_message({"content": "", "tool_calls": [{"function": {"name": "x"}}]})
    assert valid_tc is False

    # Merge two halves -> drop tied, keep contrastive
    v8 = [
        {
            "group_id": "g1",
            "task_id": "g1",
            "tier": "general_gsm8k",
            "user_prompt": "q1",
            "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}],
            "completions": [[gen_ok]] * 4,
            "rewards": [0.0] * 4,
        },
        {
            "group_id": "g2",
            "task_id": "g2",
            "tier": "general_mbpp",
            "user_prompt": "q2",
            "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "q2"}],
            "completions": [[gen_ok]] * 4,
            "rewards": [1.0] * 4,
        },
    ]
    base = [
        {
            "group_id": "g1",
            "task_id": "g1",
            "tier": "general_gsm8k",
            "completions": [[gen_ok]] * 4,
            "rewards": [1.0] * 4,
        },
        {
            "group_id": "g2",
            "task_id": "g2",
            "tier": "general_mbpp",
            "completions": [[gen_ok]] * 4,
            "rewards": [1.0] * 4,
        },
    ]
    merged = merge_general_halves(v8, base)
    assert [m["task_id"] for m in merged] == ["g1"]

    # Verify Arrow load_dataset + Harmony template rendering over mixed tool_calls + no-tool replay rows
    rows = [
        {
            "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "ctrl"}],
            "completions": [[canonical_pinout_tool_message()], [tool_msg]],
            "rewards": [1.0, 0.0],
            "tools": OPENAI_TOOLS_SCHEMA,
        },
        {
            "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "2+2?"}],
            "completions": [[gen_ok], [{"role": "assistant", "content": "4"}]],
            "rewards": [1.0, 1.0],
            "tools": [],
        },
    ]
    ds_file = tmp_path / "mix.jsonl"
    ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ds = load_dataset("json", data_files=str(ds_file), split="train")
    tpl = jinja2.Template(Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8"))
    for r in ds:
        for comp in r["completions"]:
            rendered = tpl.render(
                messages=r["prompt"] + comp,
                tools=r["tools"],
                add_generation_prompt=False,
                strftime_now=lambda fmt: "2026-12-04",
            )
            assert rendered.startswith("<|start|>system")
