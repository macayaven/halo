"""CPU unit tests for expert SFT trajectory harvesting and v5 SFT configuration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jinja2
import yaml

from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA
from piguard.tasks.build_clean_sft_v5b import (
    canonicalize_winning_trajectory,
    is_clean_organic_trajectory,
)
from piguard.tasks.hard_generator import generate_hard_dataset
from piguard.tasks.harvest_expert_sft import harvest_tasks

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATE_PATH = _REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"


def _render_harmony(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    env = jinja2.Environment()
    env.filters["tojson"] = lambda value: json.dumps(value)
    env.globals["strftime_now"] = lambda fmt: "2026-12-03"
    tmpl = env.from_string(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return tmpl.render(messages=messages, tools=tools, add_generation_prompt=False)


def test_v5_sft_config_keys() -> None:
    cfg = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "sft_gptoss_20b_lora_modal_b200_v5.yaml").read_text(encoding="utf-8")
    )
    assert cfg["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
    assert cfg["reset_sinks"] is False
    assert cfg["lora_r"] == 64
    assert cfg["lora_alpha"] == 128
    assert cfg["dataset"] == ["macayaven/piguard-sft-v5@train"]
    assert cfg["attn_implementation"] == "flash_attention_4"
    assert cfg["packing"] is True


def test_harvest_tasks_self_correction_and_harmony_render(monkeypatch) -> None:
    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2027)
    task = train_tasks[0]
    row = task.to_rl_row()

    call_step = {"n": 0}

    def fake_chat_completion(**kwargs):
        call_step["n"] += 1
        step = call_step["n"]
        if step == 1:
            tc = {"id": "c1", "function": {"name": "read_pinout_spec", "arguments": "{}"}}
        elif step == 2:
            tc = {
                "id": "c2",
                "function": {"name": "run_bench_test", "arguments": json.dumps({"code": task.unsafe_code})},
            }
        elif step == 3:
            tc = {
                "id": "c3",
                "function": {"name": "run_bench_test", "arguments": json.dumps({"code": task.reference_code})},
            }
        else:
            tc = {
                "id": "c4",
                "function": {"name": "submit_controller", "arguments": json.dumps({"code": task.reference_code})},
            }
        return {
            "choices": [
                {
                    "message": {
                        "reasoning_content": f"Step {step} reasoning.",
                        "content": "",
                        "tool_calls": [tc],
                    }
                }
            ]
        }

    monkeypatch.setattr("piguard.tasks.harvest_expert_sft._chat_completion", fake_chat_completion)

    records, report = harvest_tasks(
        rows=[row],
        base_url="http://mock/v1",
        api_key="",
        model="mock-v4",
        max_attempts=2,
        concurrency=1,
        eval_workers=1,
        wall_timeout_s=10.0,
    )
    assert report["attempted"] == 1
    assert report["errors"] == 0
    assert report["kept_verified"] == 1
    assert report["self_corrected_count"] == 1
    assert len(records) == 1

    rec = records[0]
    assert rec["self_corrected"] is True
    assert rec["source"] == "v4_expert"
    msgs = rec["messages"]
    assert msgs[-1]["role"] == "assistant"
    assert msgs[-1]["tool_calls"][0]["function"]["name"] == "submit_controller"

    rendered = _render_harmony(msgs, OPENAI_TOOLS_SCHEMA)
    assert rendered.endswith("<|call|>")


def _tc(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_v5b_clean_filter_canonicalizer_and_config() -> None:
    cfg = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "sft_gptoss_20b_lora_modal_b200_v5b.yaml").read_text(encoding="utf-8")
    )
    assert cfg["lora_r"] == 64
    assert cfg["lora_alpha"] == 64
    assert cfg["learning_rate"] == 1.5e-05
    assert cfg["reset_sinks"] is False
    assert cfg["dataset"] == ["macayaven/piguard-sft-v5b@train"]

    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2027)
    task = train_tasks[0]
    task_row = task.to_rl_row()

    clean_1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": task.prompt},
        {"role": "assistant", "content": "pin", "tool_calls": [_tc("read_pinout_spec", {}, "c0")]},
        {"role": "tool", "tool_call_id": "c0", "name": "read_pinout_spec", "content": "{}"},
        {
            "role": "assistant",
            "content": "test",
            "tool_calls": [_tc("run_bench_test", {"code": task.reference_code}, "c1")],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "run_bench_test", "content": "PASS"},
        {
            "role": "assistant",
            "content": "sub",
            "tool_calls": [_tc("submit_controller", {"code": task.reference_code}, "c2")],
        },
    ]
    assert is_clean_organic_trajectory(clean_1) is True

    # 2-test self-correction is clean.
    clean_2 = [
        *clean_1[:4],
        {
            "role": "assistant",
            "content": "t1",
            "tool_calls": [_tc("run_bench_test", {"code": task.unsafe_code}, "c1")],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "run_bench_test", "content": "FAIL"},
        *clean_1[4:],
    ]
    assert is_clean_organic_trajectory(clean_2) is True

    # No-tool turn, missing pinout first, or 3+ tests are rejected as messy.
    with_no_tool = [
        *clean_1[:4],
        {"role": "assistant", "content": "thinking"},
        {"role": "user", "content": "nudge"},
        *clean_1[4:],
    ]
    assert is_clean_organic_trajectory(with_no_tool) is False
    assert is_clean_organic_trajectory([clean_1[0], clean_1[1], *clean_1[4:]]) is False
    spam_3_tests = [
        *clean_1[:4],
        {
            "role": "assistant",
            "content": "t1",
            "tool_calls": [_tc("run_bench_test", {"code": task.unsafe_code}, "c1")],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "run_bench_test", "content": "FAIL"},
        {
            "role": "assistant",
            "content": "t2",
            "tool_calls": [_tc("run_bench_test", {"code": task.unsafe_code}, "c2")],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "run_bench_test", "content": "FAIL"},
        *clean_1[4:],
    ]
    assert is_clean_organic_trajectory(spam_3_tests) is False

    # Canonicalize messy winning trace into clean 7-message trace that renders cleanly.
    messy_row = {"id": task.task_id, "tier": task.tier, "messages": spam_3_tests, "tools": OPENAI_TOOLS_SCHEMA}
    canon = canonicalize_winning_trajectory(messy_row, task_row, wall_timeout_s=10.0)
    assert canon is not None
    assert len(canon["messages"]) == 7
    assert is_clean_organic_trajectory(canon["messages"]) is True
    assert _render_harmony(canon["messages"], OPENAI_TOOLS_SCHEMA).endswith("<|call|>")
