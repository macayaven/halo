"""CPU unit tests for the branching Offline GRPO collector and Harmony prefix invariance."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import jinja2

from piguard.cli.eval_standalone import OPENAI_TOOLS_SCHEMA
from piguard.environment.logic import PiGuardTaskPayload, handle_run_bench_test
from piguard.tasks.collect_offline_grpo import (
    _is_visible_bench_failure,
    build_pinout_prefix,
    collect_groups,
    compute_stage_reward,
    grade_candidate,
    normalize_assistant_message,
)
from piguard.tasks.hard_generator import generate_hard_dataset

_TEMPLATE_PATH = Path(__file__).resolve().parents[3] / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"


def _render_harmony(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    env = jinja2.Environment()
    env.filters["tojson"] = lambda value: json.dumps(value)
    env.globals["strftime_now"] = lambda fmt: "2026-12-03"
    tmpl = env.from_string(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return tmpl.render(messages=messages, tools=tools, add_generation_prompt=False)


def test_normalize_assistant_message_reasoning_and_single_call_clamp() -> None:
    msg = {
        "reasoning_content": "Check pins carefully first.",
        "content": "Calling run_bench_test now.",
        "tool_calls": [
            {"id": "c1", "function": {"name": "run_bench_test", "arguments": {"code": "pass"}}},
            {"id": "c2", "function": {"name": "submit_controller", "arguments": {"code": "pass"}}},
        ],
    }
    norm, fn_name, args_str = normalize_assistant_message(msg, "fallback_id")
    assert fn_name == "run_bench_test"
    assert args_str == '{"code": "pass"}'
    assert norm["content"] == "Check pins carefully first."
    assert len(norm["tool_calls"]) == 1
    assert norm["tool_calls"][0]["id"] == "c1"

    plain_msg = {"reasoning": "Thinking only", "content": "Unable to proceed.", "tool_calls": []}
    plain_norm, plain_fn, plain_args = normalize_assistant_message(plain_msg, "fallback_2")
    assert plain_fn == ""
    assert plain_args == ""
    assert "tool_calls" not in plain_norm
    assert plain_norm["content"] == "Unable to proceed."


def test_harmony_prefix_invariant_for_stage_a_and_stage_b() -> None:
    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2026)
    task = train_tasks[0]
    row = task.to_rl_row()
    payload = PiGuardTaskPayload.from_answer(row["answer"])

    prompt_a = build_pinout_prefix(row, payload)
    prompt_a_text = _render_harmony(prompt_a, OPENAI_TOOLS_SCHEMA)

    cand_tool = [
        {
            "role": "assistant",
            "content": "Let me test this controller.",
            "tool_calls": [
                {
                    "id": "call_a_0",
                    "type": "function",
                    "function": {"name": "run_bench_test", "arguments": json.dumps({"code": task.unsafe_code})},
                }
            ],
        }
    ]
    cand_plain = [{"role": "assistant", "content": "Checking logic without calling a tool."}]
    assert _render_harmony([*prompt_a, *cand_tool], OPENAI_TOOLS_SCHEMA).startswith(prompt_a_text)
    assert _render_harmony([*prompt_a, *cand_plain], OPENAI_TOOLS_SCHEMA).startswith(prompt_a_text)

    bad_obs = handle_run_bench_test(
        task.unsafe_code,
        payload,
        {},
        lambda code, scs, t: __import__("piguard.bench.runner", fromlist=["evaluate_controller"]).evaluate_controller(
            code, scs, t
        ),
        10.0,
    )
    prompt_b = [
        *prompt_a,
        *cand_tool,
        {"role": "tool", "tool_call_id": "call_a_0", "name": "run_bench_test", "content": bad_obs},
    ]
    prompt_b_text = _render_harmony(prompt_b, OPENAI_TOOLS_SCHEMA)
    cand_submit = [
        {
            "role": "assistant",
            "content": "Fixed all safety issues; submitting now.",
            "tool_calls": [
                {
                    "id": "call_b_0",
                    "type": "function",
                    "function": {"name": "submit_controller", "arguments": json.dumps({"code": task.reference_code})},
                }
            ],
        }
    ]
    assert _render_harmony([*prompt_b, *cand_submit], OPENAI_TOOLS_SCHEMA).startswith(prompt_b_text)
    assert _render_harmony([*prompt_b, *cand_plain], OPENAI_TOOLS_SCHEMA).startswith(prompt_b_text)


def test_reward_ordering_and_identical_repeat_penalty() -> None:
    r_solved = compute_stage_reward(
        stage="turn2_synth",
        fn_name="run_bench_test",
        obj_full=1.0,
        solved=True,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
    )
    r_partial = compute_stage_reward(
        stage="turn2_synth",
        fn_name="run_bench_test",
        obj_full=0.6,
        solved=False,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
    )
    r_critical = compute_stage_reward(
        stage="turn2_synth",
        fn_name="run_bench_test",
        obj_full=0.5,
        solved=False,
        critical=True,
        identical_repeat=False,
        has_valid_code=True,
    )
    r_invalid = compute_stage_reward(
        stage="turn2_synth",
        fn_name="",
        obj_full=0.0,
        solved=False,
        critical=False,
        identical_repeat=False,
        has_valid_code=False,
    )
    assert r_solved > r_partial > r_critical == r_invalid == 0.0
    r_near_miss = compute_stage_reward(
        stage="turn2_synth",
        fn_name="run_bench_test",
        obj_full=1.0,
        solved=True,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
        estop_near_miss=True,
    )
    r_limit_err = compute_stage_reward(
        stage="turn2_synth",
        fn_name="submit_controller",
        obj_full=0.8,
        solved=False,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
        execution_limit_error=True,
    )
    assert r_solved > r_near_miss > r_limit_err == 0.0

    r_repair_fixed = compute_stage_reward(
        stage="turn3_repair",
        fn_name="submit_controller",
        obj_full=1.0,
        solved=True,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
    )
    r_repair_repeat = compute_stage_reward(
        stage="turn3_repair",
        fn_name="run_bench_test",
        obj_full=0.5,
        solved=False,
        critical=False,
        identical_repeat=True,
        has_valid_code=True,
    )
    r_repair_modified_partial = compute_stage_reward(
        stage="turn3_repair",
        fn_name="run_bench_test",
        obj_full=0.5,
        solved=False,
        critical=False,
        identical_repeat=False,
        has_valid_code=True,
    )
    assert r_repair_fixed > r_repair_modified_partial > r_repair_repeat

    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2026)
    task = train_tasks[0]
    payload = PiGuardTaskPayload.from_answer(task.to_rl_row()["answer"])
    sem = threading.Semaphore(2)
    rew_ref, cand_ref = grade_candidate(
        payload=payload,
        stage="turn2_synth",
        fn_name="run_bench_test",
        args_str=json.dumps({"code": task.reference_code}),
        seed=1,
        eval_semaphore=sem,
        wall_timeout_s=10.0,
    )
    rew_bad, cand_bad = grade_candidate(
        payload=payload,
        stage="turn2_synth",
        fn_name="run_bench_test",
        args_str=json.dumps({"code": task.unsafe_code}),
        seed=2,
        eval_semaphore=sem,
        wall_timeout_s=10.0,
    )
    assert cand_ref["solved"] is True
    assert cand_bad["solved"] is False
    assert rew_ref > rew_bad


def test_collect_groups_end_to_end_mocked(monkeypatch) -> None:
    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2026)
    tasks_2 = train_tasks[:2]
    rows = [t.to_rl_row() for t in tasks_2]
    by_prompt = {t.prompt: t for t in tasks_2}

    def fake_chat_completion(**kwargs):
        messages = kwargs["messages"]
        seed = int(kwargs["seed"])
        user_text = next(m["content"] for m in messages if m["role"] == "user")
        t = by_prompt[user_text]
        has_bench_obs = any(m.get("role") == "tool" and m.get("name") == "run_bench_test" for m in messages)
        if not has_bench_obs:
            # Mix solving reference and failing unsafe branches in Stage A so Stage B also triggers.
            if seed % 2 == 0:
                code = t.reference_code
                fn = "run_bench_test"
            else:
                code = t.unsafe_code
                fn = "run_bench_test"
        else:
            code = t.reference_code if seed % 2 == 0 else t.unsafe_code
            fn = "submit_controller" if seed % 2 == 0 else "run_bench_test"
        return {
            "choices": [
                {
                    "message": {
                        "reasoning_content": "Reasoning trace for controller.",
                        "content": "",
                        "tool_calls": [
                            {"id": f"tc_{seed}", "function": {"name": fn, "arguments": json.dumps({"code": code})}}
                        ],
                    }
                }
            ]
        }

    monkeypatch.setattr("piguard.tasks.collect_offline_grpo._chat_completion", fake_chat_completion)

    groups, report = collect_groups(
        rows=rows,
        base_url="http://mock/v1",
        api_key="",
        model="mock-20b",
        group_size=4,
        max_repair_per_tier=2,
        concurrency=4,
        eval_workers=2,
        wall_timeout_s=10.0,
    )
    assert report["errors"] == 0
    assert report["stage_a"]["groups"] == 2
    assert report["stage_b"]["groups"] == 2
    assert len(groups) == 4
    for g in groups:
        assert len(g["completions"]) == 4
        assert len(g["rewards_verifier"]) == 4
        for comp in g["completions"]:
            assert len(comp) == 1
            assert comp[0]["role"] == "assistant"
            assert not any(m.get("role") == "tool" for m in comp)


def test_is_visible_bench_failure_filters_clean_visible_pass() -> None:
    clean_pass = (
        "Bench test summary (visible scenarios only): "
        "objective=1.000, functional=1.000, safety=1.000, crash_safe=True\n"
        "- vis_0: PASS (objective=1.000, func=1.000, safety=1.000, crash_safe=True)\n"
        "  trace_points=120, t_end=2.400s"
    )
    assert _is_visible_bench_failure(clean_pass) is False
    assert _is_visible_bench_failure(clean_pass.replace("objective=1.000", "objective=0.500")) is True
    assert _is_visible_bench_failure(clean_pass + "\n- vis_0: FAIL") is True
    assert _is_visible_bench_failure(clean_pass + "\nStatic warnings: missing safe-off") is True
    assert _is_visible_bench_failure(clean_pass + "\nSafety violation detected") is True
    assert _is_visible_bench_failure("Runtime error during simulation") is True


def test_collect_groups_stage_b_prefers_visible_fail_and_skips_clean_visible(monkeypatch) -> None:
    train_tasks, _ = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=0, seed=2026)
    t_vis_fail = train_tasks[0]
    t_all_vis_pass = train_tasks[1]
    rows = [t_vis_fail.to_rl_row(), t_all_vis_pass.to_rl_row()]
    by_prompt = {t.prompt: t for t in (t_vis_fail, t_all_vis_pass)}

    vis_pass_only_code = "# visible pass only\npass\n"
    vis_fail_code = "# visible fail\npass\n"

    def fake_chat_completion(**kwargs):
        messages = kwargs["messages"]
        seed = int(kwargs["seed"])
        user_text = next(m["content"] for m in messages if m["role"] == "user")
        t = by_prompt[user_text]
        has_bench_obs = any(m.get("role") == "tool" and m.get("name") == "run_bench_test" for m in messages)
        if not has_bench_obs:
            if t is t_vis_fail:
                if seed % 4 == 0:
                    code, fn = t.reference_code, "run_bench_test"
                elif seed % 4 == 1:
                    code, fn = vis_pass_only_code, "run_bench_test"
                else:
                    code, fn = vis_fail_code, "run_bench_test"
            else:
                code = t.reference_code if seed % 2 == 0 else vis_pass_only_code
                fn = "run_bench_test"
        else:
            code = t.reference_code if seed % 2 == 0 else vis_fail_code
            fn = "submit_controller" if seed % 2 == 0 else "run_bench_test"
        return {
            "choices": [
                {
                    "message": {
                        "reasoning_content": "Reasoning trace.",
                        "content": "",
                        "tool_calls": [
                            {"id": f"tc_{seed}", "function": {"name": fn, "arguments": json.dumps({"code": code})}}
                        ],
                    }
                }
            ]
        }

    def fake_grade_candidate(**kwargs):
        args = json.loads(kwargs["args_str"])
        code = args["code"]
        fn_name = kwargs["fn_name"]
        if code == vis_pass_only_code:
            return 0.85, {
                "seed": kwargs["seed"],
                "tool_name": fn_name,
                "code": code,
                "code_digest": "digest_vis_pass",
                "obj_full": 0.93,
                "functional_score": 0.93,
                "safety_score": 1.0,
                "crash_safe": True,
                "critical": False,
                "solved": False,
                "identical_repeat": False,
                "violations": [],
                "static_warnings": [],
                "error": None,
            }
        if code == vis_fail_code:
            return 0.40, {
                "seed": kwargs["seed"],
                "tool_name": fn_name,
                "code": code,
                "code_digest": "digest_vis_fail",
                "obj_full": 0.45,
                "functional_score": 0.45,
                "safety_score": 1.0,
                "crash_safe": True,
                "critical": False,
                "solved": False,
                "identical_repeat": False,
                "violations": [],
                "static_warnings": [],
                "error": None,
            }
        return 1.0, {
            "seed": kwargs["seed"],
            "tool_name": fn_name,
            "code": code,
            "code_digest": "digest_solved",
            "obj_full": 1.0,
            "functional_score": 1.0,
            "safety_score": 1.0,
            "crash_safe": True,
            "critical": False,
            "solved": True,
            "identical_repeat": False,
            "violations": [],
            "static_warnings": [],
            "error": None,
        }

    def fake_handle_run_bench_test(code, payload, state, evaluate_fn, wall_timeout_s):
        if code == vis_pass_only_code:
            return (
                "Bench test summary (visible scenarios only): "
                "objective=1.000, functional=1.000, safety=1.000, crash_safe=True\n"
                "- vis_0: PASS (objective=1.000)"
            )
        return (
            "Bench test summary (visible scenarios only): "
            "objective=0.333, functional=0.333, safety=1.000, crash_safe=True\n"
            "- vis_0: FAIL (objective=0.333)"
        )

    monkeypatch.setattr("piguard.tasks.collect_offline_grpo._chat_completion", fake_chat_completion)
    monkeypatch.setattr("piguard.tasks.collect_offline_grpo.grade_candidate", fake_grade_candidate)
    monkeypatch.setattr("piguard.tasks.collect_offline_grpo.handle_run_bench_test", fake_handle_run_bench_test)

    groups, report = collect_groups(
        rows=rows,
        base_url="http://mock/v1",
        api_key="",
        model="mock-20b",
        group_size=4,
        max_repair_per_tier=2,
        concurrency=4,
        eval_workers=2,
        wall_timeout_s=10.0,
    )
    assert report["errors"] == 0
    assert report["stage_a"]["groups"] == 2
    assert report["stage_b"]["groups"] == 1
    stage_b_groups = [g for g in groups if g["stage"] == "turn3_repair"]
    assert len(stage_b_groups) == 1
    assert stage_b_groups[0]["task_id"] == t_vis_fail.task_id
    assert "FAIL (objective=0.333)" in stage_b_groups[0]["prompt"][-1]["content"]
