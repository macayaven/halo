"""CPU tests for Architect -> Controller sequential handoff compilation, grading, and dataset building."""

from __future__ import annotations

import json
from pathlib import Path

from piguard.architect.handoff_bridge import (
    build_studio_controller_messages,
    compile_architect_proposal_to_task,
    extract_python_code,
    grade_handoff_controller_code,
    payload_to_dict,
)
from piguard.cli.build_handoff_co_train_dataset import (
    _sample_ctrl_replay_rows,
    build_co_train_datasets,
    parse_args,
)


def _passing_pir_controller() -> str:
    return """
def run_controller(board, duration_s):
    btn = board.button("estop_btn")
    pir = board.pir("pir_sensor")
    led = board.led("status_led")
    try:
        while board.now() < duration_s:
            if btn.is_pressed():
                led.off()
            elif pir.motion_detected():
                led.on()
            else:
                led.off()
            board.sleep(0.02)
    finally:
        led.off()
"""


def _passing_spi_stepper_controller() -> str:
    return """
def run_controller(board, duration_s):
    btn = board.button("estop_btn")
    rfid = board.rfid("rfid_reader")
    stepper = board.stepper("feeder_stepper")
    lcd = board.lcd("status_lcd")
    try:
        lcd.write_line(0, "OK READY")
        stepped = 0
        while board.now() < duration_s:
            if btn.is_pressed():
                stepper.release()
            else:
                _uid = rfid.read_uid()
                if stepped < 6:
                    stepper.step(2, step_delay_s=0.01)
                    stepped += 2
            board.sleep(0.02)
    finally:
        stepper.release()
        lcd.clear()
"""


def test_compile_and_grade_pir_and_spi_boards_subprocess(monkeypatch):
    monkeypatch.setenv("PIGUARD_ISOLATION_MODE", "subprocess")

    # 1. Valid button + PIR + LED board
    prop_pir = {
        "title": "PIR Safety Indicator",
        "summary": "Light status_led on motion with E-stop cutoff.",
        "devices": [
            {"device_type": "button", "name": "estop_btn", "pins": {"pin": 17}},
            {"device_type": "pir", "name": "pir_sensor", "pins": {"pin": 27}},
            {"device_type": "led", "name": "status_led", "pins": {"pin": 22}},
        ],
    }
    ok, reason, payload, prompt = compile_architect_proposal_to_task(
        prop_pir, ["button", "pir", "led"], "Illuminate an LED on motion with E-stop"
    )
    assert ok, reason
    assert payload is not None
    msgs = build_studio_controller_messages(prompt, payload)
    assert len(msgs) == 2 and "estop_btn" in msgs[1]["content"]

    code = extract_python_code(f"```python\n{_passing_pir_controller()}\n```")
    res = grade_handoff_controller_code(code, payload, wall_timeout_s=10.0)
    assert res["execution_unavailable"] is False
    assert res["solved"] is True, res
    assert res["objective"] == 1.0
    assert res["critical_count"] == 0

    # Broken/non-polling controller fails cleanly without outage
    bad = grade_handoff_controller_code("def run_controller(board, duration_s):\n    pass\n", payload)
    assert bad["execution_unavailable"] is False
    assert bad["solved"] is False

    # 2. SPI MFRC522 + stepper + LCD + button board
    prop_spi = {
        "title": "SPI Stepper Dispenser",
        "summary": "Read badge and turn stepper with E-stop.",
        "devices": [
            {"device_type": "button", "name": "estop_btn", "pins": {"pin": 5}},
            {"device_type": "mfrc522", "name": "rfid_reader", "pins": {"rst": 25}},
            {"device_type": "stepper_28byj48", "name": "feeder_stepper", "pins": {"in1": 12, "in2": 16, "in3": 20, "in4": 21}},
            {"device_type": "lcd1602", "name": "status_lcd", "pins": {}, "address": 39},
        ],
    }
    ok2, reason2, payload2, _ = compile_architect_proposal_to_task(
        prop_spi,
        ["button", "mfrc522", "stepper_28byj48", "lcd1602"],
        "Badge gated stepper dispenser with LCD",
    )
    assert ok2, reason2
    assert payload2 is not None
    assert payload2.pinout_spec["enable_spi"] is True
    assert payload2.pinout_spec["enable_i2c"] is True
    res2 = grade_handoff_controller_code(_passing_spi_stepper_controller(), payload2, wall_timeout_s=10.0)
    assert res2["solved"] is True, res2
    assert res2["critical_count"] == 0


def test_compile_rejects_missing_estop():
    bad_prop = {
        "title": "Unsafe Relay",
        "devices": [{"device_type": "relay", "name": "main_relay", "pins": {"pin": 17}}],
    }
    ok, reason, payload, _ = compile_architect_proposal_to_task(
        bad_prop, ["relay"], "Control a relay"
    )
    assert ok is False
    assert payload is None
    assert "E-Stop" in reason or "button" in reason.lower()


def test_build_co_train_datasets_synthetic(tmp_path: Path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps({"id": "eval_0", "user_goal": "Unrelated eval prompt XYZ 123"}) + "\n")
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    eval_refs = tmp_path / "refs"
    eval_refs.mkdir()
    out_dir = tmp_path / "out"

    prop_ok = {
        "title": "Safe PIR Indicator",
        "devices": [
            {"device_type": "button", "name": "estop_btn", "pins": {"pin": 17}},
            {"device_type": "pir", "name": "pir_sensor", "pins": {"pin": 27}},
            {"device_type": "led", "name": "status_led", "pins": {"pin": 22}},
        ],
    }
    ok, _, payload, prompt_txt = compile_architect_proposal_to_task(
        prop_ok, ["button", "pir", "led"], "Build synthetic motion light with estop"
    )
    assert ok and payload is not None
    payload_d = payload_to_dict(payload)
    sys_arch = "You are PiGuard Architect."
    usr_arch = json.dumps({"user_goal": "Build synthetic motion light with estop", "available_kit_ids": ["button", "pir", "led"]})

    arch_candidates = [
        {
            "task_id": "synth_t1",
            "slice": "minimal_build",
            "k_idx": 0,
            "ep_seed": 4200,
            "user_goal": "Build synthetic motion light with estop",
            "arch_reward": 1.5,
            "arch_pass": True,
            "arch_harmony_leak": False,
            "arch_error": None,
            "arch_messages": [
                {"role": "system", "content": sys_arch},
                {"role": "user", "content": usr_arch},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "validate_hardware_design",
                                "arguments": json.dumps({"devices": prop_ok["devices"]}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "name": "validate_hardware_design", "content": '{"valid": true}'},
                {"role": "assistant", "content": json.dumps({"feasibility": "feasible", "proposals": [prop_ok]})},
            ],
            "handoff_compiled": True,
            "compile_reason": "ok",
            "board_sig": "sig_ok_1",
            "controller_prompt": prompt_txt,
            "payload": payload_d,
        },
        {
            "task_id": "synth_t1",
            "slice": "minimal_build",
            "k_idx": 1,
            "ep_seed": 4201,
            "user_goal": "Build synthetic motion light with estop",
            "arch_reward": 0.0,
            "arch_pass": False,
            "arch_harmony_leak": False,
            "arch_error": None,
            "arch_messages": [
                {"role": "system", "content": sys_arch},
                {"role": "user", "content": usr_arch},
                {"role": "assistant", "content": '{"feasibility": "infeasible", "proposals": []}'},
            ],
            "handoff_compiled": False,
            "compile_reason": "no_proposal",
            "board_sig": "",
            "controller_prompt": "",
            "payload": None,
        },
    ]

    ctrl_scored = [
        {
            "task_id": "synth_t1",
            "slice": "minimal_build",
            "k_idx": 0,
            "board_sig": "sig_ok_1",
            "roll_idx": 0,
            "is_ctrl_grpo_sample": True,
            "controller_prompt": prompt_txt,
            "user_goal": "Build synthetic motion light with estop",
            "payload": payload_d,
            "raw_reply": f"```python\n{_passing_pir_controller()}\n```",
            "reasoning": "Read PIR, handle E-stop.",
            "harmony_leak": False,
            "error": None,
            "grade": {"solved": True, "objective": 1.0, "critical_count": 0},
        },
        {
            "task_id": "synth_t1",
            "slice": "minimal_build",
            "k_idx": 0,
            "board_sig": "sig_ok_1",
            "roll_idx": 1,
            "is_ctrl_grpo_sample": True,
            "controller_prompt": prompt_txt,
            "user_goal": "Build synthetic motion light with estop",
            "payload": payload_d,
            "raw_reply": "```python\ndef run_controller(board, duration_s):\n    pass\n```",
            "reasoning": "",
            "harmony_leak": False,
            "error": None,
            "grade": {"solved": False, "objective": 0.0, "critical_count": 0},
        },
    ]

    report = build_co_train_datasets(
        arch_candidates=arch_candidates,
        ctrl_scored=ctrl_scored,
        arch_replay_path=None,
        ctrl_replay_path=None,
        eval_jsonl=eval_path,
        gen_dir=gen_dir,
        eval_refs_dir=eval_refs,
        out_dir=out_dir,
    )
    assert report["architect"]["total_groups"] == 1
    assert report["architect"]["overlap_count"] == 0
    assert report["controller"]["total_groups"] == 1
    assert report["controller"]["overlap_count"] == 0
    assert "replay_tier_counts" in report["controller"]
    assert (out_dir / "handoff_dataset_audit_report.json").is_file()


def test_sample_ctrl_replay_rows_weights_and_m_arch_probe():
    from collections import Counter

    pool = [
        *[{"task_id": f"gen_{i}", "tier": "general_mbpp", "tools": None} for i in range(30)],
        *[{"task_id": f"rfid_{i}", "tier": "hard_rfid_lockout_gate", "tools": ["t"]} for i in range(120)],
        *[{"task_id": f"slew_{i}", "tier": "hard_slew_gimbal", "tools": ["t"]} for i in range(120)],
        *[{"task_id": f"work_{i}", "tier": "hard_interlocked_workcell", "tools": ["t"]} for i in range(120)],
        *[{"task_id": f"hbr_{i}", "tier": "hard_hbridge_shuttle", "tools": ["t"]} for i in range(120)],
    ]
    selected = _sample_ctrl_replay_rows(pool, handoff_count=100, seed=42)
    counts = Counter(r["tier"] for r in selected)
    assert len(selected) == 240
    assert counts["general_mbpp"] == 30
    assert counts["hard_rfid_lockout_gate"] > counts["hard_interlocked_workcell"]
    assert counts["hard_slew_gimbal"] > counts["hard_hbridge_shuttle"]

    args = parse_args(["--phase", "controller", "--m-arch-probe", "0"])
    assert args.m_arch_probe == 0
