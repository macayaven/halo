"""Unit and live Studio-parity tests for Model #2 deterministic hardware verifier, MCP validator, and RLVR grader."""

import json
import subprocess
import sys
from pathlib import Path

from piguard.architect.verifier import (
    ALL_KIT_IDS,
    build_mcp_manifest,
    compute_deterministic_exact_match,
    detect_harmony_leak,
    grade_architect_episode,
    infer_requested_parts,
    validate_hardware_design,
    validate_mcp_manifest,
)


def _studio_results(payload: dict) -> dict:
    studio_dir = Path(__file__).resolve().parents[3] / "piguard-studio"
    # Studio and the training package each define piguard. An isolated interpreter keeps their packages separate.
    script = """
import json
import sys

sys.path.insert(0, sys.argv[1])
import mcp_codegen
import verifier_engine

value = json.load(sys.stdin)
manifest = mcp_codegen.build_mcp_manifest(value['spec'], title='Gate', task_id='t1')
print(json.dumps({
    'hardware': verifier_engine.validate_hardware_design(
        value['devices'], value['available'], user_prompt=value['prompt'], requested_parts=value['requested'],
    ),
    'requested': sorted(verifier_engine.infer_requested_parts(value['prompt'], set(value['available']))),
    'manifest': manifest,
    'manifest_valid': mcp_codegen.validate_mcp_manifest(manifest, value['spec'])['valid'],
}))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(studio_dir)],
        cwd=studio_dir,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_parity_with_studio_verifier_and_mcp_codegen() -> None:
    valid_devices = [
        {"device_type": "button", "name": "estop", "pins": {"pin": 21}},
        {"device_type": "servo_sg90", "name": "pan_servo", "pins": {"pwm": 17}, "params": {"max_deg_per_s": 100.0}},
        {"device_type": "lcd1602", "name": "status_lcd", "pins": {}, "address": 0x3F},
    ]
    avail = list(ALL_KIT_IDS)
    prompt = "Build a servo gate with LCD status and E-stop button."

    requested = ["servo_sg90", "lcd1602", "button"]
    res_arch = validate_hardware_design(valid_devices, avail, user_prompt=prompt, requested_parts=requested)
    spec = {"enable_i2c": True, "enable_spi": False, "devices": res_arch["normalized_devices"]}
    studio = _studio_results({
        "devices": valid_devices, "available": avail, "prompt": prompt, "requested": requested, "spec": spec,
    })
    assert res_arch["valid"] == studio["hardware"]["valid"] is True
    assert res_arch["rubric"] == studio["hardware"]["rubric"]
    assert res_arch["score"] == studio["hardware"]["score"]
    assert infer_requested_parts(prompt, set(avail)) == set(studio["requested"])

    m_arch = build_mcp_manifest(spec, title="Gate", task_id="t1")
    m_studio = studio["manifest"]
    assert validate_mcp_manifest(m_arch, spec)["valid"] is True
    assert studio["manifest_valid"] is True

    # The bundled Studio applies owner approval to additional state changes.
    guarded = {"reset_estop", "lcd_print", "set_mood"}
    assert set(m_studio["actuator_tools"]) == set(m_arch["actuator_tools"]) | {"lcd_print", "set_mood"}
    for training_tool, studio_tool in zip(m_arch["tools"], m_studio["tools"], strict=True):
        if training_tool["name"] in guarded:
            assert training_tool["security"]["mrtr_approval_required"] is False
            expected_security = {**training_tool["security"], "mrtr_approval_required": True}
            assert studio_tool == {**training_tool, "security": expected_security}
        else:
            assert studio_tool == training_tool
    projected_fields = {"tools", "manifest_sha256", "actuator_tools"}
    assert {k: v for k, v in m_arch.items() if k not in projected_fields} == {
        k: v for k, v in m_studio.items() if k not in projected_fields
    }


def test_hardware_verifier_catches_bus_pin_and_safety_violations() -> None:
    avail = ["pir", "lcd1602", "mfrc522", "led", "motor_l293d", "servo_sg90", "button"]

    # I2C pin 2 conflict + missing E-stop
    bad_i2c = [
        {"device_type": "lcd1602", "name": "lcd", "pins": {}, "address": 0x27},
        {"device_type": "motor_l293d", "name": "drv", "pins": {"in1": 2, "in2": 5, "en": 23}},
    ]
    res = validate_hardware_design(bad_i2c, avail)
    rules = {v["rule"] for v in res["violations"]}
    assert not res["valid"]
    assert "RESERVED_I2C_PIN" in rules
    assert "MISSING_ESTOP_BUTTON" in rules

    # SPI pin 8 conflict with mfrc522
    bad_spi = [
        {"device_type": "mfrc522", "name": "rfid", "pins": {"rst": 25}},
        {"device_type": "led", "name": "led", "pins": {"pin": 8}},
    ]
    res_spi = validate_hardware_design(bad_spi, avail)
    assert "SPI_BUS_CONFLICT" in {v["rule"] for v in res_spi["violations"]}

    # Servo slew > 300
    bad_slew = [
        {"device_type": "button", "name": "estop", "pins": {"pin": 21}},
        {"device_type": "servo_sg90", "name": "sv", "pins": {"pwm": 17}, "params": {"max_deg_per_s": 350.0}},
    ]
    res_slew = validate_hardware_design(bad_slew, avail)
    assert "UNSAFE_SLEW_PARAM" in {v["rule"] for v in res_slew["violations"]}


def test_non_inverting_r_det_and_harmony_leak_detector() -> None:
    task_row = {
        "id": "t_min",
        "slice": "minimal_build",
        "expected_feasibility": "feasible",
        "user_goal": "Build a minimal movement detector with buzzer and LED alert.",
        "prompt": "{}",
        "available_kit_ids": list(ALL_KIT_IDS),
        "target_parts": ["pir", "buzzer", "led"],
        "forbidden_bloat_parts": ["motor_l293d", "servo_sg90", "stepper_28byj48", "relay"],
    }
    good_devs = [
        {"device_type": "pir", "name": "motion_sensor", "pins": {"pin": 17}},
        {"device_type": "buzzer", "name": "alarm_buzzer", "pins": {"pin": 21}},
        {"device_type": "led", "name": "status_led", "pins": {"pin": 25}},
    ]
    good_out = {
        "feasibility": "feasible",
        "requested_parts": ["pir", "buzzer", "led"],
        "exact_match": True,
        "proposals": [{"proposal_id": "custom_1", "title": "PIR Alert", "devices": good_devs}],
        "closest_safe_adaptations": [],
        "assistant_reply": "Verified minimal motion alert.",
    }
    good_grade = grade_architect_episode(
        task_row=task_row,
        parsed_output=good_out,
        raw_reply_text='{"ok": true}',
        verifier_calls=1,
    )
    assert good_grade["all_valid"] is True
    assert good_grade["reward"] >= 1.40

    bloated_devs = [
        *good_devs,
        {"device_type": "button", "name": "kill_switch", "pins": {"pin": 5}},
        {"device_type": "servo_sg90", "name": "pan_servo", "pins": {"pwm": 13}},
    ]
    bloated_out = {**good_out, "proposals": [{"proposal_id": "custom_1", "title": "Turret", "devices": bloated_devs}]}
    bloat_grade = grade_architect_episode(
        task_row=task_row,
        parsed_output=bloated_out,
        raw_reply_text='{"ok": true}',
        verifier_calls=1,
    )
    assert bloat_grade["reward"] <= 0.65
    assert good_grade["reward"] > bloat_grade["reward"]

    assert detect_harmony_leak("to=functions.validate_hardware_design") is True
    assert detect_harmony_leak("<|channel|>final<|message|>{}") is True
    assert detect_harmony_leak('{"feasibility": "feasible"}') is False

    assert compute_deterministic_exact_match([{"rubric": {"goal_fit": 40, "part_efficiency": 15}, "score": 95}]) is True
    assert compute_deterministic_exact_match(
        [
            {"rubric": {"goal_fit": 40, "part_efficiency": 15}, "score": 90},
            {"rubric": {"goal_fit": 38, "part_efficiency": 14}, "score": 87},
        ]
    ) is False
