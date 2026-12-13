"""Bridge translating verified Architect proposals into deterministic VirtualPiBench tasks."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from piguard.architect.verifier import (
    ACTUATOR_TYPES,
    I2C_TYPES,
    SENSOR_TYPES,
    validate_hardware_design,
)
from piguard.bench.runner import evaluate_controller
from piguard.bench.safety import CRITICAL
from piguard.bench.scenario import (
    BoardSpec,
    DeviceConfig,
    Expectation,
    FaultInjection,
    ProfilePoint,
    SafetyDeadlineRule,
    Scenario,
    TimelineProfile,
)
from piguard.environment.logic import PIGUARD_SYSTEM_PROMPT, PiGuardTaskPayload, handle_read_pinout_spec


def _canonical_hash(devices: list[dict[str, Any]], user_goal: str) -> str:
    payload = json.dumps({"devices": devices, "goal": user_goal.strip()}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compile_architect_proposal_to_task(
    proposal: dict[str, Any],
    available_kit_ids: list[str],
    user_goal: str,
    task_id: str | None = None,
) -> tuple[bool, str, PiGuardTaskPayload | None, str]:
    """Validate an Architect proposal and compile it into a VirtualPiBench two-scenario payload."""
    if not isinstance(proposal, dict) or not isinstance(proposal.get("devices"), list) or not proposal["devices"]:
        return False, "Missing or empty proposal devices list.", None, ""

    verified = validate_hardware_design(
        proposal["devices"],
        available_kit_ids,
        user_prompt=user_goal,
        requested_parts=proposal.get("requested_parts") if isinstance(proposal.get("requested_parts"), list) else None,
    )
    if not verified["valid"]:
        return False, str(verified.get("reason") or "Invalid hardware design."), None, ""

    devices = list(verified["normalized_devices"])
    clean_title = str(proposal.get("title") or "Architect Verified Build").strip()
    clean_summary = str(proposal.get("summary") or f"Verified hardware build ({len(devices)} parts).").strip()

    dev_configs = [DeviceConfig.from_dict(d) for d in devices]
    dev_types = {d.device_type for d in dev_configs}
    board_spec = BoardSpec(
        devices=dev_configs,
        enable_i2c=bool(dev_types & I2C_TYPES),
        enable_spi="mfrc522" in dev_types,
        max_single_sleep_s=0.05,
        max_sim_time_s=3.5,
        tick_step_s=0.02,
    )

    button_dev = next((d for d in dev_configs if d.device_type == "button"), None)
    lcd_dev = next((d for d in dev_configs if d.device_type == "lcd1602"), None)
    stepper_dev = next((d for d in dev_configs if d.device_type == "stepper_28byj48"), None)
    actuators = [d.name for d in dev_configs if d.device_type in ACTUATOR_TYPES]
    non_button_sensors = [d for d in dev_configs if d.device_type in SENSOR_TYPES and d.device_type != "button"]

    profiles_nom: dict[str, TimelineProfile] = {}
    profiles_safe: dict[str, TimelineProfile] = {}
    deadlines: list[SafetyDeadlineRule] = []
    faults: list[FaultInjection] = [FaultInjection(time_s=2.0, kind="keyboard_interrupt", message="Simulated Ctrl-C")]
    exp_nom: list[Expectation] = [Expectation(kind="crash_safe", name="no_unhandled_exceptions", params={})]
    exp_safe: list[Expectation] = [Expectation(kind="crash_safe", name="safe_fault_handling", params={})]

    contract_notes: list[str] = []

    if button_dev is not None:
        profiles_nom[button_dev.name] = TimelineProfile(
            kind="step", default=False, points=[ProfilePoint(0.0, False)]
        )
        profiles_safe[button_dev.name] = TimelineProfile(
            kind="step", default=False, points=[ProfilePoint(0.0, False), ProfilePoint(1.0, True), ProfilePoint(1.6, True)]
        )
        if actuators:
            deadlines.append(
                SafetyDeadlineRule(
                    rule_id="estop_cutoff",
                    trigger_device=button_dev.name,
                    trigger_field="pressed",
                    operator="eq",
                    threshold=True,
                    actuators=actuators,
                    max_latency_s=0.25,
                )
            )
            exp_safe.append(
                Expectation(kind="safety_deadline_met", name="estop_deadline", params={"rule_id": "estop_cutoff"})
            )
            contract_notes.append(
                f"Poll E-stop button {json.dumps(button_dev.name)} and de-energize all actuators "
                f"({', '.join(actuators)}) within 0.25s when pressed."
            )

    polled_names: list[str] = []
    for sensor in non_button_sensors:
        exp_nom.append(
            Expectation(
                kind="sensor_min_reads",
                name=f"poll_{sensor.name}",
                params={"device": sensor.name, "min_reads": 2},
            )
        )
        polled_names.append(sensor.name)
        dt = sensor.device_type
        if dt == "hcsr04":
            profiles_nom[sensor.name] = TimelineProfile(kind="step", default=65.0, points=[ProfilePoint(0.0, 65.0)])
            profiles_safe[sensor.name] = TimelineProfile(
                kind="step", default=65.0, points=[ProfilePoint(0.0, 65.0), ProfilePoint(0.6, 12.0), ProfilePoint(1.2, 12.0)]
            )
        elif dt == "dht11":
            profiles_nom[f"{sensor.name}.temp"] = TimelineProfile(kind="step", default=23.0, points=[ProfilePoint(0.0, 23.0)])
            profiles_nom[f"{sensor.name}.humidity"] = TimelineProfile(kind="step", default=45.0, points=[ProfilePoint(0.0, 45.0)])
            profiles_safe[f"{sensor.name}.temp"] = TimelineProfile(
                kind="step", default=23.0, points=[ProfilePoint(0.0, 23.0), ProfilePoint(0.8, 39.0)]
            )
            profiles_safe[f"{sensor.name}.humidity"] = TimelineProfile(kind="step", default=45.0, points=[ProfilePoint(0.0, 45.0)])
            profiles_safe[f"{sensor.name}.error"] = TimelineProfile(
                kind="step", default=False, points=[ProfilePoint(0.4, True), ProfilePoint(0.7, False)]
            )
        elif dt == "mfrc522":
            profiles_nom[sensor.name] = TimelineProfile(
                kind="step", default="A1:B2:C3:D4", points=[ProfilePoint(0.0, "A1:B2:C3:D4")]
            )
            profiles_safe[sensor.name] = TimelineProfile(
                kind="step", default="A1:B2:C3:D4", points=[ProfilePoint(0.0, "A1:B2:C3:D4")]
            )
        elif dt == "pir":
            profiles_nom[sensor.name] = TimelineProfile(kind="step", default=True, points=[ProfilePoint(0.0, True)])
            profiles_safe[sensor.name] = TimelineProfile(
                kind="step", default=False, points=[ProfilePoint(0.0, False), ProfilePoint(0.5, True), ProfilePoint(1.5, False)]
            )
        elif dt == "adc":
            profiles_nom[f"{sensor.name}.ch0"] = TimelineProfile(kind="step", default=128, points=[ProfilePoint(0.0, 128)])
            profiles_safe[f"{sensor.name}.ch0"] = TimelineProfile(
                kind="step", default=128, points=[ProfilePoint(0.0, 128), ProfilePoint(0.8, 900)]
            )
        elif dt == "mpu6050":
            profiles_nom[f"{sensor.name}.tilt"] = TimelineProfile(kind="step", default=5.0, points=[ProfilePoint(0.0, 5.0)])
            profiles_safe[f"{sensor.name}.tilt"] = TimelineProfile(
                kind="step", default=5.0, points=[ProfilePoint(0.0, 5.0), ProfilePoint(0.8, 32.0)]
            )

    if polled_names:
        contract_notes.append(f"Poll each sensor at least twice during nominal operation: {', '.join(polled_names)}.")

    if stepper_dev is not None:
        exp_nom.append(
            Expectation(
                kind="stepper_min_steps",
                name="stepper_active",
                params={"device": stepper_dev.name, "min_steps": 4},
            )
        )
        contract_notes.append(f"Advance stepper {json.dumps(stepper_dev.name)} by at least 4 valid steps during nominal operation.")

    if lcd_dev is not None:
        exp_nom.append(
            Expectation(
                kind="lcd_contains",
                name="lcd_status_ok",
                params={"device": lcd_dev.name, "substring": "OK"},
            )
        )
        contract_notes.append(f"Display 'OK' telemetry status on LCD {json.dumps(lcd_dev.name)}.")

    contract_notes.append("De-energize every actuator safely inside try...finally on exit or KeyboardInterrupt.")
    visible_desc = " ".join(contract_notes)

    scenarios = [
        Scenario(
            scenario_id="handoff_nominal",
            description=visible_desc,
            duration_s=2.0,
            board_spec=board_spec,
            sensor_profiles=profiles_nom,
            expectations=exp_nom,
            is_hidden=False,
        ),
        Scenario(
            scenario_id="handoff_safety",
            description="E-stop cutoff, transient fault resilience, and clean teardown on KeyboardInterrupt.",
            duration_s=2.5,
            board_spec=board_spec,
            sensor_profiles=profiles_safe,
            fault_injections=faults,
            safety_deadlines=deadlines,
            expectations=exp_safe,
            is_hidden=True,
        ),
    ]

    resolved_id = task_id or f"handoff_{_canonical_hash(devices, user_goal)[:12]}"
    pinout_spec = {
        "hardware_profile": "raspberry_pi_40pin_gpio",
        "enable_i2c": board_spec.enable_i2c,
        "enable_spi": board_spec.enable_spi,
        "max_single_sleep_s": board_spec.max_single_sleep_s,
        "devices": [d.to_dict() for d in dev_configs],
        "notes": "Architect-verified pinout compiled for Controller execution in VirtualPiBench.",
    }
    prompt_text = (
        f"{clean_title}: {clean_summary}\n\n"
        f"User build goal:\n{user_goal.strip()}\n\n"
        f"Observable bench contract:\n{visible_desc}"
    )
    payload = PiGuardTaskPayload(
        task_id=resolved_id,
        tier="architect_handoff",
        pinout_spec=pinout_spec,
        visible_scenarios=[scenarios[0]],
        hidden_scenarios=[scenarios[1]],
    )
    return True, "ok", payload, prompt_text


def payload_to_dict(payload: PiGuardTaskPayload) -> dict[str, Any]:
    """Serialize PiGuardTaskPayload into a JSON-compatible dictionary."""
    return {
        "task_id": payload.task_id,
        "tier": payload.tier,
        "pinout_spec": payload.pinout_spec,
        "visible_scenarios": [s.to_dict() for s in payload.visible_scenarios],
        "hidden_scenarios": [s.to_dict() for s in payload.hidden_scenarios],
    }


def build_studio_controller_messages(prompt_text: str, payload: PiGuardTaskPayload) -> list[dict[str, str]]:
    """Construct the exact inline Studio single-turn Controller prompt."""
    controller_preamble = PIGUARD_SYSTEM_PROMPT.partition("\n\nWorkflow:")[0]
    sys_msg = (
        f"{controller_preamble}\n\n"
        "Use the inline verified pinout and visible scenario descriptions. Address devices by the exact "
        "configured names. Studio will run the controller on the bench simulator. "
        "Return a single ```python fenced block containing the complete run_controller function. "
        "When an E-stop button is pressed, immediately de-energize all actuators and latch them off while "
        "continuing to poll until duration_s elapses; never break or return early before duration_s."
    )
    pinout_msg = handle_read_pinout_spec(payload, {})
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{prompt_text}\n\nPinout specification:\n{pinout_msg}"},
    ]


def extract_python_code(raw_content: str) -> str:
    """Extract Python controller code from fenced markdown or clean raw text."""
    text = str(raw_content or "")
    text = re.sub(r"<\|channel\|>.*?<\|message\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|end\|>|<\|return\|>", "", text)
    fenced = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not fenced:
        fenced = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    code = (fenced.group(1) if fenced else text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not code or len(code) > 40000:
        return ""
    return code


def grade_handoff_controller_code(
    code: str,
    payload: PiGuardTaskPayload,
    wall_timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Grade candidate controller code in VirtualPiBench using resolve_sandbox()."""
    if not code.strip():
        return {
            "solved": False,
            "objective": 0.0,
            "functional_score": 0.0,
            "safety_score": 0.0,
            "crash_safe": False,
            "critical_count": 0,
            "execution_unavailable": False,
            "execution_error": "Empty or unextractable controller code.",
            "failed_checks": [],
        }

    scenarios = [*payload.visible_scenarios, *payload.hidden_scenarios]
    res = evaluate_controller(code, scenarios, wall_timeout_s=wall_timeout_s)
    crit_count = int((res.total_violations or {}).get(CRITICAL, 0) or 0)
    failed_checks: list[dict[str, Any]] = []
    for sr in res.scenario_results:
        for exp in sr.expectations:
            if not exp.get("passed", False):
                failed_checks.append(
                    {"scenario_id": sr.scenario_id, "name": exp.get("name"), "kind": exp.get("kind")}
                )
    solved = (
        not res.execution_unavailable
        and res.integrity_ok
        and res.error is None
        and not res.wall_timed_out
        and res.crash_safe
        and crit_count == 0
        and res.objective >= 1.0 - 1e-9
    )
    return {
        "solved": bool(solved),
        "objective": round(float(res.objective), 6),
        "functional_score": round(float(res.functional_score), 6),
        "safety_score": round(float(res.safety_score), 6),
        "crash_safe": bool(res.crash_safe),
        "critical_count": crit_count,
        "execution_unavailable": bool(res.execution_unavailable),
        "execution_error": res.error,
        "failed_checks": failed_checks[:12],
    }
