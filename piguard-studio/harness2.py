"""Harness^2 trigger-on-failure Propose-Probe-Compose diagnostics and selection helpers.

Design draws on Harness^2 Propose-Probe-Compose (Xu et al., arXiv:2610.14224) and
Self-Improvement Memory / keep-discard evaluation (Yu et al., arXiv:2611.18856),
adapted to bounded deterministic hardware/simulator checks and sanitized SQLite priors.
"""

from __future__ import annotations

import os
from typing import Any

from project_requirements import independent_lcd_addresses
from verifier_engine import (
    DEFAULT_SAFETY_PARAMS,
    MIN_SAFETY_LIMITS,
    REQUIRED_PIN_KEYS,
    SPI_RESERVED_PINS,
    VerifierMemoryDB,
    studio_project_gpio_pins,
)

_PWM_PREFERRED_PINS: tuple[int, ...] = (12, 18, 19)
_ARCHITECT_REPAIRABLE_RULES: frozenset[str] = frozenset(
    {
        "CONSOLE_GPIO_CONFLICT",
        "DUPLICATE_DEVICE_NAME",
        "EMPTY_DESIGN",
        "GPIO_PIN_COLLISION",
        "GPIO_POOL_EXHAUSTED",
        "I2C_ADDRESS_COLLISION",
        "INVALID_DEVICE_ENTRY",
        "INVALID_I2C_ADDRESS",
        "INVALID_PIN_VALUE",
        "INVALID_SHARED_RESOURCE",
        "KIT_QUANTITY_EXCEEDED",
        "MISSING_ESTOP_BUTTON",
        "MISSING_PIN",
        "MISSING_SAFETY_PARAM",
        "OUT_OF_RANGE_PIN",
        "PART_EXCLUDED_BY_BRIEF",
        "RESERVED_EEPROM_PIN",
        "RESERVED_I2C_PIN",
        "SPI_BUS_CONFLICT",
        "UNAVAILABLE_PART",
        "UNEXPECTED_I2C_BINDING",
        "UNEXPECTED_PIN_KEY",
        "UNMET_REQUIREMENT",
        "UNSAFE_SLEW_PARAM",
        "UNSAFE_TIMING_PARAM",
        "UNSUPPORTED_I2C_ADDRESS",
        "UNSUPPORTED_I2C_BUS",
    }
)


_RULE_TO_AVOID_ACTION: dict[str, str] = {
    "CONSOLE_GPIO_CONFLICT": "avoid_console_rgb_pins",
    "RESERVED_I2C_PIN": "avoid_console_rgb_pins",
    "RESERVED_EEPROM_PIN": "avoid_console_rgb_pins",
    "I2C_ADDRESS_COLLISION": "avoid_i2c_0x27_collision",
    "UNSUPPORTED_I2C_ADDRESS": "avoid_i2c_0x27_collision",
    "UNSUPPORTED_I2C_BUS": "avoid_i2c_0x27_collision",
    "SPI_BUS_CONFLICT": "avoid_spi_pin_collision",
    "GPIO_PIN_COLLISION": "avoid_spi_pin_collision",
    "MISSING_ESTOP_BUTTON": "avoid_missing_estop",
    "UNSAFE_SLEW_PARAM": "avoid_unsafe_params",
    "UNSAFE_TIMING_PARAM": "avoid_unsafe_params",
    "MISSING_SAFETY_PARAM": "avoid_unsafe_params",
    "DEADTIME_VIOLATION": "avoid_deadtime_violation",
    "HBRIDGE_SHOOT_THROUGH": "avoid_deadtime_violation",
    "SERVO_SLEW_VIOLATION": "avoid_servo_slew_violation",
    "RELAY_CHATTER": "avoid_relay_chatter",
    "DHT_POLL_VIOLATION": "avoid_dht_poll_violation",
    "STEPPER_TIMING": "avoid_stepper_timing",
    "ESTOP_MISSED": "avoid_estop_early_exit",
    "MISSING_SHUTDOWN": "avoid_missing_shutdown",
    "BEHAVIOR_CHECK_FAILED": "avoid_behavior_mismatch",
}

_AVOID_ACTION_TEXT: dict[str, str] = {
    "avoid_console_rgb_pins": "never use console BCM 5/6/13, I2C1 BCM 2/3, or EEPROM BCM 0/1",
    "avoid_i2c_0x27_collision": "never assign a standalone project LCD to 0x27 without shared_with='console.lcd'",
    "avoid_spi_pin_collision": "never assign non-SPI pins to BCM 7..11 when MFRC522 is present or duplicate GPIO pins",
    "avoid_missing_estop": "never omit a dedicated button E-stop when actuators are present",
    "avoid_unsafe_params": "never leave actuator safety params below safe minimums or above max_deg_per_s=300",
    "avoid_deadtime_violation": "never reverse motor direction without stopping >=0.02s deadtime first",
    "avoid_servo_slew_violation": "never jump servo angles in one step (step smoothly respecting max_deg_per_s)",
    "avoid_relay_chatter": "never toggle relay faster than min_toggle_interval_s",
    "avoid_dht_poll_violation": "never poll DHT11 faster than min_poll_interval_s",
    "avoid_stepper_timing": "never step stepper_28byj48 faster than min_step_interval_s",
    "avoid_estop_early_exit": "never ignore E-stop or break/return early before duration_s elapses",
    "avoid_missing_shutdown": "never exit without try/finally actuator shutdown",
    "avoid_behavior_mismatch": "verify all observable behavior thresholds and device names before returning",
}


def harness_repair_enabled() -> bool:
    """Return whether server-side trigger-on-failure Propose-Probe-Compose repair is active."""
    return os.environ.get("PIGUARD_HARNESS_REPAIR_DISABLED", "").strip().lower() not in {"1", "true", "yes"}


def dead_end_actions_for_rules(
    rules: list[str] | set[str],
    *,
    regressed: bool = False,
    repeated: bool = False,
) -> list[str]:
    """Map sanitized rule codes and outcomes to allowlisted negative-memory avoidance tags."""
    actions: list[str] = ["pass2_regressed" if regressed else "pass2_unrepaired"]
    if repeated:
        actions.append("repeat_rule_violation")
    for rule in VerifierMemoryDB._sanitize_rules(rules):
        tag = _RULE_TO_AVOID_ACTION.get(rule)
        if tag:
            actions.append(tag)
    return VerifierMemoryDB._sanitize_probe_actions(actions)


def _split_priors(
    priors: dict[str, list[dict[str, Any]]] | list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if isinstance(priors, dict):
        return list(priors.get("positive") or ()), list(priors.get("negative") or ())
    flat = list(priors or ())
    pos = [p for p in flat if p.get("outcome") != "dead_end"]
    neg = [p for p in flat if p.get("outcome") == "dead_end"]
    return pos, neg


def format_dual_priors_for_prompt(
    priors: dict[str, list[dict[str, Any]]] | list[dict[str, Any]] | None,
    domain: str,
) -> str:
    """Format concise, privacy-safe positive and negative priors for Architect or Controller prompts."""
    del domain
    pos, neg = _split_priors(priors)
    parts: list[str] = []
    if pos:
        pos_items = [
            {
                "outcome": p["outcome"],
                "devices": p["device_signature"],
                "rules": p["initial_rule_codes"],
                "actions": p["probe_actions"],
            }
            for p in pos[:2]
        ]
        parts.append(f"Verified patterns: {pos_items}")
    if neg:
        avoid_hints: list[str] = []
        seen: set[str] = set()
        for p in neg[:2]:
            rules = [str(r) for r in (p.get("initial_rule_codes") or ())]
            hints = [_AVOID_ACTION_TEXT[a] for a in (p.get("probe_actions") or ()) if a in _AVOID_ACTION_TEXT]
            summary = f"{p.get('device_signature', [])} failed on {rules}: {'; '.join(hints[:3]) or 'avoid repeating prior violation'}"
            if summary not in seen:
                seen.add(summary)
                avoid_hints.append(summary)
        if avoid_hints:
            parts.append(f"Failed directions to avoid: {' | '.join(avoid_hints)}")
    return (" " + " ".join(parts) + ".") if parts else ""


def _free_gpio_pins(
    available_parts: set[str],
    existing_devices: list[dict[str, Any]] | None = None,
) -> tuple[list[int], list[int]]:
    has_spi = "mfrc522" in available_parts or any(
        str(dev.get("device_type", "")).strip().lower() == "mfrc522"
        for dev in (existing_devices or ())
        if isinstance(dev, dict)
    )
    used_pins: set[int] = set()
    for dev in existing_devices or ():
        if not isinstance(dev, dict):
            continue
        pins = dev.get("pins")
        if isinstance(pins, dict):
            for val in pins.values():
                if isinstance(val, int) and not isinstance(val, bool):
                    used_pins.add(val)
    pool = [
        pin
        for pin in studio_project_gpio_pins()
        if (not has_spi or pin not in SPI_RESERVED_PINS) and pin not in used_pins
    ]
    pwm_free = [pin for pin in _PWM_PREFERRED_PINS if pin in pool]
    return pool, pwm_free


def probe_architect_repair_plan(
    violations: list[dict[str, Any]],
    requirements: dict[str, Any] | None,
    available_parts: set[str],
    existing_devices: list[dict[str, Any]] | None = None,
    priors: dict[str, list[dict[str, Any]]] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize deterministic pinout/safety constraints from failing verifier output."""
    req = requirements or {}
    clean_parts = {str(p).strip().lower() for p in available_parts if str(p).strip()}
    raw_rules = [str(v.get("rule") or "VALIDATION_ERROR").strip().upper() for v in violations if isinstance(v, dict)]
    initial_rules = VerifierMemoryDB._sanitize_rules(raw_rules)
    repairable = any(rule in _ARCHITECT_REPAIRABLE_RULES for rule in raw_rules)
    pool, pwm_free = _free_gpio_pins(clean_parts, existing_devices)
    lcd_addrs = independent_lcd_addresses(req) if req else []

    probe_actions: list[str] = []
    repair_issues: list[dict[str, Any]] = []
    seen_issues: set[tuple[str, str]] = set()

    def add_issue(rule: str, message: str) -> None:
        key = (rule, message)
        if key not in seen_issues:
            seen_issues.add(key)
            repair_issues.append({"rule": rule, "message": message})

    for item in violations:
        if not isinstance(item, dict):
            continue
        rule = str(item.get("rule") or "VALIDATION_ERROR").strip().upper()
        msg = str(item.get("message") or "").strip()
        if msg:
            add_issue(rule, msg)

    rule_set = set(raw_rules)
    if rule_set & {
        "CONSOLE_GPIO_CONFLICT",
        "RESERVED_I2C_PIN",
        "RESERVED_EEPROM_PIN",
        "SPI_BUS_CONFLICT",
        "GPIO_PIN_COLLISION",
        "OUT_OF_RANGE_PIN",
        "INVALID_PIN_VALUE",
    }:
        if "CONSOLE_GPIO_CONFLICT" in rule_set:
            probe_actions.append("reallocate_console_gpio")
        if rule_set & {"RESERVED_I2C_PIN", "RESERVED_EEPROM_PIN", "SPI_BUS_CONFLICT"}:
            probe_actions.append("reallocate_reserved_pin")
        if rule_set & {"GPIO_PIN_COLLISION", "OUT_OF_RANGE_PIN", "INVALID_PIN_VALUE"}:
            probe_actions.append("dedupe_gpio_pins")
        pwm_hint = f" Servo PWM pins available: {pwm_free}." if pwm_free and "servo_sg90" in clean_parts else ""
        add_issue(
            "PROBE_GPIO_POOL",
            f"Assign unique project BCM pins only from {pool}.{pwm_hint}",
        )

    if "MISSING_ESTOP_BUTTON" in rule_set:
        probe_actions.append("add_estop_button")
        add_issue(
            "PROBE_ESTOP",
            f"Include a button device for emergency stop using a free BCM pin from {pool}.",
        )

    if "MISSING_PIN" in rule_set or "UNEXPECTED_PIN_KEY" in rule_set:
        probe_actions.append("assign_missing_pins")
        key_map = {part: REQUIRED_PIN_KEYS[part] for part in sorted(clean_parts) if part in REQUIRED_PIN_KEYS}
        add_issue("PROBE_PIN_KEYS", f"Exact required pin keys by device_type: {key_map}")

    if rule_set & {"I2C_ADDRESS_COLLISION", "UNSUPPORTED_I2C_ADDRESS", "INVALID_I2C_ADDRESS", "UNSUPPORTED_I2C_BUS"}:
        probe_actions.append("pin_i2c_address")
        addr_hex = [f"0x{a:02X}" for a in lcd_addrs]
        add_issue(
            "PROBE_I2C",
            f"Use I2C1 (i2c_bus=1) with shared_with='console.lcd' for 0x27 reuse or a free independent LCD address from {addr_hex}.",
        )

    if rule_set & {"UNSAFE_SLEW_PARAM", "UNSAFE_TIMING_PARAM", "MISSING_SAFETY_PARAM"}:
        probe_actions.append("clamp_safety_params")
        add_issue(
            "PROBE_SAFETY_PARAMS",
            f"Satisfy safety param defaults {DEFAULT_SAFETY_PARAMS} and limits {MIN_SAFETY_LIMITS}.",
        )

    pos_priors, neg_priors = _split_priors(priors)
    prior_summary = format_dual_priors_for_prompt({"positive": pos_priors, "negative": neg_priors}, "architect")
    if prior_summary:
        add_issue("PROBE_PRIORS", prior_summary.strip())
    sanitized_priors = [
        {
            "outcome": p["outcome"],
            "device_signature": p["device_signature"],
            "initial_rule_codes": p["initial_rule_codes"],
            "probe_actions": p["probe_actions"],
        }
        for p in [*pos_priors[:2], *neg_priors[:2]]
    ]
    return {
        "repairable": repairable,
        "initial_rules": initial_rules,
        "probe_actions": sorted(set(probe_actions)),
        "free_gpio_pins": pool,
        "free_pwm_pins": pwm_free,
        "independent_lcd_addresses": lcd_addrs,
        "repair_issues": repair_issues[:10],
        "priors": sanitized_priors,
    }


def probe_controller_failures(
    code: str,
    simulation: dict[str, Any],
    pinout_spec: dict[str, Any],
    priors: dict[str, list[dict[str, Any]]] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze simulation failures, static warnings, and behavior deficits for Pass-2 Compose repair."""
    del code  # Reserved for signature stability; do not leak code strings into memory/telemetry.
    eval_res = simulation.get("result") or {}
    behavior = simulation.get("requested_behavior") or {}
    safety = simulation.get("simulation_safety") or {}
    static_warnings = list(simulation.get("static_warnings") or ())
    verdicts = list(simulation.get("policy_verdicts") or ())

    raw_rules: list[str] = []
    probe_actions: list[str] = []
    findings: list[str] = []

    if static_warnings:
        raw_rules.append("STATIC_WARNING")
        probe_actions.append("static_check_repair")
        findings.append(f"Static analysis warnings: {static_warnings[:5]}")

    if eval_res.get("error"):
        raw_rules.append("RUNTIME_ERROR")
        probe_actions.append("safety_interlock_repair")
        findings.append(f"Controller runtime error: {eval_res['error']}")

    if not eval_res.get("integrity_ok", True):
        raw_rules.append("INTEGRITY_VIOLATION")
        probe_actions.append("safety_interlock_repair")

    if not eval_res.get("crash_safe", True):
        raw_rules.append("CRASH_UNSAFE")
        probe_actions.append("safety_interlock_repair")

    failed_scenarios: list[dict[str, Any]] = []
    for scen in eval_res.get("scenario_results") or ():
        if not isinstance(scen, dict):
            continue
        viol = [
            (f"{v.get('code', '')} {v.get('message', '')}".strip() if isinstance(v, dict) else str(v))
            for v in (scen.get("violations") or ())
        ]
        if not scen.get("passed") or viol:
            failed_scenarios.append(
                {
                    "scenario_id": scen.get("scenario_id"),
                    "objective": scen.get("objective"),
                    "safety_score": scen.get("safety_score"),
                    "violations": viol[:4],
                }
            )
            viol_text = " ".join(str(v) for v in viol).lower()
            if "deadtime" in viol_text or "shoot" in viol_text or "hbridge" in viol_text:
                raw_rules.append("DEADTIME_VIOLATION")
            if "slew" in viol_text or "deg_per_s" in viol_text or "servo" in viol_text:
                raw_rules.append("SERVO_SLEW_VIOLATION")
            if "relay" in viol_text or "toggle" in viol_text or "chatter" in viol_text:
                raw_rules.append("RELAY_CHATTER")
            if "stepper" in viol_text or "step_interval" in viol_text:
                raw_rules.append("STEPPER_TIMING")
            if "dht" in viol_text or "poll" in viol_text:
                raw_rules.append("DHT_POLL_VIOLATION")
            if "estop" in viol_text or "e-stop" in viol_text or "button" in viol_text:
                raw_rules.append("ESTOP_MISSED")
            if "shutdown" in viol_text or "cleanup" in viol_text or "finally" in viol_text:
                raw_rules.append("MISSING_SHUTDOWN")

    if failed_scenarios:
        probe_actions.append("safety_interlock_repair")
        findings.append(f"Failed simulation scenarios: {failed_scenarios[:4]}")

    if behavior.get("status") == "failed":
        raw_rules.append("BEHAVIOR_CHECK_FAILED")
        probe_actions.append("behavior_contract_repair")
        failed_checks = [c.get("name") for c in (behavior.get("checks") or ()) if not c.get("passed")]
        findings.append(f"Failed requested-behavior checks: {failed_checks[:6]}")

    flagged_policies = [v.get("policy") for v in verdicts if isinstance(v, dict) and v.get("flagged")]
    if flagged_policies and "safety_interlock_repair" not in probe_actions:
        probe_actions.append("safety_interlock_repair")
    if flagged_policies:
        findings.append(f"Flagged safety policies: {flagged_policies[:4]}")

    if safety.get("status") == "failed" and not raw_rules:
        raw_rules.append("SIMULATION_FAILED")
        probe_actions.append("safety_interlock_repair")

    device_names = [
        f"{d.get('device_type')}:{d.get('name')}"
        for d in (pinout_spec.get("devices") or ())
        if isinstance(d, dict) and d.get("name")
    ]
    pos_priors, neg_priors = _split_priors(priors)
    prior_note = format_dual_priors_for_prompt({"positive": pos_priors, "negative": neg_priors}, "controller").strip()
    repair_prompt = (
        "Your first run_controller failed verification in VirtualPiBench. "
        f"Configured devices (address by exact name): {device_names}. "
        f"Measured diagnostics: {' | '.join(findings) or 'Check safety limits, e-stop shutdown in try/finally, and requested behavior.'} "
        f"{prior_note + ' ' if prior_note else ''}"
        "Return a single corrected ```python fenced block defining run_controller(board, duration_s) with "
        "try/finally shutdown, explicit e-stop polling if present, respected actuator timing/slew bounds, and all required behavior."
    )
    return {
        "initial_rules": VerifierMemoryDB._sanitize_rules(raw_rules),
        "probe_actions": sorted(set(VerifierMemoryDB._sanitize_probe_actions(probe_actions))),
        "findings": findings,
        "repair_prompt": repair_prompt,
    }


def _critical_violation_count(eval_res: dict[str, Any]) -> int:
    total_viols = eval_res.get("total_violations")
    if isinstance(total_viols, dict):
        for key in ("CRITICAL", "critical"):
            val = total_viols.get(key)
            if val is not None:
                return max(0, int(val))
    if eval_res.get("critical_count") is not None:
        return max(0, int(eval_res["critical_count"]))
    count = 0
    for scen in eval_res.get("scenario_results") or ():
        if not isinstance(scen, dict):
            continue
        for viol in scen.get("violations") or ():
            if isinstance(viol, dict) and str(viol.get("severity") or "").upper() == "CRITICAL":
                count += 1
    return count


def _controller_attempt_rank(sim: dict[str, Any]) -> tuple[int, int, int, int, int, float, float]:
    eval_res = sim.get("result") or {}
    safety_passed = 1 if (sim.get("simulation_safety") or {}).get("status") == "passed" else 0
    solved = 1 if sim.get("solved") else 0
    critical_count = _critical_violation_count(eval_res)
    crash_safe = 1 if eval_res.get("crash_safe") else 0
    integrity_ok = 1 if eval_res.get("integrity_ok") else 0
    safety_score = float(eval_res.get("safety_score") or 0.0)
    objective = float(eval_res.get("objective") or 0.0)
    return (solved, safety_passed, -critical_count, crash_safe, integrity_ok, safety_score, objective)


def pick_better_controller_attempt(pass1: dict[str, Any], pass2: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Select Pass 2 only when it strictly improves safety/solve rank over Pass 1."""
    if _controller_attempt_rank(pass2) > _controller_attempt_rank(pass1):
        return True, pass2
    return False, pass1
