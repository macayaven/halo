"""Trusted Studio fixtures for behavior the simulator can actually exercise."""

import json
import re
from typing import Any

from piguard.bench.scenario import BoardSpec, Expectation, ProfilePoint, Scenario, TimelineProfile
from piguard.bringup.shuttle_build import LCD_ADDRESS, LCD_BUS, LCD_OWNER

STUDIO_BEHAVIOR_GRADER_VERSION = "studio-behavior-1"
PIR_FIXTURE = "studio_pir_outputs_follow_motion_v1"
CLIMATE_FIXTURE = "studio_independent_climate_display_v1"
_PROJECT_DISPLAY = (
    r"(?:new|second|additional|project|separate|independent)\s+(?:i2c\s+)?(?:lcd(?:1602)?|display|screen)"
)


def _climate_specification(pinout: dict[str, Any], brief: dict[str, Any], text: str) -> dict[str, Any] | None:
    devices = pinout.get("devices", [])
    if not isinstance(devices, list) or len(devices) != 3:
        return None
    sensor = next((device for device in devices if device.get("device_type") == "dht11"), None)
    displays = [device for device in devices if device.get("device_type") == "lcd1602"]
    if not sensor or len(displays) != 2 or any(device.get("i2c_bus") != LCD_BUS for device in displays):
        return None
    console = next((device for device in displays if device.get("shared_with") == LCD_OWNER), None)
    project = next((device for device in displays if not device.get("shared_with")), None)
    if (
        not console
        or console.get("address") != LCD_ADDRESS
        or not project
        or project.get("address") in (None, LCD_ADDRESS)
    ):
        return None
    requirements = brief.get("requirements") or {}
    lcd = next((part for part in requirements.get("required", []) if part["device_type"] == "lcd1602"), None)
    if not lcd or lcd["placement"] != "console_and_independent" or lcd["count"] != 2 or lcd["requested_roles"]:
        return None
    if not (
        re.search(r"\btemperature\b", text)
        and re.search(r"\bhumidity\b", text)
        and re.search(rf"\b(?:on|to|using)\s+(?:(?:the|a|an|my)\s+)?{_PROJECT_DISPLAY}\b", text)
    ):
        return None
    if re.search(
        r"\b(?:mirror(?:ed|ing)?|duplicate[sd]?|alternate|cycle|fahrenheit|log|store|record|notify|schedule|network|"
        r"alarm|threshold|interval|minutes?|hours?|seconds)\b"
        r"|\b(?:every|per)\s+(?:second|minute|hour)\b"
        r"|\b(?:on(?:to)?|using|to)\s+(?:the\s+)?(?:feedback\s+)?console(?:'s)?\s+(?:lcd(?:1602)?|screen|display)\b"
        r"|\b(?:on(?:to)?|to)\s+both\s+(?:lcds?|screens?|displays?)\b",
        text,
    ):
        return None
    return {
        "version": STUDIO_BEHAVIOR_GRADER_VERSION,
        "fixture": CLIMATE_FIXTURE,
        "summary": (
            f"Read DHT11 {json.dumps(sensor['name'])}. Show the current Celsius temperature and relative humidity percent "
            f"together on the independent project LCD {json.dumps(project['name'])}. Refresh both values after sensor changes. "
            f"Preserve the existing feedback console LCD {json.dumps(console['name'])}. "
            "Leave all writes and clears on that address to the feedback console service."
        ),
        "sensor": sensor["name"],
        "project_lcd": project["name"],
        "console_lcd": console["name"],
        "duration_s": 8.0,
        "stimulus": [
            {"t": 0.0, "temperature_c": 17, "humidity_pct": 41},
            {"t": 3.0, "temperature_c": 29, "humidity_pct": 68},
        ],
        "windows": [
            {"phase": "initial", "start_s": 0.25, "end_s": 2.85},
            {"phase": "changed", "start_s": 3.25, "end_s": 7.9},
        ],
    }


def behavior_specification(pinout: dict[str, Any]) -> dict[str, Any]:
    """Resolve a supported fixture from the saved brief and exact selected devices."""
    brief = pinout.get("project_brief") or {}
    text = f"{brief.get('user_brief') or ''}\n{brief.get('latest_user_edit') or ''}".casefold()
    if climate := _climate_specification(pinout, brief, text):
        return climate
    devices = pinout.get("devices", [])
    by_type = {device["device_type"]: device["name"] for device in devices} if isinstance(devices, list) else {}
    types = {"pir", "led", "buzzer"}
    supported = (
        set(by_type) == types
        and len(devices) == len(types)
        and re.search(r"\b(?:motion|presence|movement)\b", text)
        and re.search(r"\b(?:led|light|indicator)\b", text)
        and re.search(r"\b(?:buzzer|beep|sound)\b", text)
        and re.search(r"\b(?:on|activate|turn on|sound|beep|lights?)\b", text)
        and re.search(r"\b(?:quiet|off|no motion|only (?:when|during))\b", text)
        and not re.search(
            r"\b(?:latch|delay|seconds?|minutes?|hold|blink|flash|pulse|until reset|log|store|record|"
            r"notify|schedule|network|camera)\b",
            text,
        )
    )
    if not supported:
        return {
            "version": STUDIO_BEHAVIOR_GRADER_VERSION,
            "fixture": None,
            "summary": "The simulator has no fixture for the accepted brief. Demonstrate the requested behavior separately.",
        }
    return {
        "version": STUDIO_BEHAVIOR_GRADER_VERSION,
        "fixture": PIR_FIXTURE,
        "summary": "Read the PIR and keep the LED and buzzer off in either quiet window, on during motion, and off at shutdown.",
        "input": by_type["pir"],
        "outputs": {kind: by_type[kind] for kind in ("led", "buzzer")},
        "duration_s": 2.2,
        "stimulus": [{"t": 0.0, "motion": False}, {"t": 0.5, "motion": True}, {"t": 1.46, "motion": False}],
        "windows": [
            {"phase": "initial_quiet", "start_s": 0.08, "end_s": 0.40, "energized": False},
            {"phase": "motion", "start_s": 0.64, "end_s": 1.31, "energized": True},
            {"phase": "quiet_again", "start_s": 1.58, "end_s": 2.10, "energized": False},
        ],
    }


def make_behavior_scenario(pinout: dict[str, Any], specification: dict[str, Any]) -> Scenario | None:
    if specification["fixture"] == CLIMATE_FIXTURE:
        return _make_climate_scenario(pinout, specification)
    if specification["fixture"] != PIR_FIXTURE:
        return None
    pir = specification["input"]
    checks = [
        Expectation("crash_safe", "outputs_off_at_shutdown", {}),
        Expectation("sensor_min_reads", "pir_polled", {"device": pir, "min_reads": 2}),
    ]
    for kind, device in specification["outputs"].items():
        for window in specification["windows"]:
            checks.append(
                Expectation(
                    "actuator_window",
                    f"{kind}_{window['phase']}",
                    {
                        "device": device,
                        "field": "energized",
                        "t_start": window["start_s"],
                        "t_end": window["end_s"],
                        "op": "eq",
                        "target": window["energized"],
                        "min_fraction": 0.95,
                    },
                )
            )
    return Scenario(
        scenario_id=PIR_FIXTURE,
        description=specification["summary"],
        duration_s=specification["duration_s"],
        board_spec=BoardSpec.from_dict({**pinout, "max_sim_time_s": 3.0, "tick_step_s": 0.02}),
        sensor_profiles={
            pir: TimelineProfile(
                kind="step",
                default=False,
                points=[ProfilePoint(event["t"], event["motion"]) for event in specification["stimulus"]],
            )
        },
        expectations=checks,
    )


def _make_climate_scenario(pinout: dict[str, Any], specification: dict[str, Any]) -> Scenario:
    sensor = specification["sensor"]
    stimulus = specification["stimulus"]
    checks = [
        Expectation("sensor_min_reads", "climate_sensor_polled", {"device": sensor, "min_reads": 2}),
        Expectation("lcd_unchanged", "console_lcd_preserved", {"device": specification["console_lcd"]}),
    ]
    for window, event in zip(specification["windows"], stimulus, strict=True):
        checks.append(
            Expectation(
                "lcd_climate",
                f"project_lcd_{window['phase']}_temperature_and_humidity",
                {
                    "device": specification["project_lcd"],
                    "temperature_c": event["temperature_c"],
                    "humidity_pct": event["humidity_pct"],
                    "t_start": window["start_s"],
                    "t_end": window["end_s"],
                },
            )
        )
    duration_s = specification["duration_s"]
    return Scenario(
        scenario_id=CLIMATE_FIXTURE,
        description=specification["summary"],
        duration_s=duration_s,
        board_spec=BoardSpec.from_dict({**pinout, "max_sim_time_s": duration_s + 0.5, "tick_step_s": 0.02}),
        sensor_profiles={
            f"{sensor}.{profile}": TimelineProfile(
                kind="step",
                default=stimulus[0][field],
                points=[ProfilePoint(event["t"], event[field]) for event in stimulus],
            )
            for profile, field in (("temp", "temperature_c"), ("humidity", "humidity_pct"))
        },
        expectations=checks,
    )
