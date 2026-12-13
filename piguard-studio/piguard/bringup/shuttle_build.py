"""Versioned physical binding for the featured Pi 4B shuttle."""

from __future__ import annotations

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Any

from piguard.bench.scenario import DeviceConfig

BUILD_ID = "test_ht1_002_pi4_v1"
SOURCE_TASK_ID = "test_ht1_002"
_KIT = os.environ.get("PIGUARD_KIT", "")
if _KIT not in ("", "fnk0025"):
    raise ValueError("Unknown PIGUARD_KIT. Set fnk0025 for common anode or unset it for common cathode.")
FREENOVE = _KIT == "fnk0025"
PROFILE_ID = "pi4b-fnk0025-anode-v1" if FREENOVE else "pi4b-feedback-console-v1"
ASSEMBLY_REVISION = "FNK0025-830-r2"
RGB_PINS = (5, 6, 13)
RGB_ACTIVE_HIGH = not FREENOVE
LCD_BUS = 1
LCD_ADDRESS = 0x27
LCD_OWNER = "console.lcd"
PROJECT_PINS = {
    "motor_in1": 17,
    "motor_in2": 22,
    "motor_enable": 25,
    "sonar_trigger": 19,
    "sonar_echo": 21,
    "stop_button": 23,
    "beacon": 27,
}
_DEVICE_PINS = {
    "motor_l293d": {
        "in1": PROJECT_PINS["motor_in1"],
        "in2": PROJECT_PINS["motor_in2"],
        "en": PROJECT_PINS["motor_enable"],
    },
    "hcsr04": {"trigger": PROJECT_PINS["sonar_trigger"], "echo": PROJECT_PINS["sonar_echo"]},
    "button": {"pin": PROJECT_PINS["stop_button"]},
    "led": {"pin": PROJECT_PINS["beacon"]},
    "lcd1602": {},
}


def hardware_profile() -> dict[str, Any]:
    return {
        "id": PROFILE_ID,
        **({"assembly_revision": ASSEMBLY_REVISION} if FREENOVE else {}),
        "board": "Raspberry Pi 4 Model B",
        "version": 1,
        "rgb_pins": list(RGB_PINS),
        "rgb_active_high": RGB_ACTIVE_HIGH,
        "i2c_bus": LCD_BUS,
        "i2c_pins": {"sda": 2, "scl": 3},
        "lcd_address": LCD_ADDRESS,
    }


def shuttle_pinout(source_spec: dict[str, Any]) -> dict[str, Any]:
    """Derive the physical mapping while preserving names and simulator limits."""
    spec = deepcopy(source_spec)
    spec["hardware_profile"] = hardware_profile()
    for device in spec["devices"]:
        device["pins"] = dict(_DEVICE_PINS[device["device_type"]])
        if device["device_type"] == "lcd1602":
            device.update(address=LCD_ADDRESS, i2c_bus=LCD_BUS, shared_with=LCD_OWNER)
            device["params"].update(i2c_bus=LCD_BUS, shared_with=LCD_OWNER)
    return spec


def shuttle_payload(source):
    """Derive the scenario board wiring from the same pinout used by Studio and the Pi."""
    pinout = shuttle_pinout(source.pinout_spec)
    devices = [DeviceConfig.from_dict(device) for device in pinout["devices"]]

    def remap(scenario):
        return replace(scenario, board_spec=replace(scenario.board_spec, devices=deepcopy(devices)))

    return replace(
        source,
        task_id=BUILD_ID,
        pinout_spec=pinout,
        visible_scenarios=[remap(s) for s in source.visible_scenarios],
        hidden_scenarios=[remap(s) for s in source.hidden_scenarios],
    )


def validate_profile(*, rgb_pins, rgb_active_high, lcd_bus, lcd_address) -> None:
    if tuple(rgb_pins) != RGB_PINS:
        raise ValueError(f"{PROFILE_ID} requires RGB BCM pins {RGB_PINS}.")
    if rgb_active_high is not RGB_ACTIVE_HIGH:
        polarity = "active-high RGB (common cathode)" if RGB_ACTIVE_HIGH else "active-low RGB (common anode)"
        raise ValueError(f"{PROFILE_ID} requires {polarity}.")
    if (lcd_bus, lcd_address) != (LCD_BUS, LCD_ADDRESS):
        raise ValueError(f"{PROFILE_ID} requires LCD bus {LCD_BUS}, address 0x{LCD_ADDRESS:02x}.")


@contextmanager
def acquire_hardware_lock():
    """Exclude the shuttle bring-up console and controller from concurrent pin/LCD access."""
    # File locking is only needed on the POSIX hardware path.
    import fcntl  # noqa: PLC0415

    path = "/tmp/piguard-pi4b-feedback-console-v1.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The shuttle GPIO and LCD are already in use.") from exc
        yield
    finally:
        os.close(fd)
