"""Exercise the browser's pinout and breadboard routing against the project's hardware contract."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from piguard.bringup.verifier import build_bringup_steps
from verifier_engine import validate_hardware_design

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "static" / "feedback-console.js"


@pytest.fixture(scope="module")
def node():
    executable = shutil.which("node")
    if executable is None:
        pytest.skip("Node is needed to exercise the browser wiring modules")
    return executable


def test_project_breadboard_routes(node):
    suite = ROOT / "tests" / "test_wiring_layout.mjs"
    subprocess.run([node, "--test", str(suite)], check=True)


def test_console_conflict_note_for_selected_pinout(node):
    from app import get_studio_project  # noqa: PLC0415

    project = get_studio_project("test_ht1_002")
    captured_steps = [vars(step) for step in build_bringup_steps(project["pinout_spec"])]

    script = """
      import assert from "node:assert/strict";
      const { defaultConsoleConflictNote } = await import(process.argv[1]);
      const captured = defaultConsoleConflictNote(JSON.parse(process.argv[2]));
      assert.match(captured, /BCM 5 and 13\\b/);
      assert.match(captured, /I²C 0x27\\b/);
      assert.match(captured, /acknowledg.*second.*display/i);
      assert.match(captured, /same physical LCD/i);
      assert.match(captured, /distinct addresses/i);
      assert.match(captured, /Interactive practice/);

      const otherDevice = defaultConsoleConflictNote([{ bus: "i2c", device_type: "adc", i2c_address: "0x27" }]);
      assert.match(otherDevice, /distinct addresses/i);
      assert.doesNotMatch(otherDevice, /same physical LCD/i);

      const gpio = [
        { bus: "gpio", expected_pins: [13, 16, 5] },
        { bus: "spi", expected_pins: [6, 5] },
      ];
      assert.match(defaultConsoleConflictNote(gpio), /BCM 5, 6, and 13\\b/);
      assert.doesNotMatch(defaultConsoleConflictNote(gpio), /0x27/);
      for (const address of [39, "39", " 0X27 "]) {
        const lcd = defaultConsoleConflictNote([{ bus: "i2c", device_type: "lcd1602", i2c_address: address }]);
        assert.match(lcd, /I²C 0x27\\b/);
        assert.doesNotMatch(lcd, /BCM/);
      }
      const adc = defaultConsoleConflictNote([{ bus: "i2c", i2c_address: "0x48" }]);
      assert.match(adc, /unexpected I²C address 0x27/i);
      assert.match(adc, /Interactive practice/);
      assert.equal(defaultConsoleConflictNote([{ bus: "i2c", i2c_address: "0x48" }], true), "");
      assert.equal(defaultConsoleConflictNote([{ bus: "gpio", expected_pins: [4, 17] }]), "");
      assert.equal(defaultConsoleConflictNote(), "");
    """
    result = subprocess.run(
        [node, "--input-type=module", "-e", script, MODULE.as_uri(), json.dumps(captured_steps)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_explicit_adc_cannot_be_omitted_from_a_valid_led_design():
    result = validate_hardware_design(
        [{"device_type": "led", "name": "indicator", "pins": {"pin": 20}}],
        ["adc", "led"],
        user_prompt="Use an ADC dial to set the LED brightness.",
        requested_parts=["led"],
    )
    assert result["electrical_valid"]
    assert not result["valid"]
    assert {item["rule"] for item in result["violations"]} == {"UNMET_REQUIREMENT"}
    assert next(item for item in result["requirement_checks"] if item["device_type"] == "adc")["status"] == "unmet"


def test_two_displays_cannot_be_collapsed_into_the_shared_console_role():
    shared = {"device_type": "lcd1602", "name": "console_display", "pins": {}, "shared_with": "console.lcd"}
    second = {"device_type": "lcd1602", "name": "plant_display", "pins": {}, "address": 0x3F}
    kit = ["lcd1602"]
    solo = validate_hardware_design([shared], kit, "Use one shared console LCD for status.")
    assert solo["valid"]
    brief = "Show plant readings on a second I2C display while using the console screen at the same time."
    collapsed = validate_hardware_design([shared], kit, brief)
    assert not collapsed["valid"] and collapsed["electrical_valid"]
    unbound_console = validate_hardware_design([second], kit, brief)
    assert not unbound_console["valid"] and unbound_console["electrical_valid"]
    assert validate_hardware_design([second], kit, "Use one LCD for plant readings.")["valid"]
    assert validate_hardware_design([shared, second], kit, brief)["valid"]
    collision = validate_hardware_design([shared, {**second, "address": 0x27}], kit, brief)
    assert not collision["electrical_valid"]
    wrong_bus = validate_hardware_design([shared, {**second, "i2c_bus": 0}], kit, brief)
    assert not wrong_bus["electrical_valid"]


def test_two_named_display_roles_need_two_addressed_kit_resources():
    brief = "Use one display for temperature and one for humidity."
    roles = [
        {"device_type": "lcd1602", "name": "temperature_display", "pins": {}, "address": 0x26},
        {"device_type": "lcd1602", "name": "humidity_display", "pins": {}, "address": 0x3F},
        {"device_type": "dht11", "name": "climate_sensor", "pins": {"pin": 20}},
    ]
    kit = ["lcd1602", "lcd1602", "dht11"]
    both = validate_hardware_design(roles, kit, brief)
    assert both["valid"]
    check = next(item for item in both["requirement_checks"] if item["device_type"] == "lcd1602")
    assert check["roles"] == {"temperature": "temperature_display", "humidity": "humidity_display"}
    wrong_roles = [{**roles[0], "name": "status_display"}, *roles[1:]]
    assert not validate_hardware_design(wrong_roles, kit, brief)["valid"]
    assert not validate_hardware_design(roles, ["lcd1602", "dht11"], brief)["valid"]


def test_a_valid_pinout_cannot_silently_change_a_requested_gpio():
    brief = "Put the LED on GPIO 20 or BCM 21."
    led = {"device_type": "led", "name": "indicator"}
    for pin in (20, 21):
        assert validate_hardware_design([{**led, "pins": {"pin": pin}}], ["led"], brief)["valid"]
    mismatched = validate_hardware_design([{**led, "pins": {"pin": 24}}], ["led"], brief)
    assert mismatched["electrical_valid"] and not mismatched["valid"]


def test_exact_count_applies_even_when_the_kit_contains_a_spare():
    kit = ["led", "led"]
    devices = [
        {"device_type": "led", "name": "first_indicator", "pins": {"pin": 20}},
        {"device_type": "led", "name": "extra_indicator", "pins": {"pin": 21}},
    ]
    exact = validate_hardware_design(devices, kit, "Use one LED for the status indicator.")
    assert exact["electrical_valid"] and not exact["valid"]
    assert validate_hardware_design(devices, kit, "Use at least one LED for the status indicator.")["valid"]


def test_reserved_console_gpio_has_a_labeled_rebind_when_pin_is_replaceable():
    devices = [{"device_type": "led", "name": "indicator", "pins": {"pin": 20}}]
    result = validate_hardware_design(devices, ["led"], "Use one LED wired to GPIO 5 for status.")
    assert result["valid"]
    (coverage,) = result["requirement_checks"]
    assert coverage["status"] == "changed"
    assert "BCM 5" in coverage["detail"] and "BCM 20" in coverage["detail"]
    fixed = validate_hardware_design(devices, ["led"], "Use one LED wired to GPIO 5. The LED must stay on that pin.")
    assert not fixed["valid"] and fixed["electrical_valid"]
