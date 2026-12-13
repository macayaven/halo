"""The independent climate display must leave the feedback console alone."""

import pytest
from piguard.bench.board import VirtualBoard
from piguard.bench.peripherals import VirtualDHT11, VirtualLCD1602
from piguard.bench.scenario import Scenario
from project_behavior import behavior_specification, make_behavior_scenario
from project_requirements import describe_requirements

CLIMATE_BRIEF = "Keep the console screen running and show air temperature and humidity on a second I2C LCD at 0x27."


def climate_pinout(brief=CLIMATE_BRIEF, *, latest_edit=None):
    return {
        "enable_i2c": True,
        "devices": [
            {"device_type": "dht11", "name": "air", "pins": {"pin": 20}},
            {
                "device_type": "lcd1602",
                "name": "feedback",
                "pins": {},
                "address": 0x27,
                "i2c_bus": 1,
                "shared_with": "console.lcd",
            },
            {"device_type": "lcd1602", "name": "climate", "pins": {}, "address": 0x26, "i2c_bus": 1},
        ],
        "project_brief": {
            "user_brief": brief,
            "latest_user_edit": latest_edit,
            "requirements": describe_requirements(brief, ["dht11", "lcd1602"], latest_edit=latest_edit),
        },
    }


@pytest.mark.parametrize(
    "controller,expected",
    [
        ("independent", True),
        ("mirrors", False),
        ("console_write_then_clear", False),
        ("stale", False),
        ("separate_values", False),
        ("console_bus_write", False),
        ("swapped_labels", False),
        ("contradictory_units", False),
        ("compact_labels", True),
        ("units_only", True),
    ],
)
def test_trusted_observer_checks_both_climate_values_and_all_console_operations(controller, expected):
    pinout = climate_pinout()
    specification = behavior_specification(pinout)
    fixture = make_behavior_scenario(pinout, specification)
    assert fixture is not None
    assert '"climate"' in specification["summary"] and '"feedback"' in specification["summary"]
    fixture = Scenario.from_dict(fixture.to_dict())
    board = VirtualBoard(fixture)
    sensor = board.get_device("air", VirtualDHT11)
    project = board.get_device("climate", VirtualLCD1602)
    console = board.get_device("feedback", VirtualLCD1602)
    values = sensor.read()
    if controller == "console_write_then_clear":
        console.write_line(0, "brief overwrite")
        console.clear()
    if controller == "console_bus_write":
        with pytest.raises(OSError):
            board.i2c.write_byte_data(0x27, 0x00, 0x00)
    for window in specification["windows"]:
        board.clock.advance_to(window["start_s"] + 0.1)
        observed_values = sensor.read()
        temperature, humidity = values if controller == "stale" else observed_values
        if controller == "swapped_labels":
            temperature, humidity = humidity, temperature
        first, second = f"T {temperature:.0f} C", f"RH {humidity:.0f}%"
        if controller == "contradictory_units":
            first, second = f"T {temperature:.0f}%", f"RH {humidity:.0f}°C"
        if controller == "compact_labels":
            first, second = f"T{temperature:.0f}", f"RH{humidity:.0f}"
        if controller == "units_only":
            first, second = f"{temperature:.0f}°C", f"{humidity:.0f}%"
        project.write_line(0, first)
        if controller == "separate_values":
            board.clock.advance_to(board.clock.now() + 0.1)
            project.clear()
        project.write_line(1, second)
        if controller == "mirrors":
            console.write_line(0, str(temperature))
    board.clock.advance_to(fixture.duration_s)
    _, checked = board.evaluate_expectations()
    by_name = {item["name"]: item["passed"] for item in checked}
    assert by_name["console_lcd_preserved"] is (
        controller not in {"mirrors", "console_write_then_clear", "console_bus_write"}
    )
    assert all(by_name.values()) is expected


@pytest.mark.parametrize(
    "brief,latest_edit,remove_binding",
    [
        (CLIMATE_BRIEF, "Update the readings every ten minutes and sound an alarm above 30 °C.", None),
        (CLIMATE_BRIEF, "Mirror the temperature and humidity on both displays.", None),
        (CLIMATE_BRIEF, "Show temperature on the project screen and humidity on the console screen.", None),
        (CLIMATE_BRIEF, None, "feedback"),
        ("Use one shared console LCD for temperature and humidity.", None, "climate"),
    ],
)
def test_other_display_contracts_do_not_inherit_the_climate_fixture(brief, latest_edit, remove_binding):
    pinout = climate_pinout(brief, latest_edit=latest_edit)
    pinout["devices"] = [device for device in pinout["devices"] if device["name"] != remove_binding]
    assert behavior_specification(pinout)["fixture"] is None
