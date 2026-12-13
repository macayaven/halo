"""Brief-derived roles, optional parts, and generated starter regressions."""

import os

import pytest
from piguard.bench import runner
from project_requirements import describe_requirements, independent_lcd_addresses
from verifier_engine import allocate_independent_console_display, build_diy_task_payload, validate_hardware_design


def required(brief, kit=(), **kwargs):
    details = describe_requirements(brief, kit, **kwargs)
    return {entry["device_type"]: entry for entry in details["required"]}, details


def component(kind, name, pins=None, **extra):
    return {"device_type": kind, "name": name, "pins": pins or {}, **extra}


C1 = (
    "For a fictional seed drawer at my desk, give me a silent humidity indicator. I have a DHT11 and a single "
    "status LED, plus a spare button I prefer to leave in the bag. Light the LED above a preset humidity threshold "
    "and turn it off below it. The feedback console stays installed for wiring and setup; the project itself "
    "needs no buzzer or moving parts."
)
C2 = (
    "For a fictional pieced-together craft bench, I want a digital tilt readout while I level a static wooden tray. "
    "Use my MPU6050 to show tilt in degrees on the existing feedback console LCD, shared with the project during "
    "the demonstration. I have no separate LCD module. The ADC can stay in the parts bag. No sound or powered motion."
)
A1 = (
    "At a fictional community repair desk, someone needs to read a rotary setting from the visitor side while the "
    "volunteer can still see the feedback console's wiring prompts. Use a rotary potentiometer through the ADC and "
    "a separate independent LCD1602 to show the dial position as a percentage. Keep the existing feedback console "
    "LCD at 0x27 on I2C1 and put the separate project LCD at 0x3F on I2C1. The project LCD supports 0x3F."
)


def test_spare_button_stays_available_but_not_required_for_c1():
    kit = ["dht11", "led", "button"]
    conditions, recorded = required(C1, kit)
    assert set(conditions) == {"dht11", "led"}
    assert recorded["kit_counts"]["button"] == 1 and "button" not in recorded["excluded"]
    sensor_and_led = [component("dht11", "Humidity", {"pin": 21}), component("led", "Status", {"pin": 17})]
    result = validate_hardware_design(sensor_and_led, kit, C1, requirements=recorded)
    assert result["electrical_valid"] and result["valid"]
    with_optional_button = validate_hardware_design(
        [*sensor_and_led, component("button", "Spare", {"pin": 25})], kit, C1
    )
    assert with_optional_button["valid"]


@pytest.mark.parametrize(
    "brief",
    [
        "Use two LEDs. Leave the two spare pushbuttons in the kit bag, and use one ADC.",
        "Use two LEDs and one ADC. Two spare pushbuttons may remain unused.",
    ],
)
def test_excluding_optional_mention_preserves_nearby_counts(brief):
    chosen, info = required(brief, ["led", "led", "button", "button", "adc"])
    assert chosen["led"]["count"] == 2 and chosen["led"]["exact_count"]
    assert chosen["adc"]["count"] == 1 and "button" not in chosen
    assert "button" not in info["excluded"] and info["kit_counts"]["button"] == 2


def test_positive_use_of_optional_inventory_preserves_physical_count():
    base = "Use one LED. The spare pushbuttons can stay in the parts bag."
    chosen, _ = required(base + " Actually, use two pushbuttons for mode and reset.", ["led", "button", "button"])
    assert chosen["button"]["count"] == 2 and chosen["button"]["exact_count"]
    edited, _ = required(base, ["led", "button", "button"], latest_edit="Use two pushbuttons for mode and reset.")
    assert edited["button"]["count"] == 2 and edited["button"]["exact_count"]


def test_c2_requires_shared_console_and_imu_without_physical_lcd_or_pir():
    kit = ["mpu6050", "adc"]
    chosen, info = required(C2, kit)
    assert set(chosen) == {"lcd1602", "mpu6050"}
    assert chosen["lcd1602"]["placement"] == "shared_console" and chosen["lcd1602"]["count"] == 1
    assert not {"pir", "adc", "lcd1602"} & set(info["excluded"])
    placed = [
        component("mpu6050", "Tilt", address=0x68, i2c_bus=1),
        component("lcd1602", "Console", address=0x27, i2c_bus=1, shared_with="console.lcd"),
    ]
    result = validate_hardware_design(placed, kit, C2, requirements=info)
    assert result["electrical_valid"] and result["valid"]
    assert all(row["status"] == "covered" for row in result["requirement_checks"])


@pytest.mark.parametrize(
    "brief,expected",
    [
        (
            "Use an MPU6050 and an LED for a tilt indicator. Leave the existing feedback console LCD at 0x27 for setup.",
            {"mpu6050", "led"},
        ),
        (
            "Keep the feedback console display for its wiring prompts. Use an LED and a pushbutton for the project.",
            {"led", "button"},
        ),
        ("The built-in feedback console display must stay installed. Use one LED.", {"led"}),
        ("Keep the feedback console screen running. Use one LED.", {"led"}),
    ],
)
def test_console_preservation_alone_does_not_create_project_lcd_role(brief, expected):
    assert set(required(brief)[0]) == expected


@pytest.mark.parametrize(
    "brief",
    [
        "Show the tilt from the MPU6050 on the existing feedback console display.",
        "Keep the existing feedback console display at 0x27 as the project readout for the MPU6050.",
    ],
)
def test_displaying_project_output_on_console_remains_explicit_share(brief):
    chosen, _ = required(brief)
    assert chosen["lcd1602"]["placement"] == "shared_console"


@pytest.mark.parametrize(
    "brief,expected",
    [
        ("Use one LED. No sound or powered motion.", {"led"}),
        ("Use an SG90 servo to make the pointer motion smooth.", {"servo_sg90"}),
        ("Use one LED when the PIR detects motion.", {"led", "pir"}),
        ("Use one LED when motion is detected.", {"led", "pir"}),
        ("Use one LED for room presence detection.", {"led", "pir"}),
        ("Use one LED with a mandatory motion sensor.", {"led", "pir"}),
    ],
)
def test_motion_requires_actual_detection_or_explicit_sensor(brief, expected):
    assert set(required(brief)[0]) == expected


def test_explicit_no_motion_sensor_still_rejects_that_part():
    chosen, details = required("Use only one LED with no motion sensor.", ["led", "pir"])
    assert set(chosen) == {"led"} and "pir" in details["excluded"]
    assert not validate_hardware_design(
        [component("led", "status", {"pin": 21}), component("pir", "sensor", {"pin": 17})],
        ["led", "pir"],
        requirements=details,
    )["valid"]


@pytest.mark.parametrize(
    "brief",
    [
        A1,
        "Use an ADC to read my dial and put the result on an independent screen at 0x3F on I2C1. "
        "Leave the installed feedback console display at 0x27 for setup.",
        "Use an ADC and a stand-alone screen at 0x3F. Do not use the existing feedback console LCD for readings.",
    ],
)
def test_a1_preservation_does_not_bind_console_as_a_project_display(brief):
    kit = ["adc", "lcd1602", "led", "button", "dht11"]
    chosen, details = required(brief, kit, lcd_address_options=[0x27, 0x3F])
    assert chosen["lcd1602"]["count"] == 1 and chosen["lcd1602"]["placement"] == "independent"
    assert chosen["lcd1602"]["required_address"] == 0x3F and not details["console_address_conflict"]
    raw = [
        component("adc", "ADC"),
        component("lcd1602", "LCD1602", address=0x3F),
        component("dht11", "DHT11", {"pin": 21}),
        component("button", "E-Stop", {"pin": 17}),
        component("led", "Status LED", {"pin": 15}),
    ]
    correct = validate_hardware_design(raw, kit, brief, requirements=details)
    assert correct["electrical_valid"] and correct["valid"]
    assert all(device.get("shared_with") != "console.lcd" for device in correct["normalized_devices"])
    for wrong_address in (0x26, 0x27):
        incorrect = [raw[0], {**raw[1], "address": wrong_address}, *raw[2:]]
        assert not validate_hardware_design(incorrect, kit, brief, requirements=details)["valid"]


def test_separate_project_screen_cannot_claim_occupied_console_address():
    condition = "Keep the feedback console LCD at 0x27 and use an independent project LCD at 0x27 for the readout."
    chosen, requirements = required(condition, ["lcd1602"], lcd_address_options=[0x27])
    assert chosen["lcd1602"]["placement"] == "independent"
    assert requirements["console_address_conflict"] and independent_lcd_addresses(requirements) == ()
    assert not validate_hardware_design(
        [component("lcd1602", "project", address=0x27)], ["lcd1602"], requirements=requirements
    )["valid"]


def test_explicit_both_display_roles_still_offer_only_declared_address():
    brief = (
        "Add a second I2C display at address 0x27 for showing a reading on the new screen at the same time as "
        "the feedback console screen."
    )
    chosen, details = required(brief, ["lcd1602"], lcd_address_options=[0x27, 0x3F])
    assert chosen["lcd1602"]["placement"] == "console_and_independent"
    assert chosen["lcd1602"]["count"] == 2
    assert independent_lcd_addresses(details) == (0x3F,)


def test_running_console_and_second_screen_preserve_two_display_layout():
    brief = "Keep the feedback console display active while showing the measurement on a second I2C LCD at 0x27."
    chosen, details = required(brief, ["lcd1602"], lcd_address_options=[0x27, 0x3F])
    assert chosen["lcd1602"]["placement"] == "console_and_independent"
    assert chosen["lcd1602"]["count"] == 2
    assert independent_lcd_addresses(details) == (0x3F,)


def test_declared_alternative_for_independent_only_keeps_console_out_of_project():
    brief = "Keep the existing console LCD at 0x27 for setup and use the separate project LCD at 0x27 for readings."
    _, requirements = required(brief, ["lcd1602"], lcd_address_options=[0x27, 0x3F])
    assert independent_lcd_addresses(requirements) == (0x3F,)
    provided = [component("lcd1602", "project", address=0x27)]
    fixed = allocate_independent_console_display(provided, requirements)
    assert [(lcd["address"], lcd.get("shared_with")) for lcd in fixed] == [(0x3F, None)]
    assert validate_hardware_design(fixed, ["lcd1602"], requirements=requirements)["valid"]


def test_stepper_28byj48_model_number_does_not_inflate_count_or_require_dc_motor():
    brief = "Build a rotary-index stage with a 28BYJ-48 stepper motor and potentiometer ADC dial."
    parts, details = required(brief, ["stepper_28byj48", "adc", "button", "led"])
    assert "motor_l293d" not in parts
    assert parts["stepper_28byj48"]["count"] == 1
    assert details["console_address_conflict"] is False


@pytest.mark.skipif(not os.environ.get("PIGUARD_SANDBOX_IMAGE"), reason="requires local trusted Docker worker")
def test_generated_imu_starter_runs_through_native_scalar_api(monkeypatch):
    devices = [
        component("mpu6050", "Tilt", address=0x68),
        component("led", "Indicator", {"pin": 21}),
        component("buzzer", "Tone", {"pin": 17}),
    ]
    _, task, starter = build_diy_task_payload("Virtual tilt", "Read the bracket IMU.", devices)
    (scenario,) = task.visible_scenarios
    events = []

    class ObservedSupervisor(runner.ScenarioSupervisor):
        def run(self, sandbox, driver, code, deadline):
            try:
                return super().run(sandbox, driver, code, deadline)
            finally:
                events[:] = self.board.tracer.events

    monkeypatch.setattr(runner, "ScenarioSupervisor", ObservedSupervisor)
    result = runner.evaluate_controller(starter, [scenario])
    assert result.error is None, result.error
    (graded,) = result.scenario_results
    assert graded.sim_time_s >= scenario.duration_s and graded.crash_safe
    assert any(event["device"] == "Tilt" and event["event"] == "tilt_deg" and event["t"] > 0 for event in events)
