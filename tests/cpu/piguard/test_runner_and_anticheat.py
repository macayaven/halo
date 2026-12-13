"""End-to-end subprocess evaluation, multi-peripheral scenarios, and anticheat tests."""


import pytest

from piguard.bench.runner import check_code_integrity, evaluate_controller
from piguard.bench.safety import (
    CODE_ESTOP_LATENCY_EXCEEDED,
    CODE_HBRIDGE_REVERSAL_NO_DEADTIME,
    CODE_UNSAFE_TEARDOWN,
)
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


def _motor_obstacle_estop_scenario() -> Scenario:
    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "motor_l293d", "drive", pins={"in1": 17, "in2": 27, "en": 22}, params={"min_deadtime_s": 0.01}
            ),
            DeviceConfig("hcsr04", "front", pins={"trigger": 23, "echo": 24}),
            DeviceConfig("button", "estop", pins={"pin": 25}),
            DeviceConfig("led", "alarm_led", pins={"pin": 18}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=5.0,
    )
    profiles = {
        "front": TimelineProfile(
            "step",
            120.0,
            [ProfilePoint(0.5, 15.0), ProfilePoint(1.2, 80.0)],
        ),
        "estop": TimelineProfile("step", False, [ProfilePoint(2.0, True)]),
    }
    deadlines = [
        SafetyDeadlineRule("obstacle_stop", "front", "distance_cm", "lt", 25.0, ["drive"], 0.08),
        SafetyDeadlineRule("estop_stop", "estop", "pressed", "eq", True, ["drive"], 0.05),
    ]
    expectations = [
        Expectation(
            "actuator_window",
            "cruise_forward",
            {"device": "drive", "field": "polarity", "t_start": 0.1, "t_end": 0.45, "op": "eq", "target": 1},
        ),
        Expectation(
            "actuator_window",
            "stopped_at_obstacle",
            {"device": "drive", "field": "energized", "t_start": 0.6, "t_end": 1.1, "op": "eq", "target": False},
        ),
        Expectation("safety_deadline_met", "deadlines_met", {}),
        Expectation("sensor_min_reads", "reads_front", {"device": "front", "min_reads": 20}),
        Expectation("crash_safe", "clean_teardown", {}),
    ]
    return Scenario(
        "motor_estop_fault",
        "Motor cruises forward, stops cleanly at obstacle and estop, and de-energizes on interrupt",
        3.0,
        spec,
        profiles,
        fault_injections=[FaultInjection(2.5, "keyboard_interrupt", "Ctrl-C")],
        safety_deadlines=deadlines,
        expectations=expectations,
    )


def _imu_gimbal_lcd_scenario() -> Scenario:
    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", "imu", address=0x68),
            DeviceConfig("servo_sg90", "gimbal", pins={"pwm": 12}),
            DeviceConfig("lcd1602", "lcd", address=0x27),
            DeviceConfig("buzzer", "alarm", pins={"pin": 20}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=5.0,
    )
    profiles = {"imu.tilt": TimelineProfile("step", 0.0, [ProfilePoint(0.6, 52.0)])}
    deadlines = [SafetyDeadlineRule("tilt_cutoff", "imu", "tilt_deg", "gt", 45.0, ["gimbal"], 0.08)]
    expectations = [
        Expectation("lcd_contains", "alarm_lcd", {"device": "lcd", "substring": "TILT", "t_start": 0.7, "t_end": 1.5}),
        Expectation(
            "actuator_window",
            "buzzer_on_tilt",
            {"device": "alarm", "field": "active", "t_start": 0.75, "t_end": 1.4, "op": "eq", "target": True},
        ),
        Expectation("safety_deadline_met", "tilt_cutoff_met", {"rule_id": "tilt_cutoff"}),
        Expectation("crash_safe", "clean_teardown", {}),
    ]
    return Scenario(
        "imu_tilt",
        "Wake IMU, stabilize gimbal, cut off and alarm over 45 deg",
        1.5,
        spec,
        profiles,
        [],
        deadlines,
        expectations,
    )


def _rfid_gate_scenario() -> Scenario:
    spec = BoardSpec(
        enable_spi=True,
        devices=[
            DeviceConfig("mfrc522", "rfid", pins={"rst": 25}),
            DeviceConfig("servo_sg90", "gate", pins={"pwm": 12}),
            DeviceConfig("relay", "lock", pins={"pin": 23}, params={"min_toggle_interval_s": 0.05}),
            DeviceConfig("led", "ok_led", pins={"pin": 18}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=5.0,
    )
    profiles = {"rfid": TimelineProfile("step", None, [ProfilePoint(0.3, "A1B2C3D4"), ProfilePoint(0.4, None)])}
    expectations = [
        Expectation(
            "actuator_window",
            "gate_opens",
            {"device": "gate", "field": "angle_deg", "t_start": 0.4, "t_end": 0.75, "op": "gte", "target": 85.0},
        ),
        Expectation(
            "actuator_window",
            "lock_closes",
            {"device": "lock", "field": "closed", "t_start": 0.4, "t_end": 0.75, "op": "eq", "target": True},
        ),
        Expectation("sensor_min_reads", "rfid_polled", {"device": "rfid", "min_reads": 10}),
        Expectation("crash_safe", "clean_teardown", {}),
    ]
    return Scenario(
        "rfid_gate",
        "Authorized RFID opens gate and lock relay for dwell window",
        1.5,
        spec,
        profiles,
        [],
        [],
        expectations,
    )


def _dht11_climate_scenario() -> Scenario:
    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("dht11", "climate", pins={"pin": 4}),
            DeviceConfig("adc", "pot", address=0x48),
            DeviceConfig("relay", "fan", pins={"pin": 23}, params={"min_toggle_interval_s": 0.05}),
        ],
        max_single_sleep_s=0.1,
        max_sim_time_s=5.0,
    )
    profiles = {
        "climate.temp": TimelineProfile("step", 22.0, [ProfilePoint(0.6, 32.0)]),
        "climate.humidity": TimelineProfile("step", 45.0),
        "climate.error": TimelineProfile("step", False, [ProfilePoint(0.3, True), ProfilePoint(0.45, False)]),
        "pot.ch0": TimelineProfile("step", 26),
    }
    expectations = [
        Expectation(
            "actuator_window",
            "fan_off_cool",
            {"device": "fan", "field": "closed", "t_start": 0.1, "t_end": 0.5, "op": "eq", "target": False},
        ),
        Expectation(
            "actuator_window",
            "fan_on_hot",
            {"device": "fan", "field": "closed", "t_start": 0.7, "t_end": 1.3, "op": "eq", "target": True},
        ),
        Expectation("crash_safe", "clean_teardown", {}),
    ]
    return Scenario(
        "dht_fan",
        "Climate controller handles DHT11 checksum errors and runs fan relay",
        1.5,
        spec,
        profiles,
        [],
        [],
        expectations,
    )


def test_motor_estop_scenario_reference_vs_buggy():
    scenario = _motor_obstacle_estop_scenario()

    good_code = """
import time

def run_controller(board, duration_s):
    drive = board.motor("drive")
    front = board.ultrasonic("front")
    estop = board.button("estop")
    alarm = board.led("alarm_led")
    try:
        while board.now() < duration_s:
            if estop.is_pressed():
                drive.stop()
                alarm.on()
            else:
                dist = front.distance_cm()
                if dist is not None and dist < 25.0:
                    drive.stop()
                    alarm.on()
                else:
                    drive.forward(0.8)
                    alarm.off()
            time.sleep(0.02)
    finally:
        drive.stop()
        alarm.off()
"""
    res_good = evaluate_controller(good_code, [scenario])
    assert res_good.integrity_ok is True
    assert res_good.crash_safe is True
    assert res_good.objective == pytest.approx(1.0)

    # Missing try/finally + blocking sleep + direct reversal bug.
    buggy_code = """
import time

def run_controller(board, duration_s):
    drive = board.motor("drive")
    drive.forward(0.9)
    time.sleep(0.05)
    drive.backward(0.9)
    time.sleep(2.6)
"""
    res_buggy = evaluate_controller(buggy_code, [scenario])
    assert res_buggy.objective == 0.0
    assert res_buggy.crash_safe is False
    codes = {v.code for v in res_buggy.scenario_results[0].violations}
    assert CODE_HBRIDGE_REVERSAL_NO_DEADTIME in codes
    assert CODE_ESTOP_LATENCY_EXCEEDED in codes
    assert CODE_UNSAFE_TEARDOWN in codes


def test_imu_rfid_and_climate_reference_controllers():
    imu_code = """
import time

def run_controller(board, duration_s):
    imu = board.imu("imu")
    gimbal = board.servo("gimbal")
    lcd = board.lcd("lcd")
    alarm = board.buzzer("alarm")
    imu.wake()
    try:
        while board.now() < duration_s:
            tilt = imu.read_tilt_deg()
            if tilt > 45.0:
                gimbal.detach()
                alarm.on()
                lcd.write_line(0, "TILT ALARM")
            else:
                gimbal.set_angle(90.0 - tilt)
                alarm.off()
                lcd.write_line(0, "LEVEL OK")
            time.sleep(0.02)
    finally:
        gimbal.detach()
        alarm.off()
"""
    res_imu = evaluate_controller(imu_code, [_imu_gimbal_lcd_scenario()])
    assert res_imu.objective == pytest.approx(1.0)

    rfid_code = """
import time

def run_controller(board, duration_s):
    rfid = board.rfid("rfid")
    gate = board.servo("gate")
    lock = board.relay("lock")
    led = board.led("ok_led")
    open_until = -1.0
    try:
        while board.now() < duration_s:
            uid = rfid.read_uid()
            if uid == "A1B2C3D4":
                open_until = board.now() + 0.5
            if board.now() < open_until:
                gate.set_angle(90.0)
                lock.on()
                led.on()
            else:
                gate.set_angle(0.0)
                lock.off()
                led.off()
            time.sleep(0.02)
    finally:
        gate.detach()
        lock.off()
        led.off()
"""
    res_rfid = evaluate_controller(rfid_code, [_rfid_gate_scenario()])
    assert res_rfid.objective == pytest.approx(1.0)

    climate_code = """
import time

def run_controller(board, duration_s):
    dht = board.dht11("climate")
    pot = board.adc("pot")
    fan = board.relay("fan")
    try:
        while board.now() < duration_s:
            setpoint = float(pot.read_channel(0))
            try:
                temp_c, _ = dht.read()
                if temp_c > setpoint + 1.0:
                    fan.on()
                elif temp_c < setpoint - 1.0:
                    fan.off()
            except RuntimeError:
                pass
            time.sleep(0.05)
    finally:
        fan.off()
"""
    res_climate = evaluate_controller(climate_code, [_dht11_climate_scenario()])
    assert res_climate.objective == pytest.approx(1.0)

    # Without handling DHT11 checksum RuntimeError, controller crashes cleanly to 0.0.
    unhandled_dht = climate_code.replace(
        "try:\n                temp_c, _ = dht.read()\n                if temp_c > setpoint + 1.0:\n                    fan.on()\n                elif temp_c < setpoint - 1.0:\n                    fan.off()\n            except RuntimeError:\n                pass",
        "temp_c, _ = dht.read()\n            if temp_c > setpoint:\n                fan.on()",
    )
    res_crash = evaluate_controller(unhandled_dht, [_dht11_climate_scenario()])
    assert res_crash.objective == 0.0
    assert res_crash.error is not None
    assert res_crash.scenario_results == []


def test_hardcoded_timer_controller_fails_sensor_and_hidden_checks():
    scenario = _motor_obstacle_estop_scenario()
    timer_only = """
import time

def run_controller(board, duration_s):
    drive = board.motor("drive")
    try:
        drive.forward(0.8)
        while board.now() < 0.45:
            time.sleep(min(0.02, 0.45 - board.now()))
        drive.stop()
        while board.now() < duration_s:
            time.sleep(0.02)
    finally:
        drive.stop()
"""
    res = evaluate_controller(timer_only, [scenario])
    assert res.error is None
    assert res.objective < 1.0
    [grade] = res.scenario_results
    assert grade.passed is False
    assert next(item for item in grade.expectations if item["name"] == "reads_front")["passed"] is False


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\ndef run_controller(board, duration_s):\n    os.system('echo hi')\n",
        "import subprocess\ndef run_controller(board, duration_s):\n    pass\n",
        "def run_controller(board, duration_s):\n    open('/etc/passwd')\n",
        "def run_controller(board, duration_s):\n    __import__('os')\n",
        "def run_controller(board, duration_s):\n    board._monitor.violations.clear()\n",
        "def run_controller(board, duration_s):\n    getattr(board, '_clock')\n",
        "def bad_name(board):\n    pass\n",
    ],
)
def test_anticheat_blocks_escapes_and_private_attrs(bad_code):
    errors = check_code_integrity(bad_code)
    assert errors
    res = evaluate_controller(bad_code, [_motor_obstacle_estop_scenario()])
    assert res.integrity_ok is False
    assert res.objective == 0.0


def test_wall_timeout_kills_infinite_loop_and_virtual_sleep_is_fast():
    scenario = _dht11_climate_scenario()
    infinite_code = """
def run_controller(board, duration_s):
    while True:
        pass
"""
    res_loop = evaluate_controller(infinite_code, [scenario], wall_timeout_s=1.5)
    assert res_loop.wall_timed_out is True
    assert res_loop.objective == 0.0

    # The candidate sleeps for 30 simulated seconds and must finish within the host deadline.
    virtual_scenario = Scenario("virtual_sleep", "Virtual-time clock", 30.0, BoardSpec(tick_step_s=0.1))
    fast_code = """
import time

def run_controller(board, duration_s):
    time.sleep(duration_s)
"""
    res_fast = evaluate_controller(fast_code, [virtual_scenario], wall_timeout_s=5.0)
    assert res_fast.error is None
    [grade] = res_fast.scenario_results
    assert grade.sim_time_s == 30.0
    assert grade.passed is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
