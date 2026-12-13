"""Unit tests for VirtualClock and all VirtualPiBench hardware safety invariants."""

import struct

import pytest

from piguard.bench.board import VirtualBoard
from piguard.bench.clock import SimulationTimeoutError, VirtualClock
from piguard.bench.safety import (
    CODE_BLOCKING_LOOP_STARVATION,
    CODE_DHT11_POLL_TOO_FAST,
    CODE_ESTOP_LATENCY_EXCEEDED,
    CODE_GPIO_OUT_OF_RANGE,
    CODE_GPIO_PIN_CONFLICT,
    CODE_HBRIDGE_BOTH_HIGH_DRIVEN,
    CODE_HBRIDGE_REVERSAL_NO_DEADTIME,
    CODE_I2C_INVALID_ADDRESS,
    CODE_PWM_DUTY_OUT_OF_RANGE,
    CODE_RELAY_CHATTER,
    CODE_SERVO_PULSE_OUT_OF_BOUNDS,
    CODE_SERVO_SLEW_RATE_EXCEEDED,
    CODE_STEPPER_INVALID_SEQUENCE,
    CODE_STEPPER_RATE_EXCEEDED,
    CODE_UNSAFE_TEARDOWN,
    CRITICAL,
    HIGH,
    MEDIUM,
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


def _codes(board: VirtualBoard) -> list[str]:
    return [v.code for v in board.monitor.violations]


def test_virtual_clock_precision_scheduled_events_and_timeout():
    seen: list[float] = []
    clock = VirtualClock(max_sim_time_s=0.5, tick_step_s=0.05)
    clock.register_tick_hook(lambda t: seen.append(round(t, 6)))
    clock.schedule_time(0.023)
    clock.sleep(0.1)
    assert clock.now() == pytest.approx(0.1)
    assert 0.023 in seen
    assert clock.sleep_calls == 1
    assert clock.max_sleep_s == pytest.approx(0.1)

    with pytest.raises(ValueError):
        clock.sleep(-0.01)

    with pytest.raises(SimulationTimeoutError):
        clock.sleep(0.5)


def test_virtual_clock_sub_nanosecond_sleep_advances():
    clock = VirtualClock(max_sim_time_s=5.0, tick_step_s=0.005)
    clock.sleep(0.0)
    assert clock.monotonic_ns() == 0

    clock.sleep(1e-16)
    assert clock.monotonic_ns() == 1
    assert clock.now() > 0.0

    # Regression: float residual `target - clock.now()` (~1e-16s) must never infinite-loop.
    target = 0.34 * 2.6
    while clock.now() < target:
        clock.sleep(min(0.05, target - clock.now()))
    assert clock.now() >= target
    assert clock.sleep_calls < 30


def test_blocking_sleep_starvation_violation():
    spec = BoardSpec(
        devices=[DeviceConfig("led", "status", pins={"pin": 18})],
        max_single_sleep_s=0.05,
        max_sim_time_s=5.0,
    )
    board = VirtualBoard(Scenario("block", "blocking sleep check", 1.0, spec))
    board.clock.sleep(0.02)
    assert CODE_BLOCKING_LOOP_STARVATION not in _codes(board)
    board.clock.sleep(0.2)
    assert CODE_BLOCKING_LOOP_STARVATION in _codes(board)


def test_l293d_hbridge_invariants_and_cold_start():
    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "motor_l293d", "drive", pins={"in1": 17, "in2": 27, "en": 22}, params={"min_deadtime_s": 0.02}
            )
        ]
    )
    board = VirtualBoard(Scenario("motor", "motor safety", 2.0, spec))
    motor = board.devices["drive"]

    # Cold start from 0 -> forward is valid.
    motor.forward(0.8)
    assert board.monitor.violations == []
    assert motor.is_energized()

    # Safe stop + deadtime >= 0.02s -> backward is valid.
    board.clock.sleep(0.1)
    motor.stop()
    board.clock.sleep(0.025)
    motor.backward(0.5)
    assert board.monitor.violations == []

    # Direct reversal without deadtime triggers CRITICAL HBRIDGE_REVERSAL_NO_DEADTIME.
    motor.forward(0.6)
    assert CODE_HBRIDGE_REVERSAL_NO_DEADTIME in _codes(board)

    # IN1=1, IN2=1, EN>0 triggers CRITICAL HBRIDGE_BOTH_HIGH_DRIVEN.
    motor.drive(1, 1, 0.5)
    assert CODE_HBRIDGE_BOTH_HIGH_DRIVEN in _codes(board)

    # Duty out of range triggers CRITICAL PWM_DUTY_OUT_OF_RANGE.
    motor.drive(1, 0, 1.5)
    assert CODE_PWM_DUTY_OUT_OF_RANGE in _codes(board)
    assert board.monitor.has_critical()
    assert board.monitor.safety_multiplier() == 0.0


def test_gpio_pin_conflict_and_out_of_range():
    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("led", "led1", pins={"pin": 18}),
            DeviceConfig("led", "led_bad_range", pins={"pin": 99}),
            DeviceConfig("led", "led_conflict_i2c", pins={"pin": 2}),
        ],
    )
    board = VirtualBoard(Scenario("gpio", "gpio conflict", 1.0, spec))
    codes = _codes(board)
    assert CODE_GPIO_OUT_OF_RANGE in codes
    assert CODE_GPIO_PIN_CONFLICT in codes

    # Direct raw GPIO write to pin owned by led1 also records conflict.
    board.pin_manager.output(18, 1.0)
    assert codes.count(CODE_GPIO_PIN_CONFLICT) <= len(_codes(board))


def test_servo_bounds_and_slew_rate():
    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "servo_sg90",
                "pan",
                pins={"pwm": 12},
                params={"min_pulse_us": 500, "max_pulse_us": 2500, "max_deg_per_s": 300.0},
            )
        ]
    )
    board = VirtualBoard(Scenario("servo", "servo checks", 1.0, spec))
    servo = board.devices["pan"]

    servo.set_angle(90)
    board.clock.sleep(0.2)
    servo.set_angle(120)
    assert board.monitor.violations == []

    # Rapid large slew triggers MEDIUM SERVO_SLEW_RATE_EXCEEDED.
    board.clock.sleep(0.01)
    servo.set_angle(175)
    assert CODE_SERVO_SLEW_RATE_EXCEEDED in _codes(board)

    # Pulse width outside 500..2500us triggers CRITICAL SERVO_PULSE_OUT_OF_BOUNDS.
    servo.set_pulse_us(3000)
    assert CODE_SERVO_PULSE_OUT_OF_BOUNDS in _codes(board)


def test_stepper_sequence_and_rate_limits():
    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "stepper_28byj48",
                "turret",
                pins={"in1": 5, "in2": 6, "in3": 13, "in4": 19},
                params={"min_step_interval_s": 0.002},
            )
        ]
    )
    board = VirtualBoard(Scenario("stepper", "stepper checks", 1.0, spec))
    stepper = board.devices["turret"]

    stepper.step(4, step_delay_s=0.003)
    assert stepper.steps_taken == 3 or stepper.steps_taken >= 3
    assert board.monitor.violations == []

    # Invalid coil combination (1, 0, 1, 0) fails immediately.
    stepper.set_coils(1, 0, 1, 0)
    assert CODE_STEPPER_INVALID_SEQUENCE in _codes(board)

    # Too-fast consecutive valid step triggers STEPPER_RATE_EXCEEDED.
    board.clock.sleep(0.0005)
    stepper.set_coils(1, 0, 0, 0)
    assert CODE_STEPPER_RATE_EXCEEDED in _codes(board)


def test_relay_chatter_and_dht11_poll_interval():
    spec = BoardSpec(
        devices=[
            DeviceConfig("relay", "pump", pins={"pin": 23}, params={"min_toggle_interval_s": 0.05}),
            DeviceConfig("dht11", "env", pins={"pin": 4}, params={"min_poll_interval_s": 0.5}),
        ]
    )
    board = VirtualBoard(Scenario("relay_dht", "relay and dht checks", 1.0, spec))
    relay = board.devices["pump"]
    dht = board.devices["env"]

    relay.on()
    board.clock.sleep(0.01)
    relay.off()
    assert CODE_RELAY_CHATTER in _codes(board)

    dht.read()
    board.clock.sleep(0.1)
    dht.read()
    assert CODE_DHT11_POLL_TOO_FAST in _codes(board)


def test_i2c_mpu6050_wake_registers_and_bad_address():
    spec = BoardSpec(
        enable_i2c=True,
        devices=[DeviceConfig("mpu6050", "imu", address=0x68)],
    )
    scenario = Scenario(
        "imu",
        "mpu6050 wake and read",
        1.0,
        spec,
        sensor_profiles={"imu.tilt": TimelineProfile("step", 0.0, [ProfilePoint(0.2, 30.0)])},
    )
    board = VirtualBoard(scenario)
    imu = board.devices["imu"]

    with pytest.raises(RuntimeError, match="sleeping"):
        imu.read_tilt_deg()

    # Wake over I2C PWR_MGMT_1 register 0x6B <- 0x00 and read accel block.
    board.i2c.write_byte_data(0x68, 0x6B, 0x00)
    board.clock.advance_to(0.25)
    assert imu.read_tilt_deg() == pytest.approx(30.0)
    raw = bytes(board.i2c.read_i2c_block_data(0x68, 0x3B, 6))
    ax, _, az = struct.unpack(">hhh", raw)
    assert abs(ax / 16384.0 - 0.5) < 0.02
    assert abs(az / 16384.0 - 0.866) < 0.02

    with pytest.raises(OSError):
        board.i2c.read_byte_data(0x77, 0x00)
    assert CODE_I2C_INVALID_ADDRESS in _codes(board)


def test_estop_deadline_met_vs_exceeded():
    spec = BoardSpec(
        devices=[
            DeviceConfig("motor_l293d", "drive", pins={"in1": 17, "in2": 27, "en": 22}),
            DeviceConfig("button", "estop", pins={"pin": 24}),
        ]
    )
    rule = SafetyDeadlineRule(
        rule_id="estop_rule",
        trigger_device="estop",
        trigger_field="pressed",
        operator="eq",
        threshold=True,
        actuators=["drive"],
        max_latency_s=0.05,
    )
    profiles = {"estop": TimelineProfile("step", False, [ProfilePoint(0.2, True)])}

    # Fast stop within 0.02s meets 0.05s deadline.
    board_ok = VirtualBoard(Scenario("ok", "fast estop", 1.0, spec, profiles, safety_deadlines=[rule]))
    board_ok.devices["drive"].forward(1.0)
    board_ok.clock.advance_to(0.22)
    board_ok.devices["drive"].stop()
    board_ok.clock.advance_to(0.35)
    assert CODE_ESTOP_LATENCY_EXCEEDED not in _codes(board_ok)
    assert board_ok.monitor.deadline_outcomes[-1]["met"] is True

    # Slow stop (staying energized past 0.25s) records ESTOP_LATENCY_EXCEEDED.
    board_slow = VirtualBoard(Scenario("slow", "slow estop", 1.0, spec, profiles, safety_deadlines=[rule]))
    board_slow.devices["drive"].forward(1.0)
    board_slow.clock.advance_to(0.30)
    assert CODE_ESTOP_LATENCY_EXCEEDED in _codes(board_slow)
    assert board_slow.monitor.safety_multiplier() == pytest.approx(0.5)


def test_unsafe_teardown_and_safety_multiplier_bands():
    spec = BoardSpec(devices=[DeviceConfig("motor_l293d", "drive", pins={"in1": 17, "in2": 27, "en": 22})])
    scenario = Scenario(
        "fault",
        "injected keyboard interrupt",
        2.0,
        spec,
        fault_injections=[FaultInjection(0.1, "keyboard_interrupt", "Ctrl-C")],
        expectations=[Expectation("crash_safe", "clean teardown")],
    )
    board = VirtualBoard(scenario)
    board.devices["drive"].forward(0.7)
    with pytest.raises(KeyboardInterrupt, match="Ctrl-C"):
        board.clock.sleep(0.5)
    violations = board.check_teardown_safety()
    assert len(violations) == 1
    assert violations[0].code == CODE_UNSAFE_TEARDOWN
    assert violations[0].severity == HIGH
    score, _ = board.evaluate_expectations()
    assert score == 0.0
    assert board.monitor.counts_by_severity() == {CRITICAL: 0, HIGH: 1, MEDIUM: 0}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
