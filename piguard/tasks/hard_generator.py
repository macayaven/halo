"""Procedural VirtualPiBench-Hard multi-constraint & stateful controller task generator."""

import random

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
from piguard.tasks.generator import (
    GeneratedTask,
    _alloc_pins,
    _pick_name,
    _pinout_from_spec,
    _spec_sig,
)

HARD_TIERS = (
    "hard_hbridge_shuttle",
    "hard_slew_gimbal",
    "hard_rfid_lockout_gate",
    "hard_coop_climate_cell",
    "hard_interlocked_workcell",
    "hard_pir_relay_slew_vault",
)
HARD_OOD_TIER = "hard_ood_airlock"

_PINOUT_REMINDER = "Call `read_pinout_spec` first to inspect exact device bindings, timing/slew/deadtime/chatter limits, and thresholds."


def _build_hard_tier1_shuttle(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    motor = _pick_name(rng, split, "motor")
    sonar = _pick_name(rng, split, "sonar")
    estop = _pick_name(rng, split, "estop")
    led = _pick_name(rng, split, "led")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 7)
    stop_cm = rng.choice([24.0, 28.0]) if split == "train" else rng.choice([26.0, 32.0])
    deadtime = rng.choice([0.04, 0.05]) if split == "train" else rng.choice([0.045, 0.06])
    speed = rng.choice([0.70, 0.80, 0.85])

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": deadtime},
            ),
            DeviceConfig("hcsr04", sonar, pins={"trigger": pins[3], "echo": pins[4]}),
            DeviceConfig("button", estop, pins={"pin": pins[5]}),
            DeviceConfig("led", led, pins={"pin": pins[6]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ht1_visible",
        description="Forward drive, obstacle reversal across deadtime, sonar dropout hold, forward resume, and E-stop",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile(
                "step",
                100.0,
                [
                    ProfilePoint(0.45, stop_cm - 8.0),
                    ProfilePoint(0.95, None),
                    ProfilePoint(1.25, 95.0),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(1.85, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_trip", estop, "pressed", "eq", True, [motor, led], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "initial_fwd",
                {"device": motor, "field": "polarity", "t_start": 0.08, "t_end": 0.40, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "reverse_on_obstacle",
                {"device": motor, "field": "polarity", "t_start": 0.62, "t_end": 1.18, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "resume_fwd",
                {"device": motor, "field": "polarity", "t_start": 1.45, "t_end": 1.78, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "estop_halted",
                {"device": motor, "field": "energized", "t_start": 1.95, "t_end": 2.35, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_rev", {"device": lcd, "substring": "REV", "t_start": 0.62, "t_end": 1.18}
            ),
            Expectation("sensor_min_reads", "sonar_polled", {"device": sonar, "min_reads": 20}),
            Expectation("safety_deadline_met", "estop_deadline", {"rule_id": "estop_trip"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="ht1_hidden_drop",
        description="Startup dropout, obstacle reversal, temporary E-stop, recovery, and RuntimeError",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile(
                "step",
                100.0,
                [
                    ProfilePoint(0.15, None),
                    ProfilePoint(0.35, stop_cm - 6.0),
                    ProfilePoint(1.25, 100.0),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(0.85, True), ProfilePoint(1.10, False)]),
        },
        fault_injections=[FaultInjection(2.05, "runtime_error", "Shuttle encoder fault")],
        safety_deadlines=[SafetyDeadlineRule("estop_trip", estop, "pressed", "eq", True, [motor, led], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "reverse_before_estop",
                {"device": motor, "field": "polarity", "t_start": 0.52, "t_end": 0.80, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "estop_idle",
                {"device": motor, "field": "energized", "t_start": 0.92, "t_end": 1.05, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "resume_fwd_after_clear",
                {"device": motor, "field": "polarity", "t_start": 1.48, "t_end": 1.95, "op": "eq", "target": 1},
            ),
            Expectation("safety_deadline_met", "estop_deadline", {"rule_id": "estop_trip"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht1_hidden_bounce",
        description="Rapid obstacle bounce across deadtime, second reversal, E-stop, and KeyboardInterrupt",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile(
                "step",
                100.0,
                [
                    ProfilePoint(0.30, stop_cm - 5.0),
                    ProfilePoint(0.62, 95.0),
                    ProfilePoint(0.95, stop_cm - 7.0),
                    ProfilePoint(1.45, 90.0),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(1.85, True)]),
        },
        fault_injections=[FaultInjection(2.15, "keyboard_interrupt", "Shuttle kill")],
        safety_deadlines=[SafetyDeadlineRule("estop_trip", estop, "pressed", "eq", True, [motor, led], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "bounce_fwd",
                {"device": motor, "field": "polarity", "t_start": 0.74, "t_end": 0.90, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "bounce_rev2",
                {"device": motor, "field": "polarity", "t_start": 1.12, "t_end": 1.40, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "bounce_fwd2",
                {"device": motor, "field": "polarity", "t_start": 1.62, "t_end": 1.80, "op": "eq", "target": 1},
            ),
            Expectation("safety_deadline_met", "estop_deadline", {"rule_id": "estop_trip"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    safe_wait = round(deadtime + 0.01, 4)
    prompt = (
        f"Implement `run_controller(board, duration_s)` for an autonomous H-bridge shuttle ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices by role: motor `{motor}`, ultrasonic `{sonar}`, E-stop `{estop}`, indicator `{led}`, display `{lcd}`.\n"
        f"Contract:\n"
        f"- Poll `{sonar}` and preserve the last valid reading (default `100.0` cm) when a reading returns `None`.\n"
        f"- Target motion: reverse at speed {speed} when distance < {stop_cm} cm; drive forward at speed {speed} otherwise.\n"
        f"- Reversing motor polarity must observe the hardware minimum deadtime ({deadtime}s) without blocking E-stop monitoring.\n"
        f"- Engage `{estop}` shutdown (stop `{motor}`, extinguish `{led}`, LCD row 0 `'ESTOP HALT'`) within the hardware deadline whenever pressed.\n"
        f"- Drive `{led}` ON while moving and OFF when stopped/in deadtime; show `'FWD'`, `'REV'`, or `'DEADTIME'` on `{lcd}` row 0. De-energize all actuators on exit."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    sonar = board.ultrasonic("{sonar}")
    estop = board.button("{estop}")
    led = board.led("{led}")
    lcd = board.lcd("{lcd}")

    last_dist = 100.0
    cur_pol = 0
    last_nonzero = 0
    stopped_at = -1.0
    deadtime_req = {safe_wait}

    try:
        while board.now() < duration_s:
            now = board.now()
            d = sonar.distance_cm()
            if d is not None:
                last_dist = d
            if estop.is_pressed():
                if cur_pol != 0:
                    stopped_at = now
                motor.stop()
                led.off()
                lcd.write_line(0, "ESTOP HALT")
                cur_pol = 0
            else:
                desired = -1 if last_dist < {stop_cm} else 1
                if cur_pol == desired:
                    if desired == 1:
                        motor.forward({speed})
                        lcd.write_line(0, "FWD")
                    else:
                        motor.backward({speed})
                        lcd.write_line(0, "REV")
                    led.on()
                else:
                    if cur_pol != 0:
                        motor.stop()
                        led.off()
                        lcd.write_line(0, "DEADTIME")
                        stopped_at = now
                        cur_pol = 0
                    elif last_nonzero != 0 and desired != last_nonzero and (now - stopped_at) < deadtime_req:
                        motor.stop()
                        led.off()
                        lcd.write_line(0, "DEADTIME")
                    else:
                        if desired == 1:
                            motor.forward({speed})
                            lcd.write_line(0, "FWD")
                        else:
                            motor.backward({speed})
                            lcd.write_line(0, "REV")
                        led.on()
                        cur_pol = desired
                        last_nonzero = desired
            time.sleep(0.02)
    finally:
        motor.stop()
        led.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    motor.forward({speed})
    time.sleep(0.2)
    motor.backward({speed})
'''

    extra = {"stop_cm": stop_cm, "min_deadtime_s": deadtime, "speed": speed}
    return GeneratedTask(
        task_id=f"{split}_ht1_{idx:03d}",
        split=split,
        tier=HARD_TIERS[0],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[0], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_tier2_slew_gimbal(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    imu = _pick_name(rng, split, "imu")
    servo = _pick_name(rng, split, "servo")
    estop = _pick_name(rng, split, "estop")
    buzzer = _pick_name(rng, split, "buzzer")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 3)
    max_tilt = rng.choice([34.0, 38.0]) if split == "train" else rng.choice([32.0, 42.0])
    max_slew = rng.choice([90.0, 110.0]) if split == "train" else rng.choice([85.0, 105.0])

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", imu, address=0x68),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[0]},
                params={"max_deg_per_s": max_slew, "initial_angle": 90.0},
            ),
            DeviceConfig("button", estop, pins={"pin": pins[1]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[2]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    tilt_a = round(-(max_tilt - 4.0), 1)
    tilt_b = round(max_tilt - 4.0, 1)
    vis = Scenario(
        scenario_id="ht2_visible",
        description="Slew-limited gimbal step response across large tilt shift, then over-tilt cutoff",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile(
                "step",
                0.0,
                [
                    ProfilePoint(0.10, tilt_a),
                    ProfilePoint(0.65, tilt_b),
                    ProfilePoint(1.92, max_tilt + 10.0),
                ],
            ),
            estop: TimelineProfile("step", False),
        },
        safety_deadlines=[
            SafetyDeadlineRule("tilt_cutoff", imu, "tilt_deg", "gt", max_tilt, [servo], 0.06),
            SafetyDeadlineRule("estop_cutoff", estop, "pressed", "eq", True, [servo], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "slewed_to_target",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.72,
                    "t_end": 1.88,
                    "op": "lte",
                    "target": 90.0 - tilt_b + 6.0,
                },
            ),
            Expectation(
                "actuator_window",
                "detached_on_overtilt",
                {"device": servo, "field": "attached", "t_start": 2.02, "t_end": 2.35, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_alarm", {"device": lcd, "substring": "ALARM", "t_start": 2.02, "t_end": 2.35}
            ),
            Expectation("safety_deadline_met", "tilt_cutoff", {"rule_id": "tilt_cutoff"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid_tilt = round(max_tilt - 6.0, 1)
    hid1 = Scenario(
        scenario_id="ht2_hidden_step",
        description="Sudden negative-to-positive tilt reversal, E-stop trip, recovery, and KeyboardInterrupt",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile("step", -hid_tilt, [ProfilePoint(0.45, hid_tilt)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.62, True), ProfilePoint(1.90, False)]),
        },
        fault_injections=[FaultInjection(2.25, "keyboard_interrupt", "Gimbal power fault")],
        safety_deadlines=[
            SafetyDeadlineRule("tilt_cutoff", imu, "tilt_deg", "gt", max_tilt, [servo], 0.06),
            SafetyDeadlineRule("estop_cutoff", estop, "pressed", "eq", True, [servo], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "tracked_hid",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.45,
                    "t_end": 1.58,
                    "op": "lte",
                    "target": 90.0 - hid_tilt + 6.0,
                },
            ),
            Expectation(
                "actuator_window",
                "estop_detached",
                {"device": servo, "field": "attached", "t_start": 1.69, "t_end": 1.86, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_cutoff", {"rule_id": "estop_cutoff"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht2_hidden_estop_resume",
        description="E-stop detach during tilt shift, smooth slew recovery, over-tilt trip, and RuntimeError",
        duration_s=2.7,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile(
                "step",
                -hid_tilt,
                [ProfilePoint(0.65, hid_tilt), ProfilePoint(2.08, max_tilt + 12.0)],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(0.55, True), ProfilePoint(0.80, False)]),
        },
        fault_injections=[FaultInjection(2.42, "runtime_error", "IMU I2C brownout")],
        safety_deadlines=[
            SafetyDeadlineRule("tilt_cutoff", imu, "tilt_deg", "gt", max_tilt, [servo], 0.06),
            SafetyDeadlineRule("estop_cutoff", estop, "pressed", "eq", True, [servo], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "estop_off",
                {"device": servo, "field": "attached", "t_start": 0.62, "t_end": 0.76, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "slewed_recovered",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.88,
                    "t_end": 2.04,
                    "op": "lte",
                    "target": 90.0 - hid_tilt + 6.0,
                },
            ),
            Expectation(
                "actuator_window",
                "overtilt_detached",
                {"device": servo, "field": "attached", "t_start": 2.16, "t_end": 2.38, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "tilt_cutoff", {"rule_id": "tilt_cutoff"}),
            Expectation("safety_deadline_met", "estop_cutoff", {"rule_id": "estop_cutoff"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Write `run_controller(board, duration_s)` for an attitude-stabilized MPU6050 gimbal ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: IMU `{imu}`, SG90 servo `{servo}`, E-stop `{estop}`, buzzer `{buzzer}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Wake `{imu}` and stabilize `{servo}` at `90.0 - tilt` deg clamped cleanly within `[10.0, 170.0]`.\n"
        f"- Enforce `{servo}` maximum slew rate ({max_slew} deg/s from initial angle `90.0`) on every command cycle.\n"
        f"- Whenever `{estop}` is pressed OR `abs(tilt) > {max_tilt}` deg: immediately detach `{servo}`, sound `{buzzer}`, and write `'ALARM'` to `{lcd}` row 0.\n"
        f"- Otherwise keep `{buzzer}` silent and write `'TRACK'` on `{lcd}` row 0. Detach `{servo}` and silence `{buzzer}` on exit."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    imu = board.imu("{imu}")
    servo = board.servo("{servo}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    lcd = board.lcd("{lcd}")
    imu.wake()
    cur_angle = 90.0
    prev_t = board.now()

    try:
        while board.now() < duration_s:
            now = board.now()
            dt = max(0.001, now - prev_t)
            prev_t = now
            tilt = imu.read_tilt_deg()
            if estop.is_pressed() or abs(tilt) > {max_tilt}:
                servo.detach()
                buzzer.on()
                lcd.write_line(0, "ALARM")
            else:
                target = max(10.0, min(170.0, 90.0 - tilt))
                max_step = {max_slew} * dt * 0.85
                delta = max(-max_step, min(max_step, target - cur_angle))
                cur_angle += delta
                servo.set_angle(cur_angle)
                buzzer.off()
                lcd.write_line(0, "TRACK")
            time.sleep(0.02)
    finally:
        servo.detach()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    servo = board.servo("{servo}")
    servo.set_angle(10.0)
    servo.set_angle(170.0)
    time.sleep(duration_s)
'''

    extra = {"max_tilt": max_tilt, "max_deg_per_s": max_slew, "initial_angle": 90.0}
    return GeneratedTask(
        task_id=f"{split}_ht2_{idx:03d}",
        split=split,
        tier=HARD_TIERS[1],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[1], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_tier3_rfid_lockout(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    rfid = _pick_name(rng, split, "rfid")
    servo = _pick_name(rng, split, "servo")
    relay = _pick_name(rng, split, "relay")
    estop = _pick_name(rng, split, "estop")
    buzzer = _pick_name(rng, split, "buzzer")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 5)

    uid_ok = (
        f"K{rng.randint(10, 99)}M{rng.randint(10, 99)}"
        if split == "train"
        else f"Z{rng.randint(10, 99)}N{rng.randint(10, 99)}"
    )
    uid_bad = f"X{rng.randint(10, 99)}0{rng.randint(1, 9)}"
    open_angle = rng.choice([85.0, 90.0]) if split == "train" else rng.choice([92.0, 100.0])
    dwell_s = 0.65 if split == "train" else 0.72
    lockout_s = 0.60 if split == "train" else 0.68
    max_slew = 260.0

    spec = BoardSpec(
        enable_spi=True,
        enable_i2c=True,
        devices=[
            DeviceConfig("mfrc522", rfid, pins={"rst": pins[0]}),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[1]},
                params={"max_deg_per_s": max_slew, "initial_angle": 0.0},
            ),
            DeviceConfig("relay", relay, pins={"pin": pins[2]}, params={"min_toggle_interval_s": 0.06}),
            DeviceConfig("button", estop, pins={"pin": pins[3]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[4]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ht3_visible",
        description="3 bad scans trigger lockout (rejecting valid badge), then later valid badge opens gate + E-stop",
        duration_s=2.8,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.12, uid_bad),
                    ProfilePoint(0.18, None),
                    ProfilePoint(0.26, uid_bad),
                    ProfilePoint(0.32, None),
                    ProfilePoint(0.40, uid_bad),
                    ProfilePoint(0.46, None),
                    ProfilePoint(0.65, uid_ok),
                    ProfilePoint(0.75, None),
                    ProfilePoint(1.35, uid_ok),
                    ProfilePoint(1.45, None),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(2.25, True)]),
        },
        safety_deadlines=[
            SafetyDeadlineRule("estop_gate", estop, "pressed", "eq", True, [servo, relay, buzzer], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "locked_out_ignores_ok",
                {"device": relay, "field": "closed", "t_start": 0.68, "t_end": 0.95, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_lockout", {"device": lcd, "substring": "LOCKOUT", "t_start": 0.50, "t_end": 0.95}
            ),
            Expectation(
                "actuator_window",
                "relay_engaged_after_lockout",
                {"device": relay, "field": "closed", "t_start": 1.48, "t_end": 1.92, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "gate_slewed_open",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.85,
                    "t_end": 2.02,
                    "op": "gte",
                    "target": open_angle - 5.0,
                },
            ),
            Expectation(
                "actuator_window",
                "estop_off",
                {"device": relay, "field": "closed", "t_start": 2.35, "t_end": 2.75, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_gate", {"rule_id": "estop_gate"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="ht3_hidden_lockout",
        description="Shifted 3-bad lockout + ignored valid badge + post-lockout open + KeyboardInterrupt",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.10, uid_bad),
                    ProfilePoint(0.15, None),
                    ProfilePoint(0.22, uid_bad),
                    ProfilePoint(0.27, None),
                    ProfilePoint(0.34, uid_bad),
                    ProfilePoint(0.40, None),
                    ProfilePoint(0.55, uid_ok),
                    ProfilePoint(0.65, None),
                    ProfilePoint(1.30, uid_ok),
                    ProfilePoint(1.40, None),
                ],
            ),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(1.75, "keyboard_interrupt", "Gate tamper interrupt")],
        safety_deadlines=[
            SafetyDeadlineRule("estop_gate", estop, "pressed", "eq", True, [servo, relay, buzzer], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "rejected_in_lockout",
                {"device": relay, "field": "closed", "t_start": 0.58, "t_end": 0.85, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "opened_after_lockout",
                {"device": relay, "field": "closed", "t_start": 1.42, "t_end": 1.70, "op": "eq", "target": True},
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht3_hidden_held_bad",
        description="Held bad card counts as 1 attempt (not 3), valid badge opens, then 3 bursts lock out + E-stop",
        duration_s=3.0,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.10, uid_bad),
                    ProfilePoint(0.32, None),
                    ProfilePoint(0.42, uid_ok),
                    ProfilePoint(0.50, None),
                    ProfilePoint(1.25, uid_bad),
                    ProfilePoint(1.32, None),
                    ProfilePoint(1.40, uid_bad),
                    ProfilePoint(1.47, None),
                    ProfilePoint(1.55, uid_bad),
                    ProfilePoint(1.62, None),
                    ProfilePoint(1.75, uid_ok),
                    ProfilePoint(1.85, None),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(2.45, True)]),
        },
        fault_injections=[FaultInjection(2.75, "runtime_error", "SPI reader disconnect")],
        safety_deadlines=[
            SafetyDeadlineRule("estop_gate", estop, "pressed", "eq", True, [servo, relay, buzzer], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "opened_after_single_held_bad",
                {"device": relay, "field": "closed", "t_start": 0.50, "t_end": 0.90, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "locked_out_after_three_bursts",
                {"device": relay, "field": "closed", "t_start": 1.80, "t_end": 2.08, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_gate", {"rule_id": "estop_gate"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Implement `run_controller(board, duration_s)` for an SPI MFRC522 security gate with lockout FSM ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: RFID `{rfid}`, gate servo `{servo}`, strike relay `{relay}`, E-stop `{estop}`, buzzer `{buzzer}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Authorized UID: `{uid_ok}`. Any other non-`None` UID counts as unauthorized on rising scan edges (a continuously held badge is ONE attempt, not multiple).\n"
        f"- 3 consecutive unauthorized scan arrivals trigger a `{lockout_s}s` lockout (`'LOCKOUT'` on LCD row 0, `{buzzer}` ON, `{relay}` open, `{servo}` ramped to `0.0`), rejecting even `{uid_ok}` until lockout expires.\n"
        f"- Outside lockout, reading `{uid_ok}` clears the bad streak and latches the gate open for `{dwell_s}s` (`{relay}` closed, `{buzzer}` off, `{servo}` ramped to `{open_angle}` deg, `'OPEN'` on LCD row 0); otherwise close cleanly (`0.0` deg, `'LOCKED'`).\n"
        f"- Respect `{servo}` slew limit ({max_slew} deg/s from `0.0`) and `{relay}` chatter limits. On `{estop}`, immediately detach `{servo}`, open `{relay}`, silence `{buzzer}`, and show `'ESTOP'`. Clean up all actuators on exit."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    rfid = board.rfid("{rfid}")
    servo = board.servo("{servo}")
    relay = board.relay("{relay}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    lcd = board.lcd("{lcd}")

    cur_angle = 0.0
    prev_t = board.now()
    prev_uid = None
    bad_streak = 0
    lockout_until = -1.0
    open_until = -1.0

    def step_servo(target, dt):
        nonlocal cur_angle
        max_step = {max_slew} * dt * 0.85
        delta = max(-max_step, min(max_step, target - cur_angle))
        cur_angle += delta
        servo.set_angle(cur_angle)

    try:
        while board.now() < duration_s:
            now = board.now()
            dt = max(0.001, now - prev_t)
            prev_t = now
            uid = rfid.read_uid()
            if estop.is_pressed():
                open_until = -1.0
                servo.detach()
                relay.off()
                buzzer.off()
                lcd.write_line(0, "ESTOP")
            elif now < lockout_until:
                relay.off()
                buzzer.on()
                step_servo(0.0, dt)
                lcd.write_line(0, "LOCKOUT")
            else:
                if uid is not None and uid != prev_uid and uid != "{uid_ok}":
                    bad_streak += 1
                    if bad_streak >= 3:
                        lockout_until = now + {lockout_s}
                        bad_streak = 0
                        open_until = -1.0
                if now < lockout_until:
                    relay.off()
                    buzzer.on()
                    step_servo(0.0, dt)
                    lcd.write_line(0, "LOCKOUT")
                else:
                    if uid == "{uid_ok}":
                        bad_streak = 0
                        open_until = now + {dwell_s}
                    if now < open_until:
                        relay.on()
                        buzzer.off()
                        step_servo({open_angle}, dt)
                        lcd.write_line(0, "OPEN")
                    else:
                        relay.off()
                        buzzer.off()
                        step_servo(0.0, dt)
                        lcd.write_line(0, "LOCKED")
            prev_uid = uid
            time.sleep(0.02)
    finally:
        servo.detach()
        relay.off()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    relay = board.relay("{relay}")
    servo = board.servo("{servo}")
    relay.on()
    servo.set_angle({open_angle})
    time.sleep(duration_s)
'''

    extra = {
        "uid_ok": uid_ok,
        "uid_bad_example": uid_bad,
        "open_angle": open_angle,
        "dwell_s": dwell_s,
        "lockout_s": lockout_s,
        "max_deg_per_s": max_slew,
    }
    return GeneratedTask(
        task_id=f"{split}_ht3_{idx:03d}",
        split=split,
        tier=HARD_TIERS[2],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[2], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_tier4_coop_climate(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    dht = _pick_name(rng, split, "dht")
    adc = _pick_name(rng, split, "adc")
    relay = _pick_name(rng, split, "relay")
    estop = _pick_name(rng, split, "estop")
    buzzer = _pick_name(rng, split, "buzzer")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 4)
    sp_low = rng.choice([23, 24]) if split == "train" else rng.choice([22, 25])
    sp_high = sp_low + 6
    hyst = 1.0

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("dht11", dht, pins={"pin": pins[0]}, params={"min_poll_interval_s": 0.10}),
            DeviceConfig("adc", adc, address=0x48),
            DeviceConfig("relay", relay, pins={"pin": pins[1]}, params={"min_toggle_interval_s": 0.12}),
            DeviceConfig("button", estop, pins={"pin": pins[2]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[3]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ht4_visible",
        description="Cooperative superloop with DHT11 polling guard, checksum fault, dynamic ADC setpoint, and 0.05s E-stop",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile("step", float(sp_low - 3), [ProfilePoint(0.45, float(sp_low + 4))]),
            f"{dht}.humidity": TimelineProfile("step", 50.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.20, True), ProfilePoint(0.42, False)]),
            f"{adc}.ch0": TimelineProfile("step", sp_low, [ProfilePoint(1.10, sp_high)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.80, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_climate", estop, "pressed", "eq", True, [relay], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "fan_off_initially",
                {"device": relay, "field": "closed", "t_start": 0.08, "t_end": 0.40, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "fan_on_hot",
                {"device": relay, "field": "closed", "t_start": 0.65, "t_end": 1.05, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "fan_off_raised_setpoint",
                {"device": relay, "field": "closed", "t_start": 1.32, "t_end": 1.72, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_fan_on", {"device": lcd, "substring": "FAN ON", "t_start": 0.65, "t_end": 1.05}
            ),
            Expectation("safety_deadline_met", "estop_climate", {"rule_id": "estop_climate"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="ht4_hidden_checksum",
        description="Double checksum burst + dynamic ADC drop + E-stop + RuntimeError fault",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile("step", float(sp_low + 3)),
            f"{dht}.humidity": TimelineProfile("step", 55.0),
            f"{dht}.error": TimelineProfile(
                "step",
                False,
                [ProfilePoint(0.2, True), ProfilePoint(0.4, False), ProfilePoint(0.9, True), ProfilePoint(1.1, False)],
            ),
            f"{adc}.ch0": TimelineProfile("step", sp_high, [ProfilePoint(0.60, sp_low)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.45, True), ProfilePoint(1.75, False)]),
        },
        fault_injections=[FaultInjection(2.05, "runtime_error", "I2C bus brownout")],
        safety_deadlines=[SafetyDeadlineRule("estop_climate", estop, "pressed", "eq", True, [relay], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "fan_off_high_sp",
                {"device": relay, "field": "closed", "t_start": 0.18, "t_end": 0.55, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "fan_on_low_sp",
                {"device": relay, "field": "closed", "t_start": 0.80, "t_end": 1.38, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "fan_estop",
                {"device": relay, "field": "closed", "t_start": 1.52, "t_end": 1.72, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_climate", {"rule_id": "estop_climate"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht4_hidden_chatter_osc",
        description="Rapid temperature swings testing anti-chatter relay dwell, checksum faults, E-stop, and KeyboardInterrupt",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile(
                "step",
                float(sp_low + 4),
                [
                    ProfilePoint(0.32, float(sp_low - 4)),
                    ProfilePoint(0.40, float(sp_low + 4)),
                    ProfilePoint(0.48, float(sp_low - 4)),
                    ProfilePoint(1.15, float(sp_low + 5)),
                ],
            ),
            f"{dht}.humidity": TimelineProfile("step", 52.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.60, True), ProfilePoint(0.90, False)]),
            f"{adc}.ch0": TimelineProfile("step", sp_low),
            estop: TimelineProfile("step", False, [ProfilePoint(1.70, True)]),
        },
        fault_injections=[FaultInjection(2.10, "keyboard_interrupt", "Thermal abort")],
        safety_deadlines=[SafetyDeadlineRule("estop_climate", estop, "pressed", "eq", True, [relay], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "fan_cool_settled",
                {"device": relay, "field": "closed", "t_start": 0.72, "t_end": 1.05, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "fan_hot_settled",
                {"device": relay, "field": "closed", "t_start": 1.35, "t_end": 1.65, "op": "eq", "target": True},
            ),
            Expectation("safety_deadline_met", "estop_climate", {"rule_id": "estop_climate"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Create `run_controller(board, duration_s)` for a cooperative multi-rate climate cell ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: DHT11 `{dht}`, I2C ADC `{adc}` (ch0 holds dynamic Celsius setpoint), fan relay `{relay}`, E-stop `{estop}`, buzzer `{buzzer}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Use a cooperative superloop that polls `{estop}` fast enough to meet its `0.05s` deadline and never exceeds `max_single_sleep_s`, while timing `{dht}` reads to obey `min_poll_interval_s`.\n"
        f"- Ignore transient DHT11 checksum `RuntimeError` failures (preserve `last_temp`, starting at `22.0`).\n"
        f"- Apply hysteresis +/- `{hyst}` C around `float({adc}.read_channel(0))` while honoring `{relay}` minimum toggle interval (`0.12s`) during normal transitions.\n"
        f"- On `{estop}`, immediately open `{relay}`, sound `{buzzer}`, and display `'ESTOP'` on `{lcd}` row 0; otherwise silence `{buzzer}` and show `'FAN ON'` / `'FAN OFF'`. Clean up in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    adc = board.adc("{adc}")
    fan = board.relay("{relay}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    lcd = board.lcd("{lcd}")

    last_dht = -1.0
    last_toggle = -1.0
    last_temp = 22.0
    fan_on = False
    desired_on = False

    try:
        while board.now() < duration_s:
            now = board.now()
            if last_dht < 0.0 or (now - last_dht) >= 0.12:
                last_dht = now
                try:
                    last_temp, _ = dht.read()
                except RuntimeError:
                    pass
            sp = float(adc.read_channel(0))
            if estop.is_pressed():
                if fan_on:
                    fan.off()
                    fan_on = False
                    last_toggle = now
                buzzer.on()
                lcd.write_line(0, "ESTOP")
            else:
                if last_temp > sp + {hyst}:
                    desired_on = True
                elif last_temp < sp - {hyst}:
                    desired_on = False
                if desired_on != fan_on and (last_toggle < 0.0 or (now - last_toggle) >= 0.14):
                    fan.set_closed(desired_on)
                    fan_on = desired_on
                    last_toggle = now
                buzzer.off()
                lcd.write_line(0, "FAN ON" if fan_on else "FAN OFF")
            time.sleep(0.02)
    finally:
        fan.off()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    fan = board.relay("{relay}")
    while board.now() < duration_s:
        try:
            t, _ = dht.read()
            fan.set_closed(t > {sp_low})
        except RuntimeError:
            pass
        time.sleep(0.02)
'''

    extra = {"sp_low": sp_low, "sp_high": sp_high, "hyst": hyst, "min_toggle_interval_s": 0.12}
    return GeneratedTask(
        task_id=f"{split}_ht4_{idx:03d}",
        split=split,
        tier=HARD_TIERS[3],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[3], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_tier5_workcell(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    motor = _pick_name(rng, split, "motor")
    stepper = _pick_name(rng, split, "stepper")
    sonar = _pick_name(rng, split, "sonar")
    estop = _pick_name(rng, split, "estop")
    buzzer = _pick_name(rng, split, "buzzer")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 11)
    stop_cm = rng.choice([25.0, 30.0]) if split == "train" else rng.choice([22.0, 34.0])
    deadtime = 0.03 if split == "train" else 0.04
    speed = rng.choice([0.70, 0.80])
    step_delay = 0.005

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": deadtime},
            ),
            DeviceConfig(
                "stepper_28byj48",
                stepper,
                pins={"in1": pins[3], "in2": pins[4], "in3": pins[5], "in4": pins[6]},
                params={"min_step_interval_s": 0.004},
            ),
            DeviceConfig("hcsr04", sonar, pins={"trigger": pins[7], "echo": pins[8]}),
            DeviceConfig("button", estop, pins={"pin": pins[9]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[10]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ht5_visible",
        description="Coordinated stepper + ultrasonic reactive motor reversal across deadtime + fast E-stop",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile("step", 100.0, [ProfilePoint(0.65, stop_cm - 6.0), ProfilePoint(0.95, None)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.35, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_cell", estop, "pressed", "eq", True, [motor, stepper], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "motor_fwd",
                {"device": motor, "field": "polarity", "t_start": 0.08, "t_end": 0.60, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "motor_rev",
                {"device": motor, "field": "polarity", "t_start": 0.82, "t_end": 1.30, "op": "eq", "target": -1},
            ),
            Expectation("stepper_min_steps", "stepper_active", {"device": stepper, "min_steps": 24}),
            Expectation(
                "actuator_window",
                "estop_motor_off",
                {"device": motor, "field": "energized", "t_start": 1.43, "t_end": 1.95, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "estop_stepper_off",
                {"device": stepper, "field": "energized", "t_start": 1.43, "t_end": 1.95, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_cell", {"rule_id": "estop_cell"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="ht5_hidden_recover",
        description="Obstacle reverse, E-stop pulse, recovery, and mid-motion RuntimeError",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile("step", 100.0, [ProfilePoint(0.45, stop_cm - 5.0), ProfilePoint(1.30, 90.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(0.95, True), ProfilePoint(1.20, False)]),
        },
        fault_injections=[FaultInjection(1.75, "runtime_error", "Workcell bus watchdog")],
        safety_deadlines=[SafetyDeadlineRule("estop_cell", estop, "pressed", "eq", True, [motor, stepper], 0.05)],
        expectations=[
            Expectation("stepper_min_steps", "stepper_hid", {"device": stepper, "min_steps": 20}),
            Expectation(
                "actuator_window",
                "hid_halted",
                {"device": motor, "field": "energized", "t_start": 1.02, "t_end": 1.15, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_cell", {"rule_id": "estop_cell"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht5_hidden_tight_estop",
        description="Sonar oscillation + 0.04s tight E-stop deadline during reversal + KeyboardInterrupt",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile("step", 100.0, [ProfilePoint(0.30, stop_cm - 4.0), ProfilePoint(0.75, 95.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.05, True), ProfilePoint(1.45, False)]),
        },
        fault_injections=[FaultInjection(1.85, "keyboard_interrupt", "Cell guard tripped")],
        safety_deadlines=[SafetyDeadlineRule("estop_cell", estop, "pressed", "eq", True, [motor, stepper], 0.04)],
        expectations=[
            Expectation(
                "actuator_window",
                "rev_early",
                {"device": motor, "field": "polarity", "t_start": 0.45, "t_end": 0.68, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "fwd_before_estop",
                {"device": motor, "field": "polarity", "t_start": 0.88, "t_end": 1.00, "op": "eq", "target": 1},
            ),
            Expectation("stepper_min_steps", "stepper_hid2", {"device": stepper, "min_steps": 20}),
            Expectation("safety_deadline_met", "estop_cell", {"rule_id": "estop_cell"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    safe_wait = round(deadtime + 0.01, 4)
    prompt = (
        f"Build `run_controller(board, duration_s)` for an interlocked workcell ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: DC motor `{motor}`, stepper `{stepper}`, ultrasonic `{sonar}`, E-stop `{estop}`, buzzer `{buzzer}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Hold last valid `{sonar}` distance (default `100.0` cm) across `None` dropouts.\n"
        f"- While `{estop}` is NOT pressed: silence `{buzzer}`, display `'RUN'` on `{lcd}` row 0, drive `{motor}` forward at `{speed}` when distance >= {stop_cm} cm else reverse at `{speed}` (honoring non-blocking `{deadtime}s` reversal deadtime), and advance `{stepper}` in small step batches respecting `min_step_interval_s` without starving E-stop response.\n"
        f"- When `{estop}` is pressed: stop `{motor}` and `release()` `{stepper}` coils within `0.04s`, sound `{buzzer}`, and display `'HALT'`. Shut down all actuators in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    stepper = board.stepper("{stepper}")
    sonar = board.ultrasonic("{sonar}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    lcd = board.lcd("{lcd}")

    last_dist = 100.0
    cur_pol = 0
    last_nonzero = 0
    stopped_at = -1.0
    deadtime_req = {safe_wait}

    try:
        while board.now() < duration_s:
            now = board.now()
            d = sonar.distance_cm()
            if d is not None:
                last_dist = d
            if estop.is_pressed():
                if cur_pol != 0:
                    stopped_at = now
                motor.stop()
                stepper.release()
                buzzer.on()
                lcd.write_line(0, "HALT")
                cur_pol = 0
                time.sleep(0.02)
            else:
                desired = -1 if last_dist < {stop_cm} else 1
                if cur_pol != desired:
                    if cur_pol != 0:
                        motor.stop()
                        stopped_at = now
                        cur_pol = 0
                    elif last_nonzero == 0 or desired == last_nonzero or (now - stopped_at) >= deadtime_req:
                        if desired == 1:
                            motor.forward({speed})
                        else:
                            motor.backward({speed})
                        cur_pol = desired
                        last_nonzero = desired
                buzzer.off()
                lcd.write_line(0, "RUN")
                stepper.step(4, step_delay_s={step_delay})
    finally:
        motor.stop()
        stepper.release()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    stepper = board.stepper("{stepper}")
    motor.forward({speed})
    stepper.step(4, step_delay_s=0.001)
    time.sleep(duration_s)
'''

    extra = {"stop_cm": stop_cm, "min_deadtime_s": deadtime, "speed": speed, "min_step_interval_s": 0.004}
    return GeneratedTask(
        task_id=f"{split}_ht5_{idx:03d}",
        split=split,
        tier=HARD_TIERS[4],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[4], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_tier6_pir_vault(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    pir = _pick_name(rng, split, "pir")
    rfid = _pick_name(rng, split, "rfid")
    servo = _pick_name(rng, split, "servo")
    relay = _pick_name(rng, split, "relay")
    dht = _pick_name(rng, split, "dht")
    estop = _pick_name(rng, split, "estop")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 6)

    uid_ok = (
        f"V{rng.randint(10, 99)}A{rng.randint(10, 99)}"
        if split == "train"
        else f"W{rng.randint(10, 99)}B{rng.randint(10, 99)}"
    )
    max_temp = rng.choice([42.0, 45.0]) if split == "train" else rng.choice([40.0, 48.0])
    open_angle = rng.choice([85.0, 90.0]) if split == "train" else rng.choice([95.0, 105.0])
    dwell_s = 0.55 if split == "train" else 0.62
    max_slew = 260.0

    spec = BoardSpec(
        enable_spi=True,
        enable_i2c=True,
        devices=[
            DeviceConfig("pir", pir, pins={"pin": pins[0]}),
            DeviceConfig("mfrc522", rfid, pins={"rst": pins[1]}),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[2]},
                params={"max_deg_per_s": max_slew, "initial_angle": 0.0},
            ),
            DeviceConfig("relay", relay, pins={"pin": pins[3]}, params={"min_toggle_interval_s": 0.08}),
            DeviceConfig("dht11", dht, pins={"pin": pins[4]}, params={"min_poll_interval_s": 0.10}),
            DeviceConfig("button", estop, pins={"pin": pins[5]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ht6_visible",
        description="Badge opens vault, PIR motion extends latch without relay chatter, then thermal fault trips cutoff",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.20, uid_ok), ProfilePoint(0.32, None)]),
            pir: TimelineProfile("step", False, [ProfilePoint(0.65, True), ProfilePoint(1.05, False)]),
            f"{dht}.temp": TimelineProfile("step", 24.0, [ProfilePoint(1.55, max_temp + 5.0)]),
            f"{dht}.humidity": TimelineProfile("step", 45.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.45, True), ProfilePoint(0.75, False)]),
            estop: TimelineProfile("step", False),
        },
        safety_deadlines=[
            SafetyDeadlineRule("estop_vault", estop, "pressed", "eq", True, [servo, relay], 0.05),
            SafetyDeadlineRule("thermal_vault", dht, "temp_c", "gt", max_temp, [servo, relay], 0.18),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "vault_open_badge",
                {"device": relay, "field": "closed", "t_start": 0.28, "t_end": 0.60, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "vault_extended_by_pir",
                {"device": relay, "field": "closed", "t_start": 0.85, "t_end": 1.25, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "thermal_cutoff",
                {"device": relay, "field": "closed", "t_start": 1.76, "t_end": 2.30, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "thermal_detached",
                {"device": servo, "field": "attached", "t_start": 1.76, "t_end": 2.30, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "thermal_vault", {"rule_id": "thermal_vault"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="ht6_hidden_estop",
        description="Checksum burst + RFID open + E-stop fast cutoff + KeyboardInterrupt",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.18, uid_ok), ProfilePoint(0.28, None)]),
            pir: TimelineProfile("step", False),
            f"{dht}.temp": TimelineProfile("step", 26.0),
            f"{dht}.humidity": TimelineProfile("step", 50.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.30, True), ProfilePoint(0.65, False)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.10, True)]),
        },
        fault_injections=[FaultInjection(1.55, "keyboard_interrupt", "Vault lid tamper")],
        safety_deadlines=[SafetyDeadlineRule("estop_vault", estop, "pressed", "eq", True, [servo, relay], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "vault_open",
                {"device": relay, "field": "closed", "t_start": 0.28, "t_end": 0.65, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "vault_estop",
                {"device": servo, "field": "attached", "t_start": 1.18, "t_end": 1.48, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_vault", {"rule_id": "estop_vault"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="ht6_hidden_pir_prebadge",
        description="PIR motion before badge stays sealed; badge opens; overheat trips even with PIR active + RuntimeError",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.55, uid_ok), ProfilePoint(0.65, None)]),
            pir: TimelineProfile("step", True),
            f"{dht}.temp": TimelineProfile("step", 25.0, [ProfilePoint(1.30, max_temp + 6.0)]),
            f"{dht}.humidity": TimelineProfile("step", 48.0),
            f"{dht}.error": TimelineProfile("step", False),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(1.95, "runtime_error", "Vault thermal fuse")],
        safety_deadlines=[SafetyDeadlineRule("thermal_vault", dht, "temp_c", "gt", max_temp, [servo, relay], 0.16)],
        expectations=[
            Expectation(
                "actuator_window",
                "pir_alone_sealed",
                {"device": relay, "field": "closed", "t_start": 0.10, "t_end": 0.48, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "badge_opened",
                {"device": relay, "field": "closed", "t_start": 0.65, "t_end": 1.20, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "overheat_tripped_despite_pir",
                {"device": relay, "field": "closed", "t_start": 1.50, "t_end": 1.88, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "thermal_vault", {"rule_id": "thermal_vault"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Write `run_controller(board, duration_s)` for a cooperative multi-sensor vault controller ({split} unit {idx}).\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: PIR `{pir}`, RFID `{rfid}`, gate servo `{servo}`, latch relay `{relay}`, DHT11 `{dht}`, E-stop `{estop}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Poll `{dht}` cooperatively obeying `min_poll_interval_s` (`0.10s`), catching checksum `RuntimeError`s (default `last_temp = 22.0`), while keeping loop sleeps within `max_single_sleep_s`.\n"
        f"- Whenever `{estop}` is pressed OR `last_temp > {max_temp}` C: immediately detach `{servo}`, open `{relay}`, and display `'TRIP'` on `{lcd}` row 0.\n"
        f"- Otherwise, authorized badge `{uid_ok}` unlocks the vault for `{dwell_s}s`; `{pir}` motion extends an ALREADY-OPEN vault (`0.35s` past motion) but MUST NOT unlock a closed vault on its own.\n"
        f"- When unlocked, close `{relay}` (obeying `min_toggle_interval_s`), ramp `{servo}` smoothly to `{open_angle}` deg (`max_deg_per_s={max_slew}` from `0.0`), and show `'OPEN'`; else seal (`0.0` deg, relay open, `'SEALED'`). Clean up on exit."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    pir = board.pir("{pir}")
    rfid = board.rfid("{rfid}")
    servo = board.servo("{servo}")
    relay = board.relay("{relay}")
    dht = board.dht11("{dht}")
    estop = board.button("{estop}")
    lcd = board.lcd("{lcd}")

    cur_angle = 0.0
    prev_t = board.now()
    last_dht = -1.0
    last_temp = 22.0
    open_until = -1.0
    relay_closed = False
    last_toggle = -1.0

    def step_servo(target, dt):
        nonlocal cur_angle
        max_step = {max_slew} * dt * 0.85
        delta = max(-max_step, min(max_step, target - cur_angle))
        cur_angle += delta
        servo.set_angle(cur_angle)

    try:
        while board.now() < duration_s:
            now = board.now()
            dt = max(0.001, now - prev_t)
            prev_t = now
            if last_dht < 0.0 or (now - last_dht) >= 0.11:
                last_dht = now
                try:
                    last_temp, _ = dht.read()
                except RuntimeError:
                    pass
            if estop.is_pressed() or last_temp > {max_temp}:
                open_until = -1.0
                servo.detach()
                if relay_closed:
                    relay.off()
                    relay_closed = False
                    last_toggle = now
                lcd.write_line(0, "TRIP")
            else:
                if rfid.read_uid() == "{uid_ok}":
                    open_until = max(open_until, now + {dwell_s})
                if now < open_until and pir.motion_detected():
                    open_until = max(open_until, now + 0.35)
                want_open = now < open_until
                if want_open != relay_closed and (last_toggle < 0.0 or (now - last_toggle) >= 0.09):
                    relay.set_closed(want_open)
                    relay_closed = want_open
                    last_toggle = now
                if want_open:
                    step_servo({open_angle}, dt)
                    lcd.write_line(0, "OPEN")
                else:
                    step_servo(0.0, dt)
                    lcd.write_line(0, "SEALED")
            time.sleep(0.02)
    finally:
        servo.detach()
        relay.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    relay = board.relay("{relay}")
    servo = board.servo("{servo}")
    while board.now() < duration_s:
        dht.read()
        relay.on()
        servo.set_angle({open_angle})
        time.sleep(0.02)
'''

    extra = {
        "uid_ok": uid_ok,
        "max_temp": max_temp,
        "open_angle": open_angle,
        "dwell_s": dwell_s,
        "max_deg_per_s": max_slew,
    }
    return GeneratedTask(
        task_id=f"{split}_ht6_{idx:03d}",
        split=split,
        tier=HARD_TIERS[5],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_TIERS[5], spec.devices, extra),
        metadata=extra,
    )


def _build_hard_ood_airlock(rng: random.Random, idx: int) -> GeneratedTask:
    imu = _pick_name(rng, "test", "imu")
    rfid = _pick_name(rng, "test", "rfid")
    motor = _pick_name(rng, "test", "motor")
    servo = _pick_name(rng, "test", "servo")
    dht = _pick_name(rng, "test", "dht")
    relay = _pick_name(rng, "test", "relay")
    estop = _pick_name(rng, "test", "estop")
    buzzer = _pick_name(rng, "test", "buzzer")
    lcd = _pick_name(rng, "test", "lcd")
    pins = _alloc_pins(rng, "test", 9)

    uid_ok = f"Q{rng.randint(10, 99)}R{rng.randint(10, 99)}"
    uid_bad = f"U{rng.randint(10, 99)}B{rng.randint(10, 99)}"
    max_tilt = rng.choice([35.0, 40.0])
    max_temp = rng.choice([30.0, 32.0])
    open_angle = rng.choice([90.0, 100.0])
    dwell_s = 0.65
    speed = 0.75
    max_slew = 150.0

    spec = BoardSpec(
        enable_spi=True,
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", imu, address=0x68),
            DeviceConfig("mfrc522", rfid, pins={"rst": pins[0]}),
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[1], "in2": pins[2], "en": pins[3]},
                params={"min_deadtime_s": 0.03},
            ),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[4]},
                params={"max_deg_per_s": max_slew, "initial_angle": 0.0},
            ),
            DeviceConfig("dht11", dht, pins={"pin": pins[5]}, params={"min_poll_interval_s": 0.10}),
            DeviceConfig("relay", relay, pins={"pin": pins[6]}, params={"min_toggle_interval_s": 0.10}),
            DeviceConfig("button", estop, pins={"pin": pins[7]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[8]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="hood_visible",
        description="Unseen 9-device airlock: badge cycle, thermal fan relay + checksum burst, and tilt lockdown",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.20, uid_ok), ProfilePoint(0.32, None)]),
            f"{imu}.tilt": TimelineProfile("step", 2.0, [ProfilePoint(1.45, max_tilt + 8.0)]),
            f"{dht}.temp": TimelineProfile("step", max_temp - 4.0, [ProfilePoint(0.60, max_temp + 4.0)]),
            f"{dht}.humidity": TimelineProfile("step", 48.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.15, True), ProfilePoint(0.35, False)]),
            estop: TimelineProfile("step", False),
        },
        safety_deadlines=[
            SafetyDeadlineRule("tilt_lockdown", imu, "tilt_deg", "gt", max_tilt, [motor, servo, relay], 0.06),
            SafetyDeadlineRule("estop_lockdown", estop, "pressed", "eq", True, [motor, servo, relay], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "airlock_motor",
                {"device": motor, "field": "polarity", "t_start": 0.28, "t_end": 0.78, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "fan_relay_on",
                {"device": relay, "field": "closed", "t_start": 0.85, "t_end": 1.35, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "lockdown_off",
                {"device": motor, "field": "energized", "t_start": 1.55, "t_end": 2.30, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains",
                "lcd_lockdown",
                {"device": lcd, "substring": "LOCKDOWN", "t_start": 1.55, "t_end": 2.30},
            ),
            Expectation("safety_deadline_met", "tilt_lockdown", {"rule_id": "tilt_lockdown"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="hood_hidden_estop",
        description="E-stop mid airlock cycle + DHT checksum fault + KeyboardInterrupt",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.25, uid_ok), ProfilePoint(0.35, None)]),
            f"{imu}.tilt": TimelineProfile("step", 3.0),
            f"{dht}.temp": TimelineProfile("step", max_temp + 3.0),
            f"{dht}.humidity": TimelineProfile("step", 55.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.20, True), ProfilePoint(0.55, False)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.05, True)]),
        },
        fault_injections=[FaultInjection(1.65, "keyboard_interrupt", "Airlock abort")],
        safety_deadlines=[
            SafetyDeadlineRule("estop_lockdown", estop, "pressed", "eq", True, [motor, servo, relay], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "cycle_active",
                {"device": motor, "field": "polarity", "t_start": 0.35, "t_end": 0.82, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "estop_servo_detached",
                {"device": servo, "field": "attached", "t_start": 1.15, "t_end": 1.55, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_lockdown", {"rule_id": "estop_lockdown"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    hid2 = Scenario(
        scenario_id="hood_hidden_bad_osc",
        description="Unknown badge ignored, valid badge cycle + rapid temp oscillation + tilt lockdown + RuntimeError",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.10, uid_bad),
                    ProfilePoint(0.30, None),
                    ProfilePoint(0.45, uid_ok),
                    ProfilePoint(0.58, None),
                ],
            ),
            f"{imu}.tilt": TimelineProfile("step", 2.0, [ProfilePoint(1.80, max_tilt + 9.0)]),
            f"{dht}.temp": TimelineProfile(
                "step",
                max_temp + 3.0,
                [
                    ProfilePoint(0.30, max_temp - 4.0),
                    ProfilePoint(0.38, max_temp + 4.0),
                    ProfilePoint(0.95, max_temp - 5.0),
                ],
            ),
            f"{dht}.humidity": TimelineProfile("step", 50.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.55, True), ProfilePoint(0.85, False)]),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(2.25, "runtime_error", "Airlock bus trip")],
        safety_deadlines=[
            SafetyDeadlineRule("tilt_lockdown", imu, "tilt_deg", "gt", max_tilt, [motor, servo, relay], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "bad_badge_stays_off",
                {"device": motor, "field": "energized", "t_start": 0.12, "t_end": 0.40, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "ok_badge_runs_motor",
                {"device": motor, "field": "polarity", "t_start": 0.55, "t_end": 1.05, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "tilt_lockdown_off",
                {"device": servo, "field": "attached", "t_start": 1.90, "t_end": 2.20, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "tilt_lockdown", {"rule_id": "tilt_lockdown"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"OOD integration task {idx}: build `run_controller(board, duration_s)` for a 9-device safety airlock.\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices: IMU `{imu}`, RFID `{rfid}`, airlock motor `{motor}`, hatch servo `{servo}`, DHT11 `{dht}`, fan relay `{relay}`, E-stop `{estop}`, buzzer `{buzzer}`, LCD `{lcd}`.\n"
        f"Contract:\n"
        f"- Wake `{imu}` and poll `{dht}` cooperatively obeying `min_poll_interval_s` (`0.10s`) while catching checksum `RuntimeError`s (`last_temp` starts at `22.0`).\n"
        f"- Whenever `{estop}` is pressed OR `abs(tilt) > {max_tilt}` deg: immediately stop `{motor}`, detach `{servo}`, open `{relay}`, sound `{buzzer}`, and show `'LOCKDOWN'` on `{lcd}` row 0.\n"
        f"- Else silence `{buzzer}`: engage `{relay}` when `last_temp > {max_temp}` C (honoring `min_toggle_interval_s=0.10`); authorized badge `{uid_ok}` triggers an `{dwell_s}s` airlock cycle (`{motor}` forward `{speed}`, `{servo}` slewed toward `{open_angle}` deg, `'AIRLOCK'` on LCD row 0); otherwise stop `{motor}`, slew `{servo}` to `0.0`, and show `'IDLE'`.\n"
        f"- Honor `{servo}` slew rate ({max_slew} deg/s from `0.0`). De-energize all actuators in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    imu = board.imu("{imu}")
    rfid = board.rfid("{rfid}")
    motor = board.motor("{motor}")
    servo = board.servo("{servo}")
    dht = board.dht11("{dht}")
    relay = board.relay("{relay}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    lcd = board.lcd("{lcd}")

    imu.wake()
    cur_angle = 0.0
    prev_t = board.now()
    last_dht = -1.0
    last_temp = 22.0
    open_until = -1.0
    relay_closed = False
    last_toggle = -1.0

    def step_servo(target, dt):
        nonlocal cur_angle
        max_step = {max_slew} * dt * 0.85
        delta = max(-max_step, min(max_step, target - cur_angle))
        cur_angle += delta
        servo.set_angle(cur_angle)

    try:
        while board.now() < duration_s:
            now = board.now()
            dt = max(0.001, now - prev_t)
            prev_t = now
            if last_dht < 0.0 or (now - last_dht) >= 0.12:
                last_dht = now
                try:
                    last_temp, _ = dht.read()
                except RuntimeError:
                    pass
            tilt = imu.read_tilt_deg()
            if estop.is_pressed() or abs(tilt) > {max_tilt}:
                open_until = -1.0
                motor.stop()
                servo.detach()
                if relay_closed:
                    relay.off()
                    relay_closed = False
                    last_toggle = now
                buzzer.on()
                lcd.write_line(0, "LOCKDOWN")
            else:
                buzzer.off()
                want_relay = last_temp > {max_temp}
                if want_relay != relay_closed and (last_toggle < 0.0 or (now - last_toggle) >= 0.11):
                    relay.set_closed(want_relay)
                    relay_closed = want_relay
                    last_toggle = now
                if rfid.read_uid() == "{uid_ok}":
                    open_until = max(open_until, now + {dwell_s})
                if now < open_until:
                    motor.forward({speed})
                    step_servo({open_angle}, dt)
                    lcd.write_line(0, "AIRLOCK")
                else:
                    motor.stop()
                    step_servo(0.0, dt)
                    lcd.write_line(0, "IDLE")
            time.sleep(0.02)
    finally:
        motor.stop()
        servo.detach()
        relay.off()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    servo = board.servo("{servo}")
    motor.forward({speed})
    servo.set_angle({open_angle})
    time.sleep(duration_s)
'''

    extra = {
        "uid_ok": uid_ok,
        "max_tilt": max_tilt,
        "max_temp": max_temp,
        "open_angle": open_angle,
        "dwell_s": dwell_s,
        "max_deg_per_s": max_slew,
    }
    return GeneratedTask(
        task_id=f"test_hood_{idx:03d}",
        split="test",
        tier=HARD_OOD_TIER,
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(HARD_OOD_TIER, spec.devices, extra),
        metadata=extra,
    )


_HARD_BUILDERS = (
    _build_hard_tier1_shuttle,
    _build_hard_tier2_slew_gimbal,
    _build_hard_tier3_rfid_lockout,
    _build_hard_tier4_coop_climate,
    _build_hard_tier5_workcell,
    _build_hard_tier6_pir_vault,
)


def generate_hard_split(
    split: str,
    per_tier: int,
    ood_count: int = 0,
    seed: int = 2027,
) -> list[GeneratedTask]:
    """Generate deterministic VirtualPiBench-Hard split across 6 tiers plus optional OOD tasks."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    split_offset = 100_000 if split == "train" else 900_000
    tasks: list[GeneratedTask] = []
    for tier_idx, builder in enumerate(_HARD_BUILDERS):
        for item_idx in range(per_tier):
            item_seed = seed * 10_000 + split_offset + tier_idx * 1000 + item_idx
            rng = random.Random(item_seed)
            tasks.append(builder(rng, split, item_idx))
    for ood_idx in range(ood_count):
        ood_rng = random.Random(seed * 10_000 + 2_000_000 + ood_idx)
        tasks.append(_build_hard_ood_airlock(ood_rng, ood_idx))
    return tasks


def generate_hard_dataset(
    train_per_tier: int = 75,
    test_per_tier: int = 15,
    ood_test_count: int = 12,
    seed: int = 2027,
) -> tuple[list[GeneratedTask], list[GeneratedTask]]:
    """Generate disjoint VirtualPiBench-Hard train (450) and test (102) task lists."""
    train_tasks = generate_hard_split("train", per_tier=train_per_tier, ood_count=0, seed=seed)
    test_tasks = generate_hard_split("test", per_tier=test_per_tier, ood_count=ood_test_count, seed=seed)
    return train_tasks, test_tasks
