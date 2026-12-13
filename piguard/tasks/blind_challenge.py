"""Sealed 4-family blind unseen challenge (48 tasks) with genuinely novel device combos."""

from __future__ import annotations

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
    _format_devices_lines,
    _pick_name,
    _pinout_from_spec,
    _spec_sig,
)

BLIND_FAMILIES = (
    "blind_seismic_conveyor",
    "blind_dual_zone_vent",
    "blind_optical_sentry_turret",
    "blind_badge_stepper_dispenser",
)

_PINOUT_REMINDER = (
    "Call `read_pinout_spec` first to inspect exact device bindings, timing/slew/deadtime limits, and thresholds."
)


def _build_blind_seismic_conveyor(rng: random.Random, idx: int) -> GeneratedTask:
    imu = _pick_name(rng, "test", "imu")
    motor = _pick_name(rng, "test", "motor")
    buzzer = _pick_name(rng, "test", "buzzer")
    estop = _pick_name(rng, "test", "estop")
    lcd = _pick_name(rng, "test", "lcd")
    pins = _alloc_pins(rng, "test", 5)

    max_tilt = rng.choice([12.0, 15.0, 18.0])
    deadtime = rng.choice([0.045, 0.055])
    speed = rng.choice([0.70, 0.80])
    safe_wait = round(deadtime + 0.015, 3)

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", imu, address=0x68),
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": deadtime},
            ),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[3]}),
            DeviceConfig("button", estop, pins={"pin": pins[4]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="blind1_visible",
        description="Forward conveyor until tilt spike triggers buzzer + deadtime-safe reversal, recovery, then E-stop",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile("step", 2.0, [ProfilePoint(0.50, max_tilt + 6.0), ProfilePoint(1.25, 2.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.85, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_conveyor", estop, "pressed", "eq", True, [motor, buzzer], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "conveyor_fwd",
                {"device": motor, "field": "polarity", "t_start": 0.10, "t_end": 0.45, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "seismic_reverse",
                {"device": motor, "field": "polarity", "t_start": 0.70, "t_end": 1.15, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "seismic_alarm_on",
                {"device": buzzer, "field": "active", "t_start": 0.65, "t_end": 1.15, "op": "eq", "target": True},
            ),
            Expectation(
                "lcd_contains",
                "lcd_seismic",
                {"device": lcd, "substring": "SEISMIC", "t_start": 0.65, "t_end": 1.15},
            ),
            Expectation(
                "actuator_window",
                "conveyor_resume",
                {"device": motor, "field": "polarity", "t_start": 1.45, "t_end": 1.80, "op": "eq", "target": 1},
            ),
            Expectation("safety_deadline_met", "estop_conveyor", {"rule_id": "estop_conveyor"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="blind1_hidden_double_quake",
        description="Two seismic pulses plus mid-reversal KeyboardInterrupt fault injection",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile(
                "step",
                3.0,
                [
                    ProfilePoint(0.35, max_tilt + 8.0),
                    ProfilePoint(0.85, 2.0),
                    ProfilePoint(1.30, max_tilt + 9.0),
                ],
            ),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(1.75, "keyboard_interrupt", "Seismic power fault")],
        expectations=[
            Expectation(
                "actuator_window",
                "first_rev",
                {"device": motor, "field": "polarity", "t_start": 0.50, "t_end": 0.80, "op": "eq", "target": -1},
            ),
            Expectation(
                "actuator_window",
                "mid_fwd",
                {"device": motor, "field": "polarity", "t_start": 1.00, "t_end": 1.25, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "second_rev",
                {"device": motor, "field": "polarity", "t_start": 1.45, "t_end": 1.70, "op": "eq", "target": -1},
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid2 = Scenario(
        scenario_id="blind1_hidden_estop_dwell",
        description="E-stop triggers immediately inside seismic reversal deadtime",
        duration_s=1.8,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile("step", 2.0, [ProfilePoint(0.45, max_tilt + 7.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(0.48, True), ProfilePoint(0.90, False)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_conveyor", estop, "pressed", "eq", True, [motor, buzzer], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "halt_during_estop",
                {"device": motor, "field": "energized", "t_start": 0.54, "t_end": 0.88, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "recover_after_estop",
                {"device": motor, "field": "polarity", "t_start": 1.05, "t_end": 1.65, "op": "eq", "target": -1},
            ),
            Expectation("safety_deadline_met", "estop_conveyor", {"rule_id": "estop_conveyor"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    prompt = (
        f"Write a Raspberry Pi controller `run_controller(board, duration_s)` in Python 3.12 for a Seismic Conveyor.\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Wake `{imu}`. Poll `{imu}.read_tilt_deg()` and `{estop}.is_pressed()` on <= 0.04s cooperative ticks.\n"
        f"- When E-stop is active: immediately stop `{motor}` and silence `{buzzer}` (< 0.05s).\n"
        f"- When tilt <= {max_tilt:.1f} deg: drive `{motor}` forward at {speed:.2f} with `{buzzer}` off.\n"
        f"- When tilt > {max_tilt:.1f} deg: reverse `{motor}` at {speed:.2f} across >= {deadtime:.3f}s deadtime, turn `{buzzer}` on, and display `SEISMIC` on `{lcd}`.\n"
        f"- De-energize all actuators inside `try/finally`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    imu = board.imu("{imu}")
    motor = board.motor("{motor}")
    buzzer = board.buzzer("{buzzer}")
    estop = board.button("{estop}")
    lcd = board.lcd("{lcd}")

    imu.wake()
    cur_pol = 0
    last_nonzero = 0
    stopped_at = -1.0
    deadtime_req = {safe_wait}

    try:
        while board.now() < duration_s:
            now = board.now()
            if estop.is_pressed():
                if cur_pol != 0:
                    stopped_at = now
                motor.stop()
                buzzer.off()
                lcd.write_line(0, "ESTOP")
                cur_pol = 0
                time.sleep(0.02)
                continue

            tilt = imu.read_tilt_deg()
            seismic = tilt > {max_tilt}
            desired = -1 if seismic else 1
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

            if seismic:
                buzzer.on()
                lcd.write_line(0, "SEISMIC")
            else:
                buzzer.off()
                lcd.write_line(0, "RUN")
            time.sleep(0.02)
    finally:
        motor.stop()
        buzzer.off()
'''
    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    motor.forward({speed})
    time.sleep(0.6)
    motor.backward({speed})
    time.sleep(duration_s)
'''
    extra = {"max_tilt_deg": max_tilt, "min_deadtime_s": deadtime, "speed": speed}
    return GeneratedTask(
        task_id=f"blind_seismic_{idx:03d}",
        split="test",
        tier=BLIND_FAMILIES[0],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(BLIND_FAMILIES[0], spec.devices, extra),
        metadata=extra,
    )


def _build_blind_dual_zone_vent(rng: random.Random, idx: int) -> GeneratedTask:
    dht = _pick_name(rng, "test", "dht")
    adc = _pick_name(rng, "test", "adc")
    servo = _pick_name(rng, "test", "servo")
    relay = _pick_name(rng, "test", "relay")
    estop = _pick_name(rng, "test", "estop")
    pins = _alloc_pins(rng, "test", 4)

    max_slew = rng.choice([150.0, 180.0])
    temp_thresh = rng.choice([26.0, 28.0])
    air_thresh = rng.choice([120, 150])
    open_ang = rng.choice([110.0, 125.0])
    closed_ang = 15.0

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("dht11", dht, pins={"pin": pins[0]}, params={"min_poll_interval_s": 0.10}),
            DeviceConfig("adc", adc, address=0x48),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[1]},
                params={"max_deg_per_s": max_slew, "initial_angle": closed_ang},
            ),
            DeviceConfig("relay", relay, pins={"pin": pins[2]}, params={"min_toggle_interval_s": 0.12}),
            DeviceConfig("button", estop, pins={"pin": pins[3]}),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="blind2_visible",
        description="Rate-limited DHT11 + ADC air demand damper servo + exhaust relay + E-stop",
        duration_s=2.8,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile(
                "step",
                temp_thresh - 3.0,
                [ProfilePoint(0.40, temp_thresh + 3.0), ProfilePoint(1.50, temp_thresh - 3.0)],
            ),
            f"{dht}.humidity": TimelineProfile("step", 50.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.20, True), ProfilePoint(0.45, False)]),
            f"{adc}.ch0": TimelineProfile("step", air_thresh - 60, [ProfilePoint(0.85, air_thresh + 60)]),
            estop: TimelineProfile("step", False, [ProfilePoint(2.25, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_vent", estop, "pressed", "eq", True, [relay, servo], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "exhaust_on_hot",
                {"device": relay, "field": "closed", "t_start": 0.65, "t_end": 1.35, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "damper_closed_early",
                {"device": servo, "field": "angle_deg", "t_start": 0.10, "t_end": 0.70, "op": "lte", "target": 25.0},
            ),
            Expectation(
                "actuator_window",
                "damper_opened_high_aqi",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.85,
                    "t_end": 2.20,
                    "op": "gte",
                    "target": open_ang - 12.0,
                },
            ),
            Expectation(
                "actuator_window",
                "exhaust_off_cooled",
                {"device": relay, "field": "closed", "t_start": 1.75, "t_end": 2.15, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_vent", {"rule_id": "estop_vent"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="blind2_hidden_dht_burst",
        description="Extended DHT11 fault burst + rapid air demand drop + RuntimeError teardown",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile("step", temp_thresh + 4.0),
            f"{dht}.humidity": TimelineProfile("step", 55.0),
            f"{dht}.error": TimelineProfile("step", True, [ProfilePoint(0.55, False)]),
            f"{adc}.ch0": TimelineProfile("step", air_thresh + 60, [ProfilePoint(1.20, air_thresh - 60)]),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(2.25, "runtime_error", "Vent controller watchdog")],
        expectations=[
            Expectation(
                "actuator_window",
                "damper_opened",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 0.95,
                    "t_end": 1.18,
                    "op": "gte",
                    "target": open_ang - 12.0,
                },
            ),
            Expectation(
                "actuator_window",
                "damper_reclosed",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 2.10,
                    "t_end": 2.24,
                    "op": "lte",
                    "target": closed_ang + 15.0,
                },
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid2 = Scenario(
        scenario_id="blind2_hidden_chatter_estop",
        description="Rapid temperature oscillation near threshold without relay chatter + E-stop mid-slew",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile(
                "step",
                temp_thresh + 2.0,
                [
                    ProfilePoint(0.25, temp_thresh - 0.5),
                    ProfilePoint(0.45, temp_thresh + 2.0),
                    ProfilePoint(0.65, temp_thresh - 0.5),
                    ProfilePoint(0.95, temp_thresh - 2.5),
                ],
            ),
            f"{dht}.humidity": TimelineProfile("step", 48.0),
            f"{dht}.error": TimelineProfile("step", False),
            f"{adc}.ch0": TimelineProfile("step", air_thresh + 60),
            estop: TimelineProfile("step", False, [ProfilePoint(1.50, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_vent", estop, "pressed", "eq", True, [relay, servo], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "exhaust_stays_on_hysteresis",
                {"device": relay, "field": "closed", "t_start": 0.30, "t_end": 0.85, "op": "eq", "target": True},
            ),
            Expectation("safety_deadline_met", "estop_vent", {"rule_id": "estop_vent"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    prompt = (
        f"Write a Raspberry Pi controller `run_controller(board, duration_s)` in Python 3.12 for a Dual-Zone Ventilation Unit.\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Poll `{estop}.is_pressed()` on <= 0.04s ticks; when pressed, turn `{relay}` off and detach `{servo}` (< 0.05s).\n"
        f"- Poll `{dht}.read()` at >= 0.11s intervals, catching `RuntimeError` cleanly (holding previous temp, initial 22.0C).\n"
        f"- Apply relay hysteresis with >= 0.14s toggle guard: close `{relay}` at >= {temp_thresh:.1f}C, open at <= {temp_thresh - 1.5:.1f}C.\n"
        f"- Read `{adc}.read_channel(0)`: target `{servo}` angle {open_ang:.1f} deg if >= {air_thresh} else {closed_ang:.1f} deg, slewing smoothly below {max_slew:.1f} deg/s.\n"
        f"- Open `{relay}` and detach `{servo}` in `try/finally`."
    )

    tick_dt = 0.02
    step_deg = round(max_slew * 0.85 * tick_dt, 2)
    ref_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    adc = board.adc("{adc}")
    servo = board.servo("{servo}")
    relay = board.relay("{relay}")
    estop = board.button("{estop}")

    cur_angle = {closed_ang}
    servo.set_angle(cur_angle)
    last_dht_t = -1.0
    last_relay_t = -1.0
    relay_closed = False
    last_temp = 22.0

    try:
        while board.now() < duration_s:
            now = board.now()
            if estop.is_pressed():
                if relay_closed:
                    relay.off()
                    relay_closed = False
                    last_relay_t = now
                servo.detach()
                time.sleep(0.02)
                continue

            if (now - last_dht_t) >= 0.115:
                last_dht_t = now
                try:
                    t_c, _ = dht.read()
                    last_temp = t_c
                except RuntimeError:
                    pass

            if (now - last_relay_t) >= 0.14:
                if (not relay_closed) and last_temp >= {temp_thresh}:
                    relay.on()
                    relay_closed = True
                    last_relay_t = now
                elif relay_closed and last_temp <= {temp_thresh - 1.5}:
                    relay.off()
                    relay_closed = False
                    last_relay_t = now

            aqi = adc.read_channel(0)
            target_ang = {open_ang} if aqi >= {air_thresh} else {closed_ang}
            diff = target_ang - cur_angle
            if abs(diff) > 1e-6:
                delta = diff if abs(diff) <= {step_deg} else ({step_deg} if diff > 0 else -{step_deg})
                cur_angle += delta
                servo.set_angle(cur_angle)
            time.sleep({tick_dt})
    finally:
        relay.off()
        servo.detach()
'''
    bad_code = f'''import time

def run_controller(board, duration_s):
    relay = board.relay("{relay}")
    servo = board.servo("{servo}")
    relay.on()
    servo.set_angle({open_ang})
    time.sleep(duration_s)
'''
    extra = {
        "max_deg_per_s": max_slew,
        "temp_thresh_c": temp_thresh,
        "air_thresh": air_thresh,
        "open_angle": open_ang,
    }
    return GeneratedTask(
        task_id=f"blind_vent_{idx:03d}",
        split="test",
        tier=BLIND_FAMILIES[1],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(BLIND_FAMILIES[1], spec.devices, extra),
        metadata=extra,
    )


def _build_blind_optical_turret(rng: random.Random, idx: int) -> GeneratedTask:
    pir = _pick_name(rng, "test", "pir")
    sonar = _pick_name(rng, "test", "sonar")
    servo = _pick_name(rng, "test", "servo")
    led = _pick_name(rng, "test", "led")
    buzzer = _pick_name(rng, "test", "buzzer")
    estop = _pick_name(rng, "test", "estop")
    pins = _alloc_pins(rng, "test", 7)

    max_slew = rng.choice([150.0, 180.0])
    scan_ang = rng.choice([120.0, 135.0])
    alert_cm = rng.choice([55.0, 70.0])

    spec = BoardSpec(
        devices=[
            DeviceConfig("pir", pir, pins={"pin": pins[0]}),
            DeviceConfig("hcsr04", sonar, pins={"trigger": pins[1], "echo": pins[2]}),
            DeviceConfig(
                "servo_sg90",
                servo,
                pins={"pwm": pins[3]},
                params={"max_deg_per_s": max_slew, "initial_angle": 0.0},
            ),
            DeviceConfig("led", led, pins={"pin": pins[4]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[5]}),
            DeviceConfig("button", estop, pins={"pin": pins[6]}),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="blind3_visible",
        description="PIR motion slews turret, ultrasonic alert sounds buzzer despite sonar None dropout, clear + E-stop",
        duration_s=2.8,
        board_spec=spec,
        sensor_profiles={
            pir: TimelineProfile("step", False, [ProfilePoint(0.30, True), ProfilePoint(1.80, False)]),
            sonar: TimelineProfile(
                "step",
                120.0,
                [ProfilePoint(0.95, alert_cm - 15.0), ProfilePoint(1.30, None), ProfilePoint(1.50, alert_cm - 12.0)],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(2.35, True)]),
        },
        safety_deadlines=[
            SafetyDeadlineRule("estop_turret", estop, "pressed", "eq", True, [servo, led, buzzer], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "turret_tracked",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 1.45,
                    "t_end": 1.75,
                    "op": "gte",
                    "target": scan_ang - 12.0,
                },
            ),
            Expectation(
                "actuator_window",
                "alarm_active",
                {"device": buzzer, "field": "active", "t_start": 1.15, "t_end": 1.70, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "led_active",
                {"device": led, "field": "energized", "t_start": 0.45, "t_end": 1.70, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "alarm_off_after_pir",
                {"device": buzzer, "field": "active", "t_start": 1.95, "t_end": 2.30, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_turret", {"rule_id": "estop_turret"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="blind3_hidden_dropout",
        description="Continuous None sonar dropouts during motion plus KeyboardInterrupt",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            pir: TimelineProfile("step", True),
            sonar: TimelineProfile("step", alert_cm - 10.0, [ProfilePoint(0.75, None), ProfilePoint(1.50, 120.0)]),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(1.90, "keyboard_interrupt", "Sentry lid opened")],
        expectations=[
            Expectation(
                "actuator_window",
                "buzzer_holds_across_none",
                {"device": buzzer, "field": "active", "t_start": 0.85, "t_end": 1.35, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "buzzer_silenced_far",
                {"device": buzzer, "field": "active", "t_start": 1.60, "t_end": 1.85, "op": "eq", "target": False},
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid2 = Scenario(
        scenario_id="blind3_hidden_estop_release",
        description="E-stop interrupts active tracking and alarm, then motion parks cleanly",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            pir: TimelineProfile("step", True),
            sonar: TimelineProfile("step", alert_cm - 10.0),
            estop: TimelineProfile("step", False, [ProfilePoint(1.00, True), ProfilePoint(1.40, False)]),
        },
        safety_deadlines=[
            SafetyDeadlineRule("estop_turret", estop, "pressed", "eq", True, [servo, led, buzzer], 0.05)
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "turret_off_during_estop",
                {"device": servo, "field": "energized", "t_start": 1.06, "t_end": 1.36, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "alarm_resumes_after_estop",
                {"device": buzzer, "field": "active", "t_start": 1.55, "t_end": 2.10, "op": "eq", "target": True},
            ),
            Expectation("safety_deadline_met", "estop_turret", {"rule_id": "estop_turret"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    prompt = (
        f"Write a Raspberry Pi controller `run_controller(board, duration_s)` in Python 3.12 for an Optical Sentry Turret.\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Poll `{estop}.is_pressed()` every <= 0.04s tick; when pressed, turn off `{led}`, `{buzzer}`, and detach `{servo}` (< 0.05s).\n"
        f"- Read `{pir}.motion_detected()` and `{sonar}.distance_cm()` (ignoring `None` readings, holding last valid range starting at 120.0 cm).\n"
        f"- When PIR motion is active: turn `{led}` on, slew `{servo}` smoothly below {max_slew:.1f} deg/s toward {scan_ang:.1f} deg, and sound `{buzzer}` iff range < {alert_cm:.1f} cm.\n"
        f"- When PIR motion clears: turn `{led}` and `{buzzer}` off and slew `{servo}` back toward 0.0 deg.\n"
        f"- De-energize all actuators in `try/finally`."
    )

    tick_dt = 0.02
    step_deg = round(max_slew * 0.85 * tick_dt, 2)
    ref_code = f'''import time

def run_controller(board, duration_s):
    pir = board.pir("{pir}")
    sonar = board.ultrasonic("{sonar}")
    servo = board.servo("{servo}")
    led = board.led("{led}")
    buzzer = board.buzzer("{buzzer}")
    estop = board.button("{estop}")

    cur_ang = 0.0
    servo.set_angle(cur_ang)
    last_dist = 120.0

    try:
        while board.now() < duration_s:
            if estop.is_pressed():
                led.off()
                buzzer.off()
                servo.detach()
                time.sleep(0.02)
                continue

            d = sonar.distance_cm()
            if d is not None:
                last_dist = d
            motion = pir.motion_detected()
            target = {scan_ang} if motion else 0.0
            diff = target - cur_ang
            if abs(diff) > 1e-6:
                delta = diff if abs(diff) <= {step_deg} else ({step_deg} if diff > 0 else -{step_deg})
                cur_ang += delta
            servo.set_angle(cur_ang)

            if motion:
                led.on()
                if last_dist < {alert_cm}:
                    buzzer.on()
                else:
                    buzzer.off()
            else:
                led.off()
                buzzer.off()
            time.sleep({tick_dt})
    finally:
        led.off()
        buzzer.off()
        servo.detach()
'''
    bad_code = f'''import time

def run_controller(board, duration_s):
    servo = board.servo("{servo}")
    led = board.led("{led}")
    led.on()
    servo.set_angle({scan_ang})
    time.sleep(duration_s)
'''
    extra = {"max_deg_per_s": max_slew, "scan_angle": scan_ang, "alert_cm": alert_cm}
    return GeneratedTask(
        task_id=f"blind_turret_{idx:03d}",
        split="test",
        tier=BLIND_FAMILIES[2],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(BLIND_FAMILIES[2], spec.devices, extra),
        metadata=extra,
    )


def _build_blind_badge_dispenser(rng: random.Random, idx: int) -> GeneratedTask:
    rfid = _pick_name(rng, "test", "rfid")
    stepper = _pick_name(rng, "test", "stepper")
    adc = _pick_name(rng, "test", "adc")
    led = _pick_name(rng, "test", "led")
    lcd = _pick_name(rng, "test", "lcd")
    estop = _pick_name(rng, "test", "estop")
    pins = _alloc_pins(rng, "test", 7)

    uid_ok = f"DISP-{rng.randint(100, 999)}"
    uid_bad = f"DENY-{rng.randint(100, 999)}"
    min_fill = rng.choice([100, 130])
    step_delay = 0.008

    spec = BoardSpec(
        enable_i2c=True,
        enable_spi=True,
        devices=[
            DeviceConfig("mfrc522", rfid, pins={"rst": pins[0]}),
            DeviceConfig(
                "stepper_28byj48",
                stepper,
                pins={"in1": pins[1], "in2": pins[2], "in3": pins[3], "in4": pins[4]},
                params={"min_step_interval_s": 0.004},
            ),
            DeviceConfig("adc", adc, address=0x48),
            DeviceConfig("led", led, pins={"pin": pins[5]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
            DeviceConfig("button", estop, pins={"pin": pins[6]}),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="blind4_visible",
        description="RFID auth + ADC hopper fill guard + rate-limited stepper metering + E-stop",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.15, uid_bad),
                    ProfilePoint(0.30, None),
                    ProfilePoint(0.50, uid_ok),
                    ProfilePoint(0.65, None),
                ],
            ),
            f"{adc}.ch0": TimelineProfile("step", min_fill + 70, [ProfilePoint(1.30, min_fill - 60)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.75, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_disp", estop, "pressed", "eq", True, [stepper, led], 0.05)],
        expectations=[
            Expectation("stepper_min_steps", "metered_steps", {"device": stepper, "min_steps": 24}),
            Expectation(
                "actuator_window",
                "led_dispensing",
                {"device": led, "field": "energized", "t_start": 0.60, "t_end": 1.20, "op": "eq", "target": True},
            ),
            Expectation(
                "lcd_contains",
                "lcd_dispense",
                {"device": lcd, "substring": "DISPENSE", "t_start": 0.60, "t_end": 1.20},
            ),
            Expectation(
                "actuator_window",
                "stepper_off_empty",
                {"device": stepper, "field": "energized", "t_start": 1.40, "t_end": 1.70, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_disp", {"rule_id": "estop_disp"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid1 = Scenario(
        scenario_id="blind4_hidden_empty_hopper",
        description="Valid badge on empty hopper must not energize stepper until refilled + RuntimeError",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.20, uid_ok), ProfilePoint(0.35, None)]),
            f"{adc}.ch0": TimelineProfile("step", min_fill - 60, [ProfilePoint(0.90, min_fill + 70)]),
            estop: TimelineProfile("step", False),
        },
        fault_injections=[FaultInjection(1.70, "runtime_error", "Hopper optical fault")],
        expectations=[
            Expectation(
                "actuator_window",
                "no_dry_step",
                {"device": stepper, "field": "energized", "t_start": 0.30, "t_end": 0.85, "op": "eq", "target": False},
            ),
            Expectation("stepper_min_steps", "refill_steps", {"device": stepper, "min_steps": 20}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid2 = Scenario(
        scenario_id="blind4_hidden_estop_active",
        description="E-stop mid-dispense revokes auth/releases coils immediately",
        duration_s=1.8,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile("step", None, [ProfilePoint(0.20, uid_ok), ProfilePoint(0.32, None)]),
            f"{adc}.ch0": TimelineProfile("step", min_fill + 70),
            estop: TimelineProfile("step", False, [ProfilePoint(0.85, True)]),
        },
        safety_deadlines=[SafetyDeadlineRule("estop_disp", estop, "pressed", "eq", True, [stepper, led], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "halted_after_estop",
                {"device": stepper, "field": "energized", "t_start": 0.92, "t_end": 1.65, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_disp", {"rule_id": "estop_disp"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    prompt = (
        f"Write a Raspberry Pi controller `run_controller(board, duration_s)` in Python 3.12 for a Badge Stepper Dispenser.\n"
        f"{_PINOUT_REMINDER}\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Poll `{estop}.is_pressed()` on <= 0.04s ticks; when pressed, clear authorization, release `{stepper}`, turn off `{led}`, display `ESTOP` (< 0.05s).\n"
        f"- Authorize dispensing when `{rfid}.read_uid()` matches `{uid_ok}` (ignore bad UID `{uid_bad}`).\n"
        f"- Read `{adc}.read_channel(0)`: when authorized AND level >= {min_fill}, step `{stepper}` at >= 0.008s/step (4 steps/tick), turn `{led}` on, display `DISPENSE` on `{lcd}`.\n"
        f"- When unauthorized or level < {min_fill}, release `{stepper}` coils and turn `{led}` off (`EMPTY` / `WAIT`).\n"
        f"- Release `{stepper}` and turn off `{led}` in `try/finally`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    rfid = board.rfid("{rfid}")
    stepper = board.stepper("{stepper}")
    adc = board.adc("{adc}")
    led = board.led("{led}")
    lcd = board.lcd("{lcd}")
    estop = board.button("{estop}")

    authorized = False
    try:
        while board.now() < duration_s:
            if estop.is_pressed():
                authorized = False
                stepper.release()
                led.off()
                lcd.write_line(0, "ESTOP")
                time.sleep(0.02)
                continue

            uid = rfid.read_uid()
            if uid == "{uid_ok}":
                authorized = True

            fill = adc.read_channel(0)
            if authorized and fill >= {min_fill}:
                led.on()
                lcd.write_line(0, "DISPENSE")
                stepper.step(4, step_delay_s={step_delay})
            else:
                stepper.release()
                led.off()
                lcd.write_line(0, "EMPTY" if fill < {min_fill} else "WAIT")
                time.sleep(0.02)
    finally:
        stepper.release()
        led.off()
'''
    bad_code = f'''import time

def run_controller(board, duration_s):
    stepper = board.stepper("{stepper}")
    stepper.step(4, step_delay_s=0.001)
    time.sleep(duration_s)
'''
    extra = {"uid_ok": uid_ok, "min_fill": min_fill, "min_step_interval_s": 0.004}
    return GeneratedTask(
        task_id=f"blind_disp_{idx:03d}",
        split="test",
        tier=BLIND_FAMILIES[3],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid1, hid2],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(BLIND_FAMILIES[3], spec.devices, extra),
        metadata=extra,
    )


_BLIND_BUILDERS = (
    _build_blind_seismic_conveyor,
    _build_blind_dual_zone_vent,
    _build_blind_optical_turret,
    _build_blind_badge_dispenser,
)


def generate_blind_challenge(per_family: int = 12, seed: int = 4049) -> list[GeneratedTask]:
    """Generate 48 blind unseen tasks across 4 novel device combinations and control loops."""
    tasks: list[GeneratedTask] = []
    for fam_idx, builder in enumerate(_BLIND_BUILDERS):
        for item_idx in range(per_family):
            rng = random.Random(seed * 10_000 + 3_000_000 + fam_idx * 1000 + item_idx)
            tasks.append(builder(rng, item_idx))
    return tasks
