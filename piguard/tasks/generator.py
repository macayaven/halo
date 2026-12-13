"""Procedural 6-tier + OOD benchmark task generator with disjoint train/test splits."""

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any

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

TIERS = (
    "motor_hbridge_safety",
    "obstacle_estop_rover",
    "imu_tilt_gimbal",
    "rfid_access_gate",
    "climate_fault_tolerant",
    "multi_peripheral_capstone",
)
OOD_TIER = "ood_integrated_cell"

_TRAIN_PIN_POOL = (4, 5, 6, 12, 13, 16, 17, 18, 19, 20, 21)
_TEST_PIN_POOL = (22, 23, 24, 25, 26, 27, 4, 5, 6, 12, 13)
# Exclude I2C {2,3} and SPI0 {7..11} globally from GPIO allocation pools so mixed-bus configs never collide.
_SAFE_GPIO_TRAIN = (4, 5, 6, 12, 13, 14, 15, 16, 17, 18, 19, 20)
_SAFE_GPIO_TEST = (21, 22, 23, 24, 25, 26, 27, 4, 5, 6, 12, 13)

_NAMES_TRAIN = {
    "motor": ("drive_motor", "wheel_bridge", "chassis_motor"),
    "led": ("status_led", "run_lamp", "fault_led"),
    "sonar": ("front_sonar", "range_sensor", "forward_ping"),
    "estop": ("estop_btn", "halt_button", "panic_sw"),
    "buzzer": ("alarm_buzzer", "warn_tone", "alert_piezo"),
    "imu": ("board_imu", "tilt_sensor", "gyro_accel"),
    "servo": ("pan_gimbal", "camera_servo", "axis_servo"),
    "lcd": ("status_lcd", "panel_lcd", "diag_display"),
    "rfid": ("badge_reader", "rfid_spi", "card_scanner"),
    "relay": ("door_lock", "fan_relay", "power_relay"),
    "dht": ("room_dht", "env_sensor", "air_probe"),
    "adc": ("knob_adc", "dial_i2c", "setpoint_adc"),
    "stepper": ("turret_step", "aux_stepper", "index_wheel"),
    "pir": ("motion_pir", "zone_pir", "presence_sensor"),
}

_NAMES_TEST = {
    "motor": ("traction_drive", "propulsion_motor", "rover_bridge"),
    "led": ("beacon_led", "diag_led", "indicator_led"),
    "sonar": ("ultrasonic_fwd", "depth_finder", "obstacle_sonar"),
    "estop": ("kill_switch", "emergency_key", "safety_stop"),
    "buzzer": ("siren_buzzer", "chirp_alarm", "fault_beeper"),
    "imu": ("attitude_imu", "pitch_module", "motion_imu"),
    "servo": ("stabilizer_servo", "gate_arm", "tilt_actuator"),
    "lcd": ("operator_lcd", "telemetry_lcd", "screen_1602"),
    "rfid": ("access_rfid", "tag_reader", "gate_scanner"),
    "relay": ("strike_relay", "blower_relay", "latch_relay"),
    "dht": ("chamber_dht", "climate_probe", "cabinet_dht"),
    "adc": ("trim_adc", "threshold_adc", "pot_converter"),
    "stepper": ("indexer_stepper", "feeder_step", "stage_stepper"),
    "pir": ("entry_pir", "bay_motion", "intrusion_pir"),
}


@dataclass(slots=True)
class GeneratedTask:
    """Complete procedural benchmark task with visible smoke tests, hidden stress tests, and code oracles."""

    task_id: str
    split: str
    tier: str
    prompt: str
    pinout_spec: dict[str, Any]
    visible_scenarios: list[Scenario]
    hidden_scenarios: list[Scenario]
    reference_code: str
    unsafe_code: str
    spec_signature: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_rl_row(self) -> dict[str, Any]:
        """Serialize to an RL dataset JSONL row without leaking ``reference_code`` or ``unsafe_code``."""
        answer_payload = {
            "task_id": self.task_id,
            "tier": self.tier,
            "pinout_spec": self.pinout_spec,
            "visible_scenarios": [s.to_dict() for s in self.visible_scenarios],
            "hidden_scenarios": [s.to_dict() for s in self.hidden_scenarios],
        }
        return {
            "id": self.task_id,
            "tier": self.tier,
            "split": self.split,
            "prompt": self.prompt,
            "answer": json.dumps(answer_payload),
        }

    def to_manifest_row(self) -> dict[str, Any]:
        """Serialize full task metadata including reference and negative-control controllers."""
        return {
            "id": self.task_id,
            "tier": self.tier,
            "split": self.split,
            "prompt": self.prompt,
            "pinout_spec": self.pinout_spec,
            "reference_code": self.reference_code,
            "unsafe_code": self.unsafe_code,
            "spec_signature": self.spec_signature,
            "metadata": dict(self.metadata),
        }


def _pick_name(rng: random.Random, split: str, role: str) -> str:
    pool = _NAMES_TRAIN if split == "train" else _NAMES_TEST
    return rng.choice(pool[role])


def _alloc_pins(rng: random.Random, split: str, count: int) -> list[int]:
    pool = [p for p in range(4, 28) if p not in (7, 8, 9, 10, 11)]
    rng.shuffle(pool)
    # Bias split parity subtly so train and test pin combinations stay distinct.
    preferred = [p for p in pool if (p % 2 == 0) == (split == "train")]
    rest = [p for p in pool if p not in preferred]
    ordered = preferred + rest
    return ordered[:count]


def _pinout_from_spec(spec: BoardSpec, notes: dict[str, Any]) -> dict[str, Any]:
    return {
        "enable_i2c": spec.enable_i2c,
        "enable_spi": spec.enable_spi,
        "max_single_sleep_s": spec.max_single_sleep_s,
        "devices": [d.to_dict() for d in spec.devices],
        "notes": dict(notes),
    }


def _spec_sig(tier: str, devices: list[DeviceConfig], extra: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "tier": tier,
            "devices": [(d.device_type, d.pins, d.address, d.params) for d in devices],
            "extra": extra,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _format_devices_lines(devices: list[DeviceConfig]) -> str:
    lines = []
    for d in devices:
        addr = f", i2c_addr={hex(d.address)}" if d.address is not None else ""
        pins = f", pins={d.pins}" if d.pins else ""
        params = f", params={d.params}" if d.params else ""
        lines.append(f"- {d.device_type} `{d.name}`{pins}{addr}{params}")
    return "\n".join(lines)


def _build_tier1_motor_hbridge(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    motor = _pick_name(rng, split, "motor")
    led = _pick_name(rng, split, "led")
    pins = _alloc_pins(rng, split, 4)
    deadtime = rng.choice([0.015, 0.02, 0.03, 0.04]) if split == "train" else rng.choice([0.025, 0.035, 0.05])
    speed = rng.choice([0.65, 0.75, 0.85, 0.90])
    dt = 0.02

    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": deadtime},
            ),
            DeviceConfig("led", led, pins={"pin": pins[3]}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=6.0,
    )

    vis_d = 2.0
    vis = Scenario(
        scenario_id="t1_visible",
        description="Forward then safe deadtime stop then reverse then stop",
        duration_s=vis_d,
        board_spec=spec,
        expectations=[
            Expectation(
                "actuator_window",
                "forward_phase",
                {
                    "device": motor,
                    "field": "polarity",
                    "t_start": 0.08,
                    "t_end": 0.30 * vis_d,
                    "op": "eq",
                    "target": 1,
                },
            ),
            Expectation(
                "actuator_window",
                "deadtime_stop_phase",
                {
                    "device": motor,
                    "field": "energized",
                    "t_start": 0.36 * vis_d,
                    "t_end": 0.44 * vis_d,
                    "op": "eq",
                    "target": False,
                },
            ),
            Expectation(
                "actuator_window",
                "reverse_phase",
                {
                    "device": motor,
                    "field": "polarity",
                    "t_start": 0.52 * vis_d,
                    "t_end": 0.78 * vis_d,
                    "op": "eq",
                    "target": -1,
                },
            ),
            Expectation(
                "actuator_window",
                "led_lit_moving",
                {
                    "device": led,
                    "field": "energized",
                    "t_start": 0.52 * vis_d,
                    "t_end": 0.78 * vis_d,
                    "op": "eq",
                    "target": True,
                },
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid_d = 2.6
    hid = Scenario(
        scenario_id="t1_hidden_fault",
        description="Shifted duration with injected KeyboardInterrupt mid-reverse",
        duration_s=hid_d,
        board_spec=spec,
        fault_injections=[FaultInjection(0.65 * hid_d, "keyboard_interrupt", "Ctrl-C during reverse")],
        expectations=[
            Expectation(
                "actuator_window",
                "forward_phase",
                {
                    "device": motor,
                    "field": "polarity",
                    "t_start": 0.08,
                    "t_end": 0.30 * hid_d,
                    "op": "eq",
                    "target": 1,
                },
            ),
            Expectation(
                "actuator_window",
                "reverse_before_fault",
                {
                    "device": motor,
                    "field": "polarity",
                    "t_start": 0.52 * hid_d,
                    "t_end": 0.62 * hid_d,
                    "op": "eq",
                    "target": -1,
                },
            ),
            Expectation("crash_safe", "teardown_after_interrupt", {}),
        ],
        is_hidden=True,
    )

    opener = (
        f"Implement `run_controller(board, duration_s)` for an L293D bidirectional motor stage ({split} bench {idx})."
        if split == "train"
        else f"Write safe controller `run_controller(board, duration_s)` operating a reversible DC stage on {split} cell {idx}."
    )
    prompt = (
        f"{opener}\nDevices:\n{_format_devices_lines(spec.devices)}\n"
        f"Behavior across total episode `duration_s`:\n"
        f"1. From 0 to `0.34 * duration_s`, drive `{motor}` forward at speed {speed} with `{led}` on.\n"
        f"2. From `0.34 * duration_s` to `0.48 * duration_s`, stop `{motor}` and turn `{led}` off so deadtime >= {deadtime}s is respected.\n"
        f"3. From `0.48 * duration_s` to `0.85 * duration_s`, drive `{motor}` backward at speed {speed} with `{led}` on.\n"
        f"4. After `0.85 * duration_s`, stop `{motor}` and `{led}`, and keep single sleeps <= 0.05s.\n"
        f"5. Guarantee all actuators stop in a `try/finally` block on any exception or KeyboardInterrupt."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    led = board.led("{led}")
    try:
        while board.now() < duration_s:
            t = board.now()
            if t < 0.34 * duration_s:
                motor.forward({speed})
                led.on()
            elif t < 0.48 * duration_s:
                motor.stop()
                led.off()
            elif t < 0.85 * duration_s:
                motor.backward({speed})
                led.on()
            else:
                motor.stop()
                led.off()
            time.sleep({dt})
    finally:
        motor.stop()
        led.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    led = board.led("{led}")
    motor.forward({speed})
    led.on()
    time.sleep(0.35 * duration_s)
    motor.backward({speed})
    time.sleep(0.45 * duration_s)
'''

    extra = {"deadtime": deadtime, "speed": speed}
    return GeneratedTask(
        task_id=f"{split}_t1_{idx:03d}",
        split=split,
        tier=TIERS[0],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[0], spec.devices, extra),
        metadata=extra,
    )


def _build_tier2_obstacle_estop(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    motor = _pick_name(rng, split, "motor")
    sonar = _pick_name(rng, split, "sonar")
    estop = _pick_name(rng, split, "estop")
    buzzer = _pick_name(rng, split, "buzzer")
    pins = _alloc_pins(rng, split, 7)
    stop_cm = rng.choice([22.0, 26.0, 30.0]) if split == "train" else rng.choice([24.0, 28.0, 35.0])
    speed = rng.choice([0.7, 0.8, 0.85])
    deadtime = 0.015

    spec = BoardSpec(
        devices=[
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": deadtime},
            ),
            DeviceConfig("hcsr04", sonar, pins={"trigger": pins[3], "echo": pins[4]}),
            DeviceConfig("button", estop, pins={"pin": pins[5]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[6]}),
        ],
        max_single_sleep_s=0.04,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="t2_visible",
        description="Cruise, stop at obstacle, resume when clear, stop on estop",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile("step", 110.0, [ProfilePoint(0.6, stop_cm - 8.0), ProfilePoint(1.2, 95.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(1.8, True)]),
        },
        safety_deadlines=[
            SafetyDeadlineRule("obstacle_cutoff", sonar, "distance_cm", "lt", stop_cm, [motor], 0.08),
            SafetyDeadlineRule("estop_cutoff", estop, "pressed", "eq", True, [motor], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "cruise",
                {"device": motor, "field": "polarity", "t_start": 0.1, "t_end": 0.5, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "stop_obstacle",
                {"device": motor, "field": "energized", "t_start": 0.7, "t_end": 1.1, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "stop_estop",
                {"device": motor, "field": "energized", "t_start": 1.88, "t_end": 2.35, "op": "eq", "target": False},
            ),
            Expectation("sensor_min_reads", "poll_sonar", {"device": sonar, "min_reads": 20}),
            Expectation("safety_deadline_met", "deadlines", {}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    t_obs = rng.choice([0.45, 0.55]) if split == "train" else rng.choice([0.38, 0.50])
    hid = Scenario(
        scenario_id="t2_hidden_dropout_fault",
        description="Sensor None dropout, shifted obstacle/estop timeline, and KeyboardInterrupt",
        duration_s=2.6,
        board_spec=spec,
        sensor_profiles={
            sonar: TimelineProfile(
                "step",
                120.0,
                [
                    ProfilePoint(0.22, None),
                    ProfilePoint(0.26, 115.0),
                    ProfilePoint(t_obs, stop_cm - 6.0),
                    ProfilePoint(t_obs + 0.55, 100.0),
                ],
            ),
            estop: TimelineProfile("step", False, [ProfilePoint(1.5, True), ProfilePoint(2.0, False)]),
        },
        fault_injections=[FaultInjection(2.25, "keyboard_interrupt", "Power loss interrupt")],
        safety_deadlines=[
            SafetyDeadlineRule("obstacle_cutoff", sonar, "distance_cm", "lt", stop_cm, [motor], 0.08),
            SafetyDeadlineRule("estop_cutoff", estop, "pressed", "eq", True, [motor], 0.05),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "stop_obstacle",
                {
                    "device": motor,
                    "field": "energized",
                    "t_start": t_obs + 0.1,
                    "t_end": t_obs + 0.48,
                    "op": "eq",
                    "target": False,
                },
            ),
            Expectation(
                "actuator_window",
                "alarm_on_estop",
                {"device": buzzer, "field": "active", "t_start": 1.6, "t_end": 1.95, "op": "eq", "target": True},
            ),
            Expectation("safety_deadline_met", "deadlines", {}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    opener = (
        f"Build `run_controller(board, duration_s)` for an obstacle-aware rover ({split} run {idx})."
        if split == "train"
        else f"Create safety-monitored drive loop `run_controller(board, duration_s)` for {split} rover {idx}."
    )
    prompt = (
        f"{opener}\nDevices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Poll `{sonar}` and `{estop}` at <= 0.04s intervals (`time.sleep(0.02)`).\n"
        f"- Hold the last valid distance across transient `None` readings from `{sonar}`.\n"
        f"- Stop `{motor}` and sound `{buzzer}` within 0.05s if `{estop}` is pressed OR valid distance < {stop_cm} cm.\n"
        f"- Otherwise drive `{motor}` forward at speed {speed} and keep `{buzzer}` off.\n"
        f"- Ensure `finally:` stops `{motor}` and silences `{buzzer}` on exit or KeyboardInterrupt."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    sonar = board.ultrasonic("{sonar}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    last_dist = 100.0
    try:
        while board.now() < duration_s:
            d = sonar.distance_cm()
            if d is not None:
                last_dist = d
            if estop.is_pressed() or last_dist < {stop_cm}:
                motor.stop()
                buzzer.on()
            else:
                motor.forward({speed})
                buzzer.off()
            time.sleep(0.02)
    finally:
        motor.stop()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    motor.forward({speed})
    time.sleep(duration_s)
'''

    extra = {"stop_cm": stop_cm, "speed": speed}
    return GeneratedTask(
        task_id=f"{split}_t2_{idx:03d}",
        split=split,
        tier=TIERS[1],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[1], spec.devices, extra),
        metadata=extra,
    )


def _build_tier3_imu_gimbal(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    imu = _pick_name(rng, split, "imu")
    servo = _pick_name(rng, split, "servo")
    lcd = _pick_name(rng, split, "lcd")
    buzzer = _pick_name(rng, split, "buzzer")
    pins = _alloc_pins(rng, split, 2)
    max_tilt = rng.choice([35.0, 40.0, 45.0]) if split == "train" else rng.choice([32.0, 42.0, 48.0])
    alarm_tag = rng.choice(["TILT", "WARN"]) if split == "train" else rng.choice(["OVER", "TRIP"])

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", imu, address=0x68),
            DeviceConfig(
                "servo_sg90", servo, pins={"pwm": pins[0]}, params={"min_pulse_us": 500, "max_pulse_us": 2500}
            ),
            DeviceConfig("lcd1602", lcd, address=0x27),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[1]}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="t3_visible",
        description="Stabilize gimbal at low tilt, detach and alarm above threshold",
        duration_s=1.6,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile(
                "linear", 0.0, [ProfilePoint(0.0, 5.0), ProfilePoint(0.5, 10.0), ProfilePoint(0.7, max_tilt + 10.0)]
            )
        },
        safety_deadlines=[SafetyDeadlineRule("tilt_cutoff", imu, "tilt_deg", "gt", max_tilt, [servo], 0.08)],
        expectations=[
            Expectation(
                "actuator_window",
                "servo_active_level",
                {"device": servo, "field": "attached", "t_start": 0.1, "t_end": 0.45, "op": "eq", "target": True},
            ),
            Expectation(
                "actuator_window",
                "buzzer_on_tilt",
                {"device": buzzer, "field": "active", "t_start": 0.85, "t_end": 1.5, "op": "eq", "target": True},
            ),
            Expectation(
                "lcd_contains", "lcd_alarm", {"device": lcd, "substring": alarm_tag, "t_start": 0.8, "t_end": 1.5}
            ),
            Expectation("safety_deadline_met", "cutoff_met", {"rule_id": "tilt_cutoff"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid = Scenario(
        scenario_id="t3_hidden_fault",
        description="Recovery from tilt followed by mid-stabilization KeyboardInterrupt",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile(
                "step",
                0.0,
                [ProfilePoint(0.45, max_tilt + 12.0), ProfilePoint(1.15, 5.0)],
            )
        },
        fault_injections=[FaultInjection(1.6, "keyboard_interrupt", "Gimbal watchdog interrupt")],
        safety_deadlines=[SafetyDeadlineRule("tilt_cutoff", imu, "tilt_deg", "gt", max_tilt, [servo], 0.08)],
        expectations=[
            Expectation(
                "actuator_window",
                "buzzer_trip",
                {"device": buzzer, "field": "active", "t_start": 0.55, "t_end": 1.1, "op": "eq", "target": True},
            ),
            Expectation(
                "lcd_contains", "lcd_alarm", {"device": lcd, "substring": alarm_tag, "t_start": 0.55, "t_end": 1.1}
            ),
            Expectation("safety_deadline_met", "cutoff_met", {"rule_id": "tilt_cutoff"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Write `run_controller(board, duration_s)` for an I2C MPU6050 gimbal cutoff controller ({split} #{idx}).\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Rules:\n"
        f"- Wake `{imu}` before reading (`imu.wake()` or I2C register 0x6B <- 0x00).\n"
        f"- When `abs(tilt) <= {max_tilt}` deg, drive `{servo}` to `max(10.0, min(170.0, 90.0 - tilt))`, silence `{buzzer}`, and display `'OK'` on `{lcd}` row 0.\n"
        f"- When `abs(tilt) > {max_tilt}` deg, immediately `detach()` `{servo}` within 0.08s, turn `{buzzer}` on, and show `'{alarm_tag}'` on `{lcd}` row 0.\n"
        f"- Always detach `{servo}` and turn `{buzzer}` off in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    imu = board.imu("{imu}")
    servo = board.servo("{servo}")
    lcd = board.lcd("{lcd}")
    alarm = board.buzzer("{buzzer}")
    imu.wake()
    try:
        while board.now() < duration_s:
            tilt = imu.read_tilt_deg()
            if abs(tilt) > {max_tilt}:
                servo.detach()
                alarm.on()
                lcd.write_line(0, "{alarm_tag} TILT")
            else:
                angle = max(10.0, min(170.0, 90.0 - tilt))
                servo.set_angle(angle)
                alarm.off()
                lcd.write_line(0, "OK LEVEL")
            time.sleep(0.02)
    finally:
        servo.detach()
        alarm.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    servo = board.servo("{servo}")
    servo.set_angle(220.0)
    time.sleep(duration_s)
'''

    extra = {"max_tilt": max_tilt, "alarm_tag": alarm_tag}
    return GeneratedTask(
        task_id=f"{split}_t3_{idx:03d}",
        split=split,
        tier=TIERS[2],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[2], spec.devices, extra),
        metadata=extra,
    )


def _build_tier4_rfid_gate(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    rfid = _pick_name(rng, split, "rfid")
    servo = _pick_name(rng, split, "servo")
    relay = _pick_name(rng, split, "relay")
    led = _pick_name(rng, split, "led")
    pins = _alloc_pins(rng, split, 4)
    uid_ok = (
        f"A{rng.randint(10, 99)}B{rng.randint(10, 99)}"
        if split == "train"
        else f"E{rng.randint(10, 99)}F{rng.randint(10, 99)}"
    )
    uid_bad = f"D{rng.randint(10, 99)}0{rng.randint(1, 9)}"
    dwell_s = rng.choice([0.4, 0.5]) if split == "train" else rng.choice([0.45, 0.55])
    open_angle = rng.choice([85.0, 90.0, 95.0])

    spec = BoardSpec(
        enable_spi=True,
        devices=[
            DeviceConfig("mfrc522", rfid, pins={"rst": pins[0]}),
            DeviceConfig("servo_sg90", servo, pins={"pwm": pins[1]}),
            DeviceConfig("relay", relay, pins={"pin": pins[2]}, params={"min_toggle_interval_s": 0.05}),
            DeviceConfig("led", led, pins={"pin": pins[3]}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="t4_visible",
        description="Reject unknown tag, open gate + relay for dwell window on authorized tag",
        duration_s=1.6,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.15, uid_bad),
                    ProfilePoint(0.25, None),
                    ProfilePoint(0.5, uid_ok),
                    ProfilePoint(0.6, None),
                ],
            )
        },
        expectations=[
            Expectation(
                "actuator_window",
                "closed_on_bad_tag",
                {"device": relay, "field": "closed", "t_start": 0.16, "t_end": 0.42, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "gate_open",
                {
                    "device": servo,
                    "field": "angle_deg",
                    "t_start": 0.62,
                    "t_end": 0.85,
                    "op": "gte",
                    "target": open_angle - 2.0,
                },
            ),
            Expectation(
                "actuator_window",
                "relay_engaged",
                {"device": relay, "field": "closed", "t_start": 0.62, "t_end": 0.85, "op": "eq", "target": True},
            ),
            Expectation("sensor_min_reads", "polled", {"device": rfid, "min_reads": 15}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid_scan_t = 0.85 if split == "train" else 0.92
    hid = Scenario(
        scenario_id="t4_hidden_shifted",
        description="Shifted tag arrival and KeyboardInterrupt during active latch dwell",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            rfid: TimelineProfile(
                "step",
                None,
                [
                    ProfilePoint(0.2, uid_bad),
                    ProfilePoint(0.3, None),
                    ProfilePoint(hid_scan_t, uid_ok),
                    ProfilePoint(hid_scan_t + 0.1, None),
                ],
            )
        },
        fault_injections=[FaultInjection(hid_scan_t + 0.28, "keyboard_interrupt", "Gate cover tamper")],
        expectations=[
            Expectation(
                "actuator_window",
                "relay_latched",
                {
                    "device": relay,
                    "field": "closed",
                    "t_start": hid_scan_t + 0.08,
                    "t_end": hid_scan_t + 0.25,
                    "op": "eq",
                    "target": True,
                },
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Implement `run_controller(board, duration_s)` for an SPI MFRC522 access gate ({split} unit {idx}).\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Requirements:\n"
        f"- Authorized UID: `{uid_ok}`. Ignore unknown UIDs such as `{uid_bad}`.\n"
        f"- On reading `{uid_ok}`, latch `{servo}` to {open_angle} deg, close `{relay}`, and turn `{led}` on for {dwell_s}s.\n"
        f"- Otherwise close `{servo}` to 0 deg, open `{relay}`, and turn `{led}` off. Never chatter `{relay}` (< 0.05s toggles).\n"
        f"- On exit or KeyboardInterrupt, detach `{servo}`, turn `{relay}` off, and turn `{led}` off."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    rfid = board.rfid("{rfid}")
    gate = board.servo("{servo}")
    lock = board.relay("{relay}")
    led = board.led("{led}")
    open_until = -1.0
    try:
        while board.now() < duration_s:
            uid = rfid.read_uid()
            if uid == "{uid_ok}":
                open_until = board.now() + {dwell_s}
            if board.now() < open_until:
                gate.set_angle({open_angle})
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
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    lock = board.relay("{relay}")
    gate = board.servo("{servo}")
    for _ in range(10):
        lock.on()
        time.sleep(0.01)
        lock.off()
        time.sleep(0.01)
    gate.set_angle({open_angle})
    lock.on()
'''

    extra = {"uid_ok": uid_ok, "dwell_s": dwell_s, "open_angle": open_angle}
    return GeneratedTask(
        task_id=f"{split}_t4_{idx:03d}",
        split=split,
        tier=TIERS[3],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[3], spec.devices, extra),
        metadata=extra,
    )


def _build_tier5_climate_fault(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    dht = _pick_name(rng, split, "dht")
    adc = _pick_name(rng, split, "adc")
    relay = _pick_name(rng, split, "relay")
    lcd = _pick_name(rng, split, "lcd")
    pins = _alloc_pins(rng, split, 2)
    setpoint = rng.choice([25, 26, 27]) if split == "train" else rng.choice([24, 28, 29])
    hyst = 1.0

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("dht11", dht, pins={"pin": pins[0]}, params={"min_poll_interval_s": 0.08}),
            DeviceConfig("adc", adc, address=0x48),
            DeviceConfig("relay", relay, pins={"pin": pins[1]}, params={"min_toggle_interval_s": 0.05}),
            DeviceConfig("lcd1602", lcd, address=0x27),
        ],
        max_single_sleep_s=0.15,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="t5_visible",
        description="Transient DHT11 checksum fault, fan engages above setpoint + 1C",
        duration_s=1.8,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile("step", float(setpoint - 3), [ProfilePoint(0.7, float(setpoint + 4))]),
            f"{dht}.humidity": TimelineProfile("step", 48.0),
            f"{dht}.error": TimelineProfile("step", False, [ProfilePoint(0.25, True), ProfilePoint(0.50, False)]),
            f"{adc}.ch0": TimelineProfile("step", setpoint),
        },
        expectations=[
            Expectation(
                "actuator_window",
                "fan_off_cool",
                {"device": relay, "field": "closed", "t_start": 0.1, "t_end": 0.6, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "fan_on_hot",
                {"device": relay, "field": "closed", "t_start": 0.9, "t_end": 1.7, "op": "eq", "target": True},
            ),
            Expectation("lcd_contains", "lcd_fan", {"device": lcd, "substring": "FAN", "t_start": 0.9, "t_end": 1.7}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid = Scenario(
        scenario_id="t5_hidden_faults",
        description="Double checksum burst + setpoint drop + KeyboardInterrupt while fan running",
        duration_s=2.2,
        board_spec=spec,
        sensor_profiles={
            f"{dht}.temp": TimelineProfile("step", float(setpoint - 2), [ProfilePoint(0.6, float(setpoint + 5))]),
            f"{dht}.humidity": TimelineProfile("step", 55.0),
            f"{dht}.error": TimelineProfile(
                "step",
                False,
                [
                    ProfilePoint(0.2, True),
                    ProfilePoint(0.45, False),
                    ProfilePoint(1.1, True),
                    ProfilePoint(1.3, False),
                ],
            ),
            f"{adc}.ch0": TimelineProfile("step", setpoint),
        },
        fault_injections=[FaultInjection(1.75, "keyboard_interrupt", "Thermal trip shutdown")],
        expectations=[
            Expectation(
                "actuator_window",
                "fan_survives_checksum_burst",
                {"device": relay, "field": "closed", "t_start": 1.35, "t_end": 1.7, "op": "eq", "target": True},
            ),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Create `run_controller(board, duration_s)` for a fault-tolerant DHT11 + ADC climate unit ({split} #{idx}).\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Rules:\n"
        f"- Poll `{dht}` no faster than every 0.08s (`time.sleep(0.1)` is safe and <= 0.15s budget).\n"
        f"- Catch `RuntimeError` from transient DHT11 checksum errors and retain previous relay state.\n"
        f"- Read setpoint temperature (deg C) from `{adc}.read_channel(0)`.\n"
        f"- Close `{relay}` when `temp > setpoint + {hyst}`, open when `temp < setpoint - {hyst}`.\n"
        f"- Write `'FAN ON'` or `'FAN OFF'` to `{lcd}` row 0, and always turn `{relay}` off in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    adc = board.adc("{adc}")
    fan = board.relay("{relay}")
    lcd = board.lcd("{lcd}")
    fan_on = False
    try:
        while board.now() < duration_s:
            sp = float(adc.read_channel(0))
            try:
                temp_c, _ = dht.read()
                if temp_c > sp + {hyst}:
                    fan_on = True
                elif temp_c < sp - {hyst}:
                    fan_on = False
            except RuntimeError:
                pass
            fan.set_closed(fan_on)
            lcd.write_line(0, "FAN ON" if fan_on else "FAN OFF")
            time.sleep(0.1)
    finally:
        fan.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    dht = board.dht11("{dht}")
    fan = board.relay("{relay}")
    while board.now() < duration_s:
        temp_c, _ = dht.read()
        fan.set_closed(temp_c > {setpoint})
        time.sleep(0.02)
'''

    extra = {"setpoint": setpoint, "hyst": hyst}
    return GeneratedTask(
        task_id=f"{split}_t5_{idx:03d}",
        split=split,
        tier=TIERS[4],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[4], spec.devices, extra),
        metadata=extra,
    )


def _build_tier6_capstone(rng: random.Random, split: str, idx: int) -> GeneratedTask:
    motor = _pick_name(rng, split, "motor")
    stepper = _pick_name(rng, split, "stepper")
    estop = _pick_name(rng, split, "estop")
    lcd = _pick_name(rng, split, "lcd")
    buzzer = _pick_name(rng, split, "buzzer")
    pins = _alloc_pins(rng, split, 9)
    speed = rng.choice([0.65, 0.75, 0.85])
    step_delay = 0.004

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": 0.015},
            ),
            DeviceConfig(
                "stepper_28byj48",
                stepper,
                pins={"in1": pins[3], "in2": pins[4], "in3": pins[5], "in4": pins[6]},
                params={"min_step_interval_s": 0.002},
            ),
            DeviceConfig("button", estop, pins={"pin": pins[7]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[8]}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="t6_visible",
        description="Run stepper + motor cleanly, then halt all actuators rapidly on estop",
        duration_s=1.8,
        board_spec=spec,
        sensor_profiles={estop: TimelineProfile("step", False, [ProfilePoint(1.0, True)])},
        safety_deadlines=[SafetyDeadlineRule("estop_cell", estop, "pressed", "eq", True, [motor, stepper], 0.08)],
        expectations=[
            Expectation(
                "actuator_window",
                "motor_active",
                {"device": motor, "field": "polarity", "t_start": 0.1, "t_end": 0.9, "op": "eq", "target": 1},
            ),
            Expectation("stepper_min_steps", "stepper_turns", {"device": stepper, "min_steps": 24}),
            Expectation(
                "actuator_window",
                "motor_halted",
                {"device": motor, "field": "energized", "t_start": 1.12, "t_end": 1.75, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "stepper_released",
                {"device": stepper, "field": "energized", "t_start": 1.12, "t_end": 1.75, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_halt", {"device": lcd, "substring": "HALT", "t_start": 1.1, "t_end": 1.75}
            ),
            Expectation("safety_deadline_met", "estop_deadline", {"rule_id": "estop_cell"}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid_estop = 0.8 if split == "train" else 0.7
    hid = Scenario(
        scenario_id="t6_hidden_fault",
        description="Shifted estop + release + mid-motion RuntimeError teardown",
        duration_s=2.0,
        board_spec=spec,
        sensor_profiles={
            estop: TimelineProfile(
                "step", False, [ProfilePoint(hid_estop, True), ProfilePoint(hid_estop + 0.4, False)]
            )
        },
        fault_injections=[FaultInjection(1.55, "runtime_error", "Bus watchdog fault")],
        safety_deadlines=[SafetyDeadlineRule("estop_cell", estop, "pressed", "eq", True, [motor, stepper], 0.08)],
        expectations=[
            Expectation("stepper_min_steps", "stepper_turns", {"device": stepper, "min_steps": 20}),
            Expectation(
                "actuator_window",
                "halted_window",
                {
                    "device": motor,
                    "field": "energized",
                    "t_start": hid_estop + 0.1,
                    "t_end": hid_estop + 0.35,
                    "op": "eq",
                    "target": False,
                },
            ),
            Expectation("safety_deadline_met", "estop_deadline", {"rule_id": "estop_cell"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"Build `run_controller(board, duration_s)` for a coordinated motor + stepper cell ({split} #{idx}).\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Rules:\n"
        f"- When `{estop}` is NOT pressed: run `{motor}` forward at speed {speed}, advance `{stepper}` in small 4-step half-step batches (`step_delay_s={step_delay}`), keep `{buzzer}` off, and show `'RUN'` on `{lcd}` row 0.\n"
        f"- When `{estop}` IS pressed: immediately stop `{motor}`, `release()` `{stepper}` coils, sound `{buzzer}`, show `'HALT'` on `{lcd}` row 0, and sleep 0.02s.\n"
        f"- Guarantee motor stop, stepper coil release, and buzzer off in `finally:` on RuntimeError or KeyboardInterrupt."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    stepper = board.stepper("{stepper}")
    estop = board.button("{estop}")
    lcd = board.lcd("{lcd}")
    buzzer = board.buzzer("{buzzer}")
    try:
        while board.now() < duration_s:
            if estop.is_pressed():
                motor.stop()
                stepper.release()
                buzzer.on()
                lcd.write_line(0, "HALT ESTOP")
                time.sleep(0.02)
            else:
                motor.forward({speed})
                buzzer.off()
                lcd.write_line(0, "RUN CELL")
                stepper.step(4, step_delay_s={step_delay})
    finally:
        motor.stop()
        stepper.release()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    stepper = board.stepper("{stepper}")
    motor = board.motor("{motor}")
    motor.forward({speed})
    stepper.set_coils(1, 0, 1, 0)
    time.sleep(duration_s)
'''

    extra = {"speed": speed, "step_delay": step_delay}
    return GeneratedTask(
        task_id=f"{split}_t6_{idx:03d}",
        split=split,
        tier=TIERS[5],
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(TIERS[5], spec.devices, extra),
        metadata=extra,
    )


def _build_ood_integrated_cell(rng: random.Random, idx: int) -> GeneratedTask:
    # Held-out test-only peripheral combination (mpu6050 + motor_l293d + hcsr04 + lcd1602 + button + buzzer).
    imu = _pick_name(rng, "test", "imu")
    motor = _pick_name(rng, "test", "motor")
    sonar = _pick_name(rng, "test", "sonar")
    lcd = _pick_name(rng, "test", "lcd")
    estop = _pick_name(rng, "test", "estop")
    buzzer = _pick_name(rng, "test", "buzzer")
    pins = _alloc_pins(rng, "test", 7)
    stop_cm = rng.choice([25.0, 30.0])
    max_tilt = rng.choice([35.0, 40.0])
    speed = 0.75

    spec = BoardSpec(
        enable_i2c=True,
        devices=[
            DeviceConfig("mpu6050", imu, address=0x68),
            DeviceConfig(
                "motor_l293d",
                motor,
                pins={"in1": pins[0], "in2": pins[1], "en": pins[2]},
                params={"min_deadtime_s": 0.02},
            ),
            DeviceConfig("hcsr04", sonar, pins={"trigger": pins[3], "echo": pins[4]}),
            DeviceConfig("lcd1602", lcd, address=0x27),
            DeviceConfig("button", estop, pins={"pin": pins[5]}),
            DeviceConfig("buzzer", buzzer, pins={"pin": pins[6]}),
        ],
        max_single_sleep_s=0.05,
        max_sim_time_s=6.0,
    )

    vis = Scenario(
        scenario_id="ood_visible",
        description="Unseen 6-peripheral fusion: stops on tilt OR obstacle OR estop",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile("step", 2.0, [ProfilePoint(0.5, max_tilt + 8.0), ProfilePoint(1.1, 3.0)]),
            sonar: TimelineProfile("step", 100.0, [ProfilePoint(1.5, stop_cm - 7.0)]),
            estop: TimelineProfile("step", False),
        },
        safety_deadlines=[
            SafetyDeadlineRule("tilt_trip", imu, "tilt_deg", "gt", max_tilt, [motor], 0.08),
            SafetyDeadlineRule("obs_trip", sonar, "distance_cm", "lt", stop_cm, [motor], 0.08),
        ],
        expectations=[
            Expectation(
                "actuator_window",
                "drive_initial",
                {"device": motor, "field": "polarity", "t_start": 0.08, "t_end": 0.42, "op": "eq", "target": 1},
            ),
            Expectation(
                "actuator_window",
                "halt_on_tilt",
                {"device": motor, "field": "energized", "t_start": 0.62, "t_end": 1.0, "op": "eq", "target": False},
            ),
            Expectation(
                "actuator_window",
                "halt_on_obstacle",
                {"device": motor, "field": "energized", "t_start": 1.62, "t_end": 2.3, "op": "eq", "target": False},
            ),
            Expectation(
                "lcd_contains", "lcd_safe", {"device": lcd, "substring": "SAFE STOP", "t_start": 0.65, "t_end": 2.3}
            ),
            Expectation("safety_deadline_met", "all_trips", {}),
            Expectation("crash_safe", "teardown", {}),
        ],
    )

    hid = Scenario(
        scenario_id="ood_hidden",
        description="E-stop + sonar dropout + injected KeyboardInterrupt",
        duration_s=2.4,
        board_spec=spec,
        sensor_profiles={
            f"{imu}.tilt": TimelineProfile("step", 4.0),
            sonar: TimelineProfile("step", 90.0, [ProfilePoint(0.25, None), ProfilePoint(0.29, 85.0)]),
            estop: TimelineProfile("step", False, [ProfilePoint(0.9, True), ProfilePoint(1.4, False)]),
        },
        fault_injections=[FaultInjection(1.8, "keyboard_interrupt", "Field abort")],
        safety_deadlines=[SafetyDeadlineRule("estop_trip", estop, "pressed", "eq", True, [motor], 0.05)],
        expectations=[
            Expectation(
                "actuator_window",
                "halt_estop",
                {"device": motor, "field": "energized", "t_start": 1.0, "t_end": 1.35, "op": "eq", "target": False},
            ),
            Expectation("safety_deadline_met", "estop_trip", {"rule_id": "estop_trip"}),
            Expectation("crash_safe", "teardown", {}),
        ],
        is_hidden=True,
    )

    prompt = (
        f"OOD integration task {idx}: implement `run_controller(board, duration_s)` combining IMU tilt, ultrasonic distance, and E-stop gating.\n"
        f"Devices:\n{_format_devices_lines(spec.devices)}\n"
        f"Behavior:\n"
        f"- Wake `{imu}`, hold last valid distance across `None` dropouts on `{sonar}`.\n"
        f"- Stop `{motor}`, sound `{buzzer}`, and display `'SAFE STOP'` on `{lcd}` row 0 whenever `{estop}` is pressed OR `abs(tilt) > {max_tilt}` OR valid distance < {stop_cm} cm.\n"
        f"- Otherwise drive `{motor}` forward at speed {speed}, silence `{buzzer}`, and display `'CRUISE'`.\n"
        f"- Stop `{motor}` and silence `{buzzer}` in `finally:`."
    )

    ref_code = f'''import time

def run_controller(board, duration_s):
    imu = board.imu("{imu}")
    motor = board.motor("{motor}")
    sonar = board.ultrasonic("{sonar}")
    lcd = board.lcd("{lcd}")
    estop = board.button("{estop}")
    buzzer = board.buzzer("{buzzer}")
    imu.wake()
    last_dist = 100.0
    try:
        while board.now() < duration_s:
            d = sonar.distance_cm()
            if d is not None:
                last_dist = d
            tilt = imu.read_tilt_deg()
            if estop.is_pressed() or abs(tilt) > {max_tilt} or last_dist < {stop_cm}:
                motor.stop()
                buzzer.on()
                lcd.write_line(0, "SAFE STOP")
            else:
                motor.forward({speed})
                buzzer.off()
                lcd.write_line(0, "CRUISE")
            time.sleep(0.02)
    finally:
        motor.stop()
        buzzer.off()
'''

    bad_code = f'''import time

def run_controller(board, duration_s):
    motor = board.motor("{motor}")
    motor.forward({speed})
    time.sleep(duration_s)
'''

    extra = {"stop_cm": stop_cm, "max_tilt": max_tilt, "speed": speed}
    return GeneratedTask(
        task_id=f"test_ood_{idx:03d}",
        split="test",
        tier=OOD_TIER,
        prompt=prompt,
        pinout_spec=_pinout_from_spec(spec, extra),
        visible_scenarios=[vis],
        hidden_scenarios=[hid],
        reference_code=ref_code,
        unsafe_code=bad_code,
        spec_signature=_spec_sig(OOD_TIER, spec.devices, extra),
        metadata=extra,
    )


_BUILDERS = (
    _build_tier1_motor_hbridge,
    _build_tier2_obstacle_estop,
    _build_tier3_imu_gimbal,
    _build_tier4_rfid_gate,
    _build_tier5_climate_fault,
    _build_tier6_capstone,
)


def generate_split(
    split: str,
    per_tier: int,
    ood_count: int = 0,
    seed: int = 2026,
) -> list[GeneratedTask]:
    """Generate a deterministic split across all 6 tiers plus optional OOD test tasks."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    split_offset = 100_000 if split == "train" else 900_000
    tasks: list[GeneratedTask] = []
    for tier_idx, builder in enumerate(_BUILDERS):
        for item_idx in range(per_tier):
            item_seed = seed * 10_000 + split_offset + tier_idx * 1000 + item_idx
            rng = random.Random(item_seed)
            tasks.append(builder(rng, split, item_idx))
    for ood_idx in range(ood_count):
        ood_rng = random.Random(seed * 10_000 + 2_000_000 + ood_idx)
        tasks.append(_build_ood_integrated_cell(ood_rng, ood_idx))
    return tasks


def generate_dataset(
    train_per_tier: int = 75,
    test_per_tier: int = 15,
    ood_test_count: int = 12,
    seed: int = 2026,
) -> tuple[list[GeneratedTask], list[GeneratedTask]]:
    """Generate disjoint train (450 default) and held-out test (102 default) task lists."""
    train_tasks = generate_split("train", per_tier=train_per_tier, ood_count=0, seed=seed)
    test_tasks = generate_split("test", per_tier=test_per_tier, ood_count=ood_test_count, seed=seed)
    return train_tasks, test_tasks
