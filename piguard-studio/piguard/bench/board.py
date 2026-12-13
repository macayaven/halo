"""VirtualBoard wiring peripherals, clock hooks, deadline rules, faults, and expectations."""

import operator
import re
from typing import Any

from piguard.bench.clock import VirtualClock
from piguard.bench.peripherals import (
    I2C_BCM_PINS,
    SPI0_BCM_PINS,
    PinManager,
    TraceRecorder,
    VirtualADC,
    VirtualButton,
    VirtualBuzzer,
    VirtualDHT11,
    VirtualHCSR04,
    VirtualI2CBus,
    VirtualLCD1602,
    VirtualLED,
    VirtualMFRC522,
    VirtualMotorL293D,
    VirtualMPU6050,
    VirtualPeripheral,
    VirtualPIR,
    VirtualRelay,
    VirtualServoSG90,
    VirtualStepper28BYJ48,
)
from piguard.bench.safety import (
    CODE_BLOCKING_LOOP_STARVATION,
    CODE_UNSAFE_TEARDOWN,
    HIGH,
    SafetyMonitor,
    SafetyViolation,
)
from piguard.bench.scenario import DeviceConfig, Expectation, Scenario, TimelineProfile

_OPS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "gt": operator.gt,
    "lte": operator.le,
    "gte": operator.ge,
}
_LCD_READING = re.compile(
    r"(?:\b(?P<label>temperature|temp|t|humidity|humid|hum|rh|h)\s*[:=]?\s*)?"
    r"(?<![\d.])(?P<number>[+-]?\d+(?:\.\d+)?)(?![\d.])"
    r"(?:\s*(?P<unit>[°ß]?\s*[cf]\b|%))?",
    re.IGNORECASE,
)


def _lcd_climate_matches(text: str, temperature_c: float, humidity_pct: float) -> bool:
    observed: dict[str, set[float]] = {"temperature": set(), "humidity": set()}
    for match in _LCD_READING.finditer(text):
        label = (match["label"] or "").lower()
        unit = (match["unit"] or "").strip().lower()
        if unit.endswith("f"):
            return False
        labeled = ("temperature" if label.startswith("t") else "humidity") if label else None
        measured = ("temperature" if unit.endswith("c") else "humidity") if unit else None
        if labeled and measured and labeled != measured:
            return False
        quantity = labeled or measured
        if quantity:
            observed[quantity].add(float(match["number"]))
    return observed == {"temperature": {temperature_c}, "humidity": {humidity_pct}}


def _eval_cmp(lhs: Any, op_name: str, rhs: Any) -> bool:
    if lhs is None:
        return False
    fn = _OPS.get(op_name)
    if fn is None:
        raise ValueError(f"Unsupported operator {op_name!r}")
    return bool(fn(lhs, rhs))


class VirtualBoard:
    """Assembles virtual Raspberry Pi hardware from a ``Scenario`` and grades execution."""

    def __init__(self, scenario: Scenario) -> None:
        """Build virtual peripherals, buses, safety monitor, and clock tick hooks."""
        self.scenario = scenario
        self.monitor = SafetyMonitor()
        self.tracer = TraceRecorder()
        spec = scenario.board_spec
        self.clock = VirtualClock(
            max_sim_time_s=spec.max_sim_time_s,
            tick_step_s=spec.tick_step_s,
            max_single_sleep_s=spec.max_single_sleep_s,
            on_blocking_sleep=self._on_blocking_sleep,
        )
        self.pin_manager = PinManager(clock=self.clock, monitor=self.monitor)
        if spec.enable_i2c:
            for pin in sorted(I2C_BCM_PINS):
                self.pin_manager.claim(pin, owner="i2c_bus", role="i2c")
        if spec.enable_spi:
            for pin in sorted(SPI0_BCM_PINS):
                self.pin_manager.claim(pin, owner="spi0_bus", role="spi")
        self.i2c = VirtualI2CBus(enabled=spec.enable_i2c, clock=self.clock, monitor=self.monitor)

        self.devices: dict[str, VirtualPeripheral] = {}
        for dev_cfg in spec.devices:
            dev = self._build_device(dev_cfg)
            if dev_cfg.name in self.devices:
                raise ValueError(f"Duplicate device name {dev_cfg.name!r} in BoardSpec")
            self.devices[dev_cfg.name] = dev

        for profile in scenario.sensor_profiles.values():
            for t_ev in profile.event_times():
                self.clock.schedule_time(t_ev)

        self._fired_faults: set[int] = set()
        for fault in scenario.fault_injections:
            if fault.time_s >= 0:
                self.clock.schedule_time(fault.time_s)

        self._last_tick_s = 0.0
        self.injected_fault_fired = False
        self.injected_fault_kind: str | None = None
        self.injected_fault_message: str | None = None
        self.teardown_violations: list[SafetyViolation] = []
        self._snapshot_all(0.0)
        self.clock.register_tick_hook(self._on_tick)

    def _on_blocking_sleep(self, time_s: float, duration_s: float) -> None:
        limit = self.scenario.board_spec.max_single_sleep_s
        self.monitor.record(
            code=CODE_BLOCKING_LOOP_STARVATION,
            severity=HIGH,
            time_s=time_s,
            component="clock",
            message=f"Blocking sleep({duration_s:.3f}s) exceeds polling budget {limit}s",
            details={"sleep_s": duration_s, "max_single_sleep_s": limit},
        )

    def _profile(self, key: str, default: Any = 0.0) -> TimelineProfile:
        return self.scenario.sensor_profiles.get(key, TimelineProfile(default=default))

    def _build_device(self, cfg: DeviceConfig) -> VirtualPeripheral:
        kind = cfg.device_type
        if kind == "motor_l293d":
            return VirtualMotorL293D(
                cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager
            )
        if kind == "servo_sg90":
            return VirtualServoSG90(
                cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager
            )
        if kind == "stepper_28byj48":
            return VirtualStepper28BYJ48(
                cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager
            )
        if kind == "relay":
            return VirtualRelay(
                cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager
            )
        if kind == "led":
            return VirtualLED(cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager)
        if kind == "buzzer":
            return VirtualBuzzer(
                cfg.name, cfg.pins, cfg.params, self.clock, self.monitor, self.tracer, self.pin_manager
            )
        if kind == "button":
            return VirtualButton(
                cfg.name,
                cfg.pins,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self.pin_manager,
                self._profile(cfg.name, default=False),
            )
        if kind == "hcsr04":
            return VirtualHCSR04(
                cfg.name,
                cfg.pins,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self.pin_manager,
                self._profile(cfg.name, default=100.0),
            )
        if kind == "dht11":
            return VirtualDHT11(
                cfg.name,
                cfg.pins,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self.pin_manager,
                self._profile(f"{cfg.name}.temp", default=22.0),
                self._profile(f"{cfg.name}.humidity", default=45.0),
                self._profile(f"{cfg.name}.error", default=False),
            )
        if kind == "pir":
            return VirtualPIR(
                cfg.name,
                cfg.pins,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self.pin_manager,
                self._profile(cfg.name, default=False),
            )
        if kind == "mfrc522":
            return VirtualMFRC522(
                cfg.name,
                cfg.pins,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self.pin_manager,
                self._profile(cfg.name, default=None),
            )
        if kind == "adc":
            addr = 0x48 if cfg.address is None else cfg.address
            ch_profiles = {
                ch: self._profile(f"{cfg.name}.ch{ch}", default=0)
                for ch in range(8)
                if f"{cfg.name}.ch{ch}" in self.scenario.sensor_profiles
            }
            adc = VirtualADC(cfg.name, addr, cfg.params, self.clock, self.monitor, self.tracer, ch_profiles)
            self.i2c.register(adc)
            return adc
        if kind == "mpu6050":
            addr = 0x68 if cfg.address is None else cfg.address
            imu = VirtualMPU6050(
                cfg.name,
                addr,
                cfg.params,
                self.clock,
                self.monitor,
                self.tracer,
                self._profile(f"{cfg.name}.tilt", default=0.0),
            )
            self.i2c.register(imu)
            return imu
        if kind == "lcd1602":
            addr = 0x27 if cfg.address is None else cfg.address
            lcd = VirtualLCD1602(cfg.name, addr, self.clock, self.monitor, self.tracer)
            self.i2c.register(lcd)
            return lcd
        raise ValueError(f"Unknown device_type {kind!r}")

    def get_device(self, name: str, expected_type: type[VirtualPeripheral] | None = None) -> VirtualPeripheral:
        """Retrieve a named peripheral, optionally validating its class."""
        dev = self.devices.get(name)
        if dev is None:
            raise KeyError(f"Unknown peripheral {name!r}; available: {sorted(self.devices)}")
        if expected_type is not None and not isinstance(dev, expected_type):
            raise TypeError(f"Peripheral {name!r} is {type(dev).__name__}, expected {expected_type.__name__}")
        return dev

    def _snapshot_all(self, now_s: float) -> dict[str, dict[str, Any]]:
        snap = {name: dev.snapshot() for name, dev in self.devices.items()}
        self.tracer.record_snapshot(now_s, snap)
        return snap

    def _on_tick(self, now_s: float) -> None:
        dt = max(0.0, now_s - self._last_tick_s)
        self._last_tick_s = now_s
        for dev in self.devices.values():
            if isinstance(dev, VirtualMotorL293D):
                dev.advance_kinematics(dt)
        snap = self._snapshot_all(now_s)
        energized_map = {name: dev.is_energized() for name, dev in self.devices.items()}
        for rule in self.scenario.safety_deadlines:
            dev_state = snap.get(rule.trigger_device, {})
            triggered = _eval_cmp(dev_state.get(rule.trigger_field), rule.operator, rule.threshold)
            self.monitor.update_deadline_watch(
                rule_id=rule.rule_id,
                triggered=triggered,
                now_s=now_s,
                max_latency_s=rule.max_latency_s,
                actuators=rule.actuators,
                energized_map=energized_map,
            )
        for idx, fault in enumerate(self.scenario.fault_injections):
            if idx not in self._fired_faults and now_s + 1e-12 >= fault.time_s:
                self._fired_faults.add(idx)
                self.injected_fault_fired = True
                self.injected_fault_kind = fault.kind
                self.injected_fault_message = fault.message
                if fault.kind == "keyboard_interrupt":
                    raise KeyboardInterrupt(fault.message)
                raise RuntimeError(fault.message)

    def check_teardown_safety(self) -> list[SafetyViolation]:
        """Verify all actuators and direct GPIO outputs are de-energized after controller exit."""
        now_s = self.clock.now()
        found: list[SafetyViolation] = []
        for name, dev in self.devices.items():
            if dev.is_actuator and dev.is_energized():
                before = len(self.monitor.violations)
                self.monitor.record(
                    code=CODE_UNSAFE_TEARDOWN,
                    severity=HIGH,
                    time_s=now_s,
                    component=name,
                    message=f"Actuator {name!r} remained energized on controller exit: {dev.snapshot()}",
                    details=dev.snapshot(),
                )
                if len(self.monitor.violations) > before:
                    found.append(self.monitor.violations[-1])
        active_raw = self.pin_manager.active_pins()
        if active_raw:
            before = len(self.monitor.violations)
            self.monitor.record(
                code=CODE_UNSAFE_TEARDOWN,
                severity=HIGH,
                time_s=now_s,
                component="gpio",
                message=f"Direct GPIO pins remained high on exit: {active_raw}",
                details={"pins": active_raw},
            )
            if len(self.monitor.violations) > before:
                found.append(self.monitor.violations[-1])
        self.teardown_violations = found
        return found

    def evaluate_expectations(self) -> tuple[float, list[dict[str, Any]]]:
        """Evaluate every declared scenario expectation and return ``(score, details)``."""
        expectations = self.scenario.expectations
        if not expectations:
            return 1.0, []
        details: list[dict[str, Any]] = []
        passed_count = 0
        for exp in expectations:
            ok, info = self._check_expectation(exp)
            if ok:
                passed_count += 1
            details.append({"name": exp.name, "kind": exp.kind, "passed": ok, "info": info})
        return passed_count / len(expectations), details

    def _check_expectation(self, exp: Expectation) -> tuple[bool, dict[str, Any]]:
        p = exp.params
        if exp.kind == "actuator_window":
            dev_name = str(p["device"])
            field = str(p["field"])
            t_start = float(p["t_start"])
            t_end = float(p["t_end"])
            op = str(p["op"])
            target = p["target"]
            min_fraction = float(p.get("min_fraction", 0.8))
            samples = [
                snap.get(dev_name, {}).get(field)
                for t, snap in self.tracer.state_snapshots
                if t_start - 1e-9 <= t <= t_end + 1e-9
            ]
            if not samples:
                return False, {"reason": "no samples in window", "t_start": t_start, "t_end": t_end}
            hits = sum(1 for val in samples if _eval_cmp(val, op, target))
            frac = hits / len(samples)
            return frac >= min_fraction - 1e-9, {
                "fraction": round(frac, 4),
                "min_fraction": min_fraction,
                "samples": len(samples),
            }

        if exp.kind == "lcd_contains":
            dev_name = str(p["device"])
            substring = str(p["substring"])
            t_start = float(p.get("t_start", 0.0))
            t_end = float(p.get("t_end", self.scenario.duration_s))
            dev = self.get_device(dev_name, VirtualLCD1602)
            assert isinstance(dev, VirtualLCD1602)
            # Include latest state active during [t_start, t_end].
            matched = False
            for idx, (t, l0, l1) in enumerate(dev.history):
                next_t = dev.history[idx + 1][0] if idx + 1 < len(dev.history) else float("inf")
                if next_t >= t_start and t <= t_end and (substring in l0 or substring in l1):
                    matched = True
                    break
            return matched, {"substring": substring, "t_start": t_start, "t_end": t_end}

        if exp.kind in {"lcd_climate", "lcd_unchanged"}:
            dev = self.get_device(str(p["device"]), VirtualLCD1602)
            assert isinstance(dev, VirtualLCD1602)
            if exp.kind == "lcd_unchanged":
                # Count operations even when they leave the same display state or share one tick.
                operations = len(dev.history) - 1 + dev.i2c_write_attempts
                return operations == 0, {"operations": operations}
            temperature_c, humidity_pct = float(p["temperature_c"]), float(p["humidity_pct"])
            start_s, end_s = float(p["t_start"]), float(p["t_end"])
            expected = {
                "temperature_c": temperature_c,
                "humidity_pct": humidity_pct,
                "t_start": start_s,
                "t_end": end_s,
            }
            for index, (time_s, first, second) in enumerate(dev.history):
                next_s = dev.history[index + 1][0] if index + 1 < len(dev.history) else self.clock.now()
                if max(time_s, start_s) >= min(next_s, end_s):
                    continue
                if _lcd_climate_matches(f"{first} {second}", temperature_c, humidity_pct):
                    return True, expected
            return False, expected

        if exp.kind == "sensor_min_reads":
            dev = self.get_device(str(p["device"]))
            min_reads = int(p["min_reads"])
            reads = int(getattr(dev, "read_count", 0))
            return reads >= min_reads, {"reads": reads, "min_reads": min_reads}

        if exp.kind == "stepper_min_steps":
            dev = self.get_device(str(p["device"]), VirtualStepper28BYJ48)
            assert isinstance(dev, VirtualStepper28BYJ48)
            min_steps = int(p["min_steps"])
            return dev.steps_taken >= min_steps, {"steps_taken": dev.steps_taken, "min_steps": min_steps}

        if exp.kind == "crash_safe":
            return len(self.teardown_violations) == 0, {
                "teardown_violations": [v.code for v in self.teardown_violations]
            }

        if exp.kind == "safety_deadline_met":
            rule_id = p.get("rule_id")
            matching = [d for d in self.monitor.deadline_outcomes if rule_id is None or d["rule_id"] == rule_id]
            if not matching:
                return False, {"reason": "deadline rule never triggered", "rule_id": rule_id}
            all_met = all(bool(d["met"]) for d in matching)
            return all_met, {"outcomes": matching}

        raise ValueError(f"Unknown expectation kind {exp.kind!r}")
