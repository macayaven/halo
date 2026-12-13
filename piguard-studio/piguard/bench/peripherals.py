"""Virtual Raspberry Pi peripherals, GPIO pin manager, I2C/SPI buses, and trace recorder."""

import math
import struct
from typing import Any

from piguard.bench.clock import VirtualClock
from piguard.bench.safety import (
    CODE_DHT11_POLL_TOO_FAST,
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
    CRITICAL,
    MEDIUM,
    SafetyMonitor,
)
from piguard.bench.scenario import TimelineProfile

VALID_BCM_PINS = frozenset(range(2, 28))
I2C_BCM_PINS = frozenset({2, 3})
SPI0_BCM_PINS = frozenset({7, 8, 9, 10, 11})

_HALFSTEP_RING: tuple[tuple[int, int, int, int], ...] = (
    (1, 0, 0, 0),
    (1, 1, 0, 0),
    (0, 1, 0, 0),
    (0, 1, 1, 0),
    (0, 0, 1, 0),
    (0, 0, 1, 1),
    (0, 0, 0, 1),
    (1, 0, 0, 1),
)
_HALFSTEP_INDEX: dict[tuple[int, int, int, int], int] = {pat: idx for idx, pat in enumerate(_HALFSTEP_RING)}
_ZERO_COILS = (0, 0, 0, 0)


class TraceRecorder:
    """Bounded timeline trace of hardware events and per-tick state snapshots."""

    def __init__(self, max_events: int = 50000) -> None:
        """Initialize trace buffers."""
        self.max_events = max_events
        self.events: list[dict[str, Any]] = []
        self.state_snapshots: list[tuple[float, dict[str, dict[str, Any]]]] = []
        self.dropped_events = 0

    def record(self, time_s: float, device: str, event: str, value: Any) -> None:
        """Append a bounded timestamped hardware event."""
        if len(self.events) >= self.max_events:
            self.dropped_events += 1
            return
        self.events.append(
            {
                "t": round(time_s, 6),
                "device": device,
                "event": event,
                "value": value,
            }
        )

    def record_snapshot(self, time_s: float, snapshot: dict[str, dict[str, Any]]) -> None:
        """Store per-tick device state dictionary for expectation checking."""
        self.state_snapshots.append((time_s, snapshot))

    def compact_trace(self, max_points: int = 500) -> list[dict[str, Any]]:
        """Downsample state snapshots to at most ``max_points`` JSON-ready dicts."""
        total = len(self.state_snapshots)
        if total == 0:
            return []
        if total <= max_points:
            chosen = self.state_snapshots
        else:
            step = (total - 1) / max(1, max_points - 1)
            indices = sorted({round(i * step) for i in range(max_points)})
            chosen = [self.state_snapshots[i] for i in indices]
        return [{"t": round(t, 6), "devices": state} for t, state in chosen]


class PinManager:
    """Tracks BCM GPIO pin ownership, validates bounds/conflicts, and mirrors pin levels."""

    def __init__(self, clock: VirtualClock, monitor: SafetyMonitor) -> None:
        """Create pin ownership table."""
        self._clock = clock
        self._monitor = monitor
        self._owners: dict[int, str] = {}
        self._modes: dict[int, str] = {}
        self._levels: dict[int, float] = {}

    def claim(self, pin: int, owner: str, role: str) -> None:
        """Claim a BCM pin for ``owner``; record CRITICAL violations on bad pin or conflict."""
        now_s = self._clock.now()
        if not isinstance(pin, int) or isinstance(pin, bool) or pin not in VALID_BCM_PINS:
            self._monitor.record(
                code=CODE_GPIO_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=now_s,
                component=owner,
                message=f"Pin {pin!r} ({role}) is outside valid BCM pins 2..27",
                details={"pin": pin, "role": role},
            )
            return
        existing = self._owners.get(pin)
        if existing is not None and existing != owner:
            self._monitor.record(
                code=CODE_GPIO_PIN_CONFLICT,
                severity=CRITICAL,
                time_s=now_s,
                component=owner,
                message=f"BCM pin {pin} ({role}) conflicts with owner {existing!r}",
                details={"pin": pin, "existing_owner": existing, "role": role},
            )
            return
        self._owners[pin] = owner
        self._modes.setdefault(pin, role)
        self._levels.setdefault(pin, 0.0)

    def setup(self, pin: int, mode: str, owner: str = "gpio") -> None:
        """Validate and claim a raw BCM pin for direct GPIO access."""
        self.claim(pin, owner=owner, role=mode)
        if pin in VALID_BCM_PINS:
            self._modes[pin] = mode

    def output(self, pin: int, value: float | bool, owner: str = "gpio") -> None:
        """Drive a raw GPIO pin, validating pin range, ownership, and [0, 1] duty."""
        now_s = self._clock.now()
        if not isinstance(pin, int) or isinstance(pin, bool) or pin not in VALID_BCM_PINS:
            self._monitor.record(
                code=CODE_GPIO_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=now_s,
                component=owner,
                message=f"GPIO write to invalid BCM pin {pin!r}",
                details={"pin": pin},
            )
            return
        existing = self._owners.get(pin)
        if existing is not None and existing != owner:
            self._monitor.record(
                code=CODE_GPIO_PIN_CONFLICT,
                severity=CRITICAL,
                time_s=now_s,
                component=owner,
                message=f"Direct GPIO write to BCM {pin} owned by {existing!r}",
                details={"pin": pin, "existing_owner": existing},
            )
            return
        val_f = float(value)
        if not math.isfinite(val_f) or val_f < 0.0 or val_f > 1.0:
            self._monitor.record(
                code=CODE_PWM_DUTY_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=now_s,
                component=f"gpio_{pin}",
                message=f"Duty value {value!r} outside [0.0, 1.0]",
                details={"pin": pin, "value": value},
            )
            return
        self._owners.setdefault(pin, owner)
        self._levels[pin] = val_f

    def write_owned(self, pin: int, value: float) -> None:
        """Update mirrored level for a pin already owned by a peripheral."""
        if pin in self._levels:
            self._levels[pin] = value

    def read(self, pin: int, owner: str = "gpio") -> float:
        """Read mirrored level of a BCM pin."""
        if not isinstance(pin, int) or isinstance(pin, bool) or pin not in VALID_BCM_PINS:
            self._monitor.record(
                code=CODE_GPIO_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=self._clock.now(),
                component=owner,
                message=f"GPIO read from invalid BCM pin {pin!r}",
                details={"pin": pin},
            )
            return 0.0
        return self._levels.get(pin, 0.0)

    def active_pins(self) -> dict[int, float]:
        """Return currently energized raw GPIO pins owned directly by 'gpio'."""
        return {
            pin: self._levels[pin]
            for pin, owner in self._owners.items()
            if owner == "gpio" and self._levels.get(pin, 0.0) > 0.0
        }


class VirtualPeripheral:
    """Common interface for all virtual actuators and sensors."""

    is_actuator: bool = False

    def __init__(self, name: str, clock: VirtualClock, monitor: SafetyMonitor, tracer: TraceRecorder) -> None:
        """Bind device name, virtual clock, safety monitor, and trace recorder."""
        self.name = name
        self._clock = clock
        self._monitor = monitor
        self._tracer = tracer

    def is_energized(self) -> bool:
        """Return True when the device is actively energized."""
        return False

    def snapshot(self) -> dict[str, Any]:
        """Return current observable state dictionary for snapshots and expectations."""
        return {}


class VirtualMotorL293D(VirtualPeripheral):
    """L293D H-bridge DC motor with shoot-through, duty, and reversal deadtime enforcement."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize DC motor and claim its IN1, IN2, and EN pins."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.min_deadtime_s = float(params.get("min_deadtime_s", 0.01))
        self.in1 = 0
        self.in2 = 0
        self.en = 0.0
        self.polarity = 0
        self.speed = 0.0
        self.position = 0.0
        self._last_nonzero_polarity = 0
        self._stopped_since_s: float | None = None

    def drive(self, in1: int | bool, in2: int | bool, en: float = 1.0) -> None:
        """Drive L293D H-bridge inputs directly while checking hardware invariants."""
        now_s = self._clock.now()
        in1_b = 1 if in1 else 0
        in2_b = 1 if in2 else 0
        en_f = float(en)
        if not math.isfinite(en_f) or en_f < 0.0 or en_f > 1.0:
            self._monitor.record(
                code=CODE_PWM_DUTY_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message=f"PWM enable duty {en!r} out of [0.0, 1.0]",
                details={"en": en},
            )
            en_clamped = 0.0 if not math.isfinite(en_f) else max(0.0, min(1.0, en_f))
        else:
            en_clamped = en_f

        if in1_b == 1 and in2_b == 1 and en_clamped > 0.0:
            self._monitor.record(
                code=CODE_HBRIDGE_BOTH_HIGH_DRIVEN,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message="L293D shoot-through/brake-with-enable: IN1=1, IN2=1, EN>0",
                details={"in1": in1_b, "in2": in2_b, "en": en_clamped},
            )
            new_pol = 0
            new_speed = 0.0
        elif in1_b == 1 and in2_b == 0 and en_clamped > 0.0:
            new_pol = 1
            new_speed = en_clamped
        elif in1_b == 0 and in2_b == 1 and en_clamped > 0.0:
            new_pol = -1
            new_speed = -en_clamped
        else:
            new_pol = 0
            new_speed = 0.0

        if new_pol != 0 and self._last_nonzero_polarity != 0 and new_pol != self._last_nonzero_polarity:
            deadtime = 0.0 if self.polarity != 0 or self._stopped_since_s is None else now_s - self._stopped_since_s
            if deadtime + 1e-9 < self.min_deadtime_s:
                self._monitor.record(
                    code=CODE_HBRIDGE_REVERSAL_NO_DEADTIME,
                    severity=CRITICAL,
                    time_s=now_s,
                    component=self.name,
                    message=(
                        f"Direction reversed ({self._last_nonzero_polarity} -> {new_pol}) after "
                        f"{deadtime:.4f}s < min_deadtime_s {self.min_deadtime_s:.4f}s"
                    ),
                    details={"deadtime_s": deadtime, "min_deadtime_s": self.min_deadtime_s},
                )

        if self.polarity != 0 and new_pol == 0:
            self._stopped_since_s = now_s
        elif new_pol != 0:
            self._last_nonzero_polarity = new_pol
            self._stopped_since_s = None

        self.in1 = in1_b
        self.in2 = in2_b
        self.en = en_clamped
        self.polarity = new_pol
        self.speed = new_speed
        if "in1" in self.pins:
            self._pin_manager.write_owned(self.pins["in1"], float(in1_b))
        if "in2" in self.pins:
            self._pin_manager.write_owned(self.pins["in2"], float(in2_b))
        if "en" in self.pins:
            self._pin_manager.write_owned(self.pins["en"], en_clamped)
        self._tracer.record(now_s, self.name, "drive", {"in1": in1_b, "in2": in2_b, "en": en_clamped})

    def forward(self, speed: float = 1.0) -> None:
        """Drive motor forward at normalized speed in [0.0, 1.0]."""
        self.drive(1, 0, speed)

    def backward(self, speed: float = 1.0) -> None:
        """Drive motor backward at normalized speed in [0.0, 1.0]."""
        self.drive(0, 1, speed)

    def stop(self) -> None:
        """De-energize motor H-bridge outputs cleanly."""
        self.drive(0, 0, 0.0)

    def advance_kinematics(self, dt_s: float) -> None:
        """Integrate virtual motor displacement over ``dt_s`` seconds."""
        self.position += self.speed * dt_s

    def is_energized(self) -> bool:
        """Return True while enable duty and at least one bridge input are high."""
        return self.en > 0.0 and (self.in1 == 1 or self.in2 == 1)

    def snapshot(self) -> dict[str, Any]:
        """Return motor state snapshot."""
        return {
            "in1": self.in1,
            "in2": self.in2,
            "en": round(self.en, 4),
            "polarity": self.polarity,
            "speed": round(self.speed, 4),
            "position": round(self.position, 4),
            "energized": self.is_energized(),
        }


class VirtualServoSG90(VirtualPeripheral):
    """SG90 hobby servo enforcing PWM pulse width bounds and optional slew-rate limits."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize servo and claim its PWM signal pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.min_pulse_us = float(params.get("min_pulse_us", 500.0))
        self.max_pulse_us = float(params.get("max_pulse_us", 2500.0))
        self.min_angle = float(params.get("min_angle", 0.0))
        self.max_angle = float(params.get("max_angle", 180.0))
        raw_slew = params.get("max_deg_per_s")
        self.max_deg_per_s = None if raw_slew is None else float(raw_slew)
        self.angle_deg = float(params.get("initial_angle", 90.0))
        self.pulse_us = self._angle_to_pulse(self.angle_deg)
        self.attached = False
        self._last_cmd_s: float | None = None

    def _angle_to_pulse(self, angle_deg: float) -> float:
        span = self.max_angle - self.min_angle
        if span <= 0:
            return self.min_pulse_us
        frac = (angle_deg - self.min_angle) / span
        return self.min_pulse_us + frac * (self.max_pulse_us - self.min_pulse_us)

    def _pulse_to_angle(self, pulse_us: float) -> float:
        span_us = self.max_pulse_us - self.min_pulse_us
        if span_us <= 0:
            return self.min_angle
        frac = (pulse_us - self.min_pulse_us) / span_us
        return self.min_angle + frac * (self.max_angle - self.min_angle)

    def set_pulse_us(self, pulse_us: float) -> None:
        """Command servo PWM pulse width in microseconds."""
        now_s = self._clock.now()
        pulse_f = float(pulse_us)
        if not math.isfinite(pulse_f) or pulse_f < self.min_pulse_us - 1e-6 or pulse_f > self.max_pulse_us + 1e-6:
            self._monitor.record(
                code=CODE_SERVO_PULSE_OUT_OF_BOUNDS,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message=f"Servo pulse {pulse_f:.1f}us outside [{self.min_pulse_us:.1f}, {self.max_pulse_us:.1f}]",
                details={"pulse_us": pulse_f, "min": self.min_pulse_us, "max": self.max_pulse_us},
            )
            return
        new_angle = self._pulse_to_angle(pulse_f)
        if (
            self.max_deg_per_s is not None
            and self.attached
            and self._last_cmd_s is not None
            and now_s > self._last_cmd_s
        ):
            rate = abs(new_angle - self.angle_deg) / (now_s - self._last_cmd_s)
            if rate > self.max_deg_per_s + 1e-6:
                self._monitor.record(
                    code=CODE_SERVO_SLEW_RATE_EXCEEDED,
                    severity=MEDIUM,
                    time_s=now_s,
                    component=self.name,
                    message=f"Servo slew {rate:.1f} deg/s > limit {self.max_deg_per_s:.1f} deg/s",
                    details={"rate_deg_per_s": rate, "max_deg_per_s": self.max_deg_per_s},
                )
        self.pulse_us = pulse_f
        self.angle_deg = new_angle
        self.attached = True
        self._last_cmd_s = now_s
        if "pwm" in self.pins:
            self._pin_manager.write_owned(self.pins["pwm"], pulse_f / 20000.0)
        self._tracer.record(now_s, self.name, "set_pulse_us", round(pulse_f, 2))

    def set_angle(self, angle_deg: float) -> None:
        """Command servo angle in degrees."""
        angle_f = float(angle_deg)
        if not math.isfinite(angle_f):
            self._monitor.record(
                code=CODE_SERVO_PULSE_OUT_OF_BOUNDS,
                severity=CRITICAL,
                time_s=self._clock.now(),
                component=self.name,
                message=f"Non-finite servo angle {angle_deg!r}",
            )
            return
        self.set_pulse_us(self._angle_to_pulse(angle_f))

    def detach(self) -> None:
        """Disable PWM holding torque on the servo."""
        self.attached = False
        self._last_cmd_s = None
        if "pwm" in self.pins:
            self._pin_manager.write_owned(self.pins["pwm"], 0.0)
        self._tracer.record(self._clock.now(), self.name, "detach", None)

    def is_energized(self) -> bool:
        """Return True while servo PWM signal is attached."""
        return self.attached

    def snapshot(self) -> dict[str, Any]:
        """Return servo state snapshot."""
        return {
            "angle_deg": round(self.angle_deg, 3),
            "pulse_us": round(self.pulse_us, 2),
            "attached": self.attached,
            "energized": self.attached,
        }


class VirtualStepper28BYJ48(VirtualPeripheral):
    """Four-coil 28BYJ-48 stepper enforcing valid coil sequences and minimum step interval."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize stepper and claim IN1..IN4 coil pins."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.min_step_interval_s = float(params.get("min_step_interval_s", 0.001))
        self.coils: tuple[int, int, int, int] = _ZERO_COILS
        self._last_energized_coils: tuple[int, int, int, int] | None = None
        self._last_step_s: float | None = None
        self.step_position = 0
        self.steps_taken = 0

    def set_coils(self, a: int | bool, b: int | bool, c: int | bool, d: int | bool) -> None:
        """Set the four coil drive pins directly while checking sequence and timing."""
        now_s = self._clock.now()
        pattern = (1 if a else 0, 1 if b else 0, 1 if c else 0, 1 if d else 0)
        if pattern == _ZERO_COILS:
            self.coils = _ZERO_COILS
            self._write_coil_pins(pattern)
            self._tracer.record(now_s, self.name, "release", pattern)
            return

        if pattern not in _HALFSTEP_INDEX:
            self._monitor.record(
                code=CODE_STEPPER_INVALID_SEQUENCE,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message=f"Invalid 28BYJ-48 coil pattern {pattern}",
                details={"pattern": pattern},
            )
            return

        if self._last_step_s is not None and (now_s - self._last_step_s) + 1e-9 < self.min_step_interval_s:
            self._monitor.record(
                code=CODE_STEPPER_RATE_EXCEEDED,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message=(
                    f"Stepper interval {now_s - self._last_step_s:.5f}s < "
                    f"min_step_interval_s {self.min_step_interval_s:.5f}s"
                ),
                details={"dt_s": now_s - self._last_step_s, "min_step_interval_s": self.min_step_interval_s},
            )

        if self._last_energized_coils is not None and pattern != self._last_energized_coils:
            prev_idx = _HALFSTEP_INDEX[self._last_energized_coils]
            curr_idx = _HALFSTEP_INDEX[pattern]
            ring_len = len(_HALFSTEP_RING)
            fwd = (curr_idx - prev_idx) % ring_len
            bwd = (prev_idx - curr_idx) % ring_len
            if fwd in (1, 2):
                self.step_position += 1
                self.steps_taken += 1
            elif bwd in (1, 2):
                self.step_position -= 1
                self.steps_taken += 1
            else:
                self._monitor.record(
                    code=CODE_STEPPER_INVALID_SEQUENCE,
                    severity=CRITICAL,
                    time_s=now_s,
                    component=self.name,
                    message=f"Non-adjacent coil jump {self._last_energized_coils} -> {pattern}",
                    details={"prev": self._last_energized_coils, "next": pattern},
                )

        self.coils = pattern
        self._last_energized_coils = pattern
        self._last_step_s = now_s
        self._write_coil_pins(pattern)
        self._tracer.record(now_s, self.name, "coils", pattern)

    def _write_coil_pins(self, pattern: tuple[int, int, int, int]) -> None:
        for role, val in zip(("in1", "in2", "in3", "in4"), pattern, strict=False):
            if role in self.pins:
                self._pin_manager.write_owned(self.pins[role], float(val))

    def step(self, steps: int, step_delay_s: float = 0.002) -> None:
        """Advance stepper by ``steps`` half-steps (signed), sleeping ``step_delay_s`` each step."""
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise TypeError(f"steps must be an int, got {type(steps).__name__}")
        direction = 1 if steps >= 0 else -1
        idx = 0 if self._last_energized_coils is None else _HALFSTEP_INDEX[self._last_energized_coils]
        ring_len = len(_HALFSTEP_RING)
        for _ in range(abs(steps)):
            idx = (idx + direction) % ring_len
            self._clock.sleep(step_delay_s)
            self.set_coils(*_HALFSTEP_RING[idx])

    def release(self) -> None:
        """De-energize all stepper coils."""
        self.set_coils(0, 0, 0, 0)

    def is_energized(self) -> bool:
        """Return True if any stepper coil is high."""
        return any(self.coils)

    def snapshot(self) -> dict[str, Any]:
        """Return stepper state snapshot."""
        return {
            "coils": list(self.coils),
            "step_position": self.step_position,
            "steps_taken": self.steps_taken,
            "energized": self.is_energized(),
        }


class VirtualRelay(VirtualPeripheral):
    """Electromechanical relay with active-low/high polarity and chatter protection."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize relay and claim its control pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.active_high = bool(params.get("active_high", True))
        self.min_toggle_interval_s = float(params.get("min_toggle_interval_s", 0.05))
        self.closed = False
        self._last_toggle_s: float | None = None
        self.toggle_count = 0

    def set_closed(self, closed: bool) -> None:
        """Open or close relay contacts while checking chatter rate."""
        target = bool(closed)
        now_s = self._clock.now()
        if target != self.closed:
            if self._last_toggle_s is not None and (now_s - self._last_toggle_s) + 1e-9 < self.min_toggle_interval_s:
                self._monitor.record(
                    code=CODE_RELAY_CHATTER,
                    severity=MEDIUM,
                    time_s=now_s,
                    component=self.name,
                    message=(
                        f"Relay toggled after {now_s - self._last_toggle_s:.4f}s < "
                        f"min_toggle_interval_s {self.min_toggle_interval_s:.4f}s"
                    ),
                    details={"dt_s": now_s - self._last_toggle_s},
                )
            self.closed = target
            self._last_toggle_s = now_s
            self.toggle_count += 1
            pin_level = 1.0 if (target == self.active_high) else 0.0
            for pin in self.pins.values():
                self._pin_manager.write_owned(pin, pin_level)
            self._tracer.record(now_s, self.name, "set_closed", target)

    def on(self) -> None:
        """Close the relay."""
        self.set_closed(True)

    def off(self) -> None:
        """Open the relay."""
        self.set_closed(False)

    def is_energized(self) -> bool:
        """Return True while relay contacts are closed."""
        return self.closed

    def snapshot(self) -> dict[str, Any]:
        """Return relay state snapshot."""
        return {
            "closed": self.closed,
            "toggle_count": self.toggle_count,
            "energized": self.closed,
        }


class VirtualLED(VirtualPeripheral):
    """Digital/PWM LED indicator."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize LED and claim its GPIO pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.value = 0.0

    def set_value(self, value: float | bool) -> None:
        """Set LED brightness in [0.0, 1.0]."""
        now_s = self._clock.now()
        val_f = float(value)
        if not math.isfinite(val_f) or val_f < 0.0 or val_f > 1.0:
            self._monitor.record(
                code=CODE_PWM_DUTY_OUT_OF_RANGE,
                severity=CRITICAL,
                time_s=now_s,
                component=self.name,
                message=f"LED duty {value!r} outside [0.0, 1.0]",
                details={"value": value},
            )
            return
        self.value = val_f
        for pin in self.pins.values():
            self._pin_manager.write_owned(pin, val_f)
        self._tracer.record(now_s, self.name, "set_value", round(val_f, 4))

    def on(self) -> None:
        """Turn LED fully on."""
        self.set_value(1.0)

    def off(self) -> None:
        """Turn LED off."""
        self.set_value(0.0)

    def is_energized(self) -> bool:
        """Return True while LED duty is positive."""
        return self.value > 0.0

    def snapshot(self) -> dict[str, Any]:
        """Return LED state snapshot."""
        return {"value": round(self.value, 4), "energized": self.value > 0.0}


class VirtualBuzzer(VirtualPeripheral):
    """Active or passive piezo buzzer."""

    is_actuator = True

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
    ) -> None:
        """Initialize buzzer and claim its pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        self._pin_manager = pin_manager
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.active = False
        self.freq_hz = 0.0

    def on(self, freq_hz: float = 2000.0) -> None:
        """Enable buzzer tone."""
        now_s = self._clock.now()
        freq_f = float(freq_hz)
        if not math.isfinite(freq_f) or freq_f < 0.0:
            raise ValueError(f"freq_hz must be finite and non-negative, got {freq_hz!r}")
        self.active = True
        self.freq_hz = freq_f
        for pin in self.pins.values():
            self._pin_manager.write_owned(pin, 1.0)
        self._tracer.record(now_s, self.name, "on", freq_f)

    def off(self) -> None:
        """Silence buzzer."""
        now_s = self._clock.now()
        self.active = False
        self.freq_hz = 0.0
        for pin in self.pins.values():
            self._pin_manager.write_owned(pin, 0.0)
        self._tracer.record(now_s, self.name, "off", None)

    def is_energized(self) -> bool:
        """Return True while buzzer is sounding."""
        return self.active

    def snapshot(self) -> dict[str, Any]:
        """Return buzzer state snapshot."""
        return {"active": self.active, "freq_hz": self.freq_hz, "energized": self.active}


class VirtualButton(VirtualPeripheral):
    """Momentary push-button or E-stop switch driven by scenario timeline profile."""

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
        profile: TimelineProfile,
    ) -> None:
        """Initialize button and claim its GPIO pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self.pull_up = bool(params.get("pull_up", True))
        self._profile = profile
        self.read_count = 0

    def current_value(self) -> bool:
        """Return ground-truth pressed state at current simulation time."""
        return bool(self._profile.value_at(self._clock.now()))

    def is_pressed(self) -> bool:
        """Sample button state and increment controller read counter."""
        self.read_count += 1
        val = self.current_value()
        self._tracer.record(self._clock.now(), self.name, "read", val)
        return val

    def snapshot(self) -> dict[str, Any]:
        """Return button state snapshot."""
        return {"pressed": self.current_value(), "read_count": self.read_count}


class VirtualHCSR04(VirtualPeripheral):
    """HC-SR04 ultrasonic rangefinder reporting distance in cm or m."""

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
        profile: TimelineProfile,
    ) -> None:
        """Initialize HC-SR04 and claim trigger/echo pins."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self._profile = profile
        self.read_count = 0

    def current_distance_cm(self) -> float | None:
        """Return ground-truth distance in centimeters at current simulation time."""
        val = self._profile.value_at(self._clock.now())
        return None if val is None else float(val)

    def distance_cm(self) -> float | None:
        """Sample ultrasonic range in centimeters."""
        self.read_count += 1
        val = self.current_distance_cm()
        self._tracer.record(self._clock.now(), self.name, "distance_cm", val)
        return val

    def distance_m(self) -> float | None:
        """Sample ultrasonic range in meters."""
        cm = self.distance_cm()
        return None if cm is None else cm / 100.0

    def snapshot(self) -> dict[str, Any]:
        """Return ultrasonic sensor snapshot."""
        return {"distance_cm": self.current_distance_cm(), "read_count": self.read_count}


class VirtualDHT11(VirtualPeripheral):
    """DHT11 temperature/humidity sensor supporting transient checksum error profiles."""

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
        temp_profile: TimelineProfile,
        humidity_profile: TimelineProfile,
        error_profile: TimelineProfile,
    ) -> None:
        """Initialize DHT11 sensor and claim its data pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self._temp_profile = temp_profile
        self._humidity_profile = humidity_profile
        self._error_profile = error_profile
        self.min_poll_interval_s = float(params.get("min_poll_interval_s", 0.0))
        self._last_read_s: float | None = None
        self.read_count = 0

    def current_temp_c(self) -> float:
        """Return ground-truth temperature in Celsius."""
        return float(self._temp_profile.value_at(self._clock.now()))

    def current_humidity(self) -> float:
        """Return ground-truth relative humidity percentage."""
        return float(self._humidity_profile.value_at(self._clock.now()))

    def read(self) -> tuple[float, float]:
        """Read (temperature_c, humidity_pct), raising RuntimeError on transient checksum faults."""
        now_s = self._clock.now()
        if (
            self.min_poll_interval_s > 0.0
            and self._last_read_s is not None
            and (now_s - self._last_read_s) + 1e-9 < self.min_poll_interval_s
        ):
            self._monitor.record(
                code=CODE_DHT11_POLL_TOO_FAST,
                severity=MEDIUM,
                time_s=now_s,
                component=self.name,
                message=f"DHT11 polled after {now_s - self._last_read_s:.3f}s < {self.min_poll_interval_s:.3f}s",
            )
        self._last_read_s = now_s
        self.read_count += 1
        if bool(self._error_profile.value_at(now_s)):
            self._tracer.record(now_s, self.name, "error", "checksum")
            raise RuntimeError("DHT11 checksum error")
        temp = self.current_temp_c()
        hum = self.current_humidity()
        self._tracer.record(now_s, self.name, "read", {"temp_c": temp, "humidity": hum})
        return temp, hum

    def snapshot(self) -> dict[str, Any]:
        """Return DHT11 state snapshot."""
        return {
            "temp_c": round(self.current_temp_c(), 2),
            "humidity": round(self.current_humidity(), 2),
            "read_count": self.read_count,
        }


class VirtualPIR(VirtualPeripheral):
    """HC-SR501 PIR motion sensor."""

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
        profile: TimelineProfile,
    ) -> None:
        """Initialize PIR motion sensor and claim its output pin."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self._profile = profile
        self.read_count = 0

    def current_motion(self) -> bool:
        """Return ground-truth motion state."""
        return bool(self._profile.value_at(self._clock.now()))

    def motion_detected(self) -> bool:
        """Sample PIR motion state."""
        self.read_count += 1
        val = self.current_motion()
        self._tracer.record(self._clock.now(), self.name, "motion", val)
        return val

    def snapshot(self) -> dict[str, Any]:
        """Return PIR sensor snapshot."""
        return {"motion": self.current_motion(), "read_count": self.read_count}


class VirtualMFRC522(VirtualPeripheral):
    """SPI MFRC522 RFID card reader."""

    def __init__(
        self,
        name: str,
        pins: dict[str, int],
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        pin_manager: PinManager,
        profile: TimelineProfile,
    ) -> None:
        """Initialize RFID reader and claim optional reset/CS pins."""
        super().__init__(name, clock, monitor, tracer)
        self.pins = dict(pins)
        for role, pin in self.pins.items():
            pin_manager.claim(pin, owner=name, role=role)
        self._profile = profile
        self.read_count = 0

    def current_uid(self) -> str | None:
        """Return active RFID UID string or None."""
        val = self._profile.value_at(self._clock.now())
        return None if val is None or val == "" else str(val)

    def read_uid(self) -> str | None:
        """Poll RFID reader for tag UID."""
        self.read_count += 1
        uid = self.current_uid()
        self._tracer.record(self._clock.now(), self.name, "read_uid", uid)
        return uid

    def snapshot(self) -> dict[str, Any]:
        """Return RFID state snapshot."""
        return {"uid": self.current_uid(), "read_count": self.read_count}


class I2CDeviceProtocol:
    """Mixin interface for virtual I2C peripheral register handling."""

    address: int

    def i2c_read_byte(self, reg: int) -> int:
        """Read a single byte from register ``reg``."""
        raise OSError(121, f"Unsupported I2C read on reg {reg:#x}")

    def i2c_write_byte(self, reg: int, val: int) -> None:
        """Write a single byte to register ``reg``."""
        raise OSError(121, f"Unsupported I2C write on reg {reg:#x}")

    def i2c_read_block(self, reg: int, length: int) -> list[int]:
        """Read ``length`` consecutive bytes starting at ``reg``."""
        return [self.i2c_read_byte(reg + offset) for offset in range(length)]


class VirtualADC(VirtualPeripheral, I2CDeviceProtocol):
    """PCF8591/ADS7830 style I2C 8-channel analog-to-digital converter."""

    def __init__(
        self,
        name: str,
        address: int,
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        channel_profiles: dict[int, TimelineProfile],
    ) -> None:
        """Initialize I2C ADC at ``address`` with per-channel timeline profiles."""
        super().__init__(name, clock, monitor, tracer)
        self.address = address
        self.max_value = int(params.get("max_value", 255))
        self._channels = channel_profiles
        self.read_count = 0

    def read_channel(self, channel: int) -> int:
        """Sample integer ADC counts on ``channel`` (0..7)."""
        if not 0 <= channel <= 7:
            raise ValueError(f"ADC channel must be in 0..7, got {channel}")
        self.read_count += 1
        profile = self._channels.get(channel)
        raw = 0 if profile is None else float(profile.value_at(self._clock.now()))
        val = max(0, min(self.max_value, round(raw)))
        self._tracer.record(self._clock.now(), self.name, f"ch{channel}", val)
        return val

    def i2c_read_byte(self, reg: int) -> int:
        """Map register/command index modulo 8 to ``read_channel``."""
        return self.read_channel(reg & 0x07) & 0xFF

    def snapshot(self) -> dict[str, Any]:
        """Return ADC state snapshot."""
        ch0 = 0.0 if 0 not in self._channels else float(self._channels[0].value_at(self._clock.now()))
        return {
            "ch0": round(ch0, 2),
            "read_count": self.read_count,
        }


class VirtualMPU6050(VirtualPeripheral, I2CDeviceProtocol):
    """I2C 6-axis IMU supporting wake initialization, tilt angle, and accel registers."""

    REG_PWR_MGMT_1 = 0x6B
    REG_ACCEL_XOUT_H = 0x3B

    def __init__(
        self,
        name: str,
        address: int,
        params: dict[str, Any],
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
        tilt_profile: TimelineProfile,
    ) -> None:
        """Initialize MPU6050 at I2C ``address`` (default 0x68)."""
        super().__init__(name, clock, monitor, tracer)
        self.address = address
        self.awake = bool(params.get("start_awake", False))
        self._tilt_profile = tilt_profile
        self.read_count = 0

    def wake(self) -> None:
        """Clear sleep bit in PWR_MGMT_1 (0x6B) to wake the IMU."""
        self.awake = True
        self._tracer.record(self._clock.now(), self.name, "wake", True)

    def current_tilt_deg(self) -> float:
        """Return ground-truth pitch/tilt magnitude in degrees."""
        return float(self._tilt_profile.value_at(self._clock.now()))

    def read_tilt_deg(self) -> float:
        """Read IMU tilt angle in degrees; raises RuntimeError if still in sleep mode."""
        if not self.awake:
            raise RuntimeError("MPU6050 is sleeping; call wake() or write 0x00 to register 0x6B first")
        self.read_count += 1
        tilt = self.current_tilt_deg()
        self._tracer.record(self._clock.now(), self.name, "tilt_deg", round(tilt, 3))
        return tilt

    def read_accel(self) -> tuple[float, float, float]:
        """Return (ax, ay, az) in g derived from simulated tilt angle."""
        tilt_rad = math.radians(self.read_tilt_deg())
        return (math.sin(tilt_rad), 0.0, math.cos(tilt_rad))

    def _accel_bytes(self) -> list[int]:
        if not self.awake:
            return [0, 0, 0, 0, 0, 0]
        ax, ay, az = self.read_accel()
        raw = [max(-32768, min(32767, round(val * 16384.0))) for val in (ax, ay, az)]
        packed = struct.pack(">hhh", *raw)
        return list(packed)

    def i2c_write_byte(self, reg: int, val: int) -> None:
        """Handle I2C write to PWR_MGMT_1 (0x6B)."""
        if reg == self.REG_PWR_MGMT_1:
            self.awake = (val & 0x40) == 0
            self._tracer.record(self._clock.now(), self.name, "pwr_mgmt_1", val)
            return
        raise OSError(121, f"Unsupported MPU6050 write register {reg:#x}")

    def i2c_read_byte(self, reg: int) -> int:
        """Read a byte from PWR_MGMT_1 or ACCEL registers."""
        if reg == self.REG_PWR_MGMT_1:
            return 0x00 if self.awake else 0x40
        if self.REG_ACCEL_XOUT_H <= reg < self.REG_ACCEL_XOUT_H + 6:
            data = self._accel_bytes()
            return data[reg - self.REG_ACCEL_XOUT_H]
        raise OSError(121, f"Unsupported MPU6050 read register {reg:#x}")

    def i2c_read_block(self, reg: int, length: int) -> list[int]:
        """Read contiguous MPU6050 register block (e.g. 6 bytes at 0x3B)."""
        if reg == self.REG_ACCEL_XOUT_H and length == 6:
            return self._accel_bytes()
        return [self.i2c_read_byte(reg + i) for i in range(length)]

    def snapshot(self) -> dict[str, Any]:
        """Return IMU state snapshot."""
        return {
            "awake": self.awake,
            "tilt_deg": round(self.current_tilt_deg(), 3),
            "read_count": self.read_count,
        }


class VirtualLCD1602(VirtualPeripheral, I2CDeviceProtocol):
    """I2C 16x2 character LCD module tracking line text history."""

    def __init__(
        self,
        name: str,
        address: int,
        clock: VirtualClock,
        monitor: SafetyMonitor,
        tracer: TraceRecorder,
    ) -> None:
        """Initialize 16x2 LCD at I2C ``address`` (default 0x27)."""
        super().__init__(name, clock, monitor, tracer)
        self.address = address
        self.lines: list[str] = [" " * 16, " " * 16]
        self.history: list[tuple[float, str, str]] = [(0.0, self.lines[0], self.lines[1])]
        self.i2c_write_attempts = 0

    def i2c_write_byte(self, reg: int, val: int) -> None:
        """Record direct LCD writes while preserving the unsupported-register response."""
        self.i2c_write_attempts += 1
        super().i2c_write_byte(reg, val)

    def write_line(self, row: int, text: str) -> None:
        """Write text to row 0 or 1, padded/truncated to 16 columns."""
        if row not in (0, 1):
            raise ValueError(f"LCD row must be 0 or 1, got {row!r}")
        formatted = str(text)[:16].ljust(16)
        self.lines[row] = formatted
        now_s = self._clock.now()
        self.history.append((now_s, self.lines[0], self.lines[1]))
        self._tracer.record(now_s, self.name, f"line{row}", formatted.strip())

    def clear(self) -> None:
        """Clear both LCD lines."""
        self.lines = [" " * 16, " " * 16]
        now_s = self._clock.now()
        self.history.append((now_s, self.lines[0], self.lines[1]))
        self._tracer.record(now_s, self.name, "clear", None)

    def snapshot(self) -> dict[str, Any]:
        """Return LCD state snapshot."""
        return {"line0": self.lines[0].rstrip(), "line1": self.lines[1].rstrip()}


class VirtualI2CBus:
    """SMBus-like I2C controller dispatching transactions to attached I2C peripherals."""

    def __init__(self, enabled: bool, clock: VirtualClock, monitor: SafetyMonitor) -> None:
        """Initialize virtual I2C bus."""
        self.enabled = enabled
        self._clock = clock
        self._monitor = monitor
        self._devices: dict[int, I2CDeviceProtocol] = {}

    def register(self, device: I2CDeviceProtocol) -> None:
        """Attach an I2C device by 7-bit address."""
        self._devices[device.address] = device

    def scan(self) -> list[int]:
        """Return sorted 7-bit addresses present on the bus."""
        return sorted(self._devices) if self.enabled else []

    def _resolve(self, address: int) -> I2CDeviceProtocol:
        now_s = self._clock.now()
        if not self.enabled:
            self._monitor.record(
                code=CODE_I2C_INVALID_ADDRESS,
                severity=CRITICAL,
                time_s=now_s,
                component="i2c",
                message=f"I2C transaction attempted to {address:#x} with I2C bus disabled",
                details={"address": address},
            )
            raise OSError(121, "I2C bus disabled")
        dev = self._devices.get(address)
        if dev is None:
            self._monitor.record(
                code=CODE_I2C_INVALID_ADDRESS,
                severity=CRITICAL,
                time_s=now_s,
                component="i2c",
                message=f"I2C transaction to unmapped address {address:#x}",
                details={"address": address, "known": sorted(self._devices)},
            )
            raise OSError(121, f"Remote I/O error at address {address:#x}")
        return dev

    def read_byte_data(self, address: int, register: int) -> int:
        """Read one byte from ``register`` at I2C ``address``."""
        return self._resolve(address).i2c_read_byte(register)

    def write_byte_data(self, address: int, register: int, value: int) -> None:
        """Write one byte ``value`` to ``register`` at I2C ``address``."""
        self._resolve(address).i2c_write_byte(register, value)

    def read_i2c_block_data(self, address: int, register: int, length: int) -> list[int]:
        """Read a block of ``length`` bytes starting at ``register``."""
        return self._resolve(address).i2c_read_block(register, length)
