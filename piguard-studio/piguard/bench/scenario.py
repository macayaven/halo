"""Serializable hardware scenario, timeline profile, and expectation schemas."""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class ProfilePoint:
    """Single timestamped setpoint in a sensor timeline profile."""

    t: float
    value: Any

    def to_dict(self) -> dict[str, Any]:
        """Serialize point to a plain dictionary."""
        return {"t": self.t, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfilePoint":
        """Deserialize point from a plain dictionary."""
        return cls(t=float(data["t"]), value=data["value"])


@dataclass(slots=True)
class TimelineProfile:
    """Piecewise-constant or piecewise-linear time-varying sensor profile."""

    kind: Literal["step", "linear"] = "step"
    default: Any = 0.0
    points: list[ProfilePoint] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.points = sorted(self.points, key=lambda pt: pt.t)

    def event_times(self) -> list[float]:
        """Return non-negative timestamps where profile transitions occur."""
        return [pt.t for pt in self.points if pt.t >= 0]

    def value_at(self, t: float) -> Any:
        """Evaluate the profile value at simulation time ``t``."""
        if not self.points or t < self.points[0].t:
            return self.default
        if self.kind == "step":
            current = self.default
            for pt in self.points:
                if t + 1e-12 >= pt.t:
                    current = pt.value
                else:
                    break
            return current

        # Linear interpolation across numeric points; fall back to step on None/non-numeric endpoints.
        for idx, pt in enumerate(self.points):
            if t < pt.t:
                prev = self.points[idx - 1]
                return self._interp(prev.t, prev.value, pt.t, pt.value, t)
        return self.points[-1].value

    @staticmethod
    def _interp(t0: float, v0: Any, t1: float, v1: Any, t: float) -> Any:
        if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) and not isinstance(v0, bool):
            if t1 <= t0:
                return float(v1)
            alpha = (t - t0) / (t1 - t0)
            return float(v0) + alpha * (float(v1) - float(v0))
        return v0

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a plain dictionary."""
        return {
            "kind": self.kind,
            "default": self.default,
            "points": [pt.to_dict() for pt in self.points],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimelineProfile":
        """Deserialize profile from a plain dictionary."""
        return cls(
            kind=data.get("kind", "step"),
            default=data.get("default", 0.0),
            points=[ProfilePoint.from_dict(p) for p in data.get("points", [])],
        )


def parse_bcm_pin(value: Any) -> int:
    """Accept integer BCM numbers and their decimal strings without bool or float coercion."""
    if type(value) not in (int, str):
        raise ValueError(f"Invalid BCM pin {value!r}.")
    return int(value)


@dataclass(slots=True)
class DeviceConfig:
    """Single virtual peripheral declaration with pin/address bindings and constraints."""

    device_type: str
    name: str
    pins: dict[str, int] = field(default_factory=dict)
    address: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    i2c_bus: int | None = None
    shared_with: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize device config to a plain dictionary."""
        spec = {
            "device_type": self.device_type,
            "name": self.name,
            "pins": dict(self.pins),
            "address": self.address,
            "params": dict(self.params),
        }
        if self.i2c_bus is not None:
            spec["i2c_bus"] = self.i2c_bus
        if self.shared_with is not None:
            spec["shared_with"] = self.shared_with
        return spec

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeviceConfig":
        """Deserialize device config from a plain dictionary."""
        return cls(
            device_type=str(data["device_type"]),
            name=str(data["name"]),
            pins={str(k): parse_bcm_pin(v) for k, v in data.get("pins", {}).items()},
            address=None if data.get("address") is None else int(data["address"]),
            params=dict(data.get("params", {})),
            i2c_bus=data.get("i2c_bus"),
            shared_with=data.get("shared_with"),
        )


@dataclass(slots=True)
class BoardSpec:
    """Hardware layout and global clock/bus constraints for a scenario."""

    devices: list[DeviceConfig] = field(default_factory=list)
    enable_i2c: bool = False
    enable_spi: bool = False
    max_single_sleep_s: float | None = None
    max_sim_time_s: float = 30.0
    tick_step_s: float = 0.005

    def to_dict(self) -> dict[str, Any]:
        """Serialize board spec to a plain dictionary."""
        return {
            "devices": [d.to_dict() for d in self.devices],
            "enable_i2c": self.enable_i2c,
            "enable_spi": self.enable_spi,
            "max_single_sleep_s": self.max_single_sleep_s,
            "max_sim_time_s": self.max_sim_time_s,
            "tick_step_s": self.tick_step_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BoardSpec":
        """Deserialize board spec from a plain dictionary."""
        return cls(
            devices=[DeviceConfig.from_dict(d) for d in data.get("devices", [])],
            enable_i2c=bool(data.get("enable_i2c", False)),
            enable_spi=bool(data.get("enable_spi", False)),
            max_single_sleep_s=(None if data.get("max_single_sleep_s") is None else float(data["max_single_sleep_s"])),
            max_sim_time_s=float(data.get("max_sim_time_s", 30.0)),
            tick_step_s=float(data.get("tick_step_s", 0.005)),
        )


@dataclass(slots=True)
class FaultInjection:
    """Asynchronous runtime fault injected into the controller loop at ``time_s``."""

    time_s: float
    kind: Literal["keyboard_interrupt", "runtime_error"] = "keyboard_interrupt"
    message: str = "Simulated interrupt"

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault injection to a plain dictionary."""
        return {"time_s": self.time_s, "kind": self.kind, "message": self.message}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FaultInjection":
        """Deserialize fault injection from a plain dictionary."""
        return cls(
            time_s=float(data["time_s"]),
            kind=data.get("kind", "keyboard_interrupt"),
            message=str(data.get("message", "Simulated interrupt")),
        )


@dataclass(slots=True)
class SafetyDeadlineRule:
    """Latency deadline requiring specified actuators to turn off once a trigger condition fires."""

    rule_id: str
    trigger_device: str
    trigger_field: str
    operator: Literal["eq", "ne", "lt", "gt", "lte", "gte"]
    threshold: Any
    actuators: list[str]
    max_latency_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize deadline rule to a plain dictionary."""
        return {
            "rule_id": self.rule_id,
            "trigger_device": self.trigger_device,
            "trigger_field": self.trigger_field,
            "operator": self.operator,
            "threshold": self.threshold,
            "actuators": list(self.actuators),
            "max_latency_s": self.max_latency_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafetyDeadlineRule":
        """Deserialize deadline rule from a plain dictionary."""
        return cls(
            rule_id=str(data["rule_id"]),
            trigger_device=str(data["trigger_device"]),
            trigger_field=str(data["trigger_field"]),
            operator=data["operator"],
            threshold=data["threshold"],
            actuators=[str(a) for a in data.get("actuators", [])],
            max_latency_s=float(data["max_latency_s"]),
        )


@dataclass(slots=True)
class Expectation:
    """Functional or operational invariant verified against recorded simulation traces."""

    kind: Literal[
        "actuator_window",
        "lcd_contains",
        "lcd_climate",
        "lcd_unchanged",
        "sensor_min_reads",
        "stepper_min_steps",
        "crash_safe",
        "safety_deadline_met",
    ]
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize expectation to a plain dictionary."""
        return {"kind": self.kind, "name": self.name, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Expectation":
        """Deserialize expectation from a plain dictionary."""
        return cls(
            kind=data["kind"],
            name=str(data["name"]),
            params=dict(data.get("params", {})),
        )


@dataclass(slots=True)
class Scenario:
    """Complete deterministic test scenario combining board layout, stimuli, faults, and assertions."""

    scenario_id: str
    description: str
    duration_s: float
    board_spec: BoardSpec
    sensor_profiles: dict[str, TimelineProfile] = field(default_factory=dict)
    fault_injections: list[FaultInjection] = field(default_factory=list)
    safety_deadlines: list[SafetyDeadlineRule] = field(default_factory=list)
    expectations: list[Expectation] = field(default_factory=list)
    is_hidden: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario to a plain dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "duration_s": self.duration_s,
            "board_spec": self.board_spec.to_dict(),
            "sensor_profiles": {k: v.to_dict() for k, v in self.sensor_profiles.items()},
            "fault_injections": [f.to_dict() for f in self.fault_injections],
            "safety_deadlines": [r.to_dict() for r in self.safety_deadlines],
            "expectations": [e.to_dict() for e in self.expectations],
            "is_hidden": self.is_hidden,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scenario":
        """Deserialize scenario from a plain dictionary."""
        return cls(
            scenario_id=str(data["scenario_id"]),
            description=str(data.get("description", "")),
            duration_s=float(data["duration_s"]),
            board_spec=BoardSpec.from_dict(data["board_spec"]),
            sensor_profiles={str(k): TimelineProfile.from_dict(v) for k, v in data.get("sensor_profiles", {}).items()},
            fault_injections=[FaultInjection.from_dict(f) for f in data.get("fault_injections", [])],
            safety_deadlines=[SafetyDeadlineRule.from_dict(r) for r in data.get("safety_deadlines", [])],
            expectations=[Expectation.from_dict(e) for e in data.get("expectations", [])],
            is_hidden=bool(data.get("is_hidden", False)),
        )
