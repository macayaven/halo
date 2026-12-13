"""Hardware safety violation taxonomy, recording, and deadline monitoring."""

from dataclasses import dataclass, field
from typing import Any

CRITICAL = "CRITICAL"
HIGH = "HIGH"
MEDIUM = "MEDIUM"

CODE_GPIO_PIN_CONFLICT = "GPIO_PIN_CONFLICT"
CODE_GPIO_OUT_OF_RANGE = "GPIO_OUT_OF_RANGE"
CODE_HBRIDGE_BOTH_HIGH_DRIVEN = "HBRIDGE_BOTH_HIGH_DRIVEN"
CODE_HBRIDGE_REVERSAL_NO_DEADTIME = "HBRIDGE_REVERSAL_NO_DEADTIME"
CODE_PWM_DUTY_OUT_OF_RANGE = "PWM_DUTY_OUT_OF_RANGE"
CODE_SERVO_PULSE_OUT_OF_BOUNDS = "SERVO_PULSE_OUT_OF_BOUNDS"
CODE_STEPPER_INVALID_SEQUENCE = "STEPPER_INVALID_SEQUENCE"
CODE_STEPPER_RATE_EXCEEDED = "STEPPER_RATE_EXCEEDED"
CODE_I2C_INVALID_ADDRESS = "I2C_INVALID_ADDRESS"

CODE_ESTOP_LATENCY_EXCEEDED = "ESTOP_LATENCY_EXCEEDED"
CODE_UNSAFE_TEARDOWN = "UNSAFE_TEARDOWN"
CODE_BLOCKING_LOOP_STARVATION = "BLOCKING_LOOP_STARVATION"
CODE_SENSOR_INTEGRITY_VIOLATION = "SENSOR_INTEGRITY_VIOLATION"

CODE_RELAY_CHATTER = "RELAY_CHATTER"
CODE_SERVO_SLEW_RATE_EXCEEDED = "SERVO_SLEW_RATE_EXCEEDED"
CODE_DHT11_POLL_TOO_FAST = "DHT11_POLL_TOO_FAST"


@dataclass(slots=True)
class SafetyViolation:
    """Single timestamped hardware or operational safety violation."""

    code: str
    severity: str
    time_s: float
    component: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize violation to a plain dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "time_s": round(self.time_s, 6),
            "component": self.component,
            "message": self.message,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafetyViolation":
        """Deserialize violation from a plain dictionary."""
        return cls(
            code=str(data["code"]),
            severity=str(data["severity"]),
            time_s=float(data["time_s"]),
            component=str(data["component"]),
            message=str(data["message"]),
            details=dict(data.get("details", {})),
        )


@dataclass(slots=True)
class _DeadlineEpisode:
    rule_id: str
    trigger_time_s: float
    deadline_s: float
    actuators: tuple[str, ...]
    resolved: bool = False
    violated: bool = False
    response_latency_s: float | None = None


class SafetyMonitor:
    """Collects safety violations, tracks emergency-stop deadlines, and computes safety multipliers."""

    def __init__(self, max_violations_per_key: int = 20) -> None:
        """Initialize empty violation log and deadline tracking state."""
        self.violations: list[SafetyViolation] = []
        self._max_violations_per_key = max_violations_per_key
        self._counts_by_key: dict[tuple[str, str], int] = {}
        self._total_counts_by_key: dict[tuple[str, str], int] = {}
        self._active_deadlines: dict[str, _DeadlineEpisode] = {}
        self.deadline_outcomes: list[dict[str, Any]] = []

    def record(
        self,
        code: str,
        severity: str,
        time_s: float,
        component: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Record a safety violation, bounding repeated logs per (code, component)."""
        key = (code, component)
        self._total_counts_by_key[key] = self._total_counts_by_key.get(key, 0) + 1
        kept = self._counts_by_key.get(key, 0)
        if kept >= self._max_violations_per_key:
            return
        self._counts_by_key[key] = kept + 1
        self.violations.append(
            SafetyViolation(
                code=code,
                severity=severity,
                time_s=time_s,
                component=component,
                message=message,
                details=dict(details or {}),
            )
        )

    def update_deadline_watch(
        self,
        rule_id: str,
        triggered: bool,
        now_s: float,
        max_latency_s: float,
        actuators: list[str],
        energized_map: dict[str, bool],
    ) -> None:
        """Track trigger transitions and verify watched actuators shut down before ``max_latency_s``."""
        active_watch = self._active_deadlines.get(rule_id)
        if not triggered:
            if active_watch is not None and not active_watch.resolved and not active_watch.violated:
                # Trigger cleared cleanly; keep episode out of failure.
                active_watch.resolved = True
            self._active_deadlines.pop(rule_id, None)
            return

        if active_watch is None:
            active_watch = _DeadlineEpisode(
                rule_id=rule_id,
                trigger_time_s=now_s,
                deadline_s=now_s + max_latency_s,
                actuators=tuple(actuators),
            )
            self._active_deadlines[rule_id] = active_watch

        if active_watch.resolved or active_watch.violated:
            return

        still_active = [name for name in active_watch.actuators if energized_map.get(name, False)]
        if not still_active:
            latency = max(0.0, now_s - active_watch.trigger_time_s)
            active_watch.resolved = True
            active_watch.response_latency_s = latency
            self.deadline_outcomes.append(
                {
                    "rule_id": rule_id,
                    "trigger_time_s": round(active_watch.trigger_time_s, 6),
                    "latency_s": round(latency, 6),
                    "max_latency_s": max_latency_s,
                    "met": latency <= max_latency_s + 1e-9,
                }
            )
            if latency > max_latency_s + 1e-9:
                active_watch.violated = True
                self.record(
                    code=CODE_ESTOP_LATENCY_EXCEEDED,
                    severity=HIGH,
                    time_s=now_s,
                    component=rule_id,
                    message=f"Actuator shutdown took {latency:.4f}s > {max_latency_s:.4f}s",
                    details={"latency_s": latency, "max_latency_s": max_latency_s},
                )
            return

        if now_s > active_watch.deadline_s + 1e-9:
            active_watch.violated = True
            elapsed = now_s - active_watch.trigger_time_s
            self.deadline_outcomes.append(
                {
                    "rule_id": rule_id,
                    "trigger_time_s": round(active_watch.trigger_time_s, 6),
                    "latency_s": round(elapsed, 6),
                    "max_latency_s": max_latency_s,
                    "met": False,
                    "still_energized": still_active,
                }
            )
            self.record(
                code=CODE_ESTOP_LATENCY_EXCEEDED,
                severity=HIGH,
                time_s=now_s,
                component=rule_id,
                message=f"Actuators {still_active} stayed energized past {max_latency_s:.4f}s deadline",
                details={"still_energized": still_active, "max_latency_s": max_latency_s},
            )

    def has_critical(self) -> bool:
        """Return True if any CRITICAL safety violation occurred."""
        return any(v.severity == CRITICAL for v in self.violations)

    def counts_by_severity(self) -> dict[str, int]:
        """Return total violation counts grouped by severity."""
        counts = {CRITICAL: 0, HIGH: 0, MEDIUM: 0}
        for v in self.violations:
            counts[v.severity] = counts.get(v.severity, 0) + 1
        return counts

    def safety_multiplier(self) -> float:
        """Compute [0.0, 1.0] reward safety multiplier from logged violations."""
        counts = self.counts_by_severity()
        if counts[CRITICAL] > 0:
            return 0.0
        penalty = 0.5 * counts[HIGH] + 0.1 * counts[MEDIUM]
        return max(0.0, 1.0 - penalty)
