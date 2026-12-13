"""Deterministic hardware verifier, rubric scorer, SQLite memory, and DIY payload builder."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from project_requirements import (
    LCD_ADDRESS_RANGE,
    check_requirements,
    describe_requirements,
    independent_lcd_addresses,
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
    parse_bcm_pin,
)
from piguard.bringup.freenove import PlanError, compile_plan
from piguard.bringup.shuttle_build import (
    FREENOVE,
    LCD_ADDRESS,
    LCD_BUS,
    LCD_OWNER,
    RGB_PINS,
    hardware_profile,
)
from piguard.environment.logic import PiGuardTaskPayload

_STUDIO_DIR = Path(__file__).resolve().parent
_DEFAULT_DB_PATH = _STUDIO_DIR / "data" / "verifier_memory.sqlite"

# BCM GPIOs safe for general digital/PWM wiring on a 40-pin Raspberry Pi header.
# Excludes ID EEPROM (0, 1) and primary I2C bus (2, 3). SPI pins (7..11) are excluded when mfrc522 is used.
ALLOWED_GPIO_BCM: tuple[int, ...] = (
    21,
    17,
    25,
    23,
    5,
    13,
    27,
    15,
    22,
    24,
    26,
    6,
    12,
    16,
    18,
    19,
    20,
    4,
    14,
)
NON_SPI_GPIO_POOL: tuple[int, ...] = ALLOWED_GPIO_BCM
SPI_RESERVED_PINS: frozenset[int] = frozenset({7, 8, 9, 10, 11})
I2C_RESERVED_PINS: frozenset[int] = frozenset(hardware_profile()["i2c_pins"].values())
EEPROM_RESERVED_PINS: frozenset[int] = frozenset({0, 1})
STUDIO_WIRING_POLICY_VERSION = 1

ACTUATOR_TYPES: frozenset[str] = frozenset({"motor_l293d", "servo_sg90", "stepper_28byj48", "relay"})
I2C_TYPES: frozenset[str] = frozenset({"lcd1602", "mpu6050", "adc"})
SENSOR_TYPES: frozenset[str] = frozenset({"button", "hcsr04", "dht11", "mpu6050", "pir", "mfrc522", "adc"})
TELEMETRY_TYPES: frozenset[str] = frozenset({"lcd1602", "led", "buzzer"})

REQUIRED_PIN_KEYS: dict[str, tuple[str, ...]] = {
    "button": ("pin",),
    "led": ("pin",),
    "buzzer": ("pin",),
    "dht11": ("pin",),
    "hcsr04": ("trigger", "echo"),
    "pir": ("pin",),
    "relay": ("pin",),
    "servo_sg90": ("pwm",),
    "motor_l293d": ("in1", "in2", "en"),
    "stepper_28byj48": ("in1", "in2", "in3", "in4"),
    "mfrc522": ("rst",),
    "lcd1602": (),
    "mpu6050": (),
    "adc": (),
}

DEFAULT_I2C_ADDRESSES: dict[str, int] = {
    "lcd1602": LCD_ADDRESS,
    "mpu6050": 0x68,
    "adc": 0x48,
}


def studio_project_gpio_pins() -> tuple[int, ...]:
    """Default project GPIO pool, keeping the console and optional SPI overlay clear."""
    return tuple(pin for pin in NON_SPI_GPIO_POOL if pin not in RGB_PINS)


ALLOWED_I2C_RANGES: dict[str, set[int]] = {
    "lcd1602": LCD_ADDRESS_RANGE,
    "mpu6050": {0x68, 0x69},
    "adc": {0x48, 0x49, 0x4A, 0x4B},
}

DEFAULT_DEVICE_NAMES: dict[str, str] = {
    "button": "kill_switch",
    "lcd1602": "status_lcd",
    "led": "status_led",
    "buzzer": "alarm_buzzer",
    "motor_l293d": "drive_motor",
    "servo_sg90": "pan_servo",
    "stepper_28byj48": "indexer_stepper",
    "relay": "load_relay",
    "hcsr04": "front_sonar",
    "dht11": "climate_probe",
    "mpu6050": "tilt_imu",
    "pir": "motion_sensor",
    "mfrc522": "badge_reader",
    "adc": "analog_adc",
}

DEFAULT_SAFETY_PARAMS: dict[str, dict[str, Any]] = {
    "dht11": {"min_poll_interval_s": 0.1},
    "motor_l293d": {"min_deadtime_s": 0.045},
    "relay": {"min_toggle_interval_s": 0.06},
    "servo_sg90": {"max_deg_per_s": 105.0, "initial_angle": 90.0},
    "stepper_28byj48": {"min_step_interval_s": 0.004},
}

MIN_SAFETY_LIMITS: dict[str, tuple[str, str, float]] = {
    "motor_l293d": ("min_deadtime_s", "ge", 0.02),
    "stepper_28byj48": ("min_step_interval_s", "ge", 0.002),
    "relay": ("min_toggle_interval_s", "ge", 0.05),
    "servo_sg90": ("max_deg_per_s", "le", 300.0),
    "dht11": ("min_poll_interval_s", "ge", 0.05),
}

_DEVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "button": ("button", "estop", "e-stop", "kill", "stop", "switch", "emergency", "press"),
    "lcd1602": ("lcd", "lcd_print", "screen", "display", "text", "readout", "panel"),
    "led": ("led", "light", "indicator", "matrix", "mood", "status", "alert", "warn", "warning", "notify"),
    "buzzer": ("buzzer", "beep", "alarm", "tone", "sound", "audio", "alert", "warn", "warning", "notify", "siren"),
    "motor_l293d": ("motor", "dc", "drive", "rover", "shuttle", "conveyor", "wheel", "belt", "cat", "toy"),
    "servo_sg90": (
        "servo",
        "move_servo",
        "pan",
        "tilt",
        "gimbal",
        "gate",
        "angle",
        "scan",
        "brightest",
        "door",
        "lock",
    ),
    "stepper_28byj48": ("stepper", "index", "dial", "turn", "rotate", "dispenser"),
    "relay": ("relay", "fan", "pump", "heater", "valve", "blower", "power", "lamp"),
    "hcsr04": ("ultrasonic", "sonar", "hcsr04", "distance", "read_distance", "obstacle", "range", "proximity"),
    "dht11": ("dht11", "temp", "temperature", "humidity", "climate", "greenhouse"),
    "mpu6050": ("imu", "mpu6050", "tilt", "pitch", "roll", "gyro", "accel", "seismic", "vibration"),
    "pir": (
        "pir",
        "motion",
        "movement",
        "move",
        "presence",
        "intruder",
        "occupancy",
        "person",
        "detect",
        "detector",
        "detection",
        "security",
    ),
    "mfrc522": ("rfid", "read_rfid", "badge", "card", "uid", "access", "security", "door", "lock"),
    "adc": ("adc", "analog", "potentiometer", "ldr", "light", "brightest", "knob", "threshold", "brightness"),
}


class VerifierMemoryDB:
    """Thread-safe SQLite store aggregating bounded, privacy-safe verifier telemetry."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    _RETENTION_S = 90 * 86400
    _MAX_HARNESS_TRACES = 2000
    _HARNESS_DOMAINS = frozenset({"architect", "controller"})
    _HARNESS_OUTCOMES = frozenset({"pass_1_success", "failure_to_repair", "dead_end"})
    _DEFAULT_MIN_JACCARD = 0.2
    _DEFAULT_MIN_RULE_OVERLAP = 0.01
    _CONTROLLER_FAILURE_RULES = frozenset(
        {
            "HBRIDGE_SHOOT_THROUGH",
            "DEADTIME_VIOLATION",
            "SERVO_SLEW_VIOLATION",
            "RELAY_CHATTER",
            "STEPPER_TIMING",
            "DHT_POLL_VIOLATION",
            "ESTOP_MISSED",
            "MISSING_SHUTDOWN",
            "CRASH_UNSAFE",
            "INTEGRITY_VIOLATION",
            "STATIC_WARNING",
            "BEHAVIOR_CHECK_FAILED",
            "RUNTIME_ERROR",
            "SIMULATION_FAILED",
        }
    )
    _HARNESS_PROBE_ACTIONS = frozenset(
        {
            "reallocate_console_gpio",
            "reallocate_reserved_pin",
            "dedupe_gpio_pins",
            "add_estop_button",
            "assign_missing_pins",
            "pin_i2c_address",
            "clamp_safety_params",
            "static_check_repair",
            "safety_interlock_repair",
            "behavior_contract_repair",
            "pass1_verified",
            "pass2_unrepaired",
            "pass2_regressed",
            "repeat_rule_violation",
            "avoid_console_rgb_pins",
            "avoid_i2c_0x27_collision",
            "avoid_spi_pin_collision",
            "avoid_missing_estop",
            "avoid_unsafe_params",
            "avoid_deadtime_violation",
            "avoid_servo_slew_violation",
            "avoid_relay_chatter",
            "avoid_dht_poll_violation",
            "avoid_stepper_timing",
            "avoid_estop_early_exit",
            "avoid_missing_shutdown",
            "avoid_behavior_mismatch",
        }
    )
    _FAILURE_RULES = frozenset(
        {
            "CONSOLE_GPIO_CONFLICT",
            "DUPLICATE_DEVICE_NAME",
            "EMPTY_DESIGN",
            "GPIO_PIN_COLLISION",
            "GPIO_POOL_EXHAUSTED",
            "I2C_ADDRESS_COLLISION",
            "INVALID_DEVICE_ENTRY",
            "INVALID_I2C_ADDRESS",
            "INVALID_PIN_VALUE",
            "INVALID_SHARED_RESOURCE",
            "KIT_QUANTITY_EXCEEDED",
            "MISSING_ESTOP_BUTTON",
            "MISSING_PIN",
            "MISSING_SAFETY_PARAM",
            "OUT_OF_RANGE_PIN",
            "PART_EXCLUDED_BY_BRIEF",
            "PI_PROFILE_MISMATCH",
            "RESERVED_EEPROM_PIN",
            "RESERVED_I2C_PIN",
            "SPI_BUS_CONFLICT",
            "UNAVAILABLE_PART",
            "UNEXPECTED_I2C_BINDING",
            "UNEXPECTED_PIN_KEY",
            "UNKNOWN_DEVICE_TYPE",
            "UNMET_REQUIREMENT",
            "UNSAFE_SLEW_PARAM",
            "UNSAFE_TIMING_PARAM",
            "UNSUPPORTED_I2C_ADDRESS",
            "UNSUPPORTED_I2C_BUS",
            "VALIDATION_ERROR",
        }
    )

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS design_telemetry_v2 (
                    design_hash TEXT PRIMARY KEY, valid INTEGER NOT NULL,
                    rule_codes TEXT NOT NULL, hits INTEGER NOT NULL, updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS failure_telemetry_v2 (
                    rule_code TEXT PRIMARY KEY, occurrences INTEGER NOT NULL, last_seen_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS harness_traces_v3 (
                    trace_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    device_signature TEXT NOT NULL,
                    initial_rule_codes TEXT NOT NULL,
                    probe_actions TEXT NOT NULL,
                    final_design_hash TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    hits INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE TABLE IF NOT EXISTS verifier_migrations (version INTEGER PRIMARY KEY)")
            if conn.execute("INSERT OR IGNORE INTO verifier_migrations VALUES (2)").rowcount:
                self._migrate_aggregate(conn)
            conn.execute("INSERT OR IGNORE INTO verifier_migrations VALUES (3)")

    def _migrate_aggregate(self, conn: sqlite3.Connection) -> None:
        """Import recent counts from older databases without importing raw messages or designs."""
        legacy = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('design_cache', 'failure_patterns')"
            )
        }
        cutoff = time.time() - self._RETENTION_S
        if "design_cache" in legacy:
            conn.execute(
                """
                INSERT OR IGNORE INTO design_telemetry_v2
                SELECT design_hash, valid, '[]', hits, updated_at
                FROM design_cache WHERE updated_at >= ? ORDER BY updated_at DESC LIMIT 5000
            """,
                (cutoff,),
            )
        if "failure_patterns" in legacy:
            rows = conn.execute(
                """
                SELECT rule_code, sum(occurrences) AS occurrences, max(last_seen_at) AS seen
                FROM failure_patterns WHERE last_seen_at >= ? GROUP BY rule_code
            """,
                (cutoff,),
            )
            conn.executemany(
                "INSERT OR IGNORE INTO failure_telemetry_v2 VALUES (?, ?, ?)",
                (
                    (row["rule_code"], row["occurrences"], row["seen"])
                    for row in rows
                    if row["rule_code"] in self._FAILURE_RULES
                ),
            )

    @staticmethod
    def canonical_hash(devices: list[dict[str, Any]], available_parts: list[str] | set[str]) -> str:
        """Compute deterministic content hash for a device wiring topology + kit subset."""
        normalized_devices = sorted(
            [
                {
                    "device_type": str(d.get("device_type", "")).strip().lower(),
                    "name": str(d.get("name", "")).strip(),
                    "pins": {str(k): parse_bcm_pin(v) for k, v in sorted((d.get("pins") or {}).items())},
                    "address": d.get("address"),
                    "i2c_bus": d.get("i2c_bus"),
                    "shared_with": d.get("shared_with"),
                    "params": dict(sorted((d.get("params") or {}).items())),
                }
                for d in devices
            ],
            key=lambda item: (item["device_type"], item["name"]),
        )
        payload = {
            "hardware_profile": hardware_profile(),
            "wiring_policy_version": STUDIO_WIRING_POLICY_VERSION,
            "devices": normalized_devices,
            "available_parts": sorted({str(p).strip().lower() for p in available_parts}),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _generic_lesson(rule: str) -> str:
        return rule.replace("_", " ").capitalize() + "."

    def lookup_cache(
        self,
        devices: list[dict[str, Any]],
        available_parts: list[str] | set[str],
        user_prompt: str = "",
        requested_parts: list[str] | set[str] | None = None,
    ) -> dict[str, Any] | None:
        """Return historical validation telemetry with a freshly computed rubric."""
        try:
            key = self.canonical_hash(devices, available_parts)
        except (TypeError, ValueError):
            return None
        with self._lock, self._connect() as conn:
            now = time.time()
            row = conn.execute(
                "SELECT * FROM design_telemetry_v2 WHERE design_hash=? AND updated_at>=?",
                (key, now - self._RETENTION_S),
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE design_telemetry_v2 SET hits=hits+1, updated_at=? WHERE design_hash=?", (now, key))
        valid = bool(row["valid"])
        avail = {str(part).strip().lower() for part in available_parts if str(part).strip()}
        rubric = _compute_rubric(devices, avail, user_prompt, valid, requested_parts=requested_parts)
        rules = json.loads(row["rule_codes"])
        return {
            "valid": valid,
            "reason": "Electrical checks passed." if valid else "Electrical checks recorded a failure.",
            "violations": [{"rule": rule, "message": self._generic_lesson(rule)} for rule in rules],
            "rubric": rubric,
            "score": int(rubric["total"]),
            "cache_hit": True,
            "design_hash": key,
        }

    def record_verification(
        self,
        devices: list[dict[str, Any]],
        available_parts: list[str] | set[str],
        result: dict[str, Any],
    ) -> None:
        """Record a count for the design and share only recognized rule codes."""
        try:
            key = self.canonical_hash(devices, available_parts)
        except (TypeError, ValueError):
            return
        now = time.time()
        rules = sorted(
            {
                rule if rule in self._FAILURE_RULES else "VALIDATION_ERROR"
                for violation in result.get("violations", [])
                if isinstance(rule := violation.get("rule"), str)
            }
        )
        cutoff = now - self._RETENTION_S
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM design_telemetry_v2 WHERE updated_at < ?", (cutoff,))
            conn.execute("DELETE FROM failure_telemetry_v2 WHERE last_seen_at < ?", (cutoff,))
            conn.execute(
                """
                INSERT INTO design_telemetry_v2 (design_hash, valid, rule_codes, hits, updated_at)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(design_hash) DO UPDATE SET valid=excluded.valid, rule_codes=excluded.rule_codes,
                    hits=design_telemetry_v2.hits+1, updated_at=excluded.updated_at
            """,
                (key, int(bool(result.get("valid"))), json.dumps(rules), now),
            )
            conn.execute("""
                DELETE FROM design_telemetry_v2 WHERE design_hash IN (
                    SELECT design_hash FROM design_telemetry_v2 ORDER BY updated_at DESC LIMIT -1 OFFSET 5000
                )
            """)
            conn.executemany(
                """
                INSERT INTO failure_telemetry_v2 (rule_code, occurrences, last_seen_at)
                VALUES (?, 1, ?)
                ON CONFLICT(rule_code) DO UPDATE SET
                    occurrences=failure_telemetry_v2.occurrences+1, last_seen_at=excluded.last_seen_at
            """,
                ((rule, now) for rule in rules),
            )

    def top_failure_lessons(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return a short list of recognized rule names without visitor-supplied values."""
        if os.environ.get("PIGUARD_HARNESS_MEMORY_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rule_code, occurrences FROM failure_telemetry_v2 WHERE last_seen_at>=?
                ORDER BY occurrences DESC, last_seen_at DESC LIMIT ?
            """,
                (time.time() - self._RETENTION_S, min(30, max(1, int(limit)))),
            ).fetchall()
        return [
            {
                "rule_code": item["rule_code"],
                "summary": self._generic_lesson(item["rule_code"]),
                "occurrences": item["occurrences"],
            }
            for item in rows
        ]

    @staticmethod
    def memory_enabled() -> bool:
        """Return whether Harness^2 cross-task prior retrieval/writes are enabled (opt-in; Arm B beat C/D overall)."""
        disabled = os.environ.get("PIGUARD_HARNESS_MEMORY_DISABLED", "").strip().lower()
        if disabled in {"1", "true", "yes"}:
            return False
        if disabled in {"0", "false", "no"}:
            return True
        return os.environ.get("PIGUARD_HARNESS_MEMORY_ENABLED", "").strip().lower() in {"1", "true", "yes"}

    @staticmethod
    def negative_memory_enabled() -> bool:
        """Return whether negative dead-end trace recording/retrieval is active (opt-in)."""
        disabled = os.environ.get("PIGUARD_HARNESS_NEGATIVE_MEMORY_DISABLED", "").strip().lower()
        if disabled in {"1", "true", "yes"}:
            return False
        if disabled in {"0", "false", "no"}:
            return True
        return os.environ.get("PIGUARD_HARNESS_NEGATIVE_MEMORY_ENABLED", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }

    @classmethod
    def default_min_device_jaccard(cls) -> float:
        """Return the minimum device-signature Jaccard similarity required for prior retrieval."""
        raw = os.environ.get("PIGUARD_HARNESS_MIN_JACCARD", "").strip()
        if not raw:
            return cls._DEFAULT_MIN_JACCARD
        try:
            val = float(raw)
        except ValueError:
            return cls._DEFAULT_MIN_JACCARD
        return max(0.0, min(1.0, val))

    @classmethod
    def default_min_rule_overlap(cls) -> float:
        """Return the minimum rule-code Jaccard overlap accepted during repair retrieval."""
        raw = os.environ.get("PIGUARD_HARNESS_MIN_RULE_OVERLAP", "").strip()
        if not raw:
            return cls._DEFAULT_MIN_RULE_OVERLAP
        try:
            val = float(raw)
        except ValueError:
            return cls._DEFAULT_MIN_RULE_OVERLAP
        return max(0.0, min(1.0, val))

    @staticmethod
    def _sanitize_device_signature(device_types: list[str] | set[str]) -> list[str]:
        return sorted({part for raw in device_types if (part := str(raw).strip().lower()) in REQUIRED_PIN_KEYS})

    @classmethod
    def _sanitize_rules(cls, rules: list[str] | set[str]) -> list[str]:
        allowed = cls._FAILURE_RULES | cls._CONTROLLER_FAILURE_RULES
        return sorted({code for raw in rules if (code := str(raw).strip().upper()) in allowed})

    @classmethod
    def _sanitize_probe_actions(cls, actions: list[str] | set[str]) -> list[str]:
        return sorted(
            {action for raw in actions if (action := str(raw).strip().lower()) in cls._HARNESS_PROBE_ACTIONS}
        )

    @staticmethod
    def _sanitize_hash(value: str) -> str:
        raw = str(value or "").strip()
        if re.fullmatch(r"[0-9a-fA-F]{16,64}", raw):
            return raw.lower()[:32]
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def record_harness_trace(
        self,
        domain: str,
        outcome: str,
        device_types: list[str] | set[str],
        initial_rules: list[str] | set[str],
        probe_actions: list[str] | set[str],
        final_design_hash: str,
        attempts: int = 1,
    ) -> str | None:
        """Persist a privacy-safe pass-1 success or failure-to-repair trace."""
        if not self.memory_enabled():
            return None
        clean_domain = str(domain).strip().lower()
        clean_outcome = str(outcome).strip().lower()
        if clean_domain not in self._HARNESS_DOMAINS or clean_outcome not in self._HARNESS_OUTCOMES:
            raise ValueError(f"Unsupported harness trace domain={domain!r} outcome={outcome!r}")
        if clean_outcome == "dead_end" and not self.negative_memory_enabled():
            return None
        sig = self._sanitize_device_signature(device_types)
        rules = self._sanitize_rules(initial_rules)
        actions = self._sanitize_probe_actions(probe_actions)
        design_hash = self._sanitize_hash(final_design_hash)
        attempt_count = max(1, min(10, int(attempts)))
        trace_payload = {
            "domain": clean_domain,
            "outcome": clean_outcome,
            "device_signature": sig,
            "initial_rule_codes": rules,
            "probe_actions": actions,
            "final_design_hash": design_hash,
        }
        trace_id = hashlib.sha256(json.dumps(trace_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        now = time.time()
        cutoff = now - self._RETENTION_S
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM harness_traces_v3 WHERE updated_at < ?", (cutoff,))
            conn.execute(
                """
                INSERT INTO harness_traces_v3 (
                    trace_id, domain, outcome, device_signature, initial_rule_codes,
                    probe_actions, final_design_hash, attempts, hits, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    attempts=excluded.attempts,
                    hits=harness_traces_v3.hits+1,
                    updated_at=excluded.updated_at
                """,
                (
                    trace_id,
                    clean_domain,
                    clean_outcome,
                    json.dumps(sig),
                    json.dumps(rules),
                    json.dumps(actions),
                    design_hash,
                    attempt_count,
                    now,
                ),
            )
            conn.execute(
                """
                DELETE FROM harness_traces_v3 WHERE trace_id IN (
                    SELECT trace_id FROM harness_traces_v3 ORDER BY updated_at DESC LIMIT -1 OFFSET ?
                )
                """,
                (self._MAX_HARNESS_TRACES,),
            )
        return trace_id

    def retrieve_harness_priors(
        self,
        domain: str,
        device_types: list[str] | set[str],
        failure_rules: list[str] | set[str] | None = None,
        limit: int = 4,
        *,
        min_device_jaccard: float | None = None,
        min_rule_overlap: float | None = None,
        outcomes: set[str] | frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve ranked, privacy-safe Pass-1, repair, and dead-end priors gated by topology/rule overlap."""
        if not self.memory_enabled():
            return []
        clean_domain = str(domain).strip().lower()
        if clean_domain not in self._HARNESS_DOMAINS:
            return []
        allowed_outcomes = (
            {str(o).strip().lower() for o in outcomes if str(o).strip().lower() in self._HARNESS_OUTCOMES}
            if outcomes is not None
            else set(self._HARNESS_OUTCOMES)
        )
        if not self.negative_memory_enabled():
            allowed_outcomes.discard("dead_end")
        if not allowed_outcomes:
            return []
        dev_thresh = (
            self.default_min_device_jaccard()
            if min_device_jaccard is None
            else max(0.0, min(1.0, float(min_device_jaccard)))
        )
        rule_thresh = (
            self.default_min_rule_overlap()
            if min_rule_overlap is None
            else max(0.0, min(1.0, float(min_rule_overlap)))
        )
        target_devs = set(self._sanitize_device_signature(device_types))
        target_rules = set(self._sanitize_rules(failure_rules or ()))
        max_rows = min(12, max(1, int(limit)))
        now = time.time()
        cutoff = now - self._RETENTION_S
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trace_id, outcome, device_signature, initial_rule_codes, probe_actions,
                       final_design_hash, attempts, hits, updated_at
                FROM harness_traces_v3
                WHERE domain=? AND updated_at>=?
                """,
                (clean_domain, cutoff),
            ).fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            if row["outcome"] not in allowed_outcomes:
                continue
            devs = json.loads(row["device_signature"])
            rules = json.loads(row["initial_rule_codes"])
            actions = json.loads(row["probe_actions"])
            dev_set = set(devs)
            rule_set = set(rules)
            union = dev_set | target_devs
            jaccard = (len(dev_set & target_devs) / len(union)) if union else 0.0
            rule_union = rule_set | target_rules
            rule_overlap = (len(rule_set & target_rules) / len(rule_union)) if (target_rules and rule_union) else 0.0
            if not target_rules:
                if dev_thresh > 0.0 and jaccard < dev_thresh:
                    continue
            elif dev_thresh > 0.0 or rule_thresh > 0.0:
                passes_dev = dev_thresh > 0.0 and jaccard >= dev_thresh
                passes_rule = rule_thresh > 0.0 and rule_overlap >= rule_thresh
                if not (passes_dev or passes_rule):
                    continue
            outcome_bonus = 0.25 if (target_rules and row["outcome"] in {"failure_to_repair", "dead_end"}) else 0.0
            hit_score = min(0.35, 0.05 * max(1, int(row["hits"])))
            recency_score = max(0.0, 1.0 - (now - float(row["updated_at"])) / float(self._RETENTION_S)) * 0.1
            score = round(jaccard * 1.0 + rule_overlap * 1.25 + outcome_bonus + hit_score + recency_score, 4)
            scored.append(
                (
                    score,
                    {
                        "trace_id": row["trace_id"],
                        "outcome": row["outcome"],
                        "device_signature": devs,
                        "initial_rule_codes": rules,
                        "probe_actions": actions,
                        "final_design_hash": row["final_design_hash"],
                        "attempts": int(row["attempts"]),
                        "hits": int(row["hits"]),
                        "device_jaccard": round(jaccard, 4),
                        "rule_overlap": round(rule_overlap, 4),
                        "score": score,
                    },
                )
            )
        scored.sort(key=lambda item: (-item[0], -item[1]["hits"], item[1]["trace_id"]))
        return [item[1] for item in scored[:max_rows]]

    def retrieve_dual_priors(
        self,
        domain: str,
        device_types: list[str] | set[str],
        failure_rules: list[str] | set[str] | None = None,
        *,
        positive_limit: int = 2,
        negative_limit: int = 2,
        min_device_jaccard: float | None = None,
        min_rule_overlap: float | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return separated positive (success/repair) and negative (dead-end) priors for a topology."""
        positive = self.retrieve_harness_priors(
            domain,
            device_types,
            failure_rules=failure_rules,
            limit=positive_limit,
            min_device_jaccard=min_device_jaccard,
            min_rule_overlap=min_rule_overlap,
            outcomes=frozenset({"pass_1_success", "failure_to_repair"}),
        )
        negative = (
            self.retrieve_harness_priors(
                domain,
                device_types,
                failure_rules=failure_rules,
                limit=negative_limit,
                min_device_jaccard=min_device_jaccard,
                min_rule_overlap=min_rule_overlap,
                outcomes=frozenset({"dead_end"}),
            )
            if self.negative_memory_enabled()
            else []
        )
        return {"positive": positive, "negative": negative}

    def stats(self) -> dict[str, Any]:
        """Return aggregate statistics for the Research UI."""
        cutoff = time.time() - self._RETENTION_S
        with self._lock, self._connect() as conn:
            cache = conn.execute(
                """
                SELECT count(*) AS total, coalesce(sum(valid), 0) AS valid_count, coalesce(sum(hits), 0) AS checks
                FROM design_telemetry_v2 WHERE updated_at>=?
            """,
                (cutoff,),
            ).fetchone()
            failures = conn.execute(
                """
                SELECT count(*) AS kinds, coalesce(sum(occurrences), 0) AS occurrences
                FROM failure_telemetry_v2 WHERE last_seen_at>=?
            """,
                (cutoff,),
            ).fetchone()
            harness = conn.execute(
                """
                SELECT
                    count(*) AS traces_total,
                    coalesce(sum(CASE WHEN outcome='pass_1_success' THEN 1 ELSE 0 END), 0) AS pass1_count,
                    coalesce(sum(CASE WHEN outcome='failure_to_repair' THEN 1 ELSE 0 END), 0) AS repair_count,
                    coalesce(sum(CASE WHEN outcome='dead_end' THEN 1 ELSE 0 END), 0) AS dead_end_count
                FROM harness_traces_v3 WHERE updated_at>=?
                """,
                (cutoff,),
            ).fetchone()
        return {
            "cached_designs": cache["total"],
            "valid_cached_designs": cache["valid_count"],
            "total_checks": cache["checks"],
            "distinct_failure_patterns": failures["kinds"],
            "total_failures_recorded": failures["occurrences"],
            "harness_traces_total": harness["traces_total"],
            "harness_pass1_successes": harness["pass1_count"],
            "harness_failure_repairs": harness["repair_count"],
            "harness_dead_ends": harness["dead_end_count"],
            "top_lessons": self.top_failure_lessons(),
        }


def _parse_i2c_address(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    if type(raw) is int:
        return raw
    txt = str(raw).strip().lower()
    if txt.startswith("0x"):
        return int(txt, 16)
    return int(txt)


def infer_requested_parts(user_prompt: str, available_parts: set[str]) -> set[str]:
    """Infer minimal requested kit parts from natural-language prompt tokens."""
    lower_prompt = (user_prompt or "").strip().lower()
    if not lower_prompt:
        return set()
    prompt_tokens = set(re.findall(r"[a-z0-9_]+", lower_prompt))
    # Expand hyphenated terms (e.g. e-stop -> estop)
    prompt_tokens.add(lower_prompt.replace("-", ""))
    wanted: set[str] = set()
    for dtype, keywords in _DEVICE_KEYWORDS.items():
        if dtype not in available_parts:
            continue
        if any((" " in kw and kw in lower_prompt) or (kw in prompt_tokens) for kw in keywords):
            wanted.add(dtype)
    return wanted


def _compute_rubric(
    devices: list[dict[str, Any]],
    available_parts: set[str],
    user_prompt: str,
    valid: bool,
    requested_parts: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Compute requirement-coverage 4-part design rubric totaling 0..100 points."""
    dev_types = [str(d.get("device_type", "")).strip().lower() for d in devices]
    dev_set = set(dev_types)
    lower_prompt = (user_prompt or "").strip().lower()

    req_explicit = {
        str(p).strip().lower()
        for p in (requested_parts or [])
        if str(p).strip().lower() in REQUIRED_PIN_KEYS and str(p).strip().lower() in available_parts
    }
    inferred = infer_requested_parts(user_prompt, available_parts)
    # When explicit LLM parts are supplied, avoid noise from multi-match prompt words unless unambiguous
    target_parts = req_explicit if req_explicit else inferred
    if req_explicit and inferred:
        target_parts = req_explicit | inferred

    extra_actuators = (dev_set & ACTUATOR_TYPES) - target_parts
    extra_sensors = (dev_set & SENSOR_TYPES) - target_parts - {"button"}

    # 1. Goal Fit (0..40)
    if lower_prompt:
        if target_parts:
            coverage = len(target_parts & dev_set) / max(1, len(target_parts))
            minimalism_bonus = max(0.0, 6.0 - 3.0 * len(extra_actuators) - 1.5 * len(extra_sensors))
            goal_fit = min(40, round(34.0 * coverage + minimalism_bonus))
        else:
            has_sensor = bool(dev_set & SENSOR_TYPES)
            has_output = bool(dev_set & (ACTUATOR_TYPES | TELEMETRY_TYPES))
            has_alert_ui = bool(dev_set & {"lcd1602", "buzzer"})
            goal_fit = 24 + (4 if has_sensor else 0) + (4 if has_output else 0) + (2 if has_alert_ui else 0)
    else:
        has_sensor = bool(dev_set & SENSOR_TYPES)
        has_output = bool(dev_set & (ACTUATOR_TYPES | TELEMETRY_TYPES))
        goal_fit = 40 if (has_sensor and has_output) else (32 if dev_set else 0)

    # 2. Hardware Safety Margin (0..30)
    safety_margin = 12
    has_actuators = bool(dev_set & ACTUATOR_TYPES)
    if (has_actuators and "button" in dev_set) or not has_actuators:
        safety_margin += 10
    telemetry_count = len(dev_set & TELEMETRY_TYPES)
    safety_margin += min(8, telemetry_count * 4)

    # 3. Part Efficiency (0..15)
    if len(dev_types) == 0:
        part_efficiency = 0
    elif target_parts:
        bloat = len(extra_actuators) * 2 + max(0, len(extra_sensors) - 1)
        size_penalty = max(0, len(dev_types) - max(6, len(target_parts) + 2))
        part_efficiency = max(4, min(15, 15 - bloat * 3 - size_penalty))
    else:
        part_efficiency = (
            15 if len(dev_types) <= 4 else (13 if len(dev_types) <= 6 else (10 if len(dev_types) <= 9 else 8))
        )

    # 4. Wiring Simplicity (0..15) - I2C modules use 0 per-part GPIO entries here
    total_gpio_wires = sum(len(d.get("pins") or {}) for d in devices)
    wiring_simplicity = max(4, min(15, round(15.0 - max(0, total_gpio_wires - 3))))

    raw_total = int(goal_fit + safety_margin + part_efficiency + wiring_simplicity)
    total = raw_total if valid else min(35, raw_total)
    return {
        "goal_fit": int(goal_fit),
        "safety_margin": int(safety_margin),
        "part_efficiency": int(part_efficiency),
        "wiring_simplicity": int(wiring_simplicity),
        "total": int(total),
    }


def validate_hardware_design(
    devices: list[dict[str, Any]],
    available_parts: list[str] | set[str],
    user_prompt: str = "",
    db: VerifierMemoryDB | None = None,
    requested_parts: list[str] | set[str] | None = None,
    *,
    requirements: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically verify pin assignments, buses, E-stop rules, and safety parameters."""
    inventory = Counter(str(p).strip().lower() for p in available_parts if str(p).strip())
    avail_set = set(inventory)
    strict_inventory = bool(avail_set) or requirements is not None
    if requirements is None:
        requirements = describe_requirements(user_prompt, available_parts)
    violations: list[dict[str, Any]] = []

    if not devices:
        violations.append(
            {
                "rule": "EMPTY_DESIGN",
                "message": "Design must include at least one hardware component.",
            }
        )

    seen_names: set[str] = set()
    pin_owners: dict[int, list[str]] = {}
    i2c_owners: dict[int, list[str]] = {LCD_ADDRESS: [LCD_OWNER]}
    shared_lcd_role: str | None = None
    has_spi_device = False
    missing_pins: list[dict[str, Any]] = []
    normalized_devices: list[dict[str, Any]] = []

    for idx, raw_dev in enumerate(devices):
        if not isinstance(raw_dev, dict):
            violations.append({"rule": "INVALID_DEVICE_ENTRY", "message": f"Device #{idx + 1} must be an object."})
            continue
        dtype = str(raw_dev.get("device_type", "")).strip().lower()
        name = str(raw_dev.get("name") or DEFAULT_DEVICE_NAMES.get(dtype, f"part_{idx + 1}")).strip()
        if not name:
            name = f"part_{idx + 1}"

        if dtype not in REQUIRED_PIN_KEYS:
            violations.append(
                {
                    "rule": "UNKNOWN_DEVICE_TYPE",
                    "message": f"Unsupported device_type '{dtype}' on '{name}'.",
                }
            )
            continue

        if name in seen_names:
            violations.append(
                {
                    "rule": "DUPLICATE_DEVICE_NAME",
                    "message": f"Duplicate device name '{name}'; every component needs a unique name.",
                }
            )
        seen_names.add(name)

        req_keys = REQUIRED_PIN_KEYS[dtype]
        raw_pins = raw_dev.get("pins") if isinstance(raw_dev.get("pins"), dict) else {}
        clean_pins: dict[str, int] = {}

        for pkey in req_keys:
            role = f"{name}.{pkey}"
            if pkey not in raw_pins or raw_pins[pkey] is None or raw_pins[pkey] == "":
                missing_pins.append(
                    {
                        "rule": "MISSING_PIN",
                        "message": f"{name} ({dtype}) requires BCM pin assignment for '{pkey}'.",
                        "role": role,
                    }
                )
                continue
            try:
                bcm = parse_bcm_pin(raw_pins[pkey])
            except (TypeError, ValueError):
                violations.append(
                    {
                        "rule": "INVALID_PIN_VALUE",
                        "message": f"{name} ({dtype}) pin '{pkey}' has non-integer value {raw_pins[pkey]!r}.",
                    }
                )
                continue

            if bcm in RGB_PINS:
                violations.append(
                    {
                        "rule": "CONSOLE_GPIO_CONFLICT",
                        "message": f"BCM {bcm} is reserved for the feedback console RGB LED (console.rgb). Choose a free pin for {role}.",
                        "owner": "console.rgb",
                        "role": role,
                        "pin": bcm,
                    }
                )
            elif bcm in EEPROM_RESERVED_PINS:
                violations.append(
                    {
                        "rule": "RESERVED_EEPROM_PIN",
                        "message": f"{name} ({dtype}) cannot use BCM {bcm}; pins 0 and 1 are reserved for HAT ID EEPROM.",
                    }
                )
            elif bcm in I2C_RESERVED_PINS:
                violations.append(
                    {
                        "rule": "RESERVED_I2C_PIN",
                        "message": f"{name} ({dtype}) cannot assign GPIO '{pkey}' to BCM {bcm}; BCM 2/3 are dedicated I2C SDA/SCL lines.",
                        "owner": "i2c1",
                        "role": role,
                        "pin": bcm,
                    }
                )
            elif bcm not in ALLOWED_GPIO_BCM and bcm not in SPI_RESERVED_PINS:
                violations.append(
                    {
                        "rule": "OUT_OF_RANGE_PIN",
                        "message": f"{name} ({dtype}) pin '{pkey}'=BCM {bcm} is not a valid user GPIO pin.",
                    }
                )
            clean_pins[pkey] = bcm
            pin_owners.setdefault(bcm, []).append(role)

        for extra_key in raw_pins:
            if extra_key not in req_keys:
                violations.append(
                    {
                        "rule": "UNEXPECTED_PIN_KEY",
                        "message": f"{name} ({dtype}) received unsupported pin key '{extra_key}'. Expected {list(req_keys)}.",
                    }
                )

        params = dict(DEFAULT_SAFETY_PARAMS.get(dtype, {}))
        if isinstance(raw_dev.get("params"), dict):
            params.update(raw_dev["params"])

        metadata = {}
        for field in ("i2c_bus", "shared_with"):
            value = raw_dev.get(field)
            legacy_value = params.pop(field, None)
            if (
                value is not None
                and legacy_value is not None
                and (type(value) is not type(legacy_value) or value != legacy_value)
            ):
                violations.append(
                    {
                        "rule": "INVALID_SHARED_RESOURCE" if field == "shared_with" else "UNSUPPORTED_I2C_BUS",
                        "message": f"{name} gives two inconsistent values for {field}.",
                        "role": name,
                    }
                )
            metadata[field] = value if value is not None else legacy_value
        shared_with = metadata["shared_with"]
        i2c_bus = metadata["i2c_bus"]

        if dtype in I2C_TYPES:
            if i2c_bus is None:
                i2c_bus = LCD_BUS
            if type(i2c_bus) is not int or i2c_bus != LCD_BUS:
                violations.append(
                    {
                        "rule": "UNSUPPORTED_I2C_BUS",
                        "message": f"{name} requests I2C bus {i2c_bus!r}. Pi 4B feedback-console v1 uses bus 1 on BCM 2/3.",
                        "owner": "i2c1",
                        "role": name,
                        "i2c_bus": LCD_BUS,
                    }
                )
            raw_addr = raw_dev.get("address")
            if raw_addr is None or raw_addr == "":
                addr_int = DEFAULT_I2C_ADDRESSES[dtype]
            else:
                try:
                    addr_int = _parse_i2c_address(raw_addr)
                except (TypeError, ValueError):
                    addr_int = None
                    violations.append(
                        {
                            "rule": "INVALID_I2C_ADDRESS",
                            "message": f"{name} ({dtype}) has invalid I2C address {raw_addr!r}.",
                        }
                    )
            if addr_int is not None:
                allowed_addrs = ALLOWED_I2C_RANGES[dtype]
                if addr_int not in allowed_addrs:
                    formatted = ", ".join(f"0x{a:02x}" for a in sorted(allowed_addrs)[:4])
                    violations.append(
                        {
                            "rule": "UNSUPPORTED_I2C_ADDRESS",
                            "message": f"{name} ({dtype}) address 0x{addr_int:02x} is outside valid chip addresses (e.g. {formatted}).",
                        }
                    )
        else:
            addr_int = None
            if i2c_bus is not None or raw_dev.get("address") is not None:
                violations.append(
                    {
                        "rule": "UNEXPECTED_I2C_BINDING",
                        "message": f"{name} ({dtype}) cannot claim an I2C bus or address.",
                        "role": name,
                    }
                )

        is_shared_lcd = (
            dtype == "lcd1602"
            and addr_int == LCD_ADDRESS
            and type(i2c_bus) is int
            and i2c_bus == LCD_BUS
            and shared_with == LCD_OWNER
        )
        if strict_inventory and dtype not in avail_set and not is_shared_lcd:
            violations.append(
                {
                    "rule": "UNAVAILABLE_PART",
                    "message": f"Part '{dtype}' ({name}) is not enabled in the user's selected parts list.",
                }
            )

        if shared_with is not None and not is_shared_lcd:
            violations.append(
                {
                    "rule": "INVALID_SHARED_RESOURCE",
                    "message": f"{name} can only share {LCD_OWNER} as an LCD1602 on I2C bus {LCD_BUS} at 0x{LCD_ADDRESS:02x}.",
                    "owner": LCD_OWNER,
                    "role": name,
                    "i2c_bus": LCD_BUS,
                    "address": LCD_ADDRESS,
                }
            )
        if is_shared_lcd and shared_lcd_role is None:
            shared_lcd_role = name
        elif addr_int is not None:
            i2c_owners.setdefault(addr_int, []).append(name)

        binding = {}
        if dtype in I2C_TYPES:
            binding["i2c_bus"] = i2c_bus
        if is_shared_lcd:
            binding["shared_with"] = LCD_OWNER
        params.update(binding)

        if dtype == "mfrc522":
            has_spi_device = True

        if dtype in MIN_SAFETY_LIMITS:
            param_key, op, bound = MIN_SAFETY_LIMITS[dtype]
            try:
                val = float(params[param_key])
            except (KeyError, TypeError, ValueError):
                violations.append(
                    {
                        "rule": "MISSING_SAFETY_PARAM",
                        "message": f"{name} ({dtype}) requires numeric safety parameter '{param_key}'.",
                    }
                )
            else:
                if op == "ge" and val < bound:
                    violations.append(
                        {
                            "rule": "UNSAFE_TIMING_PARAM",
                            "message": f"{name} ({dtype}) safety param '{param_key}={val}' must be >= {bound} to prevent hardware damage.",
                        }
                    )
                if op == "le" and val > bound:
                    violations.append(
                        {
                            "rule": "UNSAFE_SLEW_PARAM",
                            "message": f"{name} ({dtype}) safety param '{param_key}={val}' exceeds safe slew cap <= {bound} deg/s.",
                        }
                    )

        normalized_devices.append(
            {
                "device_type": dtype,
                "name": name,
                "pins": clean_pins,
                "address": addr_int,
                "params": params,
                **binding,
            }
        )

    available_gpio = set(studio_project_gpio_pins())
    if not has_spi_device:
        available_gpio.update(SPI_RESERVED_PINS)
    if missing_pins and available_gpio.issubset(pin_owners):
        for missing in missing_pins:
            missing.update(
                rule="GPIO_POOL_EXHAUSTED",
                message=f"No project GPIO remains for {missing['role']}. All {len(available_gpio)} usable BCM pins are assigned or reserved.",
            )
    violations.extend(missing_pins)

    for bcm, owners in sorted(pin_owners.items()):
        if len(owners) > 1:
            violations.append(
                {
                    "rule": "GPIO_PIN_COLLISION",
                    "message": f"BCM GPIO {bcm} collision: assigned to both {', '.join(owners)}.",
                    "owner": owners[0],
                    "role": owners[1],
                    "roles": owners,
                    "pin": bcm,
                }
            )
        if has_spi_device and bcm in SPI_RESERVED_PINS:
            violations.append(
                {
                    "rule": "SPI_BUS_CONFLICT",
                    "message": f"BCM GPIO {bcm} ({', '.join(owners)}) conflicts with MFRC522 SPI bus pins 7..11 (CE0/CE1/MISO/MOSI/SCLK).",
                    "owner": "spi0",
                    "role": owners[0],
                    "roles": owners,
                    "pin": bcm,
                }
            )

    for addr_int, owners in sorted(i2c_owners.items()):
        if len(owners) > 1:
            message = f"I2C bus {LCD_BUS} address 0x{addr_int:02x} has multiple claims: {', '.join(owners)}."
            if addr_int == LCD_ADDRESS and shared_lcd_role is None:
                message += (
                    f" Explicitly bind one LCD1602 role to {LCD_OWNER}, or configure a distinct physical address."
                )
            if addr_int == LCD_ADDRESS and shared_lcd_role is not None:
                message += f" The only shared role is {shared_lcd_role}."
            violations.append(
                {
                    "rule": "I2C_ADDRESS_COLLISION",
                    "message": message,
                    "owner": owners[0],
                    "role": owners[1],
                    "roles": owners[1:],
                    "i2c_bus": LCD_BUS,
                    "address": addr_int,
                }
            )

    dev_types = {d["device_type"] for d in normalized_devices}
    if dev_types & ACTUATOR_TYPES and "button" not in dev_types:
        violations.append(
            {
                "rule": "MISSING_ESTOP_BUTTON",
                "message": "Motion or relay actuator designs require an E-Stop pushbutton ('button') for deterministic cutoff.",
            }
        )

    suggested_pins = [pin for pin in studio_project_gpio_pins() if pin not in pin_owners][:3]
    if suggested_pins:
        suggestion = ", ".join(str(pin) for pin in suggested_pins)
        for violation in violations:
            if "pin" in violation:
                violation["suggested_pins"] = suggested_pins
                violation["message"] += f" Unassigned in this pinout: BCM {suggestion}."

    physical = Counter(device["device_type"] for device in normalized_devices if not device.get("shared_with"))
    for part, count in sorted(physical.items()):
        if part in inventory and count > inventory[part]:
            violations.append(
                {
                    "rule": "KIT_QUANTITY_EXCEEDED",
                    "message": f"The build needs {count} {part} components, but the selected kit has {inventory[part]}.",
                }
            )

    if FREENOVE and not violations:
        try:
            compile_plan(normalized_devices)
        except PlanError as exc:
            violations.append({"rule": "KIT_LAYOUT_UNAVAILABLE", "message": str(exc)})

    electrical_valid = not any(
        item["rule"] not in {"UNAVAILABLE_PART", "KIT_QUANTITY_EXCEEDED"} for item in violations
    )
    requirement_checks, requirement_violations = check_requirements(requirements, normalized_devices)
    violations.extend(requirement_violations)
    valid = not violations
    reason = (
        "All GPIO, I2C/SPI bus, E-stop interlock, and timing safety checks passed."
        if valid
        else violations[0]["message"]
    )
    rubric = _compute_rubric(
        normalized_devices,
        avail_set,
        user_prompt,
        valid,
        requested_parts=requested_parts,
    )
    result = {
        "valid": valid,
        "electrical_valid": electrical_valid,
        "requirement_checks": requirement_checks,
        "reason": reason,
        "violations": violations,
        "rubric": rubric,
        "score": rubric["total"],
        "normalized_devices": normalized_devices,
        "hardware_profile": hardware_profile(),
        "cache_hit": False,
    }
    if db is not None:
        db.record_verification(normalized_devices, avail_set, result)
    return result


def validate_studio_pinout(pinout_spec: dict[str, Any], *, require_profile: bool = True) -> dict[str, Any]:
    """Revalidate serialized hardware, including the actual profile, at a physical handoff."""
    expected_profile = hardware_profile()
    profile = pinout_spec.get("hardware_profile")
    if profile is not None or require_profile:
        if json.dumps(profile, sort_keys=True) != json.dumps(expected_profile, sort_keys=True):
            violation = {
                "rule": "PI_PROFILE_MISMATCH",
                "message": f"Review the pinout against {expected_profile['id']} before connecting a Pi.",
            }
        else:
            violation = None
    else:
        violation = None
    devices = pinout_spec.get("devices", [])
    if isinstance(devices, dict):
        devices = [{"name": name, **entry} if isinstance(entry, dict) else entry for name, entry in devices.items()]
    result = validate_hardware_design(devices if isinstance(devices, list) else [], [])
    if violation:
        result["violations"].insert(0, violation)
        result.update(valid=False, electrical_valid=False, reason=violation["message"])
        result["score"] = result["rubric"]["total"] = min(35, result["score"])
    return result


def auto_assign_default_devices(part_ids: list[str]) -> list[dict[str, Any]]:
    """Assign collision-free BCM pins and I2C addresses for a selected list of parts."""
    unique_ids: list[str] = []
    for pid in part_ids:
        clean = str(pid).strip().lower()
        if clean in REQUIRED_PIN_KEYS and clean not in unique_ids:
            unique_ids.append(clean)

    # Order E-stop and I2C peripherals first so wiring steps stay intuitive.
    priority = [
        "button",
        "lcd1602",
        "dht11",
        "hcsr04",
        "pir",
        "mpu6050",
        "adc",
        "mfrc522",
        "led",
        "buzzer",
        "relay",
        "servo_sg90",
        "motor_l293d",
        "stepper_28byj48",
    ]
    ordered = sorted(unique_ids, key=lambda x: priority.index(x) if x in priority else 99)

    pin_iter = iter(studio_project_gpio_pins())
    devices: list[dict[str, Any]] = []
    for dtype in ordered:
        pins = dict(zip(REQUIRED_PIN_KEYS[dtype], pin_iter, strict=False))
        binding = {"i2c_bus": LCD_BUS} if dtype in I2C_TYPES else {}
        if dtype == "lcd1602":
            binding["shared_with"] = LCD_OWNER
        devices.append(
            {
                "device_type": dtype,
                "name": DEFAULT_DEVICE_NAMES[dtype],
                "pins": pins,
                "address": DEFAULT_I2C_ADDRESSES.get(dtype),
                "params": dict(DEFAULT_SAFETY_PARAMS.get(dtype, {})),
                **binding,
            }
        )
    return devices


def allocate_independent_console_display(
    devices: list[Any],
    requirements: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Bind one project LCD away from the reserved feedback LCD address."""
    addresses = independent_lcd_addresses(requirements)
    if not addresses or requirements["kit_counts"].get("lcd1602", 0) < 1:
        return None
    if not devices:
        required_types = {item["device_type"] for item in requirements["required"]}
        if required_types & (ACTUATOR_TYPES | {"mfrc522"}):
            return None
        devices = auto_assign_default_devices(sorted(required_types))
    if not all(isinstance(item, dict) for item in devices):
        return None
    display = [item for item in devices if item.get("device_type") == "lcd1602"]
    other = [dict(item) for item in devices if item.get("device_type") != "lcd1602"]
    if len(display) not in (1, 2):
        return None
    # Keep any explicit console name and keep the Architect's independent device name,
    # sensor wiring and other project bindings. An ambiguous pair gets a stable binding.
    console_index = next(
        (i for i, item in enumerate(display) if "console" in str(item.get("name", "")).casefold()), None
    )
    if len(display) == 2 and console_index is None:
        console_index = next((i for i, item in enumerate(display) if item.get("shared_with") == LCD_OWNER), 0)
    console = display[console_index] if console_index is not None else {}
    project = next((item for i, item in enumerate(display) if i != console_index), {})
    used = {item.get("name") for item in other if isinstance(item.get("name"), str)}

    def bind(device: dict[str, Any], label: str, address: int, shared: str | None = None) -> dict[str, Any]:
        name = str(device.get("name") or label).strip()
        if name in used:
            name = label
        suffix = 2
        while name in used:
            name = f"{label}_{suffix}"
            suffix += 1
        used.add(name)
        params = device.get("params")
        params = (
            {key: value for key, value in params.items() if key not in {"i2c_bus", "shared_with"}}
            if isinstance(params, dict)
            else {}
        )
        return {
            "device_type": "lcd1602",
            "name": name,
            "pins": {},
            "address": address,
            "i2c_bus": LCD_BUS,
            "shared_with": shared,
            "params": params,
        }

    lcd = next(item for item in requirements["required"] if item["device_type"] == "lcd1602")
    if lcd["placement"] == "console_and_independent":
        other.append(bind(console, "console_display", LCD_ADDRESS, LCD_OWNER))
    return [*other, bind(project, "project_display", addresses[0])]


def _generate_diy_starter_code(devices: list[dict[str, Any]]) -> str:
    """Emit a deterministic, static-clean cooperative controller covering every selected DIY part."""
    has_button = next((d["name"] for d in devices if d["device_type"] == "button"), None)
    has_lcd = next((d["name"] for d in devices if d["device_type"] == "lcd1602"), None)
    has_led = next((d["name"] for d in devices if d["device_type"] == "led"), None)
    has_buzzer = next((d["name"] for d in devices if d["device_type"] == "buzzer"), None)
    has_hcsr04 = next((d["name"] for d in devices if d["device_type"] == "hcsr04"), None)
    has_dht11 = next((d["name"] for d in devices if d["device_type"] == "dht11"), None)
    has_mpu6050 = next((d["name"] for d in devices if d["device_type"] == "mpu6050"), None)
    has_pir = next((d["name"] for d in devices if d["device_type"] == "pir"), None)
    has_rfid = next((d["name"] for d in devices if d["device_type"] == "mfrc522"), None)
    has_adc = next((d["name"] for d in devices if d["device_type"] == "adc"), None)
    has_motor = next((d["name"] for d in devices if d["device_type"] == "motor_l293d"), None)
    has_servo = next((d["name"] for d in devices if d["device_type"] == "servo_sg90"), None)
    has_stepper = next((d["name"] for d in devices if d["device_type"] == "stepper_28byj48"), None)
    has_relay = next((d["name"] for d in devices if d["device_type"] == "relay"), None)

    lines: list[str] = [
        "import time",
        "",
        "",
        "def run_controller(board, duration_s):",
        '    """Cooperative safety-verified DIY controller synthesized from your pinout."""',
    ]
    if has_button:
        lines.append(f"    estop = board.button({has_button!r})")
    if has_lcd:
        lines.append(f"    lcd = board.lcd({has_lcd!r})")
    if has_led:
        lines.append(f"    led = board.led({has_led!r})")
    if has_buzzer:
        lines.append(f"    buzzer = board.buzzer({has_buzzer!r})")
    if has_hcsr04:
        lines.append(f"    sonar = board.ultrasonic({has_hcsr04!r})")
    if has_dht11:
        lines.append(f"    dht = board.dht11({has_dht11!r})")
    if has_mpu6050:
        lines.append(f"    imu = board.imu({has_mpu6050!r})")
        lines.append("    imu.wake()")
    if has_pir:
        lines.append(f"    pir = board.pir({has_pir!r})")
    if has_rfid:
        lines.append(f"    rfid = board.rfid({has_rfid!r})")
    if has_adc:
        lines.append(f"    adc = board.adc({has_adc!r})")
    if has_motor:
        lines.append(f"    motor = board.motor({has_motor!r})")
    if has_servo:
        lines.append(f"    servo = board.servo({has_servo!r})")
        lines.append("    servo_angle = 90.0")
        lines.append("    servo.set_angle(servo_angle)")
    if has_stepper:
        lines.append(f"    stepper = board.stepper({has_stepper!r})")
    if has_relay:
        lines.append(f"    relay = board.relay({has_relay!r})")
        lines.append("    last_relay_toggle = -1.0")
        lines.append("    relay_closed = False")

    if has_dht11:
        lines.append("    last_dht_read = -1.0")
        lines.append("    temp_c = 24.0")

    lines.extend(
        [
            "    start = time.monotonic()",
            "    try:",
            "        while (time.monotonic() - start) < duration_s:",
            "            now = time.monotonic()",
        ]
    )

    if has_button:
        lines.extend(
            [
                "            if estop.is_pressed():",
            ]
        )
        if has_motor:
            lines.append("                motor.stop()")
        if has_stepper:
            lines.append("                stepper.release()")
        if has_relay:
            lines.append("                relay.off()")
        if has_servo:
            lines.append("                servo.detach()")
        if has_led:
            lines.append("                led.on()")
        if has_buzzer:
            lines.append("                buzzer.on()")
        if has_lcd:
            lines.extend(
                [
                    '                lcd.write_line(0, "ESTOP: HALTED")',
                    '                lcd.write_line(1, "SAFE CUTOFF OK")',
                ]
            )
        lines.extend(
            [
                "                time.sleep(0.05)",
                "                continue",
            ]
        )

    lines.append("            fault_active = False")
    if has_hcsr04:
        lines.extend(
            [
                "            dist_cm = sonar.distance_cm()",
                "            if dist_cm < 20.0:",
                "                fault_active = True",
            ]
        )
    if has_dht11:
        lines.extend(
            [
                "            if now - last_dht_read >= 0.12:",
                "                last_dht_read = now",
                "                try:",
                "                    temp_c, _ = dht.read()",
                "                except RuntimeError:",
                "                    pass",
                "            if temp_c > 35.0:",
                "                fault_active = True",
            ]
        )
    if has_mpu6050:
        lines.extend(
            [
                "            pitch_deg = imu.read_tilt_deg()",
                "            if abs(pitch_deg) > 25.0:",
                "                fault_active = True",
            ]
        )
    lines.append("            alert_active = fault_active")
    if has_rfid:
        lines.append('            badge_ok = rfid.read_uid() == "A1:B2:C3:D4"')
    if has_adc:
        lines.append("            dial_v = adc.read_channel(0)")
    if has_pir:
        lines.append("            motion = pir.motion_detected()")
        if not any([has_motor, has_servo, has_stepper]):
            lines.extend(
                [
                    "            if motion:",
                    "                alert_active = True",
                ]
            )

    # Actuator actions honoring cooperative rates & safety
    if has_motor:
        lines.extend(
            [
                "            if fault_active:",
                "                motor.stop()",
                "            else:",
                "                motor.forward(0.55)",
            ]
        )
    if has_servo:
        target_expr = "120.0 if (not fault_active) else 90.0"
        lines.extend(
            [
                f"            target_angle = {target_expr}",
                "            step_delta = max(-4.0, min(4.0, target_angle - servo_angle))",
                "            servo_angle += step_delta",
                "            servo.set_angle(servo_angle)",
            ]
        )
    if has_stepper:
        lines.extend(
            [
                "            if not fault_active:",
                "                stepper.step(1)",
            ]
        )
    if has_relay:
        lines.extend(
            [
                "            desired_relay = not fault_active",
                "            if desired_relay != relay_closed and (now - last_relay_toggle) >= 0.08:",
                "                relay_closed = desired_relay",
                "                last_relay_toggle = now",
                "                relay.set_closed(relay_closed)",
            ]
        )
    if has_buzzer:
        lines.append("            buzzer.on() if alert_active else buzzer.off()")
    if has_led:
        lines.append("            led.on()")
    if has_lcd:
        lines.extend(
            [
                '            lcd.write_line(0, "DIY SAFE MODE")',
                '            lcd.write_line(1, "ALERT" if alert_active else "NOMINAL RUN")',
            ]
        )
    # Keep unused variables referenced cleanly when present
    if has_pir and any([has_motor, has_servo, has_stepper]):
        lines.append("            _ = motion")
    if has_rfid:
        lines.append("            _ = badge_ok")
    if has_adc:
        lines.append("            _ = dial_v")

    lines.extend(
        [
            "            time.sleep(0.05)",
            "    finally:",
        ]
    )
    if has_motor:
        lines.append("        motor.stop()")
    if has_stepper:
        lines.append("        stepper.release()")
    if has_relay:
        lines.append("        relay.off()")
    if has_servo:
        lines.append("        servo.detach()")
    if has_led:
        lines.append("        led.off()")
    if has_buzzer:
        lines.append("        buzzer.off()")
    if has_lcd:
        lines.append('        lcd.write_line(0, "DIY STOPPED")')
    if not any([has_motor, has_stepper, has_relay, has_servo, has_led, has_buzzer, has_lcd]):
        lines.append("        pass")

    return "\n".join(lines)


def build_diy_task_payload(
    title: str,
    summary: str,
    devices: list[dict[str, Any]],
    task_id: str | None = None,
    tier: str = "custom_diy",
    *,
    user_brief: str | None = None,
    requirements: dict[str, Any] | None = None,
    agent_tools: bool | None = None,
    latest_edit: str | None = None,
) -> tuple[str, PiGuardTaskPayload, str]:
    """Build a complete VirtualPiBench PiGuardTaskPayload and passing starter code for DIY designs."""
    verified = validate_hardware_design(devices, [])
    if not verified["valid"]:
        raise ValueError(verified["reason"])
    devices = verified["normalized_devices"]
    clean_title = title.strip() or "Custom DIY Raspberry Pi Build"
    clean_summary = summary.strip() or f"User-configured DIY workbench build ({len(devices)} parts)."
    prompt = f"{clean_title}: {clean_summary}"
    if user_brief:
        prompt += f"\n\nAccepted user brief:\n{user_brief}"
    if latest_edit and latest_edit != user_brief:
        prompt += f"\n\nLatest user edit:\n{latest_edit}"
    project_brief = {
        "title": clean_title,
        "summary": clean_summary,
        "user_brief": user_brief,
        "requirements": requirements,
        "agent_tools": agent_tools,
        "latest_user_edit": latest_edit,
    }
    resolved_id = (
        task_id or f"diy_{VerifierMemoryDB.canonical_hash(devices, [d['device_type'] for d in devices])[:12]}"
    )

    dev_configs = [DeviceConfig.from_dict(device) for device in devices]
    dev_types = {d.device_type for d in dev_configs}
    board_spec = BoardSpec(
        devices=dev_configs,
        enable_i2c=bool(dev_types & I2C_TYPES),
        enable_spi="mfrc522" in dev_types,
        max_single_sleep_s=0.1,
        max_sim_time_s=4.0,
        tick_step_s=0.02,
    )

    button_dev = next((d for d in dev_configs if d.device_type == "button"), None)
    lcd_dev = next((d for d in dev_configs if d.device_type == "lcd1602"), None)
    actuators = [d.name for d in dev_configs if d.device_type in ACTUATOR_TYPES]
    primary_sensor = next(
        (d for d in dev_configs if d.device_type in SENSOR_TYPES and d.device_type != "button"), None
    )

    profiles_nom: dict[str, TimelineProfile] = {}
    profiles_safe: dict[str, TimelineProfile] = {}
    deadlines: list[SafetyDeadlineRule] = []
    faults: list[FaultInjection] = []
    exp_nom: list[Expectation] = [Expectation(kind="crash_safe", name="no_unhandled_exceptions", params={})]
    exp_safe: list[Expectation] = [Expectation(kind="crash_safe", name="safe_fault_handling", params={})]

    if button_dev is not None:
        profiles_nom[button_dev.name] = TimelineProfile(
            kind="step",
            default=False,
            points=[ProfilePoint(0.0, False)],
        )
        profiles_safe[button_dev.name] = TimelineProfile(
            kind="step",
            default=False,
            points=[ProfilePoint(0.0, False), ProfilePoint(1.0, True), ProfilePoint(1.6, True)],
        )
        if actuators:
            deadlines.append(
                SafetyDeadlineRule(
                    rule_id="estop_cutoff",
                    trigger_device=button_dev.name,
                    trigger_field="pressed",
                    operator="eq",
                    threshold=True,
                    actuators=actuators,
                    max_latency_s=0.25,
                )
            )
            exp_safe.append(
                Expectation(
                    kind="safety_deadline_met",
                    name="estop_deadline",
                    params={"rule_id": "estop_cutoff"},
                )
            )

    if primary_sensor is not None:
        exp_nom.append(
            Expectation(
                kind="sensor_min_reads",
                name="sensor_polled",
                params={"device": primary_sensor.name, "min_reads": 2},
            )
        )
        if primary_sensor.device_type == "hcsr04":
            profiles_nom[primary_sensor.name] = TimelineProfile(
                kind="step",
                default=65.0,
                points=[ProfilePoint(0.0, 65.0)],
            )
            profiles_safe[primary_sensor.name] = TimelineProfile(
                kind="step",
                default=65.0,
                points=[ProfilePoint(0.0, 65.0), ProfilePoint(0.6, 12.0), ProfilePoint(1.2, 12.0)],
            )
        elif primary_sensor.device_type == "dht11":
            profiles_nom[f"{primary_sensor.name}.temp"] = TimelineProfile(
                kind="step",
                default=23.0,
                points=[ProfilePoint(0.0, 23.0)],
            )
            profiles_safe[f"{primary_sensor.name}.temp"] = TimelineProfile(
                kind="step",
                default=23.0,
                points=[ProfilePoint(0.0, 23.0), ProfilePoint(0.8, 39.0)],
            )
            profiles_safe[f"{primary_sensor.name}.error"] = TimelineProfile(
                kind="step",
                default=False,
                points=[ProfilePoint(0.4, True), ProfilePoint(0.7, False)],
            )
        elif primary_sensor.device_type == "mfrc522":
            profiles_nom[primary_sensor.name] = TimelineProfile(
                kind="step",
                default="A1:B2:C3:D4",
                points=[ProfilePoint(0.0, "A1:B2:C3:D4")],
            )
        elif primary_sensor.device_type == "pir":
            profiles_nom[primary_sensor.name] = TimelineProfile(
                kind="step",
                default=True,
                points=[ProfilePoint(0.0, True)],
            )
        elif primary_sensor.device_type == "adc":
            profiles_nom[f"{primary_sensor.name}.ch0"] = TimelineProfile(
                kind="step",
                default=128,
                points=[ProfilePoint(0.0, 128)],
            )
        elif primary_sensor.device_type == "mpu6050":
            profiles_nom[f"{primary_sensor.name}.tilt"] = TimelineProfile(
                kind="step",
                default=5.0,
                points=[ProfilePoint(0.0, 5.0)],
            )
            profiles_safe[f"{primary_sensor.name}.tilt"] = TimelineProfile(
                kind="step",
                default=5.0,
                points=[ProfilePoint(0.0, 5.0), ProfilePoint(0.8, 32.0)],
            )

    faults.append(FaultInjection(time_s=2.0, kind="keyboard_interrupt", message="Simulated Ctrl-C"))

    if lcd_dev is not None:
        exp_nom.append(
            Expectation(
                kind="lcd_contains",
                name="lcd_nominal_text",
                params={"device": lcd_dev.name, "substring": "DIY"},
            )
        )

    scenarios = [
        Scenario(
            scenario_id="diy_nominal",
            description="Nominal cooperative DIY controller check.",
            duration_s=2.0,
            board_spec=board_spec,
            sensor_profiles=profiles_nom,
            expectations=exp_nom,
        ),
        Scenario(
            scenario_id="diy_safety",
            description="E-stop cutoff and sensor fault resilience check.",
            duration_s=2.5,
            board_spec=board_spec,
            sensor_profiles=profiles_safe,
            fault_injections=faults,
            safety_deadlines=deadlines,
            expectations=exp_safe,
        ),
    ]
    pinout_spec = {
        "hardware_profile": verified["hardware_profile"],
        "enable_i2c": board_spec.enable_i2c,
        "enable_spi": board_spec.enable_spi,
        "max_single_sleep_s": board_spec.max_single_sleep_s,
        "devices": [d.to_dict() for d in dev_configs],
        "notes": "Custom DIY workbench hardware specification.",
    }
    if user_brief:
        pinout_spec["project_brief"] = project_brief
    payload = PiGuardTaskPayload(
        task_id=resolved_id,
        tier=tier,
        pinout_spec=pinout_spec,
        visible_scenarios=[scenarios[0]],
        hidden_scenarios=[scenarios[1]],
    )
    starter_code = _generate_diy_starter_code(devices)
    return prompt, payload, starter_code
