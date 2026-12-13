"""Wire format for Studio's independent, simulator-only controller worker."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

from piguard.bench.runner import BenchResult, ScenarioResult
from piguard.bench.safety import CRITICAL, HIGH, MEDIUM, SafetyViolation
from piguard.bench.scenario import Scenario

PROTOCOL = "studio-grading-v1"
PREFIX = "/internal/grading/worker"
WORKER_HEADER = "X-PiGuard-Grading-Worker"
WORKER_SECRET_ENV = "PIGUARD_GRADING_WORKER_SECRET"
MAX_SOURCE_BYTES = 64 * 1024
MAX_INPUT_BYTES = 384 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_SCENARIOS = 12
WALL_TIMEOUT_S = 10.0
OPAQUE_ID = re.compile(r"[a-f0-9]{32}")
_SECRET = re.compile(r"[A-Za-z0-9._~-]{32,8192}")
_HASH = re.compile(r"[a-f0-9]{64}")


def valid_credential(value: object) -> bool:
    return isinstance(value, str) and _SECRET.fullmatch(value) is not None


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite grading value")


def decode(body: bytes) -> dict[str, Any]:
    value = json.loads(body, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise TypeError("Grading envelope must be an object")
    encode(value)
    return value


def unavailable() -> BenchResult:
    return BenchResult(
        0.0,
        0.0,
        0.0,
        False,
        True,
        error="Independent grading worker unavailable.",
        execution_unavailable=True,
    )


def _input_complete(code: str, scenarios: list[Scenario]) -> bool:
    ids = [scenario.scenario_id for scenario in scenarios]
    return (
        isinstance(code, str)
        and 0 < len(code.encode()) <= MAX_SOURCE_BYTES
        and 0 < len(ids) <= MAX_SCENARIOS
        and len(set(ids)) == len(ids)
        and all(isinstance(item, str) and 0 < len(item) <= 128 for item in ids)
    )


def project_job(code: str, scenarios: list[Scenario]) -> dict[str, Any]:
    if not _input_complete(code, scenarios):
        raise ValueError("Incomplete grading job")
    data = {"protocol": PROTOCOL, "code": code, "scenarios": [scenario.to_dict() for scenario in scenarios]}
    content = encode(data)
    if len(content) > MAX_INPUT_BYTES:
        raise ValueError("Grading job is too large")
    return {**data, "input_digest": hashlib.sha256(content).hexdigest()}


def load_job(request: dict[str, Any]) -> tuple[str, list[Scenario], str]:
    if set(request) != {"protocol", "code", "scenarios", "input_digest"} or request["protocol"] != PROTOCOL:
        raise ValueError("Unknown grading protocol")
    expected = request["input_digest"]
    wire = {key: request[key] for key in ("protocol", "code", "scenarios")}
    payload = encode(wire)
    if not isinstance(expected, str) or not _HASH.fullmatch(expected) or len(payload) > MAX_INPUT_BYTES:
        raise ValueError("Invalid grading envelope")
    if hashlib.sha256(payload).hexdigest() != expected or not isinstance(wire["scenarios"], list):
        raise ValueError("Incomplete grading envelope")
    if not 0 < len(wire["scenarios"]) <= MAX_SCENARIOS or not all(
        isinstance(item, dict) for item in wire["scenarios"]
    ):
        raise ValueError("Invalid scenario list")
    scenarios = [Scenario.from_dict(item) for item in wire["scenarios"]]
    if not _input_complete(wire["code"], scenarios):
        raise ValueError("Incomplete grading job")
    return wire["code"], scenarios, expected


def _number(value: object, *, ceiling: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= ceiling


def _checks(scenario: Scenario, value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(scenario.expectations):
        raise ValueError("Grading check coverage changed")
    for item, expectation in zip(value, scenario.expectations, strict=True):
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "kind", "passed", "info"}
            or item["name"] != expectation.name
            or item["kind"] != expectation.kind
            or type(item["passed"]) is not bool
            or not isinstance(item["info"], dict)
        ):
            raise ValueError("Grading check coverage changed")
    return value


def _trace(scenario: Scenario, value: Any) -> list[dict[str, Any]]:
    limit = scenario.board_spec.max_sim_time_s + 0.001
    if (
        not isinstance(value, list)
        or len(value) > 120
        or any(
            not isinstance(pt, dict)
            or not _number(pt.get("t"), ceiling=limit)
            or not isinstance(pt.get("devices"), dict)
            or any(not isinstance(dev, dict) for dev in pt["devices"].values())
            for pt in value
        )
    ):
        raise ValueError("Invalid grading trace")
    return value


def _violations(scenario: Scenario, value: Any) -> list[SafetyViolation]:
    limit = scenario.board_spec.max_sim_time_s + 0.001
    if not isinstance(value, list) or len(value) > 1000:
        raise ValueError("Invalid grading violations")
    for violation in value:
        if (
            not isinstance(violation, dict)
            or set(violation) != {"code", "severity", "time_s", "component", "message", "details"}
            or violation["severity"] not in (CRITICAL, HIGH, MEDIUM)
            or not _number(violation["time_s"], ceiling=limit)
            or not all(isinstance(violation[key], str) for key in ("code", "component", "message"))
            or not isinstance(violation["details"], dict)
        ):
            raise ValueError("Invalid grading violation")
    return [SafetyViolation.from_dict(item) for item in value]


def read_completed(scenarios: list[Scenario], values: Any) -> BenchResult:
    if (
        not isinstance(values, list)
        or any(not isinstance(item, dict) for item in values)
        or [item.get("scenario_id") for item in values] != [scenario.scenario_id for scenario in scenarios]
        or not values
    ):
        raise ValueError("Grading scenario coverage changed")
    results = []
    counts = Counter({CRITICAL: 0, HIGH: 0, MEDIUM: 0})
    for scenario, item in zip(scenarios, values, strict=True):
        if (
            set(item) != {"scenario_id", "crash_safe", "sim_time_s", "expectations", "violations", "trace_preview"}
            or type(item["crash_safe"]) is not bool
            or not _number(item["sim_time_s"], ceiling=scenario.board_spec.max_sim_time_s + 0.001)
        ):
            raise ValueError("Invalid completed scenario")
        checks = _checks(scenario, item["expectations"])
        trace = _trace(scenario, item["trace_preview"])
        violations = _violations(scenario, item["violations"])
        severity = Counter(violation.severity for violation in violations)
        counts.update(severity)
        functional = sum(check["passed"] for check in checks) / len(checks) if checks else 1.0
        safety = max(0.0, 1.0 - (0.5 * severity[HIGH] + 0.1 * severity[MEDIUM])) if severity[CRITICAL] == 0 else 0.0
        crash_safe = item["crash_safe"]
        results.append(
            ScenarioResult(
                scenario.scenario_id,
                crash_safe and safety == 1.0 and functional == 1.0,
                functional * safety,
                functional,
                safety,
                crash_safe,
                item["sim_time_s"],
                expectations=checks,
                violations=violations,
                trace_preview=trace,
            )
        )
    size = len(results)
    return BenchResult(
        sum(result.objective for result in results) / size,
        sum(result.functional_score for result in results) / size,
        sum(result.safety_multiplier for result in results) / size,
        all(result.crash_safe for result in results),
        True,
        scenario_results=results,
        total_violations=dict(counts),
    )
