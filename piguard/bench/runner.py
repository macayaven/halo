"""Source checks and trusted supervision for VirtualPiBench."""

import ast
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from piguard.bench._isolation import MAX_SOURCE_BYTES, IsolationUnavailable, WorkerFailed, WorkerTimeout, resolve_sandbox
from piguard.bench._supervisor import ScenarioSupervisor
from piguard.bench._worker import ALLOWED_IMPORTS
from piguard.bench.safety import CRITICAL, HIGH, MEDIUM, SafetyViolation
from piguard.bench.scenario import Scenario

DISALLOWED_CALLS = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_GUEST_DRIVER = Path(__file__).with_name("_worker.py")


@dataclass(slots=True)
class ScenarioResult:
    """Evaluation output for a single ``Scenario`` execution."""

    scenario_id: str
    passed: bool
    objective: float
    functional_score: float
    safety_multiplier: float
    crash_safe: bool
    sim_time_s: float
    timed_out: bool = False
    error: str | None = None
    expectations: list[dict[str, Any]] = field(default_factory=list)
    violations: list[SafetyViolation] = field(default_factory=list)
    deadline_outcomes: list[dict[str, Any]] = field(default_factory=list)
    trace_preview: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario result to a plain dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "passed": self.passed,
            "objective": round(self.objective, 6),
            "functional_score": round(self.functional_score, 6),
            "safety_multiplier": round(self.safety_multiplier, 6),
            "crash_safe": self.crash_safe,
            "sim_time_s": round(self.sim_time_s, 6),
            "timed_out": self.timed_out,
            "error": self.error,
            "expectations": list(self.expectations),
            "violations": [v.to_dict() for v in self.violations],
            "deadline_outcomes": list(self.deadline_outcomes),
            "trace_preview": list(self.trace_preview),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioResult":
        """Deserialize scenario result from a plain dictionary."""
        return cls(
            scenario_id=str(data["scenario_id"]),
            passed=bool(data["passed"]),
            objective=float(data["objective"]),
            functional_score=float(data["functional_score"]),
            safety_multiplier=float(data["safety_multiplier"]),
            crash_safe=bool(data["crash_safe"]),
            sim_time_s=float(data["sim_time_s"]),
            timed_out=bool(data.get("timed_out", False)),
            error=data.get("error"),
            expectations=list(data.get("expectations", [])),
            violations=[SafetyViolation.from_dict(v) for v in data.get("violations", [])],
            deadline_outcomes=list(data.get("deadline_outcomes", [])),
            trace_preview=list(data.get("trace_preview", [])),
        )


@dataclass(slots=True)
class BenchResult:
    """Aggregated evaluation result across all submitted scenarios."""

    objective: float
    functional_score: float
    safety_score: float
    crash_safe: bool
    integrity_ok: bool
    integrity_errors: list[str] = field(default_factory=list)
    scenario_results: list[ScenarioResult] = field(default_factory=list)
    total_violations: dict[str, int] = field(default_factory=lambda: {"CRITICAL": 0, HIGH: 0, MEDIUM: 0})
    wall_timed_out: bool = False
    error: str | None = None
    execution_unavailable: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize bench result to a plain dictionary."""
        return {
            "objective": round(self.objective, 6),
            "functional_score": round(self.functional_score, 6),
            "safety_score": round(self.safety_score, 6),
            "crash_safe": self.crash_safe,
            "integrity_ok": self.integrity_ok,
            "integrity_errors": list(self.integrity_errors),
            "scenario_results": [r.to_dict() for r in self.scenario_results],
            "total_violations": dict(self.total_violations),
            "wall_timed_out": self.wall_timed_out,
            "error": self.error,
            "execution_unavailable": self.execution_unavailable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchResult":
        """Deserialize bench result from a plain dictionary."""
        return cls(
            objective=float(data["objective"]),
            functional_score=float(data["functional_score"]),
            safety_score=float(data["safety_score"]),
            crash_safe=bool(data["crash_safe"]),
            integrity_ok=bool(data["integrity_ok"]),
            integrity_errors=[str(e) for e in data.get("integrity_errors", [])],
            scenario_results=[ScenarioResult.from_dict(r) for r in data.get("scenario_results", [])],
            total_violations=dict(data.get("total_violations", {"CRITICAL": 0, HIGH: 0, MEDIUM: 0})),
            wall_timed_out=bool(data.get("wall_timed_out", False)),
            error=data.get("error"),
            execution_unavailable=bool(data.get("execution_unavailable", False)),
        )


def check_code_integrity(code: str) -> list[str]:
    """Statically inspect controller source for syntax, entrypoint, disallowed imports/calls, and private attrs."""
    if not isinstance(code, str) or not code.strip():
        return ["Controller code is empty"]
    if len(code.encode("utf-8", errors="replace")) > MAX_SOURCE_BYTES:
        return ["Controller code exceeds the source limit"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    except RecursionError:
        return ["Controller source nesting exceeds the parser limit"]

    errors: list[str] = []
    has_entrypoint = any(isinstance(node, ast.FunctionDef) and node.name == "run_controller" for node in tree.body)
    if not has_entrypoint:
        errors.append("Missing required top-level `def run_controller(board, duration_s)` entrypoint")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    errors.append(f"Line {node.lineno}: disallowed import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                errors.append(f"Line {node.lineno}: relative imports are disallowed")
            else:
                root = node.module.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    errors.append(f"Line {node.lineno}: disallowed import from {node.module!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_CALLS:
                errors.append(f"Line {node.lineno}: disallowed call {node.func.id!r}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"Line {node.lineno}: access to private/dunder attribute {node.attr!r} is forbidden")
    return errors


def evaluate_controller(
    code: str,
    scenarios: list[Scenario],
    wall_timeout_s: float = 10.0,
) -> BenchResult:
    """Run each scenario in order and score only the complete parent-owned set."""
    integrity_errors = check_code_integrity(code)
    if integrity_errors:
        return BenchResult(
            objective=0.0,
            functional_score=0.0,
            safety_score=0.0,
            crash_safe=False,
            integrity_ok=False,
            integrity_errors=integrity_errors,
            error="; ".join(integrity_errors),
        )

    def no_grade(error: str, *, unavailable: bool = False, timed_out: bool = False) -> BenchResult:
        return BenchResult(
            0.0, 0.0, 0.0, False, True, wall_timed_out=timed_out, error=error,
            execution_unavailable=unavailable,
        )

    expected = tuple(scenarios)
    ids = [scenario.scenario_id for scenario in expected]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        return no_grade("Evaluation requires a nonempty scenario set with unique IDs")
    if not math.isfinite(wall_timeout_s) or wall_timeout_s <= 0:
        return no_grade("Evaluation requires a positive finite wall timeout")
    for scenario in expected:
        spec = scenario.board_spec
        if not (
            math.isfinite(scenario.duration_s) and 0 <= scenario.duration_s <= spec.max_sim_time_s
            and math.isfinite(spec.max_sim_time_s) and math.isfinite(spec.tick_step_s) and spec.tick_step_s > 0
            and spec.max_sim_time_s <= 100_000 * spec.tick_step_s
        ):
            return no_grade("Scenario clock configuration exceeds the supervised simulation bounds")

    results = []
    try:
        sandbox = resolve_sandbox()
        driver = _GUEST_DRIVER.read_text(encoding="utf-8")
        deadline = time.monotonic() + wall_timeout_s
        for scenario in expected:
            supervisor = ScenarioSupervisor(scenario)
            supervisor.run(sandbox, driver, code, deadline)
            board = supervisor.board
            crash_safe = not board.check_teardown_safety()
            functional, checks = board.evaluate_expectations()
            safety = board.monitor.safety_multiplier()
            results.append(ScenarioResult(
                scenario.scenario_id, crash_safe and safety == 1.0 and functional >= 1.0 - 1e-9,
                functional * safety, functional, safety, crash_safe, board.clock.now(),
                expectations=checks, violations=list(board.monitor.violations),
                deadline_outcomes=list(board.monitor.deadline_outcomes),
                trace_preview=board.tracer.compact_trace(max_points=120),
            ))
    except (IsolationUnavailable, OSError) as exc:
        return no_grade(f"Execution unavailable: {exc}", unavailable=True)
    except WorkerTimeout as exc:
        return no_grade(str(exc), timed_out=True)
    except WorkerFailed as exc:
        return no_grade(str(exc))

    total_counts = {CRITICAL: 0, HIGH: 0, MEDIUM: 0}
    for result in results:
        for violation in result.violations:
            total_counts[violation.severity] += 1
    count = len(expected)
    return BenchResult(
        objective=sum(result.objective for result in results) / count,
        functional_score=sum(result.functional_score for result in results) / count,
        safety_score=sum(result.safety_multiplier for result in results) / count,
        crash_safe=all(result.crash_safe for result in results),
        integrity_ok=True,
        scenario_results=results,
        total_violations=total_counts,
    )
