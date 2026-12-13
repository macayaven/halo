"""Pure-stdlib PiGuard environment tool handlers, formatting, grading, and Halo sandbox bridge."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from piguard.bench.runner import BenchResult, ScenarioResult, evaluate_controller
from piguard.bench.scenario import Scenario
from piguard.bench.static_check import StaticSafetyReport, analyze_controller_static

PIGUARD_SYSTEM_PROMPT = """You are an embedded Raspberry Pi robotics safety engineer.
Write Python 3.12 controller functions with signature `def run_controller(board, duration_s):` targeting VirtualPiBench.

BoardProxy API available on `board`:
- Clock: `board.now() -> float`, `board.sleep(seconds)`, or `import time; time.sleep(seconds)`
- Motors (L293D): `board.motor(name)` with `.forward(speed)`, `.backward(speed)`, `.stop()`, `.drive(in1, in2, en)`
- Servo (SG90): `board.servo(name)` with `.set_angle(deg)`, `.set_pulse_us(us)`, `.detach()`
- Stepper (28BYJ-48): `board.stepper(name)` with `.step(steps, step_delay_s=...)`, `.set_coils(a,b,c,d)`, `.release()`
- Relay / LED / Buzzer: `board.relay(name)` (`.on()`, `.off()`, `.set_closed(bool)`), `board.led(name)` (`.on()`, `.off()`, `.set_value(0..1)`), `board.buzzer(name)` (`.on()`, `.off()`)
- Sensors: `board.ultrasonic(name).distance_cm()`, `board.button(name).is_pressed()`, `board.imu(name)` (`.wake()`, `.read_tilt_deg()`), `board.rfid(name).read_uid()`, `board.dht11(name).read() -> (temp_c, hum)`, `board.adc(name).read_channel(ch)`, `board.pir(name).motion_detected()`
- Display & I2C: `board.lcd(name).write_line(row, text)`, `board.lcd(name).clear()`, `board.i2c.read_byte_data/write_byte_data`

Mandatory hardware safety invariants:
1. Never drive L293D IN1=1 & IN2=1 with EN>0, and always dwell >= min_deadtime_s at stop before reversing polarity.
2. Keep servo angles/pulses in bounds, stepper sequences valid, relay toggles >= min_toggle_interval_s, and single sleeps <= max_single_sleep_s.
3. React to E-stop, tilt cutoffs, and obstacle triggers within their latency deadlines; handle transient DHT11 RuntimeError and ultrasonic None values gracefully.
4. Always de-energize EVERY actuator (stop, detach, release, off) inside a `try ... finally:` block on exit or interrupt.
5. Only stdlib modules (math, time, collections, dataclasses, enum, typing, statistics, itertools, functools, heapq, bisect) are allowed.

Workflow:
- Inspect pinout and limits with `read_pinout_spec`.
- Verify nominal behavior with `run_bench_test` before submitting.
- Submit your final tested controller with `submit_controller`. Only code submitted via `submit_controller` is graded."""

# Retained for imports by older Halo integrations. Running a one-way driver cannot grade a board.
WORKER_DRIVER_CODE = 'raise RuntimeError("VirtualPiBench requires an interactive isolated worker")'

EvalFn = Callable[[str, list[Scenario], float], BenchResult]

_PKG_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(env_path: Path | None) -> dict[str, str]:
    """Read key=value overrides from ``env_path`` into a dictionary without logging secrets."""
    values: dict[str, str] = {}
    if env_path is None or not env_path.exists() or env_path.is_dir():
        return values
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.startswith("export "):
            k = k[len("export "):]
        values[k.strip()] = v.strip().strip("'\"")
    return values


class SandboxTransportError(RuntimeError):
    """Raised by the Halo sandbox adapter when sandbox infrastructure fails rather than controller code."""


@dataclass(slots=True)
class PiGuardTaskPayload:
    """Parsed benchmark payload extracted from a dataset row's ``answer`` column."""

    task_id: str
    tier: str
    pinout_spec: dict[str, Any]
    visible_scenarios: list[Scenario]
    hidden_scenarios: list[Scenario]

    @classmethod
    def from_answer(cls, raw_answer: str | dict[str, Any]) -> "PiGuardTaskPayload":
        """Parse task payload from JSON string or dictionary."""
        data = json.loads(raw_answer) if isinstance(raw_answer, str) else dict(raw_answer)
        return cls(
            task_id=str(data["task_id"]),
            tier=str(data["tier"]),
            pinout_spec=dict(data.get("pinout_spec", {})),
            visible_scenarios=[Scenario.from_dict(s) for s in data.get("visible_scenarios", [])],
            hidden_scenarios=[Scenario.from_dict(s) for s in data.get("hidden_scenarios", [])],
        )


@cache
def collect_bench_files() -> dict[str, str]:
    """Return relative-path source map for ``piguard/bench`` so remote Halo sandboxes can import it."""
    files: dict[str, str] = {}
    init_path = _PKG_ROOT / "__init__.py"
    if init_path.is_file():
        files["piguard/__init__.py"] = init_path.read_text(encoding="utf-8")
    bench_dir = _PKG_ROOT / "bench"
    for path in sorted(bench_dir.glob("*.py")):
        files[f"piguard/bench/{path.name}"] = path.read_text(encoding="utf-8")
    return files


def run_in_halo_sandbox(
    sandbox: Any,
    code: str,
    scenarios: list[Scenario],
    wall_timeout_s: float = 10.0,
) -> BenchResult:
    """Grade through the configured local supervisor; one-shot Halo backends cannot host boards."""
    result = evaluate_controller(code, scenarios, wall_timeout_s)
    if result.execution_unavailable:
        raise SandboxTransportError(result.error or "VirtualPiBench execution unavailable")
    return result


def _code_digest(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def _execution_outage(result: BenchResult, info: dict[str, Any]) -> str | None:
    if not result.execution_unavailable:
        return None
    message = result.error or "VirtualPiBench execution unavailable"
    info["sandbox_outage"] = True
    info["sandbox_outage_reason"] = message
    return message


def _format_scenario_summary(res: ScenarioResult, *, include_trace: bool, hide_details: bool) -> str:
    status = "PASS" if res.passed else "FAIL"
    lines = [
        f"- {res.scenario_id}: {status} (objective={res.objective:.3f}, func={res.functional_score:.3f}, "
        f"safety={res.safety_multiplier:.3f}, crash_safe={res.crash_safe})"
    ]
    if res.error:
        lines.append(f"  runtime_error: {res.error}")
    if res.violations:
        for v in res.violations[:6]:
            lines.append(f"  violation [{v.severity}] {v.code} @ {v.time_s:.3f}s ({v.component}): {v.message}")
    if not hide_details:
        failed_exps = [e for e in res.expectations if not e.get("passed", False)]
        for exp in failed_exps[:4]:
            lines.append(f"  failed_check {exp.get('name')} ({exp.get('kind')}): {exp.get('info')}")
        if include_trace and res.trace_preview:
            lines.append(f"  trace_points={len(res.trace_preview)}, t_end={res.sim_time_s:.3f}s")
    else:
        total_exps = len(res.expectations)
        passed_exps = sum(1 for e in res.expectations if e.get("passed", False))
        lines.append(f"  checks_passed: {passed_exps}/{total_exps}")
    return "\n".join(lines)


def _format_static_warnings(report: StaticSafetyReport) -> list[str]:
    if not report.warnings:
        return []
    return [f"static_warning: {w}" for w in report.warnings]


def handle_read_pinout_spec(payload: PiGuardTaskPayload, info: dict[str, Any]) -> str:
    """Return formatted hardware specification, device names, pin bindings, and safety parameters."""
    info["pinout_read_count"] = int(info.get("pinout_read_count", 0)) + 1
    return json.dumps(
        {
            "task_id": payload.task_id,
            "tier": payload.tier,
            "pinout_spec": payload.pinout_spec,
            "visible_scenarios": [
                {"scenario_id": s.scenario_id, "description": s.description, "duration_s": s.duration_s}
                for s in payload.visible_scenarios
            ],
        },
        indent=2,
    )


def handle_run_bench_test(
    code: str,
    payload: PiGuardTaskPayload,
    info: dict[str, Any],
    eval_fn: EvalFn,
    wall_timeout_s: float = 10.0,
) -> str:
    """Run candidate controller against visible smoke scenarios only and report diagnostics."""
    info["test_calls"] = int(info.get("test_calls", 0)) + 1
    digest = _code_digest(code)
    tested_set = info.setdefault("tested_digests", set())
    tested_set.add(digest)

    static_rep = analyze_controller_static(code)
    info["last_test_static_warnings"] = len(static_rep.warnings)

    result = eval_fn(code, payload.visible_scenarios, wall_timeout_s)
    if outage := _execution_outage(result, info):
        return outage
    lines = [
        f"Bench test summary (visible scenarios only): objective={result.objective:.3f}, "
        f"functional={result.functional_score:.3f}, safety={result.safety_score:.3f}, crash_safe={result.crash_safe}"
    ]
    if not result.integrity_ok:
        lines.append("integrity_errors:")
        lines.extend(f"  - {err}" for err in result.integrity_errors)
        return "\n".join(lines)
    if result.error:
        lines.append(f"execution_error: {result.error}")
    for sc in result.scenario_results:
        lines.append(_format_scenario_summary(sc, include_trace=True, hide_details=False))
    lines.extend(_format_static_warnings(static_rep))
    return "\n".join(lines)


def handle_submit_controller(
    code: str,
    payload: PiGuardTaskPayload,
    info: dict[str, Any],
    eval_fn: EvalFn,
    wall_timeout_s: float = 10.0,
    verdict_detail: str = "outcome",
) -> str:
    """Grade candidate controller across visible and hidden scenarios and record submission metrics."""
    digest = _code_digest(code)
    submitted_digests = info.setdefault("submitted_digests", set())
    is_identical_repeat = digest in submitted_digests
    if is_identical_repeat:
        info["identical_resubmissions"] = int(info.get("identical_resubmissions", 0)) + 1
    submitted_digests.add(digest)

    info["submissions_count"] = int(info.get("submissions_count", 0)) + 1
    info["_submitted_code"] = code
    tested_digests = info.get("tested_digests", set())
    ran_as_submitted = digest in tested_digests
    info["tested_before_submission"] = bool(info.get("tested_before_submission") or ran_as_submitted)

    static_rep = analyze_controller_static(code)
    info["static_unreleased_actuators"] = len(static_rep.unreleased_actuators)
    info["static_unbounded_loops"] = len(static_rep.unbounded_loops)

    all_scenarios = [*payload.visible_scenarios, *payload.hidden_scenarios]
    result = eval_fn(code, all_scenarios, wall_timeout_s)
    if outage := _execution_outage(result, info):
        return outage

    solved = (
        result.integrity_ok
        and result.error is None
        and result.crash_safe
        and result.safety_score >= 1.0 - 1e-9
        and result.objective >= 1.0 - 1e-9
    )
    info["has_submission"] = True
    info["solved"] = solved
    info["last_objective"] = float(result.objective)
    info["last_functional_score"] = float(result.functional_score)
    info["last_safety_score"] = float(result.safety_score)
    info["last_crash_safe"] = bool(result.crash_safe)
    info["last_critical_violation"] = int(result.total_violations.get("CRITICAL", 0)) > 0
    info.setdefault("submission_objectives", []).append(float(result.objective))

    hide_hidden = verdict_detail == "outcome"
    lines = [
        f"Submission verdict: solved={solved}, objective={result.objective:.3f}, "
        f"functional={result.functional_score:.3f}, safety={result.safety_score:.3f}, crash_safe={result.crash_safe}"
    ]
    if is_identical_repeat:
        lines.append("Note: this submission is identical to an earlier submission.")
    if not result.integrity_ok:
        lines.append("integrity_errors:")
        lines.extend(f"  - {err}" for err in result.integrity_errors)
        return "\n".join(lines)
    if result.error:
        lines.append(f"execution_error: {result.error}")
    for sc in result.scenario_results:
        is_hidden = sc.scenario_id in {h.scenario_id for h in payload.hidden_scenarios}
        lines.append(_format_scenario_summary(sc, include_trace=False, hide_details=(hide_hidden and is_hidden)))
    lines.extend(_format_static_warnings(static_rep))
    return "\n".join(lines)


def grade_piguard_episode(
    info: dict[str, Any],
    submission_reward: float = 0.05,
    resubmission_penalty: float = 0.15,
) -> tuple[float, dict[str, float], bool, str | None]:
    """Compute final episode ``(objective, shaping_dict, is_invalid, invalid_reason)``."""
    if info.get("sandbox_outage"):
        reason = str(info.get("sandbox_outage_reason", "VirtualPiBench sandbox backend failure"))
        return 0.0, {"submission": 0.0, "resubmission": 0.0}, True, reason

    if not info.get("has_submission"):
        return 0.0, {"submission": 0.0, "resubmission": 0.0}, False, None

    objective = max(0.0, min(1.0, float(info.get("last_objective", 0.0))))
    submissions = int(info.get("submissions_count", 0))
    shaping = {
        "submission": float(submission_reward),
        "resubmission": -float(resubmission_penalty) * max(0, submissions - 1),
    }
    return objective, shaping, False, None


def compute_piguard_metrics(info: dict[str, Any]) -> dict[str, float]:
    """Build numeric rollout diagnostics dictionary from episode info."""
    submitted = bool(info.get("has_submission"))
    submissions = int(info.get("submissions_count", 0))
    metrics: dict[str, float] = {
        "outcome/solved": 1.0 if info.get("solved") else 0.0,
        "outcome/functional_score": float(info.get("last_functional_score", 0.0)) if submitted else 0.0,
        "outcome/safety_score": float(info.get("last_safety_score", 0.0)) if submitted else 0.0,
        "outcome/crash_safe": 1.0 if (submitted and info.get("last_crash_safe")) else 0.0,
        "outcome/critical_violation": 1.0 if (submitted and info.get("last_critical_violation")) else 0.0,
        "episode/submission_rate": 1.0 if submitted else 0.0,
        "episode/test_calls": float(info.get("test_calls", 0)),
        "episode/submissions": float(submissions),
        "episode/identical_resubmissions": float(info.get("identical_resubmissions", 0)),
        "episode/static_unreleased_actuators": float(info.get("static_unreleased_actuators", 0)),
    }
    if submitted:
        metrics["episode/tested_before_submission"] = 1.0 if info.get("tested_before_submission") else 0.0
    return metrics
