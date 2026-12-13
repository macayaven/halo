"""Deterministic VirtualPiBench simulator, safety monitor, and sandboxed evaluator."""

from piguard.bench.board import VirtualBoard
from piguard.bench.clock import SimulationTimeoutError, VirtualClock
from piguard.bench.runner import BenchResult, ScenarioResult, check_code_integrity, evaluate_controller
from piguard.bench.safety import SafetyMonitor, SafetyViolation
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
from piguard.bench.static_check import StaticSafetyReport, analyze_controller_static

__all__ = [
    "BenchResult",
    "BoardSpec",
    "DeviceConfig",
    "Expectation",
    "FaultInjection",
    "ProfilePoint",
    "SafetyDeadlineRule",
    "SafetyMonitor",
    "SafetyViolation",
    "Scenario",
    "ScenarioResult",
    "SimulationTimeoutError",
    "StaticSafetyReport",
    "TimelineProfile",
    "VirtualBoard",
    "VirtualClock",
    "analyze_controller_static",
    "check_code_integrity",
    "evaluate_controller",
]
