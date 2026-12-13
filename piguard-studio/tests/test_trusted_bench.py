import os
import unittest
from unittest.mock import patch

from piguard.bench.runner import BenchResult, evaluate_controller
from piguard.bench.scenario import BoardSpec, DeviceConfig, Expectation, FaultInjection, Scenario
from piguard.environment.logic import SandboxTransportError, run_in_halo_sandbox

ADVANCE = """def run_controller(board, duration_s):
    board.sleep(duration_s)
"""


def scenario(name, **kwargs):
    return Scenario(name, name, 0.1, BoardSpec(devices=[DeviceConfig("led", "status", {"signal": 5})]), **kwargs)


class TrustedBenchTests(unittest.TestCase):
    def test_execution_unavailable_without_configured_sandbox(self):
        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}):
            result = evaluate_controller(ADVANCE, [scenario("requires-runtime")])
        self.assertTrue(result.to_dict().get("execution_unavailable"))
        self.assertTrue(BenchResult.from_dict(result.to_dict()).execution_unavailable)
        self.assertEqual(result.scenario_results, [])

    def test_legacy_backend_cannot_supply_a_grade(self):
        class OneWaySandbox:
            def run(self, *args, **kwargs):
                raise AssertionError("One-way backend should not receive any candidate source")

        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}), self.assertRaises(SandboxTransportError):
            run_in_halo_sandbox(OneWaySandbox(), ADVANCE, [scenario("requires-runtime")])

    def test_empty_or_duplicate_scenario_set_has_no_grade(self):
        for scenarios in ([], [scenario("same"), scenario("same")]):
            with self.subTest(scenarios=scenarios):
                result = evaluate_controller(ADVANCE, scenarios)
                self.assertEqual(result.objective, 0)
                self.assertEqual(result.scenario_results, [])
                self.assertIsNotNone(result.error)


@unittest.skipUnless(os.environ.get("PIGUARD_SANDBOX_IMAGE"), "requires a configured local sandbox image")
class TrustedBenchRuntimeTests(unittest.TestCase):
    def test_parent_grades_every_scenario_in_order(self):
        source = """import time

def run_controller(board, duration_s):
    led = board.led('status')
    try:
        led.on()
        time.sleep(duration_s)
    finally:
        led.off()
"""
        on = Expectation(
            "actuator_window",
            "hold light",
            {
                "device": "status",
                "field": "energized",
                "t_start": 0.025,
                "t_end": 0.075,
                "op": "eq",
                "target": True,
            },
        )
        off = Expectation("actuator_window", "no light", {**on.params, "target": False})
        result = evaluate_controller(source, [scenario("on", expectations=[on]), scenario("off", expectations=[off])])
        self.assertIsNone(result.error)
        self.assertEqual([run.scenario_id for run in result.scenario_results], ["on", "off"])
        self.assertEqual([run.passed for run in result.scenario_results], [True, False])
        self.assertEqual(result.objective, 0.5)

    def test_early_return_does_not_complete_scenario(self):
        result = evaluate_controller("def run_controller(board, duration_s):\n    pass\n", [scenario("wait")])
        self.assertEqual(result.objective, 0)
        self.assertEqual(result.scenario_results, [])

    def test_supervisor_fault_allows_early_safe_teardown(self):
        source = """def run_controller(board, duration_s):
    led = board.led('status')
    try:
        led.on()
        board.sleep(duration_s)
    finally:
        led.off()
"""
        result = evaluate_controller(source, [scenario("interrupt", fault_injections=[FaultInjection(0.06)])])
        self.assertIsNone(result.error)
        run = result.scenario_results[0]
        self.assertEqual(run.sim_time_s, 0.06)
        self.assertTrue(run.crash_safe)
        self.assertTrue(run.passed)

    def test_abnormal_exit_discards_completed_scenario_results(self):
        source = """def run_controller(board, duration_s):
    if duration_s > 0.15:
        raise ValueError('unfinished second run')
    board.sleep(duration_s)
"""
        longer = scenario("second")
        longer.duration_s = 0.2
        result = evaluate_controller(source, [scenario("first"), longer])
        self.assertEqual(result.objective, 0)
        self.assertEqual(result.scenario_results, [])
        self.assertIsNotNone(result.error)
