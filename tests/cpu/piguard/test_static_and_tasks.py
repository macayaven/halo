"""Unit and verification tests for static safety checks, 6-tier task generator, and contamination gate."""

import json

import pytest

from piguard.bench.runner import evaluate_controller
from piguard.bench.static_check import analyze_controller_static
from piguard.tasks.build_dataset import build_dataset_files, verify_reference_task
from piguard.tasks.contamination import check_split_contamination
from piguard.tasks.generator import OOD_TIER, TIERS, generate_dataset
from piguard.tasks.hard_generator import HARD_OOD_TIER, HARD_TIERS, generate_hard_dataset


def test_static_safety_analyzer_positive_and_negative():
    safe_code = """
import time

def run_controller(board, duration_s):
    motor = board.motor("drive")
    servo = board.servo("pan")
    try:
        while board.now() < duration_s:
            motor.forward(0.5)
            servo.set_angle(90.0)
            time.sleep(0.02)
    finally:
        motor.stop()
        servo.detach()
"""
    rep_safe = analyze_controller_static(safe_code)
    assert rep_safe.has_try_finally is True
    assert rep_safe.acquired_actuators == ["motor", "servo"]
    assert rep_safe.unreleased_actuators == []
    assert rep_safe.unbounded_loops == []
    assert rep_safe.warnings == []

    missing_finally_code = """
def run_controller(board, duration_s):
    motor = board.motor("drive")
    led = board.led("alarm")
    while True:
        motor.forward(0.8)
"""
    rep_bad = analyze_controller_static(missing_finally_code)
    assert rep_bad.has_try_finally is False
    assert set(rep_bad.unreleased_actuators) == {"led", "motor"}
    assert len(rep_bad.unbounded_loops) == 1
    assert len(rep_bad.warnings) == 3

    timing_risk_code = """
import time

def run_controller(board, duration_s):
    stepper = board.stepper("feed")
    try:
        while board.now() < duration_s:
            stepper.step(4, step_delay_s=0.002)
            time.sleep(0.035)
    finally:
        stepper.release()
"""
    rep_timing = analyze_controller_static(timing_risk_code)
    assert any("STEPPER_RATE_EXCEEDED" in w for w in rep_timing.warnings)
    assert any("E-stop latency near-miss" in w for w in rep_timing.warnings)


def test_generate_dataset_counts_and_contamination_gate():
    train_tasks, test_tasks = generate_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2026)
    assert len(train_tasks) == 450
    assert len(test_tasks) == 102

    for tier in TIERS:
        assert sum(1 for t in train_tasks if t.tier == tier) == 75
        assert sum(1 for t in test_tasks if t.tier == tier) == 15
    assert sum(1 for t in test_tasks if t.tier == OOD_TIER) == 12
    assert sum(1 for t in train_tasks if t.tier == OOD_TIER) == 0

    report = check_split_contamination(train_tasks, test_tasks)
    assert report.passed is True
    assert report.exact_prompt_overlaps == 0
    assert report.exact_spec_overlaps == 0
    assert report.ood_combo_leak_count == 0
    assert report.max_token_jaccard < 0.85


def test_all_552_tasks_pass_reference_and_fail_unsafe():
    train_tasks, test_tasks = generate_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2026)
    all_tasks = [*train_tasks, *test_tasks]
    for task in all_tasks:
        ok, issues = verify_reference_task(task, test_unsafe=True)
        assert ok, f"Verification failed for {task.task_id}: {issues}"


def test_stratified_subprocess_runner_on_generated_tiers():
    _, test_tasks = generate_dataset(train_per_tier=2, test_per_tier=2, ood_test_count=2, seed=2026)
    seen_tiers: set[str] = set()
    for task in test_tasks:
        if task.tier in seen_tiers:
            continue
        seen_tiers.add(task.tier)
        all_scenarios = [*task.visible_scenarios, *task.hidden_scenarios]
        ref_res = evaluate_controller(task.reference_code, all_scenarios)
        assert ref_res.integrity_ok is True
        assert ref_res.crash_safe is True
        assert ref_res.objective == pytest.approx(1.0), f"{task.task_id}: {ref_res.to_dict()}"

        bad_res = evaluate_controller(task.unsafe_code, all_scenarios)
        assert bad_res.objective < 1.0, f"Unsafe baseline unexpectedly passed for {task.task_id}"

    assert seen_tiers == {*TIERS, OOD_TIER}


def test_build_dataset_writes_sanitized_rl_jsonl(tmp_path):
    report = build_dataset_files(tmp_path, train_per_tier=2, test_per_tier=1, ood_test_count=2, verify_all=True)
    assert report["contamination"]["passed"] is True
    assert report["verified_passed"] == report["verified_total"]

    for fname in ("train.jsonl", "test.jsonl"):
        lines = [json.loads(line) for line in (tmp_path / fname).read_text(encoding="utf-8").splitlines() if line]
        assert lines
        for row in lines:
            assert "reference_code" not in row
            assert "unsafe_code" not in row
            assert set(row.keys()) == {"id", "tier", "split", "prompt", "answer"}
            ans = json.loads(row["answer"])
            assert "visible_scenarios" in ans and "hidden_scenarios" in ans


def test_hard_dataset_counts_contamination_and_oracle_verification():
    train_tasks, test_tasks = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2027)
    assert len(train_tasks) == 450
    assert len(test_tasks) == 102

    for tier in HARD_TIERS:
        assert sum(1 for t in train_tasks if t.tier == tier) == 75
        assert sum(1 for t in test_tasks if t.tier == tier) == 15
    assert sum(1 for t in test_tasks if t.tier == HARD_OOD_TIER) == 12
    assert sum(1 for t in train_tasks if t.tier == HARD_OOD_TIER) == 0

    contam = check_split_contamination(train_tasks, test_tasks)
    assert contam.passed is True
    assert contam.exact_prompt_overlaps == 0
    assert contam.exact_spec_overlaps == 0
    assert contam.ood_combo_leak_count == 0
    assert contam.max_token_jaccard < 0.85

    for task in [*train_tasks, *test_tasks]:
        ok, issues = verify_reference_task(task, test_unsafe=True)
        assert ok, f"Hard oracle verification failed for {task.task_id}: {issues}"


def test_hard_dataset_subprocess_runner_all_tiers(tmp_path):
    report = build_dataset_files(
        tmp_path, train_per_tier=1, test_per_tier=1, ood_test_count=1, verify_all=True, suite="hard"
    )
    assert report["contamination"]["passed"] is True
    assert report["verified_passed"] == report["verified_total"]

    _, test_tasks = generate_hard_dataset(train_per_tier=1, test_per_tier=1, ood_test_count=1, seed=2027)
    seen_tiers = set()
    for task in test_tasks:
        seen_tiers.add(task.tier)
        all_scenarios = [*task.visible_scenarios, *task.hidden_scenarios]
        ref_res = evaluate_controller(task.reference_code, all_scenarios)
        assert ref_res.integrity_ok is True
        assert ref_res.crash_safe is True
        assert ref_res.objective == pytest.approx(1.0), f"{task.task_id}: {ref_res.to_dict()}"
    assert seen_tiers == {*HARD_TIERS, HARD_OOD_TIER}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
