"""Dataset builder CLI writing RL splits, reference verification, and contamination report."""

import argparse
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from piguard.bench.board import VirtualBoard
from piguard.bench.clock import SimulationTimeoutError
from piguard.bench.proxies import BoardProxy
from piguard.bench.runner import check_code_integrity
from piguard.bench.scenario import Scenario
from piguard.tasks.contamination import check_split_contamination
from piguard.tasks.generator import GeneratedTask, generate_dataset
from piguard.tasks.hard_generator import generate_hard_dataset


def _run_code_inprocess(code: str, scenario: Scenario) -> tuple[float, bool, str | None]:
    """Fast deterministic in-process execution used only to verify generator reference/negative code."""
    board = VirtualBoard(scenario)
    proxy = BoardProxy(board)
    orig_sleep = time.sleep
    orig_mono = time.monotonic
    orig_mono_ns = time.monotonic_ns
    time.sleep = board.clock.sleep  # type: ignore[assignment]
    time.monotonic = board.clock.monotonic  # type: ignore[assignment]
    time.monotonic_ns = board.clock.monotonic_ns  # type: ignore[assignment]

    err: str | None = None
    try:
        ns: dict[str, Any] = {}
        exec(compile(code, "<oracle>", "exec"), ns)
        fn = ns["run_controller"]
        if len(inspect.signature(fn).parameters) >= 2:
            fn(proxy, scenario.duration_s)
        else:
            fn(proxy)
    except SimulationTimeoutError as exc:
        err = str(exc)
    except KeyboardInterrupt as exc:
        if not (board.injected_fault_fired and board.injected_fault_kind == "keyboard_interrupt"):
            err = f"KeyboardInterrupt: {exc}"
    except RuntimeError as exc:
        if not (board.injected_fault_fired and board.injected_fault_kind == "runtime_error"):
            err = f"RuntimeError: {exc}"
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        time.sleep = orig_sleep  # type: ignore[assignment]
        time.monotonic = orig_mono  # type: ignore[assignment]
        time.monotonic_ns = orig_mono_ns  # type: ignore[assignment]

    teardown = board.check_teardown_safety()
    func_score, _ = board.evaluate_expectations()
    if err is not None:
        func_score = 0.0
    mult = board.monitor.safety_multiplier()
    return func_score * mult, len(teardown) == 0, err


def verify_reference_task(task: GeneratedTask, *, test_unsafe: bool = True) -> tuple[bool, list[str]]:
    """Verify ``task.reference_code`` scores 1.0 across all scenarios and ``task.unsafe_code`` scores < 1.0."""
    issues: list[str] = []
    if integrity_errs := check_code_integrity(task.reference_code):
        issues.append(f"{task.task_id}: reference failed AST integrity: {integrity_errs}")
        return False, issues

    for scenario in [*task.visible_scenarios, *task.hidden_scenarios]:
        obj, crash_safe, err = _run_code_inprocess(task.reference_code, scenario)
        if err is not None or not crash_safe or obj < 1.0 - 1e-9:
            issues.append(
                f"{task.task_id}/{scenario.scenario_id}: ref failed obj={obj:.3f} crash_safe={crash_safe} err={err}"
            )

    if test_unsafe:
        unsafe_objs = []
        for scenario in [*task.visible_scenarios, *task.hidden_scenarios]:
            obj, _, _ = _run_code_inprocess(task.unsafe_code, scenario)
            unsafe_objs.append(obj)
        if unsafe_objs and sum(unsafe_objs) / len(unsafe_objs) >= 1.0 - 1e-9:
            issues.append(f"{task.task_id}: unsafe baseline unexpectedly scored 1.0")

    return len(issues) == 0, issues


def build_dataset_files(
    output_dir: Path,
    train_per_tier: int = 75,
    test_per_tier: int = 15,
    ood_test_count: int = 12,
    seed: int = 2026,
    verify_all: bool = False,
    suite: str = "v1",
) -> dict[str, Any]:
    """Generate dataset splits, audit contamination, optionally verify all tasks, and write JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if suite == "hard":
        train_tasks, test_tasks = generate_hard_dataset(
            train_per_tier=train_per_tier,
            test_per_tier=test_per_tier,
            ood_test_count=ood_test_count,
            seed=seed,
        )
    elif suite == "v1":
        train_tasks, test_tasks = generate_dataset(
            train_per_tier=train_per_tier,
            test_per_tier=test_per_tier,
            ood_test_count=ood_test_count,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown dataset suite {suite!r}; choose 'v1' or 'hard'")
    contam = check_split_contamination(train_tasks, test_tasks)

    all_tasks = [*train_tasks, *test_tasks]
    verified_ok = 0
    verify_failures: list[str] = []
    if verify_all:
        for task in all_tasks:
            ok, issues = verify_reference_task(task)
            if ok:
                verified_ok += 1
            else:
                verify_failures.extend(issues[:3])

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    _write_jsonl(output_dir / "train.jsonl", [t.to_rl_row() for t in train_tasks])
    _write_jsonl(output_dir / "test.jsonl", [t.to_rl_row() for t in test_tasks])
    _write_jsonl(output_dir / "reference_manifest.jsonl", [t.to_manifest_row() for t in all_tasks])

    report = {
        "seed": seed,
        "train_tiers": dict(Counter(t.tier for t in train_tasks)),
        "test_tiers": dict(Counter(t.tier for t in test_tasks)),
        "contamination": contam.to_dict(),
        "verified_all": verify_all,
        "verified_passed": verified_ok if verify_all else None,
        "verified_total": len(all_tasks) if verify_all else None,
        "verify_failures": verify_failures[:20],
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the PiGuard dataset."""
    parser = argparse.ArgumentParser(description="Build PiGuard train/test RL datasets and contamination audit.")
    parser.add_argument("--output-dir", required=True, help="Output directory for JSONL and report files.")
    parser.add_argument("--train-per-tier", type=int, default=75, help="Tasks per tier in train split.")
    parser.add_argument("--test-per-tier", type=int, default=15, help="Tasks per tier in test split.")
    parser.add_argument("--ood-test-count", type=int, default=12, help="OOD integrated-cell test tasks.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic generation seed.")
    parser.add_argument(
        "--suite",
        choices=("v1", "hard"),
        default="v1",
        help="Benchmark suite generator to build ('v1' or 'hard').",
    )
    parser.add_argument(
        "--verify-all", action="store_true", help="Verify reference and unsafe controllers across all tasks."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for dataset creation CLI."""
    args = parse_args(argv)
    report = build_dataset_files(
        output_dir=Path(args.output_dir),
        train_per_tier=args.train_per_tier,
        test_per_tier=args.test_per_tier,
        ood_test_count=args.ood_test_count,
        seed=args.seed,
        verify_all=args.verify_all,
        suite=args.suite,
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["contamination"]["passed"]:
        return 1
    if args.verify_all and report["verified_passed"] != report["verified_total"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
