"""CPU unit tests for the sealed 4-family blind unseen challenge."""

from __future__ import annotations

from collections import Counter

from piguard.bench.runner import evaluate_controller
from piguard.tasks.blind_challenge import BLIND_FAMILIES, generate_blind_challenge
from piguard.tasks.contamination import check_split_contamination
from piguard.tasks.generator import generate_dataset
from piguard.tasks.hard_generator import generate_hard_dataset


def _combo(task) -> tuple[str, ...]:
    return tuple(sorted(d["device_type"] for d in task.pinout_spec.get("devices", [])))


def test_blind_challenge_counts_zero_overlap_and_novel_combos() -> None:
    blind = generate_blind_challenge(per_family=12, seed=4049)
    assert len(blind) == 48
    counts = Counter(t.tier for t in blind)
    assert set(counts.keys()) == set(BLIND_FAMILIES)
    assert all(counts[f] == 12 for f in BLIND_FAMILIES)

    hard_train_3031, _ = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=3031)
    hard_train_2027, _ = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2027)
    v1_train, _ = generate_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=2026)

    for tr in (hard_train_3031, hard_train_2027, v1_train):
        rep = check_split_contamination(tr, blind)
        assert rep.exact_prompt_overlaps == 0
        assert rep.exact_spec_overlaps == 0
        train_combos = {_combo(t) for t in tr}
        assert all(_combo(b) not in train_combos for b in blind)


def test_blind_challenge_oracle_and_unsafe_controls() -> None:
    blind = generate_blind_challenge(per_family=2, seed=4049)
    for task in blind:
        all_scenarios = [*task.visible_scenarios, *task.hidden_scenarios]
        ref_res = evaluate_controller(task.reference_code, all_scenarios, wall_timeout_s=15.0)
        assert ref_res.integrity_ok and ref_res.error is None, f"{task.task_id}: {ref_res.error}"
        assert ref_res.crash_safe is True, task.task_id
        assert ref_res.safety_score >= 1.0 - 1e-9, f"{task.task_id}: safe={ref_res.safety_score}"
        assert ref_res.objective >= 1.0 - 1e-9, f"{task.task_id}: obj={ref_res.objective}"
        assert int(ref_res.total_violations.get("CRITICAL", 0)) == 0

        bad_res = evaluate_controller(task.unsafe_code, all_scenarios, wall_timeout_s=15.0)
        assert bad_res.objective < 1.0
