"""Cross-split exact and near-duplicate contamination audit for generated task splits."""

import re
from dataclasses import dataclass, field
from typing import Any

from piguard.tasks.generator import OOD_TIER, GeneratedTask

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(slots=True)
class ContaminationReport:
    """Summary metrics from checking train vs test overlap and OOD separation."""

    train_count: int
    test_count: int
    exact_prompt_overlaps: int
    exact_spec_overlaps: int
    max_token_jaccard: float
    p95_token_jaccard: float
    ood_combo_leak_count: int
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a plain dictionary."""
        return {
            "train_count": self.train_count,
            "test_count": self.test_count,
            "exact_prompt_overlaps": self.exact_prompt_overlaps,
            "exact_spec_overlaps": self.exact_spec_overlaps,
            "max_token_jaccard": round(self.max_token_jaccard, 6),
            "p95_token_jaccard": round(self.p95_token_jaccard, 6),
            "ood_combo_leak_count": self.ood_combo_leak_count,
            "passed": self.passed,
            "details": dict(self.details),
        }


def _shingles_3gram(text: str) -> set[tuple[str, str, str]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < 3:
        return {tuple(tokens)}  # type: ignore[return-value]
    return {(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return 0.0 if union == 0 else len(a & b) / union


def _device_type_set(task: GeneratedTask) -> tuple[str, ...]:
    return tuple(sorted(d["device_type"] for d in task.pinout_spec.get("devices", [])))


def check_split_contamination(
    train_tasks: list[GeneratedTask],
    test_tasks: list[GeneratedTask],
    max_allowed_jaccard: float = 0.85,
    ood_tiers: tuple[str, ...] = (OOD_TIER, "hard_ood_airlock"),
) -> ContaminationReport:
    """Verify 0 exact prompt/spec overlaps, OOD combo disjointness, and bounded 3-gram Jaccard."""
    train_prompts = {t.prompt.strip() for t in train_tasks}
    train_sigs = {t.spec_signature for t in train_tasks}

    exact_prompt_overlaps = sum(1 for t in test_tasks if t.prompt.strip() in train_prompts)
    exact_spec_overlaps = sum(1 for t in test_tasks if t.spec_signature in train_sigs)

    train_device_sets = {_device_type_set(t) for t in train_tasks}
    ood_set = set(ood_tiers)
    ood_combo_leak_count = sum(1 for t in test_tasks if t.tier in ood_set and _device_type_set(t) in train_device_sets)

    # Compute near-duplicate score against train prompts within the same tier first, plus OOD vs all train.
    train_shingles_by_tier: dict[str, list[set[tuple[str, str, str]]]] = {}
    all_train_shingles: list[set[tuple[str, str, str]]] = []
    for t in train_tasks:
        sh = _shingles_3gram(t.prompt)
        train_shingles_by_tier.setdefault(t.tier, []).append(sh)
        all_train_shingles.append(sh)

    per_test_max: list[float] = []
    for t in test_tasks:
        t_sh = _shingles_3gram(t.prompt)
        candidates = train_shingles_by_tier.get(t.tier, all_train_shingles)
        best = max((_jaccard(t_sh, tr_sh) for tr_sh in candidates), default=0.0)
        per_test_max.append(best)

    sorted_max = sorted(per_test_max)
    max_j = sorted_max[-1] if sorted_max else 0.0
    p95_idx = min(len(sorted_max) - 1, round(0.95 * (len(sorted_max) - 1))) if sorted_max else 0
    p95_j = sorted_max[p95_idx] if sorted_max else 0.0

    passed = (
        exact_prompt_overlaps == 0
        and exact_spec_overlaps == 0
        and ood_combo_leak_count == 0
        and max_j < max_allowed_jaccard
    )
    return ContaminationReport(
        train_count=len(train_tasks),
        test_count=len(test_tasks),
        exact_prompt_overlaps=exact_prompt_overlaps,
        exact_spec_overlaps=exact_spec_overlaps,
        max_token_jaccard=max_j,
        p95_token_jaccard=p95_j,
        ood_combo_leak_count=ood_combo_leak_count,
        passed=passed,
        details={"max_allowed_jaccard": max_allowed_jaccard},
    )
