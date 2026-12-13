"""Pure-stdlib paired comparator for sanitized general-capability item receipts."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from piguard.cli.eval_general_regression import (
    CONTENT_SOURCES,
    NORMALIZED_STATUSES,
    RECEIPT_SCHEMA,
    _atomic_write_json,
)
from piguard.cli.materialize_general_fixtures import LOCK as GENERAL_FIXTURE_LOCK

UNASSESSED_STATUSES = frozenset({"transport_error", "execution_unavailable"})
NONANSWER_STATUSES = frozenset({"truncated_length", "empty_response"})
COMPARABLE_CONDITION_KEYS = (
    "temperature",
    "seed",
    "max_tokens",
    "stop_token_ids",
    "max_examples",
    "allow_reasoning_fallback",
)
COMPARE_SCHEMA = "piguard-general-paired-comparison-v1"
CANONICAL_GENERAL_SUITES = frozenset({"humaneval", "mbpp_sanitized", "gsm8k", "mmlu_400", "ifeval_det", "tool_use_100"})
PRIVATE_SYNTHETIC_SUITES = frozenset({"tool_use_100"})
DEFAULT_SUITE_COLLAPSE_THRESHOLD = 0.05
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _locked_general_fixtures() -> dict[str, dict[str, Any]]:
    filenames = {suite: f"{suite}.jsonl" for suite in CANONICAL_GENERAL_SUITES}
    filenames["gsm8k"] = "gsm8k_test.jsonl"
    lock = json.loads(GENERAL_FIXTURE_LOCK.read_bytes())
    fixtures = lock.get("fixtures") if isinstance(lock, dict) else None
    if not isinstance(fixtures, dict) or set(fixtures) != set(filenames.values()):
        raise ValueError("Invalid general fixture lock roster")
    locked = {suite: fixtures[filename] for suite, filename in filenames.items()}
    for meta in locked.values():
        if (
            not isinstance(meta, dict)
            or type(meta.get("rows")) is not int
            or meta["rows"] <= 0
            or not isinstance(meta.get("sha256"), str)
            or not _SHA256_RE.fullmatch(meta["sha256"])
        ):
            raise ValueError("Invalid general fixture lock entry")
    return locked


def locked_fixture_coverage(suites: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Check suite summary evidence against the package's trusted fixture lock."""
    row_counts = {suite: report.get("total_items") for suite, report in suites.items()}
    coverage: dict[str, Any] = {
        "status": "lock_unavailable",
        "locked_items": None,
        "evaluated_items": sum(n for n in row_counts.values() if type(n) is int and n >= 0),
        "missing_suites": sorted(CANONICAL_GENERAL_SUITES.difference(suites)),
        "unexpected_suites": sorted(suites.keys() - CANONICAL_GENERAL_SUITES),
        "sha256_mismatch_suites": [],
        "row_count_mismatch_suites": [],
    }
    try:
        locked = _locked_general_fixtures()
    except (OSError, ValueError):
        return coverage

    shared = sorted(suites.keys() & locked.keys())
    hashes = [suite for suite in shared if suites[suite].get("fixture_sha256") != locked[suite]["sha256"]]
    counts = [
        suite for suite in shared if type(row_counts[suite]) is not int or row_counts[suite] != locked[suite]["rows"]
    ]
    invalid_counts = any(
        type(row_counts[suite]) is not int or not 0 <= row_counts[suite] <= locked[suite]["rows"] for suite in counts
    )
    if coverage["unexpected_suites"] or hashes or invalid_counts:
        status = "off_lock"
    elif coverage["missing_suites"] or counts:
        status = "limited_locked"
    else:
        status = "complete_locked"
    return {
        **coverage,
        "status": status,
        "locked_items": sum(meta["rows"] for meta in locked.values()),
        "sha256_mismatch_suites": hashes,
        "row_count_mismatch_suites": counts,
    }


def _validate_conditions(conditions: Any, label: str) -> None:
    if not isinstance(conditions, dict):
        raise ValueError(f"{label} receipt must contain 'conditions' object")
    missing = [key for key in COMPARABLE_CONDITION_KEYS if key not in conditions]
    if missing:
        raise ValueError(f"{label} receipt missing required decoding condition field(s): {missing}")

    temp = conditions["temperature"]
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0:
        raise ValueError(f"{label} receipt has invalid conditions.temperature: {temp!r}")

    seed = conditions["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"{label} receipt has invalid conditions.seed: {seed!r}")

    max_tokens = conditions["max_tokens"]
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError(f"{label} receipt has invalid conditions.max_tokens: {max_tokens!r}")

    stop_ids = conditions["stop_token_ids"]
    if stop_ids is not None and (
        not isinstance(stop_ids, list)
        or any(isinstance(tok, bool) or not isinstance(tok, int) for tok in stop_ids)
    ):
        raise ValueError(f"{label} receipt has invalid conditions.stop_token_ids: {stop_ids!r}")

    max_examples = conditions["max_examples"]
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 0:
        raise ValueError(f"{label} receipt has invalid conditions.max_examples: {max_examples!r}")

    if not isinstance(conditions["allow_reasoning_fallback"], bool):
        raise ValueError(
            f"{label} receipt has invalid conditions.allow_reasoning_fallback: {conditions['allow_reasoning_fallback']!r}"
        )


def _validate_receipt(receipt: Any, label: str) -> dict[str, Any]:
    if not isinstance(receipt, dict):
        raise ValueError(f"{label} receipt must be a JSON object")
    if receipt.get("schema") != RECEIPT_SCHEMA:
        raise ValueError(f"{label} receipt schema {receipt.get('schema')!r} != {RECEIPT_SCHEMA!r}")
    suites = receipt.get("suites")
    items = receipt.get("items")
    conditions = receipt.get("conditions")
    if not isinstance(suites, dict) or not suites:
        raise ValueError(f"{label} receipt must contain non-empty 'suites'")
    if not isinstance(items, list):
        raise ValueError(f"{label} receipt must contain 'items' list")
    _validate_conditions(conditions, label)

    by_suite: dict[str, list[dict[str, Any]]] = {suite: [] for suite in suites}
    seen_keys: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{label} receipt contains non-object item")
        suite = item.get("suite")
        item_id = item.get("item_id")
        status = item.get("status")
        passed = item.get("passed")
        content_source = item.get("content_source")
        if suite not in suites:
            raise ValueError(f"{label} receipt item references undeclared suite {suite!r}")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{label} receipt contains empty item_id in suite {suite!r}")
        if status not in NORMALIZED_STATUSES:
            raise ValueError(f"{label} receipt contains invalid status {status!r} for {suite}:{item_id}")
        if not isinstance(passed, bool) or passed != (status == "passed"):
            raise ValueError(f"{label} receipt has inconsistent passed/status for {suite}:{item_id}")
        if content_source not in CONTENT_SOURCES:
            raise ValueError(f"{label} receipt contains invalid content_source {content_source!r} for {suite}:{item_id}")
        key = (suite, item_id)
        if key in seen_keys:
            raise ValueError(f"{label} receipt contains duplicate item {suite}:{item_id}")
        seen_keys.add(key)
        by_suite[suite].append(item)

    for suite, meta in suites.items():
        if not isinstance(meta, dict):
            raise ValueError(f"{label} receipt suite metadata for {suite!r} must be an object")
        digest = meta.get("fixture_sha256")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"{label} receipt suite {suite!r} must provide a 64-hex lowercase fixture_sha256")
        expected_rows = meta.get("evaluated_rows")
        if expected_rows != len(by_suite[suite]):
            raise ValueError(
                f"{label} receipt suite {suite!r} evaluated_rows={expected_rows!r} != {len(by_suite[suite])}"
            )
    return receipt


def exact_mcnemar_two_sided_p(cand_only: int, base_only: int) -> float:
    """Exact two-sided binomial sign-test p-value on discordant paired counts."""
    if cand_only < 0 or base_only < 0:
        raise ValueError("Discordant counts must be non-negative")
    d = cand_only + base_only
    if d == 0:
        return 1.0
    k = min(cand_only, base_only)
    log_half_d = -d * math.log(2.0)
    log_fact_d = math.lgamma(d + 1)
    tail = 0.0
    for j in range(k + 1):
        log_prob = log_fact_d - math.lgamma(j + 1) - math.lgamma(d - j + 1) + log_half_d
        tail += math.exp(log_prob)
    return min(1.0, round(2.0 * tail, 12))


def _tango_z(n_total: int, base_only: int, cand_only: int, delta: float) -> float:
    """Tango (1998) asymptotic score statistic Z(delta) for paired difference p_cand - p_base = delta."""
    if delta <= -1.0:
        return math.inf
    if delta >= 1.0:
        return -math.inf
    # Constrained MLE for p10 = P(base=1, cand=0) under p01 - p10 = delta:
    # 2*N*p10^2 + [delta*(2*N + n10 - n01) - (n01 + n10)]*p10 - n10*delta*(1 - delta) = 0
    a = 2.0 * n_total
    b = delta * (2.0 * n_total + base_only - cand_only) - (cand_only + base_only)
    c = -base_only * delta * (1.0 - delta)
    disc = max(0.0, b * b - 4.0 * a * c)
    p10 = (-b + math.sqrt(disc)) / (2.0 * a)
    lo_bound = max(0.0, -delta)
    hi_bound = max(lo_bound, (1.0 - delta) / 2.0)
    p10 = min(max(p10, lo_bound), hi_bound)
    var_term = 2.0 * p10 + delta - delta * delta
    num = (cand_only - base_only) - n_total * delta
    if var_term <= 0.0:
        if num > 0.0:
            return math.inf
        if num < 0.0:
            return -math.inf
        return 0.0
    return num / math.sqrt(n_total * var_term)


def tango_paired_ci(
    both_pass: int,
    base_only: int,
    cand_only: int,
    both_fail: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided Tango (1998) paired score confidence interval for p_cand - p_base."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    n_total = both_pass + base_only + cand_only + both_fail
    if n_total <= 0:
        raise ValueError("Paired total must be positive")
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    d_hat = (cand_only - base_only) / n_total

    # Lower bound solves Z(delta_low) = +z on [-1, d_hat].
    if base_only == n_total:
        low = -1.0
    else:
        lo, hi = -1.0, d_hat
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _tango_z(n_total, base_only, cand_only, mid) > z:
                lo = mid
            else:
                hi = mid
        low = lo

    # Upper bound solves Z(delta_high) = -z on [d_hat, 1].
    if cand_only == n_total:
        high = 1.0
    else:
        lo, hi = d_hat, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _tango_z(n_total, base_only, cand_only, mid) < -z:
                hi = mid
            else:
                lo = mid
        high = hi

    return (round(max(-1.0, low), 6), round(min(1.0, high), 6))


def _summarize_pairs(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    confidence: float,
    margin: float | None,
    comparable: bool,
) -> dict[str, Any]:
    n_total = len(pairs)
    obs = {"both_pass": 0, "baseline_only": 0, "candidate_only": 0, "both_fail": 0}
    worst = {"both_pass": 0, "baseline_only": 0, "candidate_only": 0, "both_fail": 0}
    best = {"both_pass": 0, "baseline_only": 0, "candidate_only": 0, "both_fail": 0}

    unassessed = {
        "total": 0,
        "baseline_only": 0,
        "candidate_only": 0,
        "both": 0,
        "baseline_status_counts": {s: 0 for s in sorted(UNASSESSED_STATUSES)},
        "candidate_status_counts": {s: 0 for s in sorted(UNASSESSED_STATUSES)},
    }
    nonanswers = {
        "baseline": {s: 0 for s in sorted(NONANSWER_STATUSES)},
        "candidate": {s: 0 for s in sorted(NONANSWER_STATUSES)},
    }
    reasoning_fallbacks = {"baseline": 0, "candidate": 0}

    for base_item, cand_item in pairs:
        b_status = base_item["status"]
        c_status = cand_item["status"]
        if b_status in NONANSWER_STATUSES:
            nonanswers["baseline"][b_status] += 1
        if c_status in NONANSWER_STATUSES:
            nonanswers["candidate"][c_status] += 1
        if base_item["content_source"] == "reasoning_fallback":
            reasoning_fallbacks["baseline"] += 1
        if cand_item["content_source"] == "reasoning_fallback":
            reasoning_fallbacks["candidate"] += 1

        b_unassessed = b_status in UNASSESSED_STATUSES
        c_unassessed = c_status in UNASSESSED_STATUSES
        if b_unassessed:
            unassessed["baseline_status_counts"][b_status] += 1
        if c_unassessed:
            unassessed["candidate_status_counts"][c_status] += 1

        b_obs = None if b_unassessed else bool(base_item["passed"])
        c_obs = None if c_unassessed else bool(cand_item["passed"])

        if b_obs is not None and c_obs is not None:
            key = (
                "both_pass"
                if b_obs and c_obs
                else "baseline_only"
                if b_obs and not c_obs
                else "candidate_only"
                if not b_obs and c_obs
                else "both_fail"
            )
            obs[key] += 1
        else:
            unassessed["total"] += 1
            if b_unassessed and c_unassessed:
                unassessed["both"] += 1
            elif b_unassessed:
                unassessed["baseline_only"] += 1
            else:
                unassessed["candidate_only"] += 1

        # Conservative worst-case for candidate vs. baseline (Clause 5: no free wins from missing data).
        wb = True if b_obs is None else b_obs
        wc = False if c_obs is None else c_obs
        w_key = (
            "both_pass"
            if wb and wc
            else "baseline_only"
            if wb and not wc
            else "candidate_only"
            if not wb and wc
            else "both_fail"
        )
        worst[w_key] += 1

        # Diagnostic best-case bound for the identification interval.
        bb = False if b_obs is None else b_obs
        bc = True if c_obs is None else c_obs
        b_key = (
            "both_pass"
            if bb and bc
            else "baseline_only"
            if bb and not bc
            else "candidate_only"
            if not bb and bc
            else "both_fail"
        )
        best[b_key] += 1

    n_assessable = sum(obs.values())
    if n_assessable > 0:
        base_rate_obs = round((obs["both_pass"] + obs["baseline_only"]) / n_assessable, 6)
        cand_rate_obs = round((obs["both_pass"] + obs["candidate_only"]) / n_assessable, 6)
        delta_obs = round((obs["candidate_only"] - obs["baseline_only"]) / n_assessable, 6)
        ci_obs = list(
            tango_paired_ci(
                obs["both_pass"],
                obs["baseline_only"],
                obs["candidate_only"],
                obs["both_fail"],
                confidence=confidence,
            )
        )
        mcnemar_p = exact_mcnemar_two_sided_p(obs["candidate_only"], obs["baseline_only"])
    else:
        base_rate_obs = None
        cand_rate_obs = None
        delta_obs = None
        ci_obs = None
        mcnemar_p = None

    if n_total > 0:
        worst_delta = round((worst["candidate_only"] - worst["baseline_only"]) / n_total, 6)
        best_delta = round((best["candidate_only"] - best["baseline_only"]) / n_total, 6)
        worst_ci = list(
            tango_paired_ci(
                worst["both_pass"],
                worst["baseline_only"],
                worst["candidate_only"],
                worst["both_fail"],
                confidence=confidence,
            )
        )
    else:
        worst_delta = None
        best_delta = None
        worst_ci = None

    result: dict[str, Any] = {
        "total_items": n_total,
        "assessable_pairs": n_assessable,
        "unassessed": unassessed,
        "nonanswers": nonanswers,
        "reasoning_fallbacks": reasoning_fallbacks,
        "observed_counts": obs,
        "baseline_pass_rate_assessable": base_rate_obs,
        "candidate_pass_rate_assessable": cand_rate_obs,
        "delta_assessable": delta_obs,
        "tango_ci_assessable": ci_obs,
        "mcnemar_two_sided_p_assessable": mcnemar_p,
        "worst_case_counts": worst,
        "worst_case_delta": worst_delta,
        "best_case_delta": best_delta,
        "worst_case_tango_ci": worst_ci,
    }
    if margin is not None:
        result["noninferiority_margin"] = margin
        if not comparable:
            result["noninferiority_decision_status"] = "withheld_incomparable_conditions"
            result["noninferior_assessable"] = None
            result["noninferior_worst_case"] = None
        elif n_assessable == 0:
            result["noninferiority_decision_status"] = "withheld_no_assessable_pairs"
            result["noninferior_assessable"] = None
            result["noninferior_worst_case"] = None
        else:
            result["noninferiority_decision_status"] = "evaluated"
            result["noninferior_assessable"] = bool(ci_obs is not None and ci_obs[0] >= -margin)
            result["noninferior_worst_case"] = bool(worst_ci is not None and worst_ci[0] >= -margin)
    return result


def compare_receipts(
    baseline_receipt: dict[str, Any],
    candidate_receipt: dict[str, Any],
    *,
    confidence: float = 0.95,
    margin: float | None = None,
    suite_margin: float | None = None,
    suite_collapse_threshold: float | None = None,
    allow_condition_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify paired alignment between two sanitized receipt files and compute bounded regression."""
    if margin is not None and not (0.0 <= margin <= 1.0):
        raise ValueError(f"margin must be in [0, 1], got {margin!r}")
    eff_suite_margin = margin if suite_margin is None else suite_margin
    if eff_suite_margin is not None and not (0.0 <= eff_suite_margin <= 1.0):
        raise ValueError(f"suite_margin must be in [0, 1], got {eff_suite_margin!r}")
    eff_collapse = (
        DEFAULT_SUITE_COLLAPSE_THRESHOLD
        if (suite_collapse_threshold is None and margin is not None)
        else suite_collapse_threshold
    )
    if eff_collapse is not None and not (0.0 <= eff_collapse <= 1.0):
        raise ValueError(f"suite_collapse_threshold must be in [0, 1], got {eff_collapse!r}")

    base = _validate_receipt(baseline_receipt, "baseline")
    cand = _validate_receipt(candidate_receipt, "candidate")

    base_suites = list(base["suites"].keys())
    cand_suites = list(cand["suites"].keys())
    if set(base_suites) != set(cand_suites):
        raise ValueError(f"Suite mismatch: baseline={sorted(base_suites)} candidate={sorted(cand_suites)}")

    for suite in base_suites:
        b_meta = base["suites"][suite]
        c_meta = cand["suites"][suite]
        if b_meta.get("fixture_sha256") != c_meta.get("fixture_sha256"):
            raise ValueError(
                f"Fixture SHA-256 mismatch for {suite!r}: "
                f"baseline={b_meta.get('fixture_sha256')} candidate={c_meta.get('fixture_sha256')}"
            )
        if b_meta.get("evaluated_rows") != c_meta.get("evaluated_rows"):
            raise ValueError(
                f"Evaluated row count mismatch for {suite!r}: "
                f"baseline={b_meta.get('evaluated_rows')} candidate={c_meta.get('evaluated_rows')}"
            )

    condition_mismatches: dict[str, dict[str, Any]] = {}
    for key in COMPARABLE_CONDITION_KEYS:
        b_val = base["conditions"].get(key)
        c_val = cand["conditions"].get(key)
        if b_val != c_val:
            condition_mismatches[key] = {"baseline": b_val, "candidate": c_val}
    if condition_mismatches and not allow_condition_mismatch:
        raise ValueError(f"Comparable decoding condition mismatch: {sorted(condition_mismatches)}")

    conditions_comparable = not condition_mismatches

    base_by_suite: dict[str, list[dict[str, Any]]] = {suite: [] for suite in base_suites}
    cand_by_suite: dict[str, list[dict[str, Any]]] = {suite: [] for suite in base_suites}
    for item in base["items"]:
        base_by_suite[item["suite"]].append(item)
    for item in cand["items"]:
        cand_by_suite[item["suite"]].append(item)

    suite_reports: dict[str, dict[str, Any]] = {}
    all_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for suite in base_suites:
        b_items = sorted(base_by_suite[suite], key=lambda r: r["item_index"])
        c_items = sorted(cand_by_suite[suite], key=lambda r: r["item_index"])
        b_ids = [r["item_id"] for r in b_items]
        c_ids = [r["item_id"] for r in c_items]
        if b_ids != c_ids:
            raise ValueError(f"Ordered item_id mismatch in suite {suite!r}")
        pairs = list(zip(b_items, c_items, strict=True))
        suite_reports[suite] = {
            "fixture_sha256": base["suites"][suite]["fixture_sha256"],
            **_summarize_pairs(pairs, confidence=confidence, margin=eff_suite_margin, comparable=conditions_comparable),
        }
        all_pairs.extend(pairs)

    pooled = _summarize_pairs(all_pairs, confidence=confidence, margin=margin, comparable=conditions_comparable)

    def _mover_macro_ci(
        deltas: list[float],
        cis: list[list[float]],
    ) -> list[float]:
        k = len(deltas)
        mean_delta = sum(deltas) / k
        lower_sq = sum((d - ci[0]) ** 2 for d, ci in zip(deltas, cis, strict=True))
        upper_sq = sum((ci[1] - d) ** 2 for d, ci in zip(deltas, cis, strict=True))
        lo = max(-1.0, mean_delta - math.sqrt(lower_sq) / k)
        hi = min(1.0, mean_delta + math.sqrt(upper_sq) / k)
        return [round(lo, 6), round(hi, 6)]

    def _build_macro(target_suites: list[str], *, excluded_suites: list[str] | None = None) -> dict[str, Any]:
        sub_reports = [suite_reports[s] for s in target_suites]
        s_obs_deltas = [r["delta_assessable"] for r in sub_reports if r["delta_assessable"] is not None]
        s_obs_cis = [r["tango_ci_assessable"] for r in sub_reports if r["tango_ci_assessable"] is not None]
        s_worst_deltas = [r["worst_case_delta"] for r in sub_reports if r["worst_case_delta"] is not None]
        s_worst_cis = [r["worst_case_tango_ci"] for r in sub_reports if r["worst_case_tango_ci"] is not None]
        s_best_deltas = [r["best_case_delta"] for r in sub_reports if r["best_case_delta"] is not None]

        sub_assessable = bool(sub_reports) and len(s_obs_deltas) == len(sub_reports)
        sub_total = bool(sub_reports) and len(s_worst_deltas) == len(sub_reports)
        sub_ci_obs = _mover_macro_ci(s_obs_deltas, s_obs_cis) if sub_assessable else None
        sub_ci_worst = _mover_macro_ci(s_worst_deltas, s_worst_cis) if sub_total else None

        block: dict[str, Any] = {
            "suite_count": len(sub_reports),
            "suites": list(target_suites),
            "ci_method": "mover_tango_equal_suite",
            "delta_assessable": round(sum(s_obs_deltas) / len(s_obs_deltas), 6) if sub_assessable else None,
            "mover_tango_ci_assessable": sub_ci_obs,
            "worst_case_delta": round(sum(s_worst_deltas) / len(s_worst_deltas), 6) if sub_total else None,
            "best_case_delta": (
                round(sum(s_best_deltas) / len(s_best_deltas), 6)
                if sub_reports and len(s_best_deltas) == len(sub_reports)
                else None
            ),
            "worst_case_mover_tango_ci": sub_ci_worst,
        }
        if excluded_suites is not None:
            block["excluded_suites"] = list(excluded_suites)
        if margin is not None:
            block["noninferiority_margin"] = margin
            if not conditions_comparable:
                block["noninferiority_decision_status"] = "withheld_incomparable_conditions"
                block["noninferior_assessable"] = None
                block["noninferior_worst_case"] = None
            elif not sub_reports:
                block["noninferiority_decision_status"] = "withheld_no_public_suites"
                block["noninferior_assessable"] = None
                block["noninferior_worst_case"] = None
            elif not sub_assessable:
                block["noninferiority_decision_status"] = "withheld_no_assessable_pairs"
                block["noninferior_assessable"] = None
                block["noninferior_worst_case"] = None
            else:
                block["noninferiority_decision_status"] = "evaluated"
                block["noninferior_assessable"] = bool(sub_ci_obs is not None and sub_ci_obs[0] >= -margin)
                block["noninferior_worst_case"] = bool(sub_ci_worst is not None and sub_ci_worst[0] >= -margin)
        return block

    macro = _build_macro(base_suites)
    public_suites = [s for s in base_suites if s not in PRIVATE_SYNTHETIC_SUITES]
    excluded_private = [s for s in base_suites if s in PRIVATE_SYNTHETIC_SUITES]
    public_macro = _build_macro(public_suites, excluded_suites=excluded_private)
    public_macro["same_as_primary"] = public_suites == base_suites

    all_suites_assessable = bool(suite_reports) and all(
        r["delta_assessable"] is not None for r in suite_reports.values()
    )

    coverage = locked_fixture_coverage(suite_reports)
    report: dict[str, Any] = {
        "schema": COMPARE_SCHEMA,
        "confidence": confidence,
        "baseline_requested_model": base.get("requested_model", ""),
        "baseline_observed_model_ids": base.get("observed_model_ids", []),
        "candidate_requested_model": cand.get("requested_model", ""),
        "candidate_observed_model_ids": cand.get("observed_model_ids", []),
        "conditions_comparable": not condition_mismatches,
        "condition_mismatches": condition_mismatches,
        "concurrency": {
            "baseline": base["conditions"].get("concurrency"),
            "candidate": cand["conditions"].get("concurrency"),
        },
        "pooled": pooled,
        "macro_average": macro,
        "public_origin_macro_average": public_macro,
        "suites": suite_reports,
        "fixture_coverage": coverage,
    }

    anticollapse: dict[str, Any] | None = None
    if eff_collapse is not None:
        worst_candidates = [
            (s, r["worst_case_delta"])
            for s, r in suite_reports.items()
            if r["worst_case_delta"] is not None
        ]
        worst_suite_entry = (
            {"suite": min(worst_candidates, key=lambda pair: pair[1])[0], "worst_case_delta": min(worst_candidates, key=lambda pair: pair[1])[1]}
            if worst_candidates
            else None
        )
        if not conditions_comparable:
            anticollapse = {
                "threshold": eff_collapse,
                "certifies_per_suite_noninferiority": False,
                "decision_status": "withheld_incomparable_conditions",
                "passed_worst_case": None,
                "breached_suites": [],
                "worst_suite": worst_suite_entry,
            }
        elif not all_suites_assessable:
            anticollapse = {
                "threshold": eff_collapse,
                "certifies_per_suite_noninferiority": False,
                "decision_status": "withheld_no_assessable_pairs",
                "passed_worst_case": None,
                "breached_suites": [],
                "worst_suite": worst_suite_entry,
            }
        else:
            breached = sorted(
                s
                for s, r in suite_reports.items()
                if r["worst_case_delta"] is None or r["worst_case_delta"] < -eff_collapse - 1e-12
            )
            anticollapse = {
                "threshold": eff_collapse,
                "certifies_per_suite_noninferiority": False,
                "decision_status": "evaluated",
                "passed_worst_case": len(breached) == 0,
                "breached_suites": breached,
                "worst_suite": worst_suite_entry,
            }
        report["per_suite_anticollapse_diagnostic"] = anticollapse

    if margin is not None:
        report["noninferiority_margin"] = margin
        report["suite_noninferiority_margin"] = eff_suite_margin
        gate_hold = None
        hold_reasons: list[str] = []
        if not conditions_comparable:
            gate_hold = "withheld_incomparable_conditions"
            hold_reasons.append("incomparable_conditions")
        elif any(r["noninferior_worst_case"] is None for r in suite_reports.values()):
            gate_hold = "withheld_no_assessable_pairs"
            hold_reasons.append("no_assessable_pairs")

        report["noninferiority_decision_status"] = gate_hold or "evaluated"
        report["all_suites_noninferior_worst_case"] = (
            None if gate_hold else all(r["noninferior_worst_case"] for r in suite_reports.values())
        )

        # Descriptive comparisons remain available even if the locked claim is withheld.
        missing_suites = coverage["missing_suites"]
        unexpected_suites = coverage["unexpected_suites"]
        if missing_suites or unexpected_suites:
            gate_hold = gate_hold or "withheld_noncanonical_suite_roster"
            hold_reasons.append("noncanonical_suite_roster")
            hold_reasons.extend(f"missing_canonical_suite:{suite}" for suite in missing_suites)
            hold_reasons.extend(f"unexpected_suite:{suite}" for suite in unexpected_suites)
        elif coverage["status"] != "complete_locked":
            gate_hold = gate_hold or "withheld_incomplete_locked_fixture_coverage"
            hold_reasons.append(coverage["status"])

        if gate_hold:
            report["retention_gate"] = {
                "primary_margin": margin,
                "suite_collapse_threshold": eff_collapse,
                "six_suite_primary_passed": None,
                "public_origin_sensitivity_passed": None,
                "per_suite_anticollapse_passed": None,
                "certifies_per_suite_noninferiority": False,
                "public_general_claim_status": gate_hold,
                "retention_recommendation": gate_hold,
                "hold_reasons": hold_reasons,
            }
        else:
            primary_ok = bool(macro["noninferior_worst_case"])
            public_has_suites = public_macro["suite_count"] > 0
            public_ok = bool(public_macro["noninferior_worst_case"]) if public_has_suites else False
            collapse_ok = True if anticollapse is None else bool(anticollapse["passed_worst_case"])

            if not primary_ok:
                hold_reasons.append("primary_missed_margin")
            if not collapse_ok:
                hold_reasons.append("suite_anticollapse_triggered")
            if not public_has_suites:
                hold_reasons.append("no_public_origin_suites")
            elif not public_ok:
                hold_reasons.append("public_sensitivity_missed")

            if not primary_ok:
                rec = "hold_primary_missed_margin"
                pub_status = (
                    "withheld_no_public_suites"
                    if not public_has_suites
                    else "withheld_public_sensitivity_missed"
                    if not public_ok
                    else "withheld_primary_missed_margin"
                )
            elif not collapse_ok:
                rec = "hold_suite_anticollapse_triggered"
                pub_status = (
                    "withheld_no_public_suites"
                    if not public_has_suites
                    else "withheld_public_sensitivity_missed"
                    if not public_ok
                    else "withheld_suite_anticollapse_triggered"
                )
            elif not public_has_suites:
                rec = "bounded_six_suite_only_public_claim_withheld"
                pub_status = "withheld_no_public_suites"
            elif not public_ok:
                rec = "bounded_six_suite_only_public_claim_withheld"
                pub_status = "withheld_public_sensitivity_missed"
            else:
                rec = "bounded_retention_corroborated"
                pub_status = "corroborated"

            report["retention_gate"] = {
                "primary_margin": margin,
                "suite_collapse_threshold": eff_collapse,
                "six_suite_primary_passed": primary_ok,
                "public_origin_sensitivity_passed": public_macro["noninferior_worst_case"],
                "per_suite_anticollapse_passed": None if anticollapse is None else anticollapse["passed_worst_case"],
                "certifies_per_suite_noninferiority": False,
                "public_general_claim_status": pub_status,
                "retention_recommendation": rec,
                "hold_reasons": hold_reasons,
            }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline sanitized item receipt JSON.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate sanitized item receipt JSON.")
    parser.add_argument("--confidence", type=float, default=0.95, help="Two-sided Tango score CI level.")
    parser.add_argument(
        "--margin",
        type=float,
        default=None,
        help="Optional primary macro noninferiority margin in proportion units (e.g. 0.025 for 2.5 percentage points).",
    )
    parser.add_argument(
        "--suite_margin",
        type=float,
        default=None,
        help="Optional per-suite noninferiority margin (defaults to --margin if omitted).",
    )
    parser.add_argument(
        "--suite_collapse_threshold",
        type=float,
        default=None,
        help="Optional per-suite worst-case point-drop diagnostic pause threshold (default 0.05 when --margin is set).",
    )
    parser.add_argument(
        "--allow_condition_mismatch",
        action="store_true",
        help="Allow comparison across differing decoding conditions while flagging them in output.",
    )
    parser.add_argument("--output_json", type=Path, default=None, help="Optional output path for comparison JSON.")
    args = parser.parse_args(argv)

    base_receipt = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand_receipt = json.loads(args.candidate.read_text(encoding="utf-8"))
    report = compare_receipts(
        base_receipt,
        cand_receipt,
        confidence=args.confidence,
        margin=args.margin,
        suite_margin=args.suite_margin,
        suite_collapse_threshold=args.suite_collapse_threshold,
        allow_condition_mismatch=args.allow_condition_mismatch,
    )
    if args.output_json is not None:
        _atomic_write_json(args.output_json, report)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
