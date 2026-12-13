"""Calibration and unit tests for the offline general-capability retention margin planner."""

from __future__ import annotations

import json
import math
from pathlib import Path

from piguard.cli import compare_general_receipts as cgr
from piguard.cli import plan_general_retention as planner


def _bruteforce_single_suite_power(
    n: int,
    p_discord: float,
    true_delta: float,
    margin: float,
    confidence: float = 0.95,
) -> float:
    """Direct O(n^2) trinomial enumeration against compare_general_receipts.tango_paired_ci."""
    p01 = (p_discord + true_delta) / 2.0
    p10 = (p_discord - true_delta) / 2.0
    p_tie = 1.0 - p_discord
    log_fact_n = math.lgamma(n + 1)
    total = 0.0
    for l_cnt in range(n + 1):
        for w_cnt in range(n - l_cnt + 1):
            t_cnt = n - l_cnt - w_cnt
            if (l_cnt > 0 and p10 <= 0.0) or (w_cnt > 0 and p01 <= 0.0) or (t_cnt > 0 and p_tie <= 0.0):
                continue
            log_p = log_fact_n - math.lgamma(l_cnt + 1) - math.lgamma(w_cnt + 1) - math.lgamma(t_cnt + 1)
            if l_cnt:
                log_p += l_cnt * math.log(p10)
            if w_cnt:
                log_p += w_cnt * math.log(p01)
            if t_cnt:
                log_p += t_cnt * math.log(p_tie)
            lo, _ = cgr.tango_paired_ci(t_cnt, l_cnt, w_cnt, 0, confidence=confidence)
            if lo >= -margin:
                total += math.exp(log_p)
    return round(total, 6)


def test_exact_single_suite_power_matches_exhaustive_trinomial_enumeration() -> None:
    for n, pd, delta, margin in (
        (12, 0.25, 0.0, 0.20),
        (16, 0.20, -0.05, 0.15),
        (20, 0.10, 0.0, 0.10),
        (20, 0.15, -0.15, 0.15),
    ):
        exact = planner.exact_single_suite_power(n, pd, delta, margin)
        brute = _bruteforce_single_suite_power(n, pd, delta, margin)
        assert abs(exact - brute) <= 1e-6, (n, pd, delta, margin, exact, brute)


def test_zero_discordance_floor_and_impossible_small_suite_margins() -> None:
    # Matches Codex 011 verified all-pass six-suite MOVER-Tango interval: ±0.81 pp (±0.008069).
    hw6 = planner.mover_macro_zero_bias_half_width(
        planner.LOCKED_SUITES, {s: 0.0 for s in planner.LOCKED_SUITES}
    )
    assert abs(hw6 - 0.008069) <= 2e-6

    # On tool_use_100 (N=100), zero-discordance Tango lower bound is -3.70 pp, so 2pp and 3pp have 0% power.
    assert planner.exact_suite_zero_bias_half_width(100, 0.0) == 0.036993
    assert planner.exact_single_suite_power(100, 0.0, 0.0, 0.020) == 0.0
    assert planner.exact_single_suite_power(100, 0.0, 0.0, 0.030) == 0.0
    assert planner.exact_single_suite_power(100, 0.0, 0.0, 0.040) == 1.0


def test_monte_carlo_single_suite_matches_exact_analytic_power() -> None:
    exact = planner.exact_single_suite_power(164, 0.06, 0.0, 0.050)
    sim = planner.simulate_macro_mover_power(
        {"humaneval": 164},
        {"humaneval": 0.06},
        {"humaneval": 0.0},
        [0.050],
        draws=8000,
        seed=12345,
    )
    entry = sim["margins"]["0.0500"]
    lo, hi = entry["clear_prob_mc_95_ci"]
    assert lo - 0.01 <= exact <= hi + 0.01, (exact, entry)


def test_cli_is_deterministic_and_reports_calibrated_plan(tmp_path: Path) -> None:
    out1 = tmp_path / "plan1.json"
    out2 = tmp_path / "plan2.json"
    assert planner.main(["--draws", "400", "--seed", "77", "--output-json", str(out1)]) == 0
    assert planner.main(["--draws", "400", "--seed", "77", "--output-json", str(out2)]) == 0
    raw1 = out1.read_text(encoding="utf-8")
    assert raw1 == out2.read_text(encoding="utf-8")

    payload = json.loads(raw1)
    assert payload["schema"] == planner.PLAN_SCHEMA
    assert payload["total_items_6_suites"] == 2566
    assert payload["total_items_5_public_suites"] == 2466
    # Single missing item on tool_use_100 shifts worst-case suite rate by -1.0 pp and macro-6 by -0.167 pp.
    assert payload["clause5_single_missing_item_worst_case_erosion"]["tool_use_100"]["one_missing_item_suite_shift_pp"] == -1.0
    assert payload["clause5_single_missing_item_worst_case_erosion"]["tool_use_100"]["one_missing_item_macro6_shift_pp"] == -0.167

    # Directional-gain controls on N=100 verify exact boundary between (0,1) and (0,2).
    controls = {(r["base_only"], r["cand_only"]): r for r in payload["n100_directional_gain_controls"]}
    assert controls[(0, 0)]["tango_95_ci_pp"][0] == -3.6993
    assert controls[(0, 0)]["clears_margin"] is False
    assert controls[(0, 1)]["tango_95_ci_pp"][0] == -2.7363
    assert controls[(0, 1)]["clears_margin"] is False
    assert controls[(0, 2)]["tango_95_ci_pp"][0] == -1.7733
    assert controls[(0, 2)]["clears_margin"] is True

    # Joint 3-gate hierarchy is monotone: all_three <= primary_plus_anticollapse <= primary_6_suite.
    for prof_res in payload["joint_three_gate_at_2_5pp_and_5pp_diag"].values():
        p1 = prof_res["primary_6_suite"]["prob"]
        p2 = prof_res["primary_plus_anticollapse"]["prob"]
        p3 = prof_res["all_three_corroborated"]["prob"]
        assert 0.0 <= p3 <= p2 <= p1 <= 1.0

