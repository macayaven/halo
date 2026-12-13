"""Offline noninferiority margin, CI-width, and power planner for the fixed 6-suite general benchmark.

Uses the exact paired Tango (1998) score interval and equal-suite MOVER-Tango macro interval from
``piguard.cli.compare_general_receipts`` so planning calculations match the decision gate verbatim.
Pure Python stdlib (no external packages). No model outputs are read; all profiles are declared
planning assumptions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from piguard.cli.compare_general_receipts import _tango_z, tango_paired_ci

PLAN_SCHEMA = "piguard-general-retention-margin-plan-v1"

# Locked 6-suite general capability benchmark denominators (total = 2,566 items).
LOCKED_SUITES: dict[str, int] = {
    "humaneval": 164,
    "mbpp_sanitized": 257,
    "gsm8k": 1319,
    "mmlu_400": 400,
    "ifeval_det": 326,
    "tool_use_100": 100,
}

# Five public-origin suites (excluding private synthetic tool_use_100; total = 2,466 items).
PUBLIC_ORIGIN_SUITES: dict[str, int] = {
    suite: n for suite, n in LOCKED_SUITES.items() if suite != "tool_use_100"
}

# Declared domain-heterogeneous discordance planning profiles (P(base != cand) per suite).
# Grounded in expected ceiling vs non-ceiling suite variance, not tuned to any candidate outcome.
HETEROGENEOUS_PROFILES: dict[str, dict[str, float]] = {
    "low_discordance": {
        "humaneval": 0.03,
        "mbpp_sanitized": 0.03,
        "gsm8k": 0.02,
        "mmlu_400": 0.06,
        "ifeval_det": 0.08,
        "tool_use_100": 0.02,
    },
    "moderate_discordance": {
        "humaneval": 0.05,
        "mbpp_sanitized": 0.05,
        "gsm8k": 0.04,
        "mmlu_400": 0.10,
        "ifeval_det": 0.12,
        "tool_use_100": 0.02,
    },
    "high_discordance": {
        "humaneval": 0.08,
        "mbpp_sanitized": 0.08,
        "gsm8k": 0.06,
        "mmlu_400": 0.14,
        "ifeval_det": 0.18,
        "tool_use_100": 0.04,
    },
}


def wilson_ci(successes: int, trials: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Wilson interval for a Monte Carlo proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    z2 = z * z
    p = successes / trials
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def _binom_pmf_array(n: int, p: float) -> list[float]:
    """Exact Binomial(n, p) PMF using log-gamma stability."""
    if p <= 0.0:
        return [1.0] + [0.0] * n
    if p >= 1.0:
        return [0.0] * n + [1.0]
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    log_fact_n = math.lgamma(n + 1)
    return [
        math.exp(log_fact_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q)
        for k in range(n + 1)
    ]


def _binom_upper_tail(d: int, q: float, k_min: int) -> float:
    """Exact P(Binomial(d, q) >= k_min)."""
    if k_min <= 0:
        return 1.0
    if k_min > d:
        return 0.0
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    log_q = math.log(q)
    log_1mq = math.log(1.0 - q)
    log_fact_d = math.lgamma(d + 1)
    total = 0.0
    for k in range(k_min, d + 1):
        total += math.exp(log_fact_d - math.lgamma(k + 1) - math.lgamma(d - k + 1) + k * log_q + (d - k) * log_1mq)
    return min(1.0, total)


def _clears_tango_margin(n: int, base_only: int, cand_only: int, margin: float, confidence: float) -> bool:
    """Exact match to compare_general_receipts noninferiority rule: tango_ci_low >= -margin."""
    lo, _ = tango_paired_ci(n - base_only - cand_only, base_only, cand_only, 0, confidence=confidence)
    return lo >= -margin


def exact_single_suite_power(
    n: int,
    p_discord: float,
    true_delta: float,
    margin: float,
    *,
    confidence: float = 0.95,
) -> float:
    """Exact probability that a single paired suite of size n clears Tango lower bound >= -margin.

    Parameterized by discordance probability ``p_discord = p01 + p10`` and true paired difference
    ``true_delta = p01 - p10`` (so ``p01 = (p_discord + true_delta) / 2``, ``p10 = (p_discord - true_delta) / 2``).
    Zero Monte Carlo error.
    """
    if not (0.0 <= p_discord <= 1.0):
        raise ValueError(f"p_discord must be in [0, 1], got {p_discord!r}")
    if abs(true_delta) > p_discord + 1e-12:
        raise ValueError(f"|true_delta|={abs(true_delta)} cannot exceed p_discord={p_discord}")
    if p_discord == 0.0:
        return 1.0 if _clears_tango_margin(n, 0, 0, margin, confidence) else 0.0

    q = min(1.0, max(0.0, (p_discord + true_delta) / (2.0 * p_discord)))
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    pmf_d = _binom_pmf_array(n, p_discord)

    power = 0.0
    for d, prob_d in enumerate(pmf_d):
        if prob_d < 1e-15:
            continue
        # Fast monotone binary search for minimum W in [0..d] clearing lower bound >= -margin.
        # Use _tango_z(-margin) >= z for bracket, then verify against exact rounded tango_paired_ci.
        if not _clears_tango_margin(n, 0, d, margin, confidence):
            continue
        if _clears_tango_margin(n, d, 0, margin, confidence):
            power += prob_d
            continue
        lo, hi = 0, d
        while lo < hi:
            mid = (lo + hi) // 2
            # Quick necessary/sufficient score check before exact rounded check near boundary.
            d_hat = (2 * mid - d) / n
            z_val = _tango_z(n, d - mid, mid, -margin) if d_hat >= -margin else -math.inf
            if z_val > z + 1e-5:
                hi = mid
            elif z_val < z - 1e-5:
                lo = mid + 1
            else:
                if _clears_tango_margin(n, d - mid, mid, margin, confidence):
                    hi = mid
                else:
                    lo = mid + 1
        # Exact boundary polish (+/- 1) against rounded tango_paired_ci.
        w_star = lo
        while w_star > 0 and _clears_tango_margin(n, d - (w_star - 1), w_star - 1, margin, confidence):
            w_star -= 1
        while w_star <= d and not _clears_tango_margin(n, d - w_star, w_star, margin, confidence):
            w_star += 1
        power += prob_d * _binom_upper_tail(d, q, w_star)
    return round(min(1.0, max(0.0, power)), 6)


def exact_suite_zero_bias_half_width(n: int, p_discord: float, *, confidence: float = 0.95) -> float:
    """Two-sided Tango half-width at zero observed difference (cand_only == base_only == round(n*p_d/2))."""
    k = round(n * p_discord / 2.0)
    k = min(k, n // 2)
    lo, hi = tango_paired_ci(n - 2 * k, k, k, 0, confidence=confidence)
    return round(max(-lo, hi), 6)


def mover_macro_zero_bias_half_width(
    suites: dict[str, int],
    discord_by_suite: dict[str, float],
    *,
    confidence: float = 0.95,
) -> float:
    """Equal-suite MOVER-Tango half-width at zero observed difference on every suite."""
    k_suites = len(suites)
    sq_sum = 0.0
    for suite, n in suites.items():
        hw = exact_suite_zero_bias_half_width(n, discord_by_suite[suite], confidence=confidence)
        sq_sum += hw * hw
    return round(math.sqrt(sq_sum) / k_suites, 6)


def _sample_binomial(rng: random.Random, n: int, p: float) -> int:
    """Pure-stdlib exact binomial sampler using cached inverse-CDF table via binary search."""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    # Only used with a tiny set of (n, p) pairs; delegate to cached CDF helper.
    return _CACHED_BINOM.sample(rng, n, p)


class _BinomialTableCache:
    def __init__(self) -> None:
        self._cdfs: dict[tuple[int, float], tuple[int, list[float]]] = {}

    def sample(self, rng: random.Random, n: int, p: float) -> int:
        key = (n, round(p, 12))
        entry = self._cdfs.get(key)
        if entry is None:
            pmf = _binom_pmf_array(n, p)
            # Trim negligible tails (< 1e-15) for fast binary search.
            start = 0
            while start < n and pmf[start] < 1e-15:
                start += 1
            end = n
            while end > start and pmf[end] < 1e-15:
                end -= 1
            cdf: list[float] = []
            acc = 0.0
            for idx in range(start, end + 1):
                acc += pmf[idx]
                cdf.append(acc)
            cdf[-1] = 1.0
            entry = (start, cdf)
            self._cdfs[key] = entry
        start, cdf = entry
        u = rng.random()
        lo, hi = 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return start + lo


_CACHED_BINOM = _BinomialTableCache()


def _tango_lower_cached(
    cache: dict[tuple[int, int, int, float], float],
    n: int,
    base_only: int,
    cand_only: int,
    confidence: float,
) -> float:
    key = (n, base_only, cand_only, confidence)
    val = cache.get(key)
    if val is None:
        val, _ = tango_paired_ci(n - base_only - cand_only, base_only, cand_only, 0, confidence=confidence)
        cache[key] = val
    return val


def simulate_macro_mover_power(
    suites: dict[str, int],
    discord_by_suite: dict[str, float],
    delta_by_suite: dict[str, float],
    margins: list[float],
    *,
    confidence: float = 0.95,
    draws: int = 20000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Monte Carlo power and empirical half-width for equal-suite MOVER-Tango across margins."""
    rng = random.Random(seed)
    suite_names = list(suites.keys())
    k_suites = len(suite_names)
    tango_cache: dict[tuple[int, int, int, float], float] = {}

    # Precompute conditional win probability q_s = P(cand_only | discordant) for each suite.
    params: list[tuple[str, int, float, float]] = []
    for name in suite_names:
        n = suites[name]
        pd = discord_by_suite[name]
        delta = delta_by_suite[name]
        if abs(delta) > pd + 1e-12:
            raise ValueError(f"Suite {name}: |delta|={abs(delta)} exceeds discordance {pd}")
        q = 0.5 if pd == 0.0 else min(1.0, max(0.0, (pd + delta) / (2.0 * pd)))
        params.append((name, n, pd, q))

    clears = {m: 0 for m in margins}
    half_widths: list[float] = []
    lower_bounds: list[float] = []

    for _ in range(draws):
        delta_sum = 0.0
        lower_sq_sum = 0.0
        for _name, n, pd, q in params:
            d_cnt = _sample_binomial(rng, n, pd)
            w_cnt = _sample_binomial(rng, d_cnt, q) if d_cnt > 0 else 0
            l_cnt = d_cnt - w_cnt
            d_hat = (w_cnt - l_cnt) / n
            lo = _tango_lower_cached(tango_cache, n, l_cnt, w_cnt, confidence)
            delta_sum += d_hat
            diff_lo = d_hat - lo
            lower_sq_sum += diff_lo * diff_lo
        macro_delta = delta_sum / k_suites
        macro_hw = math.sqrt(lower_sq_sum) / k_suites
        macro_lo = round(max(-1.0, macro_delta - macro_hw), 6)
        half_widths.append(macro_hw)
        lower_bounds.append(macro_lo)
        for m in margins:
            if macro_lo >= -m:
                clears[m] += 1

    half_widths.sort()
    lower_bounds.sort()
    mid = draws // 2
    p95 = min(draws - 1, int(0.95 * draws))
    p05 = max(0, int(0.05 * draws))

    margin_results = {}
    for m in margins:
        lo_mc, hi_mc = wilson_ci(clears[m], draws)
        margin_results[f"{m:.4f}"] = {
            "margin": m,
            "margin_pp": round(m * 100.0, 2),
            "clear_prob": round(clears[m] / draws, 6),
            "clear_prob_mc_95_ci": [lo_mc, hi_mc],
        }

    return {
        "draws": draws,
        "seed": seed,
        "true_macro_delta": round(sum(delta_by_suite[s] for s in suite_names) / k_suites, 6),
        "median_lower_half_width": round(half_widths[mid], 6),
        "p95_lower_half_width": round(half_widths[p95], 6),
        "p05_macro_lower_bound": round(lower_bounds[p05], 6),
        "median_macro_lower_bound": round(lower_bounds[mid], 6),
        "margins": margin_results,
    }


def min_n_for_single_suite_power(
    p_discord: float,
    margin: float,
    *,
    true_delta: float = 0.0,
    target_power: float = 0.80,
    confidence: float = 0.95,
    max_n: int = 5000,
) -> int | None:
    """Find minimal sample size n achieving exact Tango noninferiority power >= target_power."""
    # Coarse geometric scan then binary search.
    step = 20
    hi = step
    while hi <= max_n and exact_single_suite_power(hi, p_discord, true_delta, margin, confidence=confidence) < target_power:
        hi = min(max_n, hi * 2) if hi < max_n else max_n + 1
    if hi > max_n:
        return None
    lo = max(10, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_single_suite_power(mid, p_discord, true_delta, margin, confidence=confidence) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def simulate_joint_three_gate_power(
    discord_by_suite: dict[str, float],
    delta_by_suite: dict[str, float],
    *,
    margin: float = 0.025,
    suite_collapse_threshold: float = 0.05,
    confidence: float = 0.95,
    draws: int = 20000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Jointly evaluate the 6-suite primary gate, -5pp per-suite diagnostic, and 5-public-suite sensitivity."""
    rng = random.Random(seed)
    suite_names = list(LOCKED_SUITES.keys())
    public_idx = [i for i, name in enumerate(suite_names) if name in PUBLIC_ORIGIN_SUITES]
    tango_cache: dict[tuple[int, int, int, float], float] = {}

    params: list[tuple[str, int, float, float]] = []
    for name in suite_names:
        n = LOCKED_SUITES[name]
        pd = discord_by_suite[name]
        delta = delta_by_suite[name]
        if abs(delta) > pd + 1e-12:
            raise ValueError(f"Suite {name}: |delta|={abs(delta)} exceeds discordance {pd}")
        q = 0.5 if pd == 0.0 else min(1.0, max(0.0, (pd + delta) / (2.0 * pd)))
        params.append((name, n, pd, q))

    c_primary = 0
    c_primary_diag = 0
    c_all_three = 0
    c_public_diverge = 0

    for _ in range(draws):
        d_hats: list[float] = []
        diff_los: list[float] = []
        diag_ok = True
        for _name, n, pd, q in params:
            d_cnt = _sample_binomial(rng, n, pd)
            w_cnt = _sample_binomial(rng, d_cnt, q) if d_cnt > 0 else 0
            l_cnt = d_cnt - w_cnt
            d_hat = (w_cnt - l_cnt) / n
            if d_hat < -suite_collapse_threshold - 1e-12:
                diag_ok = False
            lo = _tango_lower_cached(tango_cache, n, l_cnt, w_cnt, confidence)
            d_hats.append(d_hat)
            diff_los.append(d_hat - lo)

        macro6_delta = sum(d_hats) / 6.0
        macro6_lo = round(max(-1.0, macro6_delta - math.sqrt(sum(x * x for x in diff_los)) / 6.0), 6)
        pub_delta = sum(d_hats[i] for i in public_idx) / len(public_idx)
        pub_lo = round(
            max(-1.0, pub_delta - math.sqrt(sum(diff_los[i] * diff_los[i] for i in public_idx)) / len(public_idx)),
            6,
        )

        primary_ok = macro6_lo >= -margin
        public_ok = pub_lo >= -margin
        if primary_ok:
            c_primary += 1
            if diag_ok:
                c_primary_diag += 1
                if public_ok:
                    c_all_three += 1
                else:
                    c_public_diverge += 1

    def _entry(count: int) -> dict[str, Any]:
        lo, hi = wilson_ci(count, draws)
        return {"prob": round(count / draws, 6), "mc_95_ci": [lo, hi]}

    return {
        "draws": draws,
        "seed": seed,
        "margin": margin,
        "suite_collapse_threshold": suite_collapse_threshold,
        "primary_6_suite": _entry(c_primary),
        "primary_plus_anticollapse": _entry(c_primary_diag),
        "all_three_corroborated": _entry(c_all_three),
        "six_suite_only_public_withheld": _entry(c_public_diverge),
    }


def n100_directional_gain_controls(*, margin: float = 0.025, confidence: float = 0.95) -> list[dict[str, Any]]:
    """Exact N=100 Tango 95% CIs showing zero-flip impossibility vs directional-gain clearing."""
    rows: list[dict[str, Any]] = []
    for base_only, cand_only in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 3), (1, 4)):
        lo, hi = tango_paired_ci(100 - base_only - cand_only, base_only, cand_only, 0, confidence=confidence)
        rows.append(
            {
                "n": 100,
                "base_only": base_only,
                "cand_only": cand_only,
                "delta_pp": round(cand_only - base_only, 2),
                "tango_95_ci_pp": [round(lo * 100.0, 4), round(hi * 100.0, 4)],
                "clears_margin": bool(lo >= -margin),
            }
        )
    return rows


def build_plan_report(*, draws: int = 20000, seed: int = 20261207, confidence: float = 0.95) -> dict[str, Any]:
    """Compute the full offline general-retention margin, width, power, and calibration tables."""
    macro_margins = [0.010, 0.015, 0.020, 0.025, 0.030]
    suite_margins = [0.020, 0.030, 0.050, 0.075, 0.100]
    bonf_confidence = 1.0 - (1.0 - confidence) / len(LOCKED_SUITES)  # 0.991667 -> one-sided 0.025/6 per suite

    # 1. Zero-discordance mathematical floor per suite and equal-suite macro.
    zero_discord_floor = {
        "suites": {
            s: {
                "n": n,
                "tango_95_half_width_pp": round(exact_suite_zero_bias_half_width(n, 0.0, confidence=confidence) * 100.0, 2),
                "tango_bonf6_95_half_width_pp": round(
                    exact_suite_zero_bias_half_width(n, 0.0, confidence=bonf_confidence) * 100.0, 2
                ),
            }
            for s, n in LOCKED_SUITES.items()
        },
        "macro_6_suites_mover_95_half_width_pp": round(
            mover_macro_zero_bias_half_width(LOCKED_SUITES, {s: 0.0 for s in LOCKED_SUITES}, confidence=confidence) * 100.0, 2
        ),
        "macro_5_public_suites_mover_95_half_width_pp": round(
            mover_macro_zero_bias_half_width(PUBLIC_ORIGIN_SUITES, {s: 0.0 for s in PUBLIC_ORIGIN_SUITES}, confidence=confidence)
            * 100.0,
            2,
        ),
    }

    # 2. Exact single-suite and simultaneous 6-suite power across heterogeneous profiles (true_delta = 0).
    per_suite_tables: dict[str, Any] = {}
    for prof_name, pd_map in HETEROGENEOUS_PROFILES.items():
        nominal_rows: dict[str, Any] = {}
        bonf_rows: dict[str, Any] = {}
        for m in suite_margins:
            m_key = f"{m * 100:.1f}pp"
            nom_by_s = {
                s: exact_single_suite_power(n, pd_map[s], 0.0, m, confidence=confidence)
                for s, n in LOCKED_SUITES.items()
            }
            bonf_by_s = {
                s: exact_single_suite_power(n, pd_map[s], 0.0, m, confidence=bonf_confidence)
                for s, n in LOCKED_SUITES.items()
            }
            joint_nom = 1.0
            joint_bonf = 1.0
            for s in LOCKED_SUITES:
                joint_nom *= nom_by_s[s]
                joint_bonf *= bonf_by_s[s]
            nominal_rows[m_key] = {"by_suite": nom_by_s, "all_6_simultaneous": round(joint_nom, 6)}
            bonf_rows[m_key] = {"by_suite": bonf_by_s, "all_6_simultaneous": round(joint_bonf, 6)}
        per_suite_tables[prof_name] = {
            "discordance_by_suite": pd_map,
            "zero_bias_half_width_pp": {
                s: round(exact_suite_zero_bias_half_width(n, pd_map[s], confidence=confidence) * 100.0, 2)
                for s, n in LOCKED_SUITES.items()
            },
            "nominal_95_per_suite": nominal_rows,
            "bonferroni_6_simultaneous_95": bonf_rows,
        }

    # 3. Equal-suite macro MOVER-Tango power across uniform discordance AND heterogeneous profiles.
    macro_uniform_grid: dict[str, Any] = {}
    for pd in (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15):
        pd_map = {s: pd for s in LOCKED_SUITES}
        zero_bias_hw_6 = mover_macro_zero_bias_half_width(LOCKED_SUITES, pd_map, confidence=confidence)
        sim_zero_loss = simulate_macro_mover_power(
            LOCKED_SUITES,
            pd_map,
            {s: 0.0 for s in LOCKED_SUITES},
            macro_margins,
            confidence=confidence,
            draws=draws,
            seed=seed + int(round(pd * 1000)),
        )
        macro_uniform_grid[f"pd_{int(round(pd * 100)):02d}pct"] = {
            "uniform_discordance": pd,
            "zero_bias_half_width_pp": round(zero_bias_hw_6 * 100.0, 2),
            "at_zero_true_loss": sim_zero_loss,
        }

    macro_heterogeneous: dict[str, Any] = {}
    for idx, (prof_name, pd_map) in enumerate(HETEROGENEOUS_PROFILES.items()):
        by_true_loss: dict[str, Any] = {}
        for true_loss in (0.0, -0.005, -0.010, -0.015):
            # Cap per-suite shift by its discordance so cell probabilities remain valid.
            deltas = {s: max(-pd_map[s], true_loss) for s in LOCKED_SUITES}
            by_true_loss[f"delta_{true_loss * 100:+.1f}pp"] = simulate_macro_mover_power(
                LOCKED_SUITES,
                pd_map,
                deltas,
                macro_margins,
                confidence=confidence,
                draws=draws,
                seed=seed + 10000 + idx * 100 + int(round(-true_loss * 1000)),
            )
        # Also evaluate the 5-public-suite subset (excluding private synthetic tool_use_100) at zero true loss.
        pub_pd = {s: pd_map[s] for s in PUBLIC_ORIGIN_SUITES}
        pub_zero_loss = simulate_macro_mover_power(
            PUBLIC_ORIGIN_SUITES,
            pub_pd,
            {s: 0.0 for s in PUBLIC_ORIGIN_SUITES},
            macro_margins,
            confidence=confidence,
            draws=draws,
            seed=seed + 20000 + idx * 100,
        )
        macro_heterogeneous[prof_name] = {
            "discordance_by_suite": pd_map,
            "zero_bias_half_width_6_suites_pp": round(
                mover_macro_zero_bias_half_width(LOCKED_SUITES, pd_map, confidence=confidence) * 100.0, 2
            ),
            "zero_bias_half_width_5_public_pp": round(
                mover_macro_zero_bias_half_width(PUBLIC_ORIGIN_SUITES, pub_pd, confidence=confidence) * 100.0, 2
            ),
            "six_suites_by_true_delta": by_true_loss,
            "five_public_suites_at_zero_loss": pub_zero_loss,
        }

    # 4. Empirical Type-I error calibration of MOVER-Tango at the exact boundary delta = -margin (target <= 0.025).
    type1_calibration: dict[str, Any] = {}
    for margin in (0.020, 0.025, 0.030):
        for label, pd_map in (
            ("uniform_06pct", {s: 0.06 for s in LOCKED_SUITES}),
            ("moderate_heterogeneous", HETEROGENEOUS_PROFILES["moderate_discordance"]),
            ("high_heterogeneous", HETEROGENEOUS_PROFILES["high_discordance"]),
        ):
            # If a suite has pd < margin (e.g., tool_use_100 pd=0.02 vs margin=0.03), allocate remaining boundary
            # loss across the remaining suites so true macro delta equals -margin exactly.
            deltas = {s: -min(pd_map[s], margin) for s in LOCKED_SUITES}
            shortfall = -margin * len(LOCKED_SUITES) - sum(deltas.values())
            if shortfall < -1e-12:
                adjustable = [s for s in LOCKED_SUITES if pd_map[s] + deltas[s] > 1e-9]
                extra = shortfall / len(adjustable)
                for s in adjustable:
                    deltas[s] += extra
            sim = simulate_macro_mover_power(
                LOCKED_SUITES,
                pd_map,
                deltas,
                [margin],
                confidence=confidence,
                draws=draws,
                seed=seed + 30000 + int(round(margin * 1000)) + len(type1_calibration),
            )
            entry = sim["margins"][f"{margin:.4f}"]
            type1_calibration[f"margin_{margin * 100:.1f}pp__{label}"] = {
                "true_macro_delta": sim["true_macro_delta"],
                "empirical_type1_error": entry["clear_prob"],
                "mc_95_ci": entry["clear_prob_mc_95_ci"],
                "nominal_one_sided_alpha": round((1.0 - confidence) / 2.0, 6),
            }

    # 5. Minimum single-suite N required for 80% power at 2pp, 3pp, and 5pp margins (true_delta = 0).
    min_n_table: dict[str, Any] = {}
    for pd in (0.04, 0.08, 0.12):
        min_n_table[f"pd_{int(round(pd * 100)):02d}pct"] = {
            f"{m * 100:.1f}pp_nominal_95": min_n_for_single_suite_power(pd, m, confidence=confidence)
            for m in (0.020, 0.030, 0.050)
        }

    # 6. Joint 3-gate power (6-suite 2.5pp primary + -5.0pp per-suite diagnostic + 5-public-suite 2.5pp sensitivity).
    joint_three_gate: dict[str, Any] = {}
    for idx, (prof_name, pd_map) in enumerate(HETEROGENEOUS_PROFILES.items()):
        joint_three_gate[prof_name] = simulate_joint_three_gate_power(
            pd_map,
            {s: 0.0 for s in LOCKED_SUITES},
            margin=0.025,
            suite_collapse_threshold=0.05,
            confidence=confidence,
            draws=draws,
            seed=seed + 40000 + idx * 100,
        )

    # 7. Clause-5 worst-case missing-data erosion per single unassessed item (transport/worker outage).
    missing_erosion = {
        s: {
            "n": n,
            "one_missing_item_suite_shift_pp": round(-100.0 / n, 3),
            "one_missing_item_macro6_shift_pp": round(-100.0 / (6.0 * n), 3),
        }
        for s, n in LOCKED_SUITES.items()
    }

    return {
        "schema": PLAN_SCHEMA,
        "confidence": confidence,
        "one_sided_alpha": round((1.0 - confidence) / 2.0, 6),
        "locked_suites": LOCKED_SUITES,
        "total_items_6_suites": sum(LOCKED_SUITES.values()),
        "total_items_5_public_suites": sum(PUBLIC_ORIGIN_SUITES.values()),
        "zero_discordance_floor": zero_discord_floor,
        "macro_uniform_grid": macro_uniform_grid,
        "macro_heterogeneous_profiles": macro_heterogeneous,
        "joint_three_gate_at_2_5pp_and_5pp_diag": joint_three_gate,
        "n100_directional_gain_controls": n100_directional_gain_controls(margin=0.025, confidence=confidence),
        "per_suite_power_tables": per_suite_tables,
        "mover_tango_type1_calibration": type1_calibration,
        "min_single_suite_n_for_80pct_power_at_zero_loss": min_n_table,
        "clause5_single_missing_item_worst_case_erosion": missing_erosion,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=20000, help="Monte Carlo draws per MOVER-Tango cell.")
    parser.add_argument("--seed", type=int, default=20261207, help="Deterministic RNG seed.")
    parser.add_argument("--confidence", type=float, default=0.95, help="Two-sided Tango CI level.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = build_plan_report(draws=args.draws, seed=args.seed, confidence=args.confidence)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
