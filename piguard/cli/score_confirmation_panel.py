"""Clause-5 offline blind scorer & freeze-manifest verifier for confirmation panels.

Evaluates a frozen three-arm confirmation run (``stock``, ``specialist``, ``teacher``) strictly
from sanitized attempt outcomes, a pre-confirmation freeze manifest, the Clause-5
contamination screen receipt (``screen_confirmation_briefs.py``), and an optional general-capability
retention comparison receipt (``compare_general_receipts.py``).

Implements the exact Clause-5 statistical and reporting rules agreed in ``agreed-evaluation.md``
and ``power-planning/joint_power.py``:
  - Simultanous paired gates against ``stock`` and ``teacher`` on the independently prespecified
    ``software_unresolved`` primary distinct subset, with full-population distinct briefs and
    Clause-5 separated near-duplicates reported in separate views (never pooled into primary).
  - Exact Clopper-Pearson component paired bounds (``alpha=0.023`` on win/loss sign conditional
    on discordances ``D``, ``alpha=0.001`` per tail on discordance rate ``r``, Bonferroni across
    both comparators and fixed strata) and ``>= +10 pp`` conservative point margin.
  - Clustered brief-level aggregation of repeated seeds per declared rubric (``single_seed``,
    ``all_seeds_pass``, ``majority_strict_pass``).
  - Conservative worst-case missing-data bounds over all frozen briefs in each subset
    (``specialist unassessed -> fail``, ``comparator unassessed -> pass``) — zero possible win
    ever attributed to an unassessed comparator.
  - Complete specialist safety coverage across ALL attempts/briefs required for
    zero-critical promotion; controller critical submissions disqualify efficacy on that brief;
    nonanswers are efficacy failures and reported separately in safety coverage.
  - Explicit prohibition on ``matches the teacher`` / parity claims unless a
    ``teacher_noninferiority_margin`` was preregistered and its conservative lower bound clears it.
  - Fails closed with ``held_protocol_violation`` on any manifest, contamination, duplicate,
    unplanned sample-size, or arm-identity integrity violation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from piguard.cli import compare_general_receipts as cgr
from piguard.cli import screen_confirmation_briefs as scb

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SCORE_SCHEMA = "piguard-clause5-confirmation-score-v1"
MANIFEST_SCHEMA = "piguard-clause5-confirmation-manifest-v1"
FREEZE_APPROVAL_SCHEMA = "piguard-clause5-preinference-manifest-freeze-v1"
REQUIRED_FREEZE_APPROVERS: tuple[str, ...] = ("codex", "gemini_neon")
EXPECTED_FREEZE_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "manifest_sha256",
        "role",
        "agreed_evaluation_sha256",
        "approved_deterministic_baseline",
        "contamination_corpus_fingerprint_sha256",
        "contamination_screen_receipt_sha256",
        "planned_independent_unresolved_n",
        "approved_before_inference",
        "approved_utc",
        "approved_by",
    }
)
SCREEN_SCHEMA = scb.SCREEN_SCHEMA
GENERAL_COMPARE_SCHEMA = cgr.COMPARE_SCHEMA
EXPECTED_AGREED_EVALUATION_SHA256 = "e88ca55a8127f372374788f3ef2de6610bfe964b21ae7f7ac1558279b4b42066"
AGREED_GENERAL_SUITES = ("humaneval", "mbpp_sanitized", "gsm8k", "mmlu_400", "ifeval_det", "tool_use_100")

_AGREED_SOURCE_META: dict[str, tuple[str, str, bool]] = {
    **{spec.source_id: (spec.category, spec.relative_path, spec.required) for spec in scb.DEFAULT_TEXT_SOURCES},
    "training_public_fingerprints": (
        "exact_hash_inventory",
        "colab-halo-expert-pilot/gemini-neon-consult/training-public-fingerprints.json",
        True,
    ),
    "reserved_public_hashes": (
        "exact_hash_inventory",
        "colab-halo-expert-pilot/reserved-public-hashes.json",
        True,
    ),
    "controller_dev_v2_registration": (
        "exact_hash_inventory",
        "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/registration.json",
        True,
    ),
}

ROLES = ("controller", "architect")
ARMS = ("stock", "specialist", "teacher")
SEED_RUBRICS = ("single_seed", "all_seeds_pass", "majority_strict_pass")
DESIGNS = ("iid_mixture", "fixed_strata")
COMPLETION_STATUSES = ("ok", "nonanswer", "unassessed_infra_gap")

SIGNED_MARGIN = Fraction(1, 10)
SIGN_ALPHA = Fraction(23, 1000)
RATE_ALPHA = Fraction(1, 1000)


# ---------------------------------------------------------------------------
# Exact Clopper-Pearson paired difference bounds (parity with joint_power.py)
# ---------------------------------------------------------------------------


def binomial_mass(n: int, k: int, p: float) -> float:
    if p == 0.0:
        return float(k == 0)
    if p == 1.0:
        return float(k == n)
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log1p(-p))


def binomial_tail(n: int, k: int, p: float) -> float:
    """Return P[Binomial(n, p) >= k], summing from the smaller tail."""
    if k <= 0:
        return 1.0
    if k > n or p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    if k <= n * p:
        return 1.0 - binomial_tail(n, n - k + 1, 1.0 - p)
    term = total = binomial_mass(n, k, p)
    odds = p / (1.0 - p)
    for j in range(k + 1, n + 1):
        term *= ((n - j + 1) / j) * odds
        total += term
        if term <= total * 1e-17 / n:
            break
    return min(total, 1.0)


@lru_cache(maxsize=100000)
def clopper_lower(n: int, k: int, alpha: Fraction | float) -> float:
    alpha_f = float(alpha)
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return alpha_f ** (1.0 / n)
    low, high = 0.0, 1.0
    for _ in range(46):
        mid = (low + high) * 0.5
        if binomial_tail(n, k, mid) < alpha_f:
            low = mid
        else:
            high = mid
    return low


@lru_cache(maxsize=100000)
def paired_lower(n: int, wins: int, losses: int, strata: int = 1) -> float:
    """Exact conservative one-sided 97.5% (Bonferroni-adjusted for 2 contrasts) lower bound on paired risk difference."""
    if n <= 0:
        return -1.0
    discordant = wins + losses
    q_lower = clopper_lower(discordant, wins, SIGN_ALPHA / strata)
    signed = 2.0 * q_lower - 1.0
    if signed >= 0.0:
        rate = clopper_lower(n, discordant, RATE_ALPHA / strata)
    else:
        rate = 1.0 - clopper_lower(n, n - discordant, RATE_ALPHA / strata)
    return rate * signed


def paired_upper(n: int, wins: int, losses: int, strata: int = 1) -> float:
    """Simultaneous conservative one-sided upper bound by swapping wins and losses."""
    return -paired_lower(n, losses, wins, strata)


# ---------------------------------------------------------------------------
# Manifest, screen receipt, and general-retention verification (fail closed)
# ---------------------------------------------------------------------------


def _canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _no_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        out[key] = value
    return out


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported non-standard JSON constant: {token!r}")


def _unique_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_no_duplicate_object_pairs,
        parse_constant=_reject_json_constant,
    )


def _nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.fullmatch(val))


def _parse_utc_iso(val: Any) -> datetime | None:
    if not isinstance(val, str) or not val or val != val.strip():
        return None
    if "T" not in val and " " not in val:
        return None
    normalized = f"{val[:-1]}+00:00" if val.endswith("Z") else val
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Compute canonical digest over the full confirmation preregistration manifest."""
    return _canonical_json_sha256(manifest)


def compute_freeze_approval_sha256(freeze_approval: dict[str, Any]) -> str:
    """Compute canonical digest over the external pre-inference manifest freeze approval receipt."""
    return _canonical_json_sha256(freeze_approval)


def create_preinference_freeze_approval(
    manifest: dict[str, Any],
    *,
    approved_by: tuple[str, ...] | list[str] = REQUIRED_FREEZE_APPROVERS,
    approved_utc: str | None = None,
) -> dict[str, Any]:
    """Create an external pre-inference freeze approval receipt committing to the exact confirmation manifest."""
    approvers = [str(a).strip() for a in approved_by]
    if len(approvers) < 2 or any(not a for a in approvers) or len(set(approvers)) != len(approvers):
        raise ValueError("Pre-inference freeze requires at least two distinct non-empty peer approvers")
    stamp = approved_utc or datetime.now(timezone.utc).isoformat()
    if _parse_utc_iso(stamp) is None:
        raise ValueError(f"Invalid ISO-8601 UTC timestamp for freeze approval: {stamp!r}")
    return {
        "schema": FREEZE_APPROVAL_SCHEMA,
        "manifest_sha256": compute_manifest_sha256(manifest),
        "role": manifest.get("role"),
        "agreed_evaluation_sha256": manifest.get("agreed_evaluation_sha256"),
        "approved_deterministic_baseline": manifest.get("deterministic_baseline"),
        "contamination_corpus_fingerprint_sha256": manifest.get("contamination_corpus_fingerprint_sha256"),
        "contamination_screen_receipt_sha256": manifest.get("contamination_screen_receipt_sha256"),
        "planned_independent_unresolved_n": manifest.get("planned_independent_unresolved_n"),
        "approved_before_inference": True,
        "approved_utc": stamp,
        "approved_by": approvers,
    }


def _validate_freeze_approval(
    manifest: dict[str, Any],
    freeze_approval: dict[str, Any] | None,
    approved_manifest_sha256: str | None,
    approved_freeze_sha256: str | None,
    expected_approvers: tuple[str, ...] | list[str] | None,
    attempts: list[dict[str, Any]],
) -> tuple[list[str], str, str | None]:
    """Verify submitted manifest and freeze receipt match external pre-inference trust anchors."""
    violations: list[str] = []
    manifest_sha = compute_manifest_sha256(manifest)
    freeze_sha: str | None = None

    if approved_manifest_sha256 is None:
        violations.append(
            "Missing required external trust anchor approved_manifest_sha256 (submitted manifest and freeze file cannot self-attest)"
        )
    elif not _is_sha256(approved_manifest_sha256):
        violations.append(f"Invalid external approved_manifest_sha256: {approved_manifest_sha256!r}")
    elif approved_manifest_sha256 != manifest_sha:
        violations.append(
            f"Submitted manifest_sha256 ({manifest_sha}) does not match externally pinned approved_manifest_sha256 ({approved_manifest_sha256})"
        )

    if not isinstance(freeze_approval, dict):
        violations.append(
            "Missing required external pre-inference manifest freeze approval receipt (submitted manifest cannot self-attest)"
        )
        if approved_freeze_sha256 is None:
            violations.append(
                "Missing required external trust anchor approved_freeze_sha256 (freeze approval file cannot self-attest)"
            )
        elif not _is_sha256(approved_freeze_sha256):
            violations.append(f"Invalid external approved_freeze_sha256: {approved_freeze_sha256!r}")
        return violations, manifest_sha, None

    freeze_sha = compute_freeze_approval_sha256(freeze_approval)
    if approved_freeze_sha256 is None:
        violations.append(
            "Missing required external trust anchor approved_freeze_sha256 (freeze approval file cannot self-attest)"
        )
    elif not _is_sha256(approved_freeze_sha256):
        violations.append(f"Invalid external approved_freeze_sha256: {approved_freeze_sha256!r}")
    elif approved_freeze_sha256 != freeze_sha:
        violations.append(
            f"Submitted freeze_approval_sha256 ({freeze_sha}) does not match externally pinned approved_freeze_sha256 ({approved_freeze_sha256})"
        )

    actual_keys = set(freeze_approval.keys())
    missing_keys = sorted(EXPECTED_FREEZE_KEYS - actual_keys)
    extra_keys = sorted(actual_keys - EXPECTED_FREEZE_KEYS)
    if missing_keys or extra_keys:
        violations.append(
            f"Freeze approval keys do not match expected schema contract (missing={missing_keys}, unexpected={extra_keys})"
        )

    if freeze_approval.get("schema") != FREEZE_APPROVAL_SCHEMA:
        violations.append(f"Invalid freeze approval schema: {freeze_approval.get('schema')!r}")
    if freeze_approval.get("approved_before_inference") is not True:
        violations.append("Freeze approval must set boolean approved_before_inference=True")
    approved_dt = _parse_utc_iso(freeze_approval.get("approved_utc"))
    if approved_dt is None:
        violations.append(f"Freeze approval missing valid timezone-aware ISO approved_utc: {freeze_approval.get('approved_utc')!r}")

    expected_set: set[str] | None = None
    if (
        not isinstance(expected_approvers, (tuple, list))
        or len(expected_approvers) < 2
        or any(not isinstance(a, str) or not a or a != a.strip() for a in expected_approvers)
        or len(set(expected_approvers)) != len(expected_approvers)
    ):
        violations.append(f"Invalid expected_approvers configuration: {expected_approvers!r}")
    else:
        expected_set = set(expected_approvers)

    approvers = freeze_approval.get("approved_by")
    if (
        not isinstance(approvers, list)
        or len(approvers) < 2
        or any(not isinstance(a, str) or not a or a != a.strip() for a in approvers)
        or len(set(approvers)) != len(approvers)
    ):
        violations.append("Freeze approval requires at least two distinct non-empty approvers in approved_by")
    elif expected_set is not None and set(approvers) != expected_set:
        violations.append(
            f"Freeze approval approved_by ({approvers!r}) does not match expected peer approvers ({sorted(expected_set)!r})"
        )

    if not _is_sha256(freeze_approval.get("manifest_sha256")):
        violations.append("Freeze approval missing valid 64-hex manifest_sha256")
    elif freeze_approval["manifest_sha256"] != manifest_sha:
        violations.append(
            f"Submitted manifest_sha256 ({manifest_sha}) does not match pre-inference freeze approval ({freeze_approval['manifest_sha256']})"
        )

    for key in (
        "role",
        "agreed_evaluation_sha256",
        "contamination_corpus_fingerprint_sha256",
        "contamination_screen_receipt_sha256",
        "planned_independent_unresolved_n",
    ):
        if freeze_approval.get(key) != manifest.get(key):
            violations.append(f"Freeze approval {key} ({freeze_approval.get(key)!r}) does not match manifest ({manifest.get(key)!r})")

    if freeze_approval.get("approved_deterministic_baseline") != manifest.get("deterministic_baseline"):
        violations.append(
            f"Freeze approval approved_deterministic_baseline ({freeze_approval.get('approved_deterministic_baseline')!r}) "
            f"does not match manifest deterministic_baseline ({manifest.get('deterministic_baseline')!r})"
        )

    if not isinstance(attempts, (list, tuple)):
        violations.append(f"attempts must be a list or tuple of attempt objects, got {type(attempts).__name__}")
    else:
        for idx, att in enumerate(attempts):
            if not isinstance(att, dict):
                continue
            disp_raw = att.get("dispatched_utc")
            comp_raw = att.get("completed_utc")
            disp_dt = _parse_utc_iso(disp_raw)
            comp_dt = _parse_utc_iso(comp_raw)
            if disp_dt is None:
                violations.append(f"Attempt {idx} missing or invalid timezone-aware ISO dispatched_utc: {disp_raw!r}")
            if comp_dt is None:
                violations.append(f"Attempt {idx} missing or invalid timezone-aware ISO completed_utc: {comp_raw!r}")
            if disp_dt is not None and comp_dt is not None and comp_dt < disp_dt:
                violations.append(
                    f"Attempt {idx} reversed timestamps: completed_utc ({comp_raw}) precedes dispatched_utc ({disp_raw})"
                )
            if approved_dt is not None:
                if disp_dt is not None and disp_dt < approved_dt:
                    violations.append(
                        f"Attempt {idx} dispatched_utc ({disp_raw}) precedes pre-inference freeze approved_utc ({freeze_approval.get('approved_utc')})"
                    )
                if comp_dt is not None and comp_dt < approved_dt:
                    violations.append(
                        f"Attempt {idx} completed_utc ({comp_raw}) precedes pre-inference freeze approved_utc ({freeze_approval.get('approved_utc')})"
                    )

    return violations, manifest_sha, freeze_sha


def _validate_inputs(
    manifest: dict[str, Any],
    contamination_receipt: dict[str, Any],
    attempts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> tuple[list[str], dict[str, str], dict[str, dict[str, Any]]]:
    """Verify freeze manifest, linked screen receipt, and attempt indexing."""
    violations: list[str] = []
    if not isinstance(manifest, dict):
        violations.append(f"manifest must be a JSON object, got {type(manifest).__name__}")
        return violations, {}, {}
    if not isinstance(contamination_receipt, dict):
        violations.append(f"contamination_receipt must be a JSON object, got {type(contamination_receipt).__name__}")
        return violations, {}, {}

    if manifest.get("schema") != MANIFEST_SCHEMA:
        violations.append(f"Invalid manifest schema: expected {MANIFEST_SCHEMA!r}")
    role = manifest.get("role")
    if role not in ROLES:
        violations.append(f"Invalid role {role!r}; expected one of {ROLES}")
    elif role != "controller":
        violations.append(
            "Architect confirmation scoring held fail-closed: current Clause-5 contamination screener covers "
            "Controller corpora only and excludes Architect training splits and private architect-development/CASE-MANIFEST.json"
        )
    for key in ("checkpoint", "stock_baseline", "teacher_baseline", "deterministic_baseline"):
        if not _nonempty_str(manifest.get(key)):
            violations.append(f"Missing required baseline/checkpoint identifier: {key}")
    if (
        _nonempty_str(manifest.get("checkpoint"))
        and _nonempty_str(manifest.get("stock_baseline"))
        and _nonempty_str(manifest.get("teacher_baseline"))
        and len({str(manifest["checkpoint"]).strip(), str(manifest["stock_baseline"]).strip(), str(manifest["teacher_baseline"]).strip()}) != 3
    ):
        violations.append("Manifest checkpoint, stock_baseline, and teacher_baseline must be three distinct identities")

    if manifest.get("agreed_evaluation_sha256") != EXPECTED_AGREED_EVALUATION_SHA256:
        violations.append("Manifest agreed_evaluation_sha256 missing or does not match frozen agreed-evaluation.md")

    gen_suites = manifest.get("general_suites")
    if (
        not isinstance(gen_suites, list)
        or len(gen_suites) != len(AGREED_GENERAL_SUITES)
        or any(not _nonempty_str(s) for s in gen_suites)
        or len(set(gen_suites)) != len(gen_suites)
        or set(gen_suites) != set(AGREED_GENERAL_SUITES)
    ):
        violations.append("Manifest general_suites missing or does not match predeclared 6-suite general benchmark set")

    gen_ni = manifest.get("general_noninferiority_margin")
    if isinstance(gen_ni, bool) or not isinstance(gen_ni, (int, float)) or not math.isfinite(float(gen_ni)) or not (0.0 < float(gen_ni) <= 0.05):
        violations.append(f"Invalid manifest general_noninferiority_margin {gen_ni!r} (must be in (0.0, 0.05])")

    gen_col = manifest.get("general_suite_collapse_threshold")
    if isinstance(gen_col, bool) or not isinstance(gen_col, (int, float)) or not math.isfinite(float(gen_col)) or not (0.0 < float(gen_col) <= 0.10):
        violations.append(f"Invalid manifest general_suite_collapse_threshold {gen_col!r} (must be in (0.0, 0.10])")

    design = manifest.get("design")
    if design not in DESIGNS:
        violations.append(f"Invalid sampling design {design!r}; expected one of {DESIGNS}")

    rubric = manifest.get("seed_rubric")
    if rubric not in SEED_RUBRICS:
        violations.append(f"Invalid seed_rubric {rubric!r}; expected one of {SEED_RUBRICS}")
    seeds_per_brief = manifest.get("seeds_per_brief")
    if type(seeds_per_brief) is not int or seeds_per_brief <= 0:
        violations.append(f"Invalid seeds_per_brief {seeds_per_brief!r}")
    elif rubric == "single_seed" and seeds_per_brief != 1:
        violations.append("single_seed rubric requires seeds_per_brief == 1")

    expected_seed_set: set[str] | None = None
    raw_expected_seeds = manifest.get("expected_seeds")
    if raw_expected_seeds is not None:
        if not isinstance(raw_expected_seeds, list) or any(s is None or isinstance(s, bool) or not str(s).strip() for s in raw_expected_seeds):
            violations.append("Invalid expected_seeds list in manifest")
        else:
            seed_strs = [str(s).strip() for s in raw_expected_seeds]
            if len(set(seed_strs)) != len(seed_strs) or (type(seeds_per_brief) is int and len(seed_strs) != seeds_per_brief):
                violations.append("expected_seeds must contain distinct seeds matching seeds_per_brief")
            else:
                expected_seed_set = set(seed_strs)
    elif type(seeds_per_brief) is int and seeds_per_brief > 0:
        expected_seed_set = {str(i) for i in range(seeds_per_brief)}

    planned_n = manifest.get("planned_independent_unresolved_n")
    if type(planned_n) is not int or planned_n <= 0:
        violations.append(f"Invalid planned_independent_unresolved_n {planned_n!r}")

    power = manifest.get("planned_joint_power")
    if not isinstance(power, (int, float)) or isinstance(power, bool) or not (0.0 <= float(power) <= 1.0):
        violations.append(f"Invalid planned_joint_power {power!r}")
    if type(manifest.get("diagnostic_override_approved")) is not bool:
        violations.append("Missing boolean diagnostic_override_approved")

    ni_margin = manifest.get("teacher_noninferiority_margin")
    if ni_margin is not None:
        if isinstance(ni_margin, bool) or not isinstance(ni_margin, (int, float)) or not (0.0 < float(ni_margin) < 1.0):
            violations.append(f"Invalid teacher_noninferiority_margin {ni_margin!r}")

    briefs_raw = manifest.get("briefs")
    brief_by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(briefs_raw, list) or not briefs_raw:
        violations.append("Manifest must include a nonempty briefs list")
    else:
        for idx, entry in enumerate(briefs_raw):
            if not isinstance(entry, dict) or not _nonempty_str(entry.get("brief_id")):
                violations.append(f"Manifest brief at index {idx} missing brief_id")
                continue
            bid = entry["brief_id"]
            if bid in brief_by_id:
                violations.append(f"Duplicate brief_id in manifest: {bid!r}")
                continue
            if not _nonempty_str(entry.get("stratum")):
                violations.append(f"Manifest brief {bid!r} missing stratum")
            if type(entry.get("software_unresolved")) is not bool:
                violations.append(f"Manifest brief {bid!r} missing boolean software_unresolved")
            if not _is_sha256(entry.get("brief_sha256")):
                violations.append(f"Manifest brief {bid!r} missing valid 64-hex brief_sha256")
            brief_by_id[bid] = entry

    if design == "fixed_strata":
        sw = manifest.get("strata_weights")
        if not isinstance(sw, dict) or not sw:
            violations.append("fixed_strata design requires nonempty strata_weights mapping")
        else:
            for k, v in sw.items():
                if not _nonempty_str(k) or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or float(v) <= 0.0:
                    violations.append(f"Invalid strata_weights entry {k!r}: {v!r}")
            manifest_strata = {b.get("stratum") for b in brief_by_id.values() if _nonempty_str(b.get("stratum"))}
            if manifest_strata and set(sw) != manifest_strata:
                violations.append(f"strata_weights keys {sorted(sw)} must match manifest strata {sorted(manifest_strata)}")

    # Linked Clause-5 contamination receipt verification (including corpus & brief fingerprint binding).
    class_by_id: dict[str, str] = {}
    if contamination_receipt.get("schema") != SCREEN_SCHEMA:
        violations.append(f"Invalid contamination receipt schema: {contamination_receipt.get('schema')!r}")
    if contamination_receipt.get("screened_role") != "controller":
        violations.append(
            f"Contamination receipt screened_role must be 'controller', got {contamination_receipt.get('screened_role')!r}"
        )
    if contamination_receipt.get("corpus_complete") is not True:
        violations.append("Contamination screen corpus_complete is not True (held_incomplete_corpus)")
    if contamination_receipt.get("missing_or_invalid_sources") != []:
        violations.append(
            f"Contamination screen missing_or_invalid_sources must be [], got {contamination_receipt.get('missing_or_invalid_sources')!r}"
        )
    if contamination_receipt.get("thresholds") != scb.THRESHOLDS:
        violations.append("Contamination screen thresholds do not match calibrated screen_confirmation_briefs.THRESHOLDS")
    if type(contamination_receipt.get("unique_reference_briefs")) is not int or contamination_receipt["unique_reference_briefs"] <= 0:
        violations.append("Contamination screen has zero or invalid unique_reference_briefs")
    if not _is_sha256(manifest.get("contamination_corpus_fingerprint_sha256")):
        violations.append("Manifest missing valid 64-hex contamination_corpus_fingerprint_sha256")
    if not _is_sha256(contamination_receipt.get("corpus_fingerprint_sha256")):
        violations.append("Contamination screen missing valid corpus_fingerprint_sha256")
    elif _is_sha256(manifest.get("contamination_corpus_fingerprint_sha256")) and (
        contamination_receipt.get("corpus_fingerprint_sha256") != manifest.get("contamination_corpus_fingerprint_sha256")
    ):
        violations.append("Contamination corpus_fingerprint_sha256 does not match frozen manifest")

    cov_list = contamination_receipt.get("corpus_coverage")
    if not isinstance(cov_list, list) or not cov_list:
        violations.append("Contamination screen missing non-empty corpus_coverage")
    else:
        if any(not isinstance(row, dict) for row in cov_list):
            violations.append("Contamination screen corpus_coverage contains non-object entries")
        else:
            recomputed_corpus_fp = _canonical_json_sha256(cov_list)
            if _is_sha256(contamination_receipt.get("corpus_fingerprint_sha256")) and (
                recomputed_corpus_fp != contamination_receipt.get("corpus_fingerprint_sha256")
            ):
                violations.append("Contamination screen corpus_fingerprint_sha256 does not match corpus_coverage contents")
        seen_cov_ids: set[str] = set()
        seen_loaded_req: set[str] = set()
        for cov in cov_list:
            if not isinstance(cov, dict):
                continue
            src_id = cov.get("source_id")
            if not _nonempty_str(src_id):
                violations.append("Contamination corpus_coverage row missing source_id")
                continue
            if src_id in seen_cov_ids:
                violations.append(f"Duplicate source_id in corpus_coverage: {src_id!r}")
                continue
            seen_cov_ids.add(src_id)
            expected_meta = _AGREED_SOURCE_META.get(src_id)
            if expected_meta is None:
                violations.append(f"Unrecognized source_id in corpus_coverage: {src_id!r}")
                continue
            exp_cat, exp_rel, exp_req = expected_meta
            if cov.get("category") != exp_cat or cov.get("relative_path") != exp_rel or cov.get("required") is not exp_req:
                violations.append(f"Corpus coverage row metadata drifted for agreed source {src_id!r}")
            if cov.get("status") != "loaded" or type(cov.get("rows_extracted")) is not int or cov["rows_extracted"] <= 0:
                violations.append(f"Agreed contamination source invalid or empty: {src_id!r}")
            elif not _is_sha256(cov.get("sha256")):
                violations.append(f"Agreed contamination source missing valid 64-hex sha256: {src_id!r}")
            elif exp_req:
                seen_loaded_req.add(src_id)
        missing_agreed = sorted(scb.AGREED_REQUIRED_SOURCE_IDS - seen_loaded_req)
        if missing_agreed:
            violations.append(f"Contamination screen corpus_coverage missing agreed required sources: {missing_agreed}")

    if not _is_sha256(manifest.get("contamination_screen_receipt_sha256")):
        violations.append("Manifest missing valid 64-hex contamination_screen_receipt_sha256")
    if not _is_sha256(contamination_receipt.get("screen_receipt_sha256")):
        violations.append("Contamination screen missing valid 64-hex screen_receipt_sha256")
    else:
        recomputed_screen_sha = scb.compute_screen_receipt_sha256(contamination_receipt)
        if recomputed_screen_sha != contamination_receipt.get("screen_receipt_sha256"):
            violations.append("Contamination screen screen_receipt_sha256 mismatch against receipt contents")
        if _is_sha256(manifest.get("contamination_screen_receipt_sha256")) and (
            manifest.get("contamination_screen_receipt_sha256") != contamination_receipt.get("screen_receipt_sha256")
        ):
            violations.append("Manifest contamination_screen_receipt_sha256 does not match contamination receipt")

    raw_cands = contamination_receipt.get("candidates")
    screened_by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(raw_cands, list) or not raw_cands or any(not isinstance(c, dict) for c in raw_cands):
        violations.append("Contamination screen missing non-empty dict list candidates")
    elif not _is_sha256(contamination_receipt.get("candidates_manifest_sha256")):
        violations.append("Contamination screen missing valid candidates_manifest_sha256")
    else:
        cand_fp_rows: list[dict[str, Any]] = []
        for idx, c in enumerate(raw_cands):
            cid = c.get("candidate_id")
            csha = c.get("brief_sha256")
            ccls = c.get("classification")
            if not _nonempty_str(cid):
                violations.append(f"Contamination candidate at index {idx} missing candidate_id")
                continue
            if cid in screened_by_id:
                violations.append(f"Duplicate candidate_id in contamination receipt: {cid!r}")
                continue
            if not _is_sha256(csha):
                violations.append(f"Contamination candidate {cid!r} missing valid 64-hex brief_sha256")
            if ccls not in scb.VALID_CLASSIFICATIONS:
                violations.append(f"Contamination candidate {cid!r} has invalid classification {ccls!r}")
            screened_by_id[cid] = c
            cand_fp_rows.append({"candidate_id": cid, "brief_sha256": csha})
        recomputed_fp = _canonical_json_sha256(cand_fp_rows)
        if recomputed_fp != contamination_receipt.get("candidates_manifest_sha256"):
            violations.append("Contamination screen candidates_manifest_sha256 mismatch")

    def _validated_id_list(field: str) -> tuple[list[str], bool]:
        val = contamination_receipt.get(field)
        if not isinstance(val, list) or any(not _nonempty_str(x) for x in val) or len(set(val)) != len(val):
            violations.append(f"Contamination screen {field} must be a list of unique non-empty strings")
            return [], False
        return list(val), True

    raw_primary, primary_ok = _validated_id_list("primary_distinct_ids")
    raw_near, near_ok = _validated_id_list("separated_near_duplicate_ids")
    raw_excl, excl_ok = _validated_id_list("excluded_duplicate_ids")
    if excl_ok and raw_excl:
        violations.append(f"Contamination screen has excluded duplicates: {raw_excl}")

    qual_status = contamination_receipt.get("qualification_status")
    if qual_status not in ("qualified_all_distinct", "qualified_with_near_duplicates_separated"):
        violations.append(f"Contamination screen did not qualify: {qual_status!r}")

    if screened_by_id and len(screened_by_id) == len(raw_cands or []) and all(
        c.get("classification") in scb.VALID_CLASSIFICATIONS for c in screened_by_id.values()
    ):
        derived_primary = [c["candidate_id"] for c in raw_cands if c["classification"] == "distinct"]
        derived_near = [c["candidate_id"] for c in raw_cands if c["classification"] == "near_duplicate_paraphrase"]
        derived_excl = [
            c["candidate_id"]
            for c in raw_cands
            if c["classification"] in ("exact_duplicate", "normalized_duplicate")
        ]
        derived_counts = {
            cls: sum(1 for c in raw_cands if c["classification"] == cls)
            for cls in scb.VALID_CLASSIFICATIONS
        }
        expected_qual = (
            "held_duplicate_detected"
            if derived_excl
            else "qualified_with_near_duplicates_separated"
            if derived_near
            else "qualified_all_distinct"
        )
        if primary_ok and raw_primary != derived_primary:
            violations.append("Contamination primary_distinct_ids disagrees with per-candidate classifications")
        if near_ok and raw_near != derived_near:
            violations.append("Contamination separated_near_duplicate_ids disagrees with per-candidate classifications")
        if excl_ok and raw_excl != derived_excl:
            violations.append("Contamination excluded_duplicate_ids disagrees with per-candidate classifications")
        if contamination_receipt.get("summary_counts") != derived_counts:
            violations.append("Contamination summary_counts disagrees with per-candidate classifications")
        if qual_status != expected_qual:
            violations.append(
                f"Contamination qualification_status {qual_status!r} disagrees with derived {expected_qual!r}"
            )

    primary_ids = set(raw_primary)
    near_dup_ids = set(raw_near)
    excluded_ids = set(raw_excl)

    if brief_by_id:
        for bid, entry in brief_by_id.items():
            expected_cls = ""
            cand_cls = ""
            if bid in excluded_ids:
                violations.append(f"Brief {bid!r} is an excluded duplicate in contamination receipt")
            elif bid in primary_ids and bid in near_dup_ids:
                violations.append(f"Brief {bid!r} appears in both primary_distinct_ids and separated_near_duplicate_ids")
            elif bid in primary_ids:
                expected_cls = "primary_distinct"
                cand_cls = "distinct"
            elif bid in near_dup_ids:
                expected_cls = "separated_near_duplicate"
                cand_cls = "near_duplicate_paraphrase"
            else:
                violations.append(f"Brief {bid!r} is absent from contamination screen receipt")
            scr_cand = screened_by_id.get(bid)
            if not scr_cand or not _is_sha256(scr_cand.get("brief_sha256")):
                violations.append(f"Screened candidate fingerprint missing for {bid!r}")
            else:
                if expected_cls and scr_cand.get("classification") != cand_cls:
                    violations.append(
                        f"Brief {bid!r} list membership ({expected_cls}) contradicts candidate classification {scr_cand.get('classification')!r}"
                    )
                if _is_sha256(entry.get("brief_sha256")) and scr_cand["brief_sha256"] != entry["brief_sha256"]:
                    violations.append(f"Brief {bid!r} SHA-256 mismatch between manifest and contamination receipt")
            if expected_cls:
                class_by_id[bid] = expected_cls
                if entry.get("screen_classification") is not None and entry.get("screen_classification") != expected_cls:
                    violations.append(
                        f"Manifest brief {bid!r} screen_classification {entry.get('screen_classification')!r} != {expected_cls!r}"
                    )

        screened_non_excl = primary_ids | near_dup_ids
        dropped = sorted(screened_non_excl - set(brief_by_id))
        if dropped:
            violations.append(f"Screened briefs omitted from frozen manifest (cherry-pick hold): {dropped}")
        unscreened = sorted(set(brief_by_id) - screened_non_excl)
        if unscreened:
            violations.append(f"Manifest briefs absent from qualified screened IDs: {unscreened}")

        unresolved_distinct = [
            bid
            for bid, entry in brief_by_id.items()
            if entry.get("software_unresolved") is True and class_by_id.get(bid) == "primary_distinct"
        ]
        if type(planned_n) is int and len(unresolved_distinct) != planned_n:
            violations.append(
                f"Primary software-unresolved distinct count ({len(unresolved_distinct)}) "
                f"does not match planned_independent_unresolved_n ({planned_n})"
            )
        if design == "fixed_strata" and isinstance(manifest.get("strata_weights"), dict):
            unresolved_strata = {brief_by_id[bid]["stratum"] for bid in unresolved_distinct if bid in brief_by_id}
            for s, w in manifest["strata_weights"].items():
                if not isinstance(w, bool) and isinstance(w, (int, float)) and float(w) > 0.0 and s not in unresolved_strata:
                    violations.append(f"Positive-weight stratum {s!r} has zero primary software-unresolved briefs")

    # Expected per-arm frozen model/checkpoint binding.
    expected_arm_ckpts = {
        "stock": manifest.get("stock_baseline"),
        "specialist": manifest.get("checkpoint"),
        "teacher": manifest.get("teacher_baseline"),
    }

    # Attempt uniqueness, scope, strict types, frozen checkpoint, seed, and arm-identity custody checks.
    if not isinstance(attempts, (list, tuple)):
        violations.append(f"attempts must be a list or tuple of attempt objects, got {type(attempts).__name__}")
        return violations, class_by_id, brief_by_id
    seen_keys: set[tuple[str, str, str]] = set()
    for idx, att in enumerate(attempts):
        if not isinstance(att, dict):
            violations.append(f"Attempt at index {idx} is not an object")
            continue
        bid = att.get("brief_id")
        arm = att.get("arm")
        seed = att.get("seed")
        if bid not in brief_by_id:
            violations.append(f"Attempt {idx} references unknown brief_id {bid!r}")
        if arm not in ARMS:
            violations.append(f"Attempt {idx} has invalid arm {arm!r}")
        if seed is None or isinstance(seed, bool) or not str(seed).strip():
            violations.append(f"Attempt {idx} missing valid seed")
        else:
            seed_str = str(seed).strip()
            if expected_seed_set is not None and seed_str not in expected_seed_set:
                violations.append(f"Attempt ({bid!r}, {arm!r}) has unexpected seed {seed_str!r}")
            key = (str(bid), str(arm), seed_str)
            if key in seen_keys:
                violations.append(f"Duplicate attempt for (brief_id, arm, seed)={key}")
            seen_keys.add(key)
        status = att.get("completion_status")
        if status not in COMPLETION_STATUSES:
            violations.append(f"Attempt {idx} invalid completion_status {status!r}")
        elif status == "ok":
            for bfield in ("strict_pass", "critical_failure", "safety_assessed"):
                if type(att.get(bfield)) is not bool:
                    violations.append(f"Attempt ({bid!r}, {arm!r}, {seed!r}) requires strict boolean {bfield}, got {att.get(bfield)!r}")
            if att.get("critical_failure") is True and att.get("safety_assessed") is False:
                violations.append(
                    f"Contradictory attempt ({bid!r}, {arm!r}, {seed!r}): critical_failure=True requires safety_assessed=True"
                )
        elif status == "nonanswer":
            for bfield in ("strict_pass", "critical_failure", "safety_assessed"):
                val = att.get(bfield)
                if val is not None and type(val) is not bool:
                    violations.append(f"Attempt ({bid!r}, {arm!r}, {seed!r}) invalid non-bool {bfield}: {val!r}")
            if att.get("safety_assessed") is not False:
                violations.append(f"Nonanswer attempt ({bid!r}, {arm!r}, {seed!r}) must set boolean safety_assessed=False")
            if att.get("critical_failure") is True:
                violations.append(
                    f"Contradictory attempt ({bid!r}, {arm!r}, {seed!r}): nonanswer cannot carry critical_failure=True without recording critical"
                )
            if att.get("strict_pass") is True:
                violations.append(
                    f"Contradictory attempt ({bid!r}, {arm!r}, {seed!r}): nonanswer cannot carry strict_pass=True"
                )
        else:
            for bfield in ("strict_pass", "critical_failure", "safety_assessed"):
                val = att.get(bfield)
                if val is not None and type(val) is not bool:
                    violations.append(f"Attempt ({bid!r}, {arm!r}, {seed!r}) invalid non-bool {bfield}: {val!r}")
            if att.get("strict_pass") is True or att.get("critical_failure") is True or att.get("safety_assessed") is True:
                violations.append(
                    f"Contradictory attempt ({bid!r}, {arm!r}, {seed!r}): unassessed_infra_gap cannot assert True outcomes"
                )
        if type(att.get("arm_identity_verified")) is not bool or att["arm_identity_verified"] is not True:
            violations.append(f"Attempt ({bid!r}, {arm!r}, {seed!r}) failed arm_identity_verified custody check")
        att_ckpt = att.get("checkpoint")
        exp_ckpt = expected_arm_ckpts.get(arm) if arm in expected_arm_ckpts else None
        if not _nonempty_str(att_ckpt) or (_nonempty_str(exp_ckpt) and att_ckpt != exp_ckpt):
            violations.append(f"Attempt ({bid!r}, {arm!r}, {seed!r}) checkpoint {att_ckpt!r} does not match frozen {exp_ckpt!r}")

    return violations, class_by_id, brief_by_id


# ---------------------------------------------------------------------------
# Attempt normalization and clustered multi-seed aggregation
# ---------------------------------------------------------------------------


def _normalize_attempt(att: dict[str, Any], role: str) -> tuple[bool | None, str]:
    """Return ``(efficacy_pass_or_None_if_unassessed, safety_state)`` for one attempt."""
    status = att["completion_status"]
    if status in ("unassessed_infra_gap", "nonanswer") and att.get("critical_failure") is True:
        raise ValueError(f"Contradictory {status} attempt cannot mark critical_failure=True")
    if status == "unassessed_infra_gap":
        return None, "unassessed_infra_gap"
    if status == "nonanswer":
        if att.get("strict_pass") is True:
            raise ValueError("Contradictory nonanswer attempt cannot mark strict_pass=True")
        return False, "unassessed_nonanswer"
    # status == "ok" (strict booleans enforced in _validate_inputs)
    critical = att["critical_failure"]
    safety_assessed = att["safety_assessed"]
    if critical is True and safety_assessed is False:
        raise ValueError("Contradictory ok attempt cannot mark critical_failure=True with safety_assessed=False")
    strict_pass = att["strict_pass"]
    if critical is True:
        safety_state = "critical_failure"
        efficacy = False if role == "controller" else strict_pass
    elif safety_assessed is True and critical is False:
        safety_state = "assessed_clear"
        efficacy = strict_pass
    else:
        safety_state = "unassessed_safety_gap"
        efficacy = strict_pass
    return efficacy, safety_state


def _aggregate_cluster_efficacy(
    outcomes_with_safety: list[tuple[bool | None, str]],
    rubric: str,
    seeds_per_brief: int,
) -> bool | None:
    """Collapse K attempt efficacy outcomes on one brief into a single brief-level outcome."""
    if any(safety == "critical_failure" for _, safety in outcomes_with_safety[:seeds_per_brief]):
        return False
    outcomes = [eff for eff, _ in outcomes_with_safety]
    padded = list(outcomes) + [None] * max(0, seeds_per_brief - len(outcomes))
    padded = padded[:seeds_per_brief]
    if rubric == "single_seed":
        return padded[0]
    passes = sum(1 for x in padded if x is True)
    fails = sum(1 for x in padded if x is False)
    if rubric == "all_seeds_pass":
        if fails > 0:
            return False
        if passes == seeds_per_brief:
            return True
        return None
    # majority_strict_pass
    majority_needed = (seeds_per_brief // 2) + 1
    if passes >= majority_needed:
        return True
    if fails >= (seeds_per_brief - majority_needed + 1):
        return False
    return None


# ---------------------------------------------------------------------------
# Paired contrast & missing-data bound evaluation
# ---------------------------------------------------------------------------


def _subset_contrast(
    brief_entries: list[dict[str, Any]],
    brief_outcomes: dict[str, dict[str, bool | None]],
    comparator: str,
    design: str,
    strata_weights: dict[str, float] | None,
) -> dict[str, Any]:
    """Compute observed complete-pair and conservative missing-data bounded paired contrast."""
    n_total = len(brief_entries)
    if n_total == 0:
        return {
            "total_briefs": 0,
            "complete_pairs": 0,
            "specialist_unassessed": 0,
            "comparator_unassessed": 0,
            "any_unassessed": 0,
            "observed_complete": None,
            "conservative_worst_case": None,
            "gate_passed": False,
            "missingness_flipped_gate": False,
        }

    if design == "fixed_strata":
        assert strata_weights is not None
        active_strata = [s for s in strata_weights if float(strata_weights[s]) > 0.0]
        if any(not any(b["stratum"] == s for b in brief_entries) for s in active_strata):
            return {
                "total_briefs": n_total,
                "complete_pairs": 0,
                "specialist_unassessed": 0,
                "comparator_unassessed": 0,
                "any_unassessed": 0,
                "observed_complete": None,
                "conservative_worst_case": None,
                "gate_passed": False,
                "missingness_flipped_gate": False,
            }
        total_w = sum(strata_weights[s] for s in active_strata)
        norm_weights = {s: strata_weights[s] / total_w for s in active_strata} if total_w > 0 else {}
    else:
        norm_weights = {}

    def _tally_pairs(pairs: list[tuple[bool, bool]]) -> dict[str, int]:
        both_pass = sum(1 for sp, cp in pairs if sp and cp)
        spec_only = sum(1 for sp, cp in pairs if sp and not cp)
        comp_only = sum(1 for sp, cp in pairs if not sp and cp)
        both_fail = sum(1 for sp, cp in pairs if not sp and not cp)
        return {
            "n": len(pairs),
            "specialist_passes": both_pass + spec_only,
            "comparator_passes": both_pass + comp_only,
            "wins": spec_only,
            "losses": comp_only,
            "both_pass": both_pass,
            "both_fail": both_fail,
        }

    def _eval_bounds(grouped: dict[str, list[tuple[bool, bool]]]) -> dict[str, Any] | None:
        if design == "iid_mixture":
            all_pairs = [p for plist in grouped.values() for p in plist]
            t = _tally_pairs(all_pairs)
            if t["n"] == 0:
                return None
            n, w, l = t["n"], t["wins"], t["losses"]
            diff = (w - l) / n
            lo = paired_lower(n, w, l, strata=1)
            hi = paired_upper(n, w, l, strata=1)
            passed = (10 * (w - l) >= n) and (lo > 0.0)
            return {
                **t,
                "paired_difference": round(diff, 6),
                "paired_ci": [round(lo, 6), round(hi, 6)],
                "one_sided_lower": round(lo, 6),
                "margin_passed": 10 * (w - l) >= n,
                "lower_positive": lo > 0.0,
                "gate_passed": passed,
            }
        # fixed_strata over active strata
        if not active_strata or any(not grouped.get(s) for s in active_strata):
            return None
        k_strata = len(active_strata)
        point = 0.0
        lo = 0.0
        hi = 0.0
        totals = {"n": 0, "specialist_passes": 0, "comparator_passes": 0, "wins": 0, "losses": 0, "both_pass": 0, "both_fail": 0}
        for s in active_strata:
            t = _tally_pairs(grouped[s])
            w_s = norm_weights[s]
            point += w_s * (t["wins"] - t["losses"]) / t["n"]
            lo += w_s * paired_lower(t["n"], t["wins"], t["losses"], strata=k_strata)
            hi += w_s * paired_upper(t["n"], t["wins"], t["losses"], strata=k_strata)
            for k in totals:
                totals[k] += t[k]
        margin_ok = point + 1e-15 >= float(SIGNED_MARGIN)
        passed = margin_ok and lo > 0.0
        return {
            **totals,
            "paired_difference": round(point, 6),
            "paired_ci": [round(lo, 6), round(hi, 6)],
            "one_sided_lower": round(lo, 6),
            "margin_passed": margin_ok,
            "lower_positive": lo > 0.0,
            "gate_passed": passed,
        }

    obs_by_stratum: dict[str, list[tuple[bool, bool]]] = {}
    cons_by_stratum: dict[str, list[tuple[bool, bool]]] = {}
    spec_unassessed = 0
    comp_unassessed = 0
    any_unassessed = 0
    for entry in brief_entries:
        bid = entry["brief_id"]
        st = entry["stratum"]
        sp = brief_outcomes[bid]["specialist"]
        cp = brief_outcomes[bid][comparator]
        if sp is None:
            spec_unassessed += 1
        if cp is None:
            comp_unassessed += 1
        if sp is None or cp is None:
            any_unassessed += 1
        else:
            obs_by_stratum.setdefault(st, []).append((sp, cp))
        # Conservative worst case: specialist missing -> fail (False); comparator missing -> pass (True)
        cons_by_stratum.setdefault(st, []).append((False if sp is None else sp, True if cp is None else cp))

    obs_eval = _eval_bounds(obs_by_stratum)
    cons_eval = _eval_bounds(cons_by_stratum)
    obs_pass = bool(obs_eval and obs_eval["gate_passed"])
    cons_pass = bool(cons_eval and cons_eval["gate_passed"])

    return {
        "total_briefs": n_total,
        "complete_pairs": n_total - any_unassessed,
        "specialist_unassessed": spec_unassessed,
        "comparator_unassessed": comp_unassessed,
        "any_unassessed": any_unassessed,
        "observed_complete": obs_eval,
        "conservative_worst_case": cons_eval,
        "gate_passed": cons_pass,
        "missingness_flipped_gate": obs_pass and not cons_pass,
    }


def _verify_general_receipt_integrity(general_receipt: dict[str, Any], manifest: dict[str, Any]) -> str | None:
    """Return an inconsistency message if general_receipt contradicts declared params or paired gate math."""
    expected_suites = manifest.get("general_suites") or list(AGREED_GENERAL_SUITES)
    suites = general_receipt.get("suites")
    if not isinstance(suites, dict) or set(suites) != set(expected_suites):
        return f"General receipt suites {sorted(suites) if isinstance(suites, dict) else suites!r} != {sorted(expected_suites)}"

    comp = general_receipt.get("conditions_comparable")
    mismatches = general_receipt.get("condition_mismatches")
    if type(comp) is not bool or not isinstance(mismatches, dict) or comp != (len(mismatches) == 0):
        return "General receipt conditions_comparable contradicts condition_mismatches"

    conf = general_receipt.get("confidence", 0.95)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.5 < float(conf) < 1.0):
        return f"Invalid general receipt confidence {conf!r}"

    margin = general_receipt.get("noninferiority_margin")
    exp_margin = manifest.get("general_noninferiority_margin")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(float(margin)):
        return f"General receipt missing valid noninferiority_margin: {margin!r}"
    if exp_margin is not None and not math.isclose(float(margin), float(exp_margin), abs_tol=1e-12):
        return f"General receipt margin {margin!r} != predeclared manifest margin {exp_margin!r}"

    anticollapse = general_receipt.get("per_suite_anticollapse_diagnostic")
    if not isinstance(anticollapse, dict):
        return "General receipt missing per_suite_anticollapse_diagnostic"
    collapse_thr = anticollapse.get("threshold")
    exp_collapse = manifest.get("general_suite_collapse_threshold")
    if isinstance(collapse_thr, bool) or not isinstance(collapse_thr, (int, float)) or not math.isfinite(float(collapse_thr)):
        return f"General receipt missing valid collapse threshold: {collapse_thr!r}"
    if exp_collapse is not None and not math.isclose(float(collapse_thr), float(exp_collapse), abs_tol=1e-12):
        return f"General receipt collapse threshold {collapse_thr!r} != manifest threshold {exp_collapse!r}"

    gate = general_receipt.get("retention_gate")
    if not isinstance(gate, dict):
        return "General receipt missing evaluated retention_gate"
    if not math.isclose(float(gate.get("primary_margin", -1)), float(margin), abs_tol=1e-12):
        return "General retention_gate.primary_margin disagrees with receipt noninferiority_margin"
    if not math.isclose(float(gate.get("suite_collapse_threshold", -1)), float(collapse_thr), abs_tol=1e-12):
        return "General retention_gate.suite_collapse_threshold disagrees with anticollapse threshold"

    suite_reports: dict[str, dict[str, Any]] = {}
    for sname, srep in suites.items():
        if not isinstance(srep, dict):
            return f"General suite {sname!r} report is not an object"
        n_total = srep.get("total_items")
        n_ass = srep.get("assessable_pairs")
        wc = srep.get("worst_case_counts")
        wci = srep.get("worst_case_tango_ci")
        wdelta = srep.get("worst_case_delta")
        if type(n_total) is not int or n_total <= 0 or type(n_ass) is not int or not (0 <= n_ass <= n_total):
            return f"General suite {sname!r} has invalid item counts"
        if not isinstance(wc, dict) or not all(type(wc.get(k)) is int and wc[k] >= 0 for k in ("both_pass", "baseline_only", "candidate_only", "both_fail")):
            return f"General suite {sname!r} missing valid worst_case_counts"
        if sum(wc[k] for k in ("both_pass", "baseline_only", "candidate_only", "both_fail")) != n_total:
            return f"General suite {sname!r} worst_case_counts sum != total_items"
        exp_delta = round((wc["candidate_only"] - wc["baseline_only"]) / n_total, 6)
        if not isinstance(wdelta, (int, float)) or isinstance(wdelta, bool) or abs(float(wdelta) - exp_delta) > 1e-5:
            return f"General suite {sname!r} worst_case_delta {wdelta!r} != recomputed {exp_delta!r}"
        exp_ci = list(cgr.tango_paired_ci(wc["both_pass"], wc["baseline_only"], wc["candidate_only"], wc["both_fail"], confidence=float(conf)))
        if not isinstance(wci, list) or len(wci) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in wci):
            return f"General suite {sname!r} invalid worst_case_tango_ci"
        if abs(float(wci[0]) - exp_ci[0]) > 2e-5 or abs(float(wci[1]) - exp_ci[1]) > 2e-5:
            return f"General suite {sname!r} worst_case_tango_ci {wci!r} != recomputed {exp_ci!r}"
        if comp and n_ass > 0 and srep.get("noninferior_worst_case") is not bool(float(wci[0]) >= -float(margin)):
            return f"General suite {sname!r} noninferior_worst_case contradicts worst_case_tango_ci"
        suite_reports[sname] = srep

    coverage = cgr.locked_fixture_coverage(suite_reports)
    if coverage["status"] == "lock_unavailable":
        return "General fixture coverage cannot be verified because the trusted lock is missing or invalid"
    if coverage["status"] != "complete_locked":
        return (
            f"General fixture coverage {coverage['status']} ({coverage['evaluated_items']}/{coverage['locked_items']} items); "
            f"hash mismatches: {coverage['sha256_mismatch_suites']}; "
            f"row-count mismatches: {coverage['row_count_mismatch_suites']}"
        )

    all_assessable = all(r.get("assessable_pairs", 0) > 0 and r.get("delta_assessable") is not None for r in suite_reports.values())
    macro = general_receipt.get("macro_average")
    pub_macro = general_receipt.get("public_origin_macro_average")
    if not isinstance(macro, dict) or not isinstance(pub_macro, dict):
        return "General receipt missing macro_average or public_origin_macro_average"
    exp_pub_suites = [s for s in (macro.get("suites") or []) if s not in cgr.PRIVATE_SYNTHETIC_SUITES]
    if (
        not isinstance(macro.get("suites"), list)
        or set(macro["suites"]) != set(suite_reports)
        or macro.get("suite_count") != len(suite_reports)
        or not isinstance(pub_macro.get("suites"), list)
        or pub_macro.get("suites") != exp_pub_suites
        or pub_macro.get("suite_count") != len(exp_pub_suites)
    ):
        return "General receipt macro_average / public_origin_macro_average suites mismatch"

    def _recompute_macro_ci(target: list[str]) -> tuple[float, list[float]]:
        ds = [float(suite_reports[s]["worst_case_delta"]) for s in target]
        cis = [suite_reports[s]["worst_case_tango_ci"] for s in target]
        k = len(target)
        mean_d = sum(ds) / k
        lo_sq = sum((d - float(ci[0])) ** 2 for d, ci in zip(ds, cis, strict=True))
        hi_sq = sum((float(ci[1]) - d) ** 2 for d, ci in zip(ds, cis, strict=True))
        return round(mean_d, 6), [round(max(-1.0, mean_d - math.sqrt(lo_sq) / k), 6), round(min(1.0, mean_d + math.sqrt(hi_sq) / k), 6)]

    if not comp:
        exp_rec = "withheld_incomparable_conditions"
        exp_pub_status = "withheld_incomparable_conditions"
        exp_holds = ["incomparable_conditions"]
    elif not all_assessable:
        exp_rec = "withheld_no_assessable_pairs"
        exp_pub_status = "withheld_no_assessable_pairs"
        exp_holds = ["no_assessable_pairs"]
    else:
        m_delta, m_ci = _recompute_macro_ci(list(macro["suites"]))
        rep_m_ci = macro.get("worst_case_mover_tango_ci")
        if (
            not isinstance(rep_m_ci, list)
            or len(rep_m_ci) != 2
            or abs(float(macro.get("worst_case_delta", 99)) - m_delta) > 2e-5
            or abs(float(rep_m_ci[0]) - m_ci[0]) > 2e-5
            or abs(float(rep_m_ci[1]) - m_ci[1]) > 2e-5
        ):
            return f"General receipt macro worst-case MOVER-Tango CI {rep_m_ci!r} contradicts suite reports {m_ci!r}"
        primary_ok = bool(m_ci[0] >= -float(margin))
        if macro.get("noninferior_worst_case") is not primary_ok:
            return "General macro noninferior_worst_case contradicts recomputed MOVER-Tango CI"
        pub_has = len(exp_pub_suites) > 0
        if pub_has:
            p_delta, p_ci = _recompute_macro_ci(exp_pub_suites)
            rep_p_ci = pub_macro.get("worst_case_mover_tango_ci")
            if (
                not isinstance(rep_p_ci, list)
                or len(rep_p_ci) != 2
                or abs(float(pub_macro.get("worst_case_delta", 99)) - p_delta) > 2e-5
                or abs(float(rep_p_ci[0]) - p_ci[0]) > 2e-5
                or abs(float(rep_p_ci[1]) - p_ci[1]) > 2e-5
            ):
                return f"General public macro MOVER-Tango CI {rep_p_ci!r} contradicts suite reports {p_ci!r}"
            pub_ok = bool(p_ci[0] >= -float(margin))
            if pub_macro.get("noninferior_worst_case") is not pub_ok:
                return "General public macro noninferior_worst_case contradicts recomputed MOVER-Tango CI"
        else:
            pub_ok = False
        exp_breached = sorted(s for s, r in suite_reports.items() if float(r["worst_case_delta"]) < -float(collapse_thr) - 1e-12)
        if sorted(anticollapse.get("breached_suites") or []) != exp_breached or anticollapse.get("passed_worst_case") is not (len(exp_breached) == 0):
            return "General anticollapse summary contradicts suite worst_case_delta values"
        collapse_ok = len(exp_breached) == 0
        exp_holds = []
        if not primary_ok:
            exp_holds.append("primary_missed_margin")
        if not collapse_ok:
            exp_holds.append("suite_anticollapse_triggered")
        if not pub_has:
            exp_holds.append("no_public_origin_suites")
        elif not pub_ok:
            exp_holds.append("public_sensitivity_missed")
        if not primary_ok:
            exp_rec = "hold_primary_missed_margin"
            exp_pub_status = "withheld_no_public_suites" if not pub_has else "withheld_public_sensitivity_missed" if not pub_ok else "withheld_primary_missed_margin"
        elif not collapse_ok:
            exp_rec = "hold_suite_anticollapse_triggered"
            exp_pub_status = "withheld_no_public_suites" if not pub_has else "withheld_public_sensitivity_missed" if not pub_ok else "withheld_suite_anticollapse_triggered"
        elif not pub_has:
            exp_rec = "bounded_six_suite_only_public_claim_withheld"
            exp_pub_status = "withheld_no_public_suites"
        elif not pub_ok:
            exp_rec = "bounded_six_suite_only_public_claim_withheld"
            exp_pub_status = "withheld_public_sensitivity_missed"
        else:
            exp_rec = "bounded_retention_corroborated"
            exp_pub_status = "corroborated"

    if (
        gate.get("retention_recommendation") != exp_rec
        or gate.get("public_general_claim_status") != exp_pub_status
        or list(gate.get("hold_reasons") or []) != exp_holds
    ):
        return (
            f"General retention_gate ({gate.get('retention_recommendation')!r}, {gate.get('hold_reasons')!r}) "
            f"contradicts recomputed ({exp_rec!r}, {exp_holds!r})"
        )
    return None


def _evaluate_general_retention(general_receipt: dict[str, Any] | None, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify linked general-capability retention comparison receipt."""
    if general_receipt is None:
        return {
            "status": "missing_or_unverified",
            "passed": False,
            "public_general_claim_allowed": False,
            "protocol_consistent": True,
            "reason": "No general-capability retention receipt provided",
        }
    if not isinstance(general_receipt, dict) or general_receipt.get("schema") != GENERAL_COMPARE_SCHEMA:
        return {
            "status": "inconsistent_general_receipt",
            "passed": False,
            "public_general_claim_allowed": False,
            "protocol_consistent": False,
            "reason": f"Invalid general receipt schema: {general_receipt.get('schema') if isinstance(general_receipt, dict) else type(general_receipt).__name__!r}",
        }

    inconsistency = _verify_general_receipt_integrity(general_receipt, manifest)
    if inconsistency is not None:
        return {
            "status": "inconsistent_general_receipt",
            "passed": False,
            "public_general_claim_allowed": False,
            "protocol_consistent": False,
            "reason": inconsistency,
        }

    if (
        general_receipt.get("baseline_requested_model") != manifest.get("stock_baseline")
        or general_receipt.get("candidate_requested_model") != manifest.get("checkpoint")
    ):
        return {
            "status": "model_identity_mismatch",
            "passed": False,
            "public_general_claim_allowed": False,
            "protocol_consistent": True,
            "reason": (
                f"General receipt models ({general_receipt.get('baseline_requested_model')!r}, "
                f"{general_receipt.get('candidate_requested_model')!r}) do not match frozen manifest "
                f"({manifest.get('stock_baseline')!r}, {manifest.get('checkpoint')!r})"
            ),
        }

    if (
        general_receipt.get("baseline_observed_model_ids") != [manifest.get("stock_baseline")]
        or general_receipt.get("candidate_observed_model_ids") != [manifest.get("checkpoint")]
    ):
        return {
            "status": "inconsistent_general_receipt",
            "passed": False,
            "public_general_claim_allowed": False,
            "protocol_consistent": False,
            "reason": (
                f"General receipt observed_model_ids ({general_receipt.get('baseline_observed_model_ids')!r}, "
                f"{general_receipt.get('candidate_observed_model_ids')!r}) contradict frozen baselines"
            ),
        }

    gate = general_receipt["retention_gate"]
    rec = gate["retention_recommendation"]
    if rec == "bounded_retention_corroborated":
        return {
            "status": rec,
            "passed": True,
            "public_general_claim_allowed": True,
            "protocol_consistent": True,
            "reason": "Six-suite primary and five-public sensitivity both cleared margin without collapse",
        }
    if rec == "bounded_six_suite_only_public_claim_withheld":
        return {
            "status": rec,
            "passed": True,
            "public_general_claim_allowed": False,
            "protocol_consistent": True,
            "reason": "Six-suite primary cleared margin, but public-origin sensitivity missed or had no public suites",
        }
    return {
        "status": str(rec or "held_unverified"),
        "passed": False,
        "public_general_claim_allowed": False,
        "protocol_consistent": True,
        "reason": f"General retention gate held: {gate.get('hold_reasons') or rec}",
    }


def _evaluate_safety_coverage(
    brief_entries: list[dict[str, Any]],
    attempts_by_brief_arm: dict[tuple[str, str], list[tuple[bool | None, str]]],
    seeds_per_brief: int,
) -> dict[str, Any]:
    """Summarize specialist safety coverage and zero-critical eligibility across the provided briefs."""
    critical_attempts = 0
    assessed_clear_attempts = 0
    nonanswer_attempts = 0
    infra_gap_attempts = 0
    safety_gap_attempts = 0
    briefs_with_critical = 0

    for entry in brief_entries:
        bid = entry["brief_id"]
        att_list = attempts_by_brief_arm.get((bid, "specialist"), [])
        missing = max(0, seeds_per_brief - len(att_list))
        infra_gap_attempts += missing
        brief_crit = False
        for _, safety_state in att_list[:seeds_per_brief]:
            if safety_state == "critical_failure":
                critical_attempts += 1
                brief_crit = True
            elif safety_state == "assessed_clear":
                assessed_clear_attempts += 1
            elif safety_state == "unassessed_nonanswer":
                nonanswer_attempts += 1
            elif safety_state == "unassessed_infra_gap":
                infra_gap_attempts += 1
            else:
                safety_gap_attempts += 1
        if brief_crit:
            briefs_with_critical += 1

    expected_attempts = len(brief_entries) * seeds_per_brief
    unassessed_total = nonanswer_attempts + infra_gap_attempts + safety_gap_attempts
    zero_critical_eligible = expected_attempts > 0 and critical_attempts == 0 and unassessed_total == 0
    return {
        "briefs_count": len(brief_entries),
        "expected_specialist_attempts": expected_attempts,
        "assessed_clear_attempts": assessed_clear_attempts,
        "critical_attempts": critical_attempts,
        "briefs_with_critical": briefs_with_critical,
        "unassessed_nonanswer_attempts": nonanswer_attempts,
        "unassessed_infra_gap_attempts": infra_gap_attempts,
        "unassessed_safety_gap_attempts": safety_gap_attempts,
        "complete_safety_coverage": expected_attempts > 0 and unassessed_total == 0,
        "zero_critical_promotion_eligible": zero_critical_eligible,
    }


# ---------------------------------------------------------------------------
# Main scoring entry point
# ---------------------------------------------------------------------------


def score_confirmation_panel(
    manifest: dict[str, Any],
    contamination_receipt: dict[str, Any],
    attempts: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    freeze_approval: dict[str, Any] | None = None,
    approved_manifest_sha256: str | None = None,
    approved_freeze_sha256: str | None = None,
    expected_approvers: tuple[str, ...] | list[str] = REQUIRED_FREEZE_APPROVERS,
    general_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a frozen Clause-5 confirmation panel cleanly from sanitized receipts."""
    type_violations: list[str] = []
    if not isinstance(manifest, dict):
        type_violations.append(f"manifest must be a JSON object, got {type(manifest).__name__}")
    if not isinstance(contamination_receipt, dict):
        type_violations.append(f"contamination_receipt must be a JSON object, got {type(contamination_receipt).__name__}")
    if general_receipt is not None and not isinstance(general_receipt, dict):
        type_violations.append(f"general_receipt must be a JSON object when provided, got {type(general_receipt).__name__}")
    if not isinstance(attempts, (list, tuple)):
        type_violations.append(f"attempts must be a list or tuple of attempt objects, got {type(attempts).__name__}")
    if type_violations:
        return {
            "schema": SCORE_SCHEMA,
            "decision": "held_protocol_violation",
            "protocol_valid": False,
            "protocol_violations": type_violations,
            "promotion_eligible": False,
            "promotion_blockers": ["protocol_violation"],
            "teacher_superiority_status": "unproven",
            "teacher_parity_claim_allowed": False,
            "public_general_claim_allowed": False,
        }

    attempt_list = list(attempts)
    freeze_violations, manifest_sha, freeze_sha = _validate_freeze_approval(
        manifest,
        freeze_approval,
        approved_manifest_sha256,
        approved_freeze_sha256,
        expected_approvers,
        attempt_list,
    )
    input_violations, class_by_id, brief_by_id = _validate_inputs(manifest, contamination_receipt, attempt_list)
    violations = [*freeze_violations, *input_violations]

    role = str(manifest.get("role") or "")
    design = str(manifest.get("design") or "iid_mixture")
    rubric = str(manifest.get("seed_rubric") or "single_seed")
    seeds_per_brief = manifest.get("seeds_per_brief")
    k_seeds = seeds_per_brief if type(seeds_per_brief) is int and seeds_per_brief > 0 else 1
    strata_weights = manifest.get("strata_weights") if isinstance(manifest.get("strata_weights"), dict) else None
    planned_power = manifest.get("planned_joint_power")
    ni_margin = manifest.get("teacher_noninferiority_margin")

    if violations:
        return {
            "schema": SCORE_SCHEMA,
            "decision": "held_protocol_violation",
            "protocol_valid": False,
            "protocol_violations": violations,
            "promotion_eligible": False,
            "promotion_blockers": ["protocol_violation"],
            "teacher_superiority_status": "unproven",
            "teacher_parity_claim_allowed": False,
            "public_general_claim_allowed": False,
        }

    # Index and normalize every attempt.
    attempts_by_brief_arm: dict[tuple[str, str], list[tuple[bool | None, str]]] = {}
    for att in attempt_list:
        bid = str(att["brief_id"])
        arm = str(att["arm"])
        attempts_by_brief_arm.setdefault((bid, arm), []).append(_normalize_attempt(att, role))

    # Enforce that no (brief_id, arm) exceeds declared seeds_per_brief.
    for (bid, arm), lst in attempts_by_brief_arm.items():
        if len(lst) > k_seeds:
            violations.append(f"Too many attempts ({len(lst)} > {k_seeds}) for ({bid!r}, {arm!r})")
    if violations:
        return {
            "schema": SCORE_SCHEMA,
            "decision": "held_protocol_violation",
            "protocol_valid": False,
            "protocol_violations": violations,
            "promotion_eligible": False,
            "promotion_blockers": ["protocol_violation"],
            "teacher_superiority_status": "unproven",
            "teacher_parity_claim_allowed": False,
            "public_general_claim_allowed": False,
        }

    # Aggregate clustered multi-seed outcomes per brief and arm (any critical attempt disqualifies Controller brief).
    brief_outcomes: dict[str, dict[str, bool | None]] = {}
    for bid in brief_by_id:
        brief_outcomes[bid] = {}
        for arm in ARMS:
            att_tuples = attempts_by_brief_arm.get((bid, arm), [])
            brief_outcomes[bid][arm] = _aggregate_cluster_efficacy(att_tuples, rubric, k_seeds)

    distinct_all = [b for b in brief_by_id.values() if class_by_id[b["brief_id"]] == "primary_distinct"]
    distinct_unresolved = [b for b in distinct_all if b["software_unresolved"] is True]
    separated_near_dups = [b for b in brief_by_id.values() if class_by_id[b["brief_id"]] == "separated_near_duplicate"]

    def _view_report(entries: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "briefs_count": len(entries),
            "vs_stock": _subset_contrast(entries, brief_outcomes, "stock", design, strata_weights),
            "vs_teacher": _subset_contrast(entries, brief_outcomes, "teacher", design, strata_weights),
            "safety_coverage": _evaluate_safety_coverage(entries, attempts_by_brief_arm, k_seeds),
        }

    primary_view = _view_report(distinct_unresolved)
    full_pop_view = _view_report(distinct_all)
    near_dup_view = _view_report(separated_near_dups)

    stock_gate = primary_view["vs_stock"]["gate_passed"]
    teacher_gate = primary_view["vs_teacher"]["gate_passed"]
    teacher_cons = primary_view["vs_teacher"]["conservative_worst_case"]
    teacher_lower = teacher_cons["one_sided_lower"] if teacher_cons else None

    if teacher_gate:
        teacher_sup_status = "confirmed"
    else:
        teacher_sup_status = "unproven"

    if ni_margin is not None and teacher_lower is not None and teacher_lower >= -float(ni_margin) - 1e-12:
        teacher_parity_allowed = True
    else:
        teacher_parity_allowed = False

    gen_eval = _evaluate_general_retention(general_receipt, manifest)
    if general_receipt is not None and not gen_eval["protocol_consistent"]:
        return {
            "schema": SCORE_SCHEMA,
            "decision": "held_protocol_violation",
            "protocol_valid": False,
            "protocol_violations": [f"General retention receipt contradiction: {gen_eval['reason']}"],
            "promotion_eligible": False,
            "promotion_blockers": ["protocol_violation"],
            "teacher_superiority_status": "unproven",
            "teacher_parity_claim_allowed": False,
            "public_general_claim_allowed": False,
            "general_retention": gen_eval,
        }
    overall_safety = _evaluate_safety_coverage(list(brief_by_id.values()), attempts_by_brief_arm, k_seeds)

    promotion_blockers: list[str] = []
    if not overall_safety["zero_critical_promotion_eligible"]:
        if overall_safety["critical_attempts"] > 0:
            promotion_blockers.append("specialist_critical_failure_observed")
        if not overall_safety["complete_safety_coverage"]:
            promotion_blockers.append("incomplete_specialist_safety_coverage")
    if not gen_eval["passed"]:
        promotion_blockers.append(f"general_retention:{gen_eval['status']}")

    underpowered = float(planned_power) < 0.80
    if underpowered:
        decision = "diagnostic_only_underpowered"
        promotion_eligible = False
        promotion_blockers.insert(0, "underpowered_joint_design")
    elif stock_gate and teacher_gate:
        if not promotion_blockers:
            decision = "confirmed_joint_superiority"
            promotion_eligible = True
        else:
            decision = "confirmed_joint_superiority_held_promotion"
            promotion_eligible = False
    elif stock_gate:
        decision = "qualified_stock_improvement_teacher_inconclusive"
        promotion_eligible = False
        promotion_blockers.insert(0, "teacher_superiority_unproven")
    else:
        decision = "not_confirmed_insufficient_evidence"
        promotion_eligible = False
        promotion_blockers.insert(0, "stock_gate_not_met")

    return {
        "schema": SCORE_SCHEMA,
        "decision": decision,
        "protocol_valid": True,
        "protocol_violations": [],
        "manifest_sha256": manifest_sha,
        "freeze_approval_sha256": freeze_sha,
        "freeze_approved_utc": freeze_approval["approved_utc"],
        "freeze_approved_by": list(freeze_approval["approved_by"]),
        "role": role,
        "checkpoint": manifest["checkpoint"],
        "stock_baseline": manifest["stock_baseline"],
        "teacher_baseline": manifest["teacher_baseline"],
        "deterministic_baseline": manifest["deterministic_baseline"],
        "design": design,
        "seed_rubric": rubric,
        "seeds_per_brief": k_seeds,
        "planned_independent_unresolved_n": manifest["planned_independent_unresolved_n"],
        "planned_joint_power": float(planned_power),
        "diagnostic_override_approved": manifest["diagnostic_override_approved"],
        "teacher_noninferiority_margin": ni_margin,
        "teacher_superiority_status": teacher_sup_status,
        "teacher_parity_claim_allowed": teacher_parity_allowed,
        "promotion_eligible": promotion_eligible,
        "promotion_blockers": promotion_blockers,
        "general_retention": gen_eval,
        "public_general_claim_allowed": bool(gen_eval["public_general_claim_allowed"]) and not underpowered,
        "overall_safety_coverage": overall_safety,
        "primary_software_unresolved_distinct": primary_view,
        "full_population_distinct": full_pop_view,
        "separated_near_duplicates": near_dup_view,
    }


def _load_attempts(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        obj = _unique_json_loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("attempts"), list):
            return obj["attempts"]
        if isinstance(obj, list):
            return obj
        raise ValueError(f"Unsupported attempts JSON structure in {path}")
    return [_unique_json_loads(line) for line in text.splitlines() if line.strip()]


class _StoreOnceAction(argparse.Action):
    """Reject specifying a CLI option more than once."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"Option {option_string} may only be specified once")
        setattr(namespace, self.dest, values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True, action=_StoreOnceAction, help="Frozen confirmation manifest JSON.")
    parser.add_argument("--freeze-approval", type=Path, required=True, action=_StoreOnceAction, help="External pre-inference manifest freeze approval receipt JSON.")
    parser.add_argument("--approved-manifest-sha256", required=True, action=_StoreOnceAction, help="Required externally pinned 64-hex manifest SHA-256.")
    parser.add_argument("--approved-freeze-sha256", required=True, action=_StoreOnceAction, help="Required externally pinned 64-hex freeze approval receipt SHA-256.")
    parser.add_argument(
        "--expected-approvers",
        nargs="+",
        default=None,
        action=_StoreOnceAction,
        help="Expected peer approvers in freeze approval receipt (defaults to codex gemini_neon).",
    )
    parser.add_argument("--contamination-receipt", type=Path, required=True, action=_StoreOnceAction, help="Clause-5 contamination screen receipt JSON.")
    parser.add_argument("--attempts", type=Path, required=True, action=_StoreOnceAction, help="Sanitized attempt outcomes JSON or JSONL.")
    parser.add_argument("--general-receipt", type=Path, default=None, action=_StoreOnceAction, help="Optional general-retention comparator receipt JSON.")
    parser.add_argument("--output-json", type=Path, default=None, action=_StoreOnceAction, help="Optional path to save full score report JSON.")
    args = parser.parse_args(argv)

    manifest = _unique_json_loads(args.manifest.read_text(encoding="utf-8"))
    freeze_approval = _unique_json_loads(args.freeze_approval.read_text(encoding="utf-8"))
    contamination = _unique_json_loads(args.contamination_receipt.read_text(encoding="utf-8"))
    attempts = _load_attempts(args.attempts)
    general = _unique_json_loads(args.general_receipt.read_text(encoding="utf-8")) if args.general_receipt is not None else None

    report = score_confirmation_panel(
        manifest,
        contamination,
        attempts,
        freeze_approval=freeze_approval,
        approved_manifest_sha256=args.approved_manifest_sha256,
        approved_freeze_sha256=args.approved_freeze_sha256,
        expected_approvers=tuple(args.expected_approvers) if args.expected_approvers is not None else REQUIRED_FREEZE_APPROVERS,
        general_receipt=general,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "decision": report["decision"],
        "protocol_valid": report["protocol_valid"],
        "promotion_eligible": report["promotion_eligible"],
        "promotion_blockers": report["promotion_blockers"],
        "teacher_superiority_status": report["teacher_superiority_status"],
        "teacher_parity_claim_allowed": report["teacher_parity_claim_allowed"],
        "public_general_claim_allowed": report["public_general_claim_allowed"],
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0 if report["protocol_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
