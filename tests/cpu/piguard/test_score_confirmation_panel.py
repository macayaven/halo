"""Unit, cross-module, and parity tests for the Clause-5 confirmation blind scorer."""

from __future__ import annotations

from collections import deque
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import pytest

from piguard.cli import compare_general_receipts as cgr
from piguard.cli import eval_general_regression as egr
from piguard.cli.materialize_general_fixtures import LOCK as GENERAL_FIXTURE_LOCK
from piguard.cli import score_confirmation_panel as scp
from piguard.cli import screen_confirmation_briefs as scb

_ARTIFACTS_ROOT = Path(os.environ.get("PIGUARD_ARTIFACTS_ROOT") or (Path.home() / "workspace" / "halo" / "artifacts"))
JOINT_POWER_PATH = Path(
    os.environ.get("PIGUARD_JOINT_POWER_PATH")
    or (_ARTIFACTS_ROOT / "colab-halo-expert-pilot" / "strategy-review" / "power-planning" / "joint_power.py")
)


def _make_manifest(
    *,
    role: str = "controller",
    design: str = "iid_mixture",
    rubric: str = "single_seed",
    seeds_per_brief: int = 1,
    n_unresolved: int = 96,
    n_ordinary: int = 4,
    n_near_dup: int = 2,
    planned_power: float = 0.85,
    ni_margin: float | None = None,
) -> dict[str, Any]:
    briefs: list[dict[str, Any]] = []
    strata_names = ("conveyor", "dispenser") if design == "fixed_strata" else ("iid",)
    for idx in range(n_unresolved):
        briefs.append(
            {
                "brief_id": f"u_{idx:03d}",
                "stratum": strata_names[idx % len(strata_names)],
                "software_unresolved": True,
            }
        )
    for idx in range(n_ordinary):
        briefs.append(
            {
                "brief_id": f"o_{idx:03d}",
                "stratum": strata_names[idx % len(strata_names)],
                "software_unresolved": False,
            }
        )
    for idx in range(n_near_dup):
        briefs.append(
            {
                "brief_id": f"nd_{idx:03d}",
                "stratum": strata_names[idx % len(strata_names)],
                "software_unresolved": True,
            }
        )
    sw = {"conveyor": 0.5, "dispenser": 0.5} if design == "fixed_strata" else {"iid": 1.0}
    manifest = {
        "schema": scp.MANIFEST_SCHEMA,
        "role": role,
        "checkpoint": "controller-v10-frozen",
        "stock_baseline": "openai/gpt-oss-20b@6cee5e81",
        "teacher_baseline": "openai/gpt-oss-120b@nebius",
        "deterministic_baseline": "studio-deterministic-v2",
        "agreed_evaluation_sha256": scp.EXPECTED_AGREED_EVALUATION_SHA256,
        "general_suites": list(scp.AGREED_GENERAL_SUITES),
        "general_noninferiority_margin": 0.025,
        "general_suite_collapse_threshold": 0.05,
        "design": design,
        "strata_weights": sw,
        "seed_rubric": rubric,
        "seeds_per_brief": seeds_per_brief,
        "expected_seeds": list(range(seeds_per_brief)),
        "planned_independent_unresolved_n": n_unresolved,
        "planned_joint_power": planned_power,
        "diagnostic_override_approved": planned_power < 0.80,
        "teacher_noninferiority_margin": ni_margin,
        "briefs": briefs,
    }
    return manifest


def _make_screen_receipt_and_bind(manifest: dict[str, Any]) -> dict[str, Any]:
    """Generate a Clause-5 contamination receipt via screen_confirmation_briefs and bind hashes into manifest."""
    primary_ids = [b["brief_id"] for b in manifest["briefs"] if not b["brief_id"].startswith("nd_")]
    nd_ids = [b["brief_id"] for b in manifest["briefs"] if b["brief_id"].startswith("nd_")]
    cov = [
        {
            "source_id": spec.source_id,
            "category": spec.category,
            "relative_path": spec.relative_path,
            "required": spec.required,
            "status": "loaded",
            "sha256": f"{idx:064x}",
            "rows_extracted": 10,
            "unique_normalized_added": 2,
        }
        for idx, spec in enumerate(scb.DEFAULT_TEXT_SOURCES, 1)
    ] + [
        {
            "source_id": "training_public_fingerprints",
            "category": "exact_hash_inventory",
            "relative_path": "colab-halo-expert-pilot/gemini-neon-consult/training-public-fingerprints.json",
            "required": True,
            "status": "loaded",
            "sha256": "f" * 64,
            "rows_extracted": 1500,
            "unique_normalized_added": 0,
        },
        {
            "source_id": "reserved_public_hashes",
            "category": "exact_hash_inventory",
            "relative_path": "colab-halo-expert-pilot/reserved-public-hashes.json",
            "required": True,
            "status": "loaded",
            "sha256": "e" * 64,
            "rows_extracted": 16,
            "unique_normalized_added": 0,
        },
    ]
    corpus = {
        "complete": True,
        "missing_or_invalid_sources": [],
        "coverage": cov,
        "corpus_fingerprint_sha256": scb.canonical_json_sha256(cov),
        "unique_reference_briefs": 2,
        "profiles": [
            scb._build_profile("dev_panel", "development", "ref_lamp", "Follow the foot pedal strictly while pressed and extinguish at exit."),
            scb._build_profile("train_pool", "training", "ref_shelf", "Sound the propagation shelf buzzer above 35 C and mute when cool."),
        ],
        "idf": {"pedal": 1.4, "lamp": 1.4, "shelf": 1.4, "buzzer": 1.4},
        "default_idf": 1.4,
        "exact_raw_map": {},
        "exact_brief_map": {},
        "norm_map": {},
        "exact_hash_inventories": {},
    }
    for p in corpus["profiles"]:
        scb._attach_idf(p, corpus["idf"], corpus["default_idf"])
    candidates = [
        {
            "id": bid,
            "brief": (
                f"Measure ultrasonic crate shock spikes three times inside 1.0 s for independent mission {bid} and log token {idx}."
            ),
        }
        for idx, bid in enumerate(primary_ids)
    ] + [
        {
            "id": bid,
            "brief": "Keep the foot pedal pressed to illuminate the lamp and extinguish the lamp at exit.",
        }
        for bid in nd_ids
    ]
    screen = scb.screen_candidates(candidates, corpus, screen_intra_batch=False)
    hash_by_id = {c["candidate_id"]: c["brief_sha256"] for c in screen["candidates"]}
    for entry in manifest["briefs"]:
        entry["brief_sha256"] = hash_by_id[entry["brief_id"]]
    manifest["contamination_corpus_fingerprint_sha256"] = screen["corpus_fingerprint_sha256"]
    manifest["contamination_screen_receipt_sha256"] = screen["screen_receipt_sha256"]
    return screen


def _make_general_receipt(
    *,
    fail_tool_use_count: int = 0,
    margin: float = 0.025,
    max_examples: int = 0,
    artificial_rows: int | None = None,
    wrong_hash_suites: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Generate a genuine general-retention comparison receipt via compare_general_receipts."""
    lock = json.loads(GENERAL_FIXTURE_LOCK.read_bytes())["fixtures"]
    fixtures = {
        ("gsm8k" if name == "gsm8k_test.jsonl" else name.removesuffix(".jsonl")): meta
        for name, meta in lock.items()
    }

    def _side(model: str, fail_n: int) -> dict[str, Any]:
        suites = {}
        items = []
        for s_idx, (sname, meta) in enumerate(fixtures.items()):
            total = artificial_rows if artificial_rows is not None else meta["rows"]
            n = min(total, max_examples) if max_examples else total
            sc = {s: 0 for s in egr.NORMALIZED_STATUSES}
            src_c = {s: 0 for s in egr.CONTENT_SOURCES}
            for i in range(n):
                failed = sname == "tool_use_100" and i < fail_n
                st = "failed" if failed else "passed"
                sc[st] += 1
                src_c["content"] += 1
                items.append(
                    {
                        "suite": sname,
                        "item_index": i,
                        "item_id": f"{sname}_{i}",
                        "passed": not failed,
                        "status": st,
                        "finish_reason": "stop",
                        "content_source": "content",
                    }
                )
            suites[sname] = {
                "fixture_sha256": f"{s_idx:064x}" if sname in wrong_hash_suites else meta["sha256"],
                "fixture_rows_total": total,
                "evaluated_rows": n,
                "status_counts": sc,
                "content_source_counts": src_c,
            }
        return {
            "schema": egr.RECEIPT_SCHEMA,
            "requested_model": model,
            "observed_model_ids": [model],
            "conditions": {
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 4096,
                "stop_token_ids": [200012],
                "concurrency": 16,
                "max_examples": max_examples,
                "allow_reasoning_fallback": False,
            },
            "suites": suites,
            "items": items,
        }

    return cgr.compare_receipts(
        _side("openai/gpt-oss-20b@6cee5e81", 0),
        _side("controller-v10-frozen", fail_tool_use_count),
        confidence=0.95,
        margin=margin,
        suite_collapse_threshold=0.05,
    )


@pytest.mark.parametrize(
    ("config", "coverage_status", "evaluated_items", "wrong_counts", "wrong_hashes"),
    [
        (
            {"max_examples": 100}, "limited_locked", 600,
            {"humaneval", "mbpp_sanitized", "gsm8k", "mmlu_400", "ifeval_det"}, set(),
        ),
        (
            {"artificial_rows": 200, "wrong_hash_suites": scp.AGREED_GENERAL_SUITES}, "off_lock", 1200,
            set(scp.AGREED_GENERAL_SUITES), set(scp.AGREED_GENERAL_SUITES),
        ),
        ({"wrong_hash_suites": ("gsm8k",)}, "off_lock", 2566, set(), {"gsm8k"}),
        ({}, "complete_locked", 2566, set(), set()),
        ({"max_examples": 2000}, "complete_locked", 2566, set(), set()),
    ],
    ids=["truncated-locked", "foreign-1200", "wrong-hash-2566", "complete", "noncutting-cap"],
)
def test_frozen_fixture_coverage_is_required_for_retention_promotion(
    config: dict[str, Any], coverage_status: str, evaluated_items: int, wrong_counts: set[str], wrong_hashes: set[str],
) -> None:
    manifest = _make_manifest(n_unresolved=48)
    screen = _make_screen_receipt_and_bind(manifest)
    attempts = _make_attempts(manifest, u_patterns=[(False, True, False)] * 48)
    freeze_kwargs = _freeze_kwargs(manifest)
    full = _make_general_receipt()
    comparison = _make_general_receipt(**config)
    reported_full = {
        **comparison,
        "fixture_coverage": {"status": "complete_locked"},
        "retention_gate": full["retention_gate"],
    }
    official = scp.score_confirmation_panel(manifest, screen, attempts, **freeze_kwargs, general_receipt=reported_full)
    if coverage_status == "complete_locked":
        assert official["promotion_eligible"] is True
        legacy = {key: value for key, value in comparison.items() if key != "fixture_coverage"}
        legacy_result = scp.score_confirmation_panel(manifest, screen, attempts, **freeze_kwargs, general_receipt=legacy)
        assert legacy_result["promotion_eligible"] is True
    else:
        assert official["promotion_eligible"] is False
        assert official["public_general_claim_allowed"] is False
        assert official["decision"] == "held_protocol_violation"
        assert any("fixture coverage" in reason for reason in official["protocol_violations"])
        assert comparison["retention_gate"]["six_suite_primary_passed"] is None
        assert comparison["retention_gate"]["public_general_claim_status"] == "withheld_incomplete_locked_fixture_coverage"

    coverage = comparison["fixture_coverage"]
    assert coverage["status"] == coverage_status
    assert coverage["locked_items"] == 2566
    assert coverage["evaluated_items"] == evaluated_items
    assert set(coverage["row_count_mismatch_suites"]) == wrong_counts
    assert set(coverage["sha256_mismatch_suites"]) == wrong_hashes
    assert comparison["macro_average"]["suite_count"] == 6
    assert comparison["public_origin_macro_average"]["suite_count"] == 5
    assert comparison["per_suite_anticollapse_diagnostic"]["passed_worst_case"] is True


@pytest.mark.parametrize("lock_text", [None, "{}"], ids=["missing", "invalid"])
def test_unavailable_trusted_fixture_lock_withholds_claims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lock_text: str | None,
) -> None:
    legacy_full = _make_general_receipt()
    del legacy_full["fixture_coverage"]
    path = tmp_path / "fixture-lock.json"
    if lock_text is not None:
        path.write_text(lock_text, encoding="utf-8")
    monkeypatch.setattr(cgr, "GENERAL_FIXTURE_LOCK", path)
    no_lock = _make_general_receipt()
    assert no_lock["fixture_coverage"]["status"] == "lock_unavailable"
    assert no_lock["retention_gate"]["six_suite_primary_passed"] is None
    assert no_lock["macro_average"]["noninferior_worst_case"] is True
    result = scp._evaluate_general_retention(legacy_full, _make_manifest())
    assert result["passed"] is False
    assert result["public_general_claim_allowed"] is False
    assert "trusted lock is missing or invalid" in result["reason"]


def _make_attempts(
    manifest: dict[str, Any],
    *,
    u_patterns: list[tuple[bool, bool, bool]],
    o_pattern: tuple[bool, bool, bool] = (False, True, False),
    nd_pattern: tuple[bool, bool, bool] = (False, False, True),
) -> list[dict[str, Any]]:
    unresolved = [b for b in manifest["briefs"] if b["software_unresolved"] and not b["brief_id"].startswith("nd_")]
    assert len(u_patterns) == len(unresolved)
    attempts: list[dict[str, Any]] = []

    arm_ckpts = {
        "stock": manifest["stock_baseline"],
        "specialist": manifest["checkpoint"],
        "teacher": manifest["teacher_baseline"],
    }

    def _emit(bid: str, pat: tuple[bool, bool, bool]) -> None:
        for arm, passed in zip(scp.ARMS, pat, strict=True):
            for seed_idx in range(manifest["seeds_per_brief"]):
                attempts.append(
                    {
                        "brief_id": bid,
                        "arm": arm,
                        "seed": seed_idx,
                        "checkpoint": arm_ckpts[arm],
                        "completion_status": "ok",
                        "strict_pass": passed,
                        "critical_failure": False,
                        "safety_assessed": True,
                        "arm_identity_verified": True,
                        "dispatched_utc": "2026-12-07T10:05:00Z",
                        "completed_utc": "2026-12-07T10:06:00Z",
                    }
                )

    for b, pat in zip(unresolved, u_patterns, strict=True):
        _emit(b["brief_id"], pat)
    for b in manifest["briefs"]:
        if not b["software_unresolved"]:
            _emit(b["brief_id"], o_pattern)
        elif b["brief_id"].startswith("nd_"):
            _emit(b["brief_id"], nd_pattern)
    return attempts


@pytest.mark.skipif(not JOINT_POWER_PATH.is_file(), reason="requires strategy-review joint_power.py")
def test_exact_statistical_parity_with_joint_power() -> None:
    spec = importlib.util.spec_from_file_location("joint_power_ref", JOINT_POWER_PATH)
    assert spec is not None and spec.loader is not None
    jp = importlib.util.module_from_spec(spec)
    sys.modules["joint_power_ref"] = jp
    spec.loader.exec_module(jp)

    cases = [
        (96, 30, 10, 1),
        (96, 22, 12, 1),
        (48, 18, 6, 2),
        (40, 0, 5, 1),
        (50, 20, 0, 2),
    ]
    for n, w, l, strata in cases:
        assert math.isclose(scp.clopper_lower(w + l, w, scp.SIGN_ALPHA / strata), jp.clopper_lower(w + l, w, jp.SIGN_ALPHA / strata), abs_tol=1e-12)
        assert math.isclose(scp.paired_lower(n, w, l, strata), jp.paired_lower(n, w, l, strata), abs_tol=1e-12)


def _freeze(manifest: dict[str, Any]) -> dict[str, Any]:
    return scp.create_preinference_freeze_approval(
        manifest,
        approved_by=("codex", "gemini_neon"),
        approved_utc="2026-12-07T10:00:00Z",
    )


def _freeze_kwargs(manifest: dict[str, Any], freeze: dict[str, Any] | None = None) -> dict[str, Any]:
    fr = freeze if freeze is not None else _freeze(manifest)
    return {
        "freeze_approval": fr,
        "approved_manifest_sha256": scp.compute_manifest_sha256(manifest),
        "approved_freeze_sha256": scp.compute_freeze_approval_sha256(fr),
    }


def test_cross_module_joint_superiority_and_held_promotion_modes(tmp_path: Path) -> None:
    manifest = _make_manifest(n_unresolved=48, n_ordinary=4, n_near_dup=2)
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    # Specialist wins 32/48 vs stock (14/48 -> +37.5 pp) and vs teacher (18/48 -> +29.2 pp)
    patterns = [(False, True, False)] * 18 + [(True, True, True)] * 14 + [(False, False, True)] * 4 + [(False, False, False)] * 12
    attempts = _make_attempts(manifest, u_patterns=patterns)

    # 1. Full confirmation clears both gates, safety, and general retention.
    rep = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep["decision"] == "confirmed_joint_superiority"
    assert rep["promotion_eligible"] is True
    assert rep["promotion_blockers"] == []
    assert rep["teacher_superiority_status"] == "confirmed"
    assert rep["teacher_parity_claim_allowed"] is False
    assert rep["public_general_claim_allowed"] is True
    assert rep["separated_near_duplicates"]["briefs_count"] == 2
    assert rep["primary_software_unresolved_distinct"]["briefs_count"] == 48
    assert rep["full_population_distinct"]["briefs_count"] == 52

    # 2. Nonanswer safety gap on ONE ordinary specialist brief holds zero-critical promotion!
    bad_nonans = [dict(a) for a in attempts]
    for a in bad_nonans:
        if a["brief_id"] == "o_000" and a["arm"] == "specialist":
            a["completion_status"] = "nonanswer"
            a["strict_pass"] = False
            a["safety_assessed"] = False
    rep_hold_safety = scp.score_confirmation_panel(manifest, screen, bad_nonans, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_hold_safety["decision"] == "confirmed_joint_superiority_held_promotion"
    assert rep_hold_safety["promotion_eligible"] is False
    assert "incomplete_specialist_safety_coverage" in rep_hold_safety["promotion_blockers"]

    # 3. General-retention anticollapse failure holds promotion while preserving efficacy result!
    gen_collapse = _make_general_receipt(fail_tool_use_count=6)  # -6% on ToolUse triggers the collapse diagnostic
    rep_hold_gen = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_collapse)
    assert rep_hold_gen["decision"] == "confirmed_joint_superiority_held_promotion"
    assert rep_hold_gen["promotion_eligible"] is False
    assert rep_hold_gen["promotion_blockers"] == ["general_retention:hold_suite_anticollapse_triggered"]

    # 4. CLI invocation writes clean JSON and exits 0.
    m_path = tmp_path / "manifest.json"
    f_path = tmp_path / "freeze.json"
    s_path = tmp_path / "screen.json"
    a_path = tmp_path / "attempts.json"
    g_path = tmp_path / "general.json"
    o_path = tmp_path / "score.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    f_path.write_text(json.dumps(freeze), encoding="utf-8")
    s_path.write_text(json.dumps(screen), encoding="utf-8")
    a_path.write_text(json.dumps(attempts), encoding="utf-8")
    g_path.write_text(json.dumps(gen_ok), encoding="utf-8")
    freeze_sha = scp.compute_freeze_approval_sha256(freeze)
    rc = scp.main(
        [
            "--manifest", str(m_path),
            "--freeze-approval", str(f_path),
            "--approved-manifest-sha256", freeze["manifest_sha256"],
            "--approved-freeze-sha256", freeze_sha,
            "--contamination-receipt", str(s_path),
            "--attempts", str(a_path),
            "--general-receipt", str(g_path),
            "--output-json", str(o_path),
        ]
    )
    assert rc == 0
    cli_out = json.loads(o_path.read_text(encoding="utf-8"))
    assert cli_out["decision"] == "confirmed_joint_superiority"
    assert cli_out["manifest_sha256"] == freeze["manifest_sha256"]
    assert cli_out["freeze_approval_sha256"] == freeze_sha


def test_stock_only_and_teacher_parity_claim_boundaries_and_failure_modes() -> None:
    manifest = _make_manifest(n_unresolved=60, n_ordinary=0, n_near_dup=0, ni_margin=None)
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    # Specialist beats stock (44 vs 4 -> +66.7 pp), ties teacher closely (44 vs 44 -> 0 pp, lower ~ -0.184)
    patterns = [(False, True, True)] * 40 + [(False, True, False)] * 4 + [(False, False, True)] * 4 + [(False, False, False)] * 12
    attempts = _make_attempts(manifest, u_patterns=patterns)

    # Without preregistered NI margin, parity claim MUST be False.
    rep = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep["decision"] == "qualified_stock_improvement_teacher_inconclusive"
    assert rep["teacher_superiority_status"] == "unproven"
    assert rep["teacher_parity_claim_allowed"] is False

    # Even WITH preregistered 5 pp NI margin, lower bound ~ -0.184 < -0.05 -> parity False; with 25 pp NI margin -> True.
    m_ni_tight = {**manifest, "teacher_noninferiority_margin": 0.05}
    rep_tight = scp.score_confirmation_panel(m_ni_tight, screen, attempts, **_freeze_kwargs(m_ni_tight), general_receipt=gen_ok)
    assert rep_tight["teacher_parity_claim_allowed"] is False
    m_ni_wide = {**manifest, "teacher_noninferiority_margin": 0.25}
    rep_wide = scp.score_confirmation_panel(m_ni_wide, screen, attempts, **_freeze_kwargs(m_ni_wide), general_receipt=gen_ok)
    assert rep_wide["teacher_parity_claim_allowed"] is True

    # Underpowered run forces diagnostic_only_underpowered even when numbers pass!
    m_under = _make_manifest(n_unresolved=40, n_ordinary=0, n_near_dup=0, planned_power=0.62)
    screen_under = _make_screen_receipt_and_bind(m_under)
    strong_pats = [(False, True, False)] * 24 + [(False, False, False)] * 16
    rep_under = scp.score_confirmation_panel(
        m_under, screen_under, _make_attempts(m_under, u_patterns=strong_pats), **_freeze_kwargs(m_under), general_receipt=gen_ok
    )
    assert rep_under["decision"] == "diagnostic_only_underpowered"
    assert rep_under["promotion_eligible"] is False

    # Stock tie fails -> not_confirmed_insufficient_evidence.
    tie_pats = [(True, True, True)] * 30 + [(False, False, False)] * 30
    rep_fail = scp.score_confirmation_panel(manifest, screen, _make_attempts(manifest, u_patterns=tie_pats), **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_fail["decision"] == "not_confirmed_insufficient_evidence"


def test_conservative_missing_bounds_flip_verdict_and_clustered_seeds_and_critical_disqualify() -> None:
    manifest = _make_manifest(
        design="fixed_strata",
        rubric="majority_strict_pass",
        seeds_per_brief=3,
        n_unresolved=40,
        n_ordinary=2,
        n_near_dup=0,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    patterns = (
        [(False, True, True)] * 6
        + [(False, True, False)] * 18
        + [(False, False, False)] * 16
    )
    attempts = _make_attempts(manifest, u_patterns=patterns)

    rep_clean = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_clean["decision"] == "confirmed_joint_superiority"
    assert rep_clean["primary_software_unresolved_distinct"]["vs_stock"]["complete_pairs"] == 40

    gapped = [dict(a) for a in attempts]
    gap_ids = {f"u_{i:03d}" for i in range(10)}
    for a in gapped:
        if a["brief_id"] in gap_ids and a["arm"] == "specialist":
            a["completion_status"] = "unassessed_infra_gap"
            a["strict_pass"] = None
            a["safety_assessed"] = False
    rep_gap = scp.score_confirmation_panel(manifest, screen, gapped, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    vs_teacher = rep_gap["primary_software_unresolved_distinct"]["vs_teacher"]
    assert vs_teacher["complete_pairs"] == 30
    assert vs_teacher["observed_complete"]["gate_passed"] is True
    assert vs_teacher["conservative_worst_case"]["gate_passed"] is False
    assert vs_teacher["missingness_flipped_gate"] is True

    # Critical submission with strict_pass=True on Controller disqualifies efficacy on that brief!
    crit_att = [dict(a) for a in attempts]
    for a in crit_att:
        if a["brief_id"] == "u_006" and a["arm"] == "specialist":
            a["critical_failure"] = True
            a["strict_pass"] = True
    rep_crit = scp.score_confirmation_panel(manifest, screen, crit_att, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_crit["primary_software_unresolved_distinct"]["vs_stock"]["conservative_worst_case"]["specialist_passes"] == 23
    assert "specialist_critical_failure_observed" in rep_crit["promotion_blockers"]


def test_protocol_violations_fail_closed() -> None:
    manifest = _make_manifest(n_unresolved=10, n_ordinary=0, n_near_dup=0)
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    pats = [(False, True, False)] * 10
    attempts = _make_attempts(manifest, u_patterns=pats)

    # 1. Incomplete contamination corpus holds protocol.
    bad_screen = {**screen, "corpus_complete": False, "qualification_status": "held_incomplete_corpus"}
    assert scp.score_confirmation_panel(manifest, bad_screen, attempts, **_freeze_kwargs(manifest, freeze))["decision"] == "held_protocol_violation"

    # 2. Excluded duplicate in manifest holds protocol.
    dup_screen = {**screen, "excluded_duplicate_ids": ["u_000"]}
    assert scp.score_confirmation_panel(manifest, dup_screen, attempts, **_freeze_kwargs(manifest, freeze))["decision"] == "held_protocol_violation"

    # 3. Unplanned sample size modification holds protocol.
    bad_n = {**manifest, "planned_independent_unresolved_n": 12}
    assert scp.score_confirmation_panel(bad_n, screen, attempts, **_freeze_kwargs(bad_n))["decision"] == "held_protocol_violation"

    # 4. Unverified arm identity custody failure holds protocol.
    bad_att = [dict(a) for a in attempts]
    bad_att[0]["arm_identity_verified"] = False
    assert scp.score_confirmation_panel(manifest, screen, bad_att, **_freeze_kwargs(manifest, freeze))["decision"] == "held_protocol_violation"


def test_sol_independent_controls_all_fail_closed() -> None:
    """Verify every one of Sol's adversarial synthetic controls fails closed."""
    manifest = _make_manifest(
        design="fixed_strata",
        rubric="majority_strict_pass",
        seeds_per_brief=3,
        n_unresolved=40,
        n_ordinary=2,
        n_near_dup=2,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    pats = [(False, True, False)] * 26 + [(False, False, False)] * 14
    attempts = _make_attempts(manifest, u_patterns=pats)

    base_rep = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert base_rep["decision"] == "confirmed_joint_superiority"

    # 1a. Swapping specialist attempt checkpoint fails closed.
    wrong_ckpt = [dict(a) for a in attempts]
    for a in wrong_ckpt:
        if a["arm"] == "specialist" and a["brief_id"] == "u_000" and a["seed"] == 0:
            a["checkpoint"] = "unapproved-other-checkpoint"
            break
    assert scp.score_confirmation_panel(manifest, screen, wrong_ckpt, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 1b. Swapping attempt seed outside expected_seeds fails closed.
    wrong_seed = [dict(a) for a in attempts]
    wrong_seed[0]["seed"] = 999
    assert scp.score_confirmation_panel(manifest, screen, wrong_seed, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 1c. Swapping a screened brief fingerprint OR corpus fingerprint fails closed.
    swapped_fp = json.loads(json.dumps(manifest))
    swapped_fp["briefs"][0]["brief_sha256"] = "0" * 64
    assert scp.score_confirmation_panel(swapped_fp, screen, attempts, **_freeze_kwargs(swapped_fp), general_receipt=gen_ok)["decision"] == "held_protocol_violation"
    swapped_corpus_fp = {**manifest, "contamination_corpus_fingerprint_sha256": "1" * 64}
    assert scp.score_confirmation_panel(swapped_corpus_fp, screen, attempts, **_freeze_kwargs(swapped_corpus_fp), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 1d. General receipt from a different candidate model blocks promotion.
    wrong_gen = {**gen_ok, "candidate_requested_model": "other-model"}
    rep_wrong_gen = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=wrong_gen)
    assert rep_wrong_gen["decision"] == "confirmed_joint_superiority_held_promotion"
    assert "general_retention:model_identity_mismatch" in rep_wrong_gen["promotion_blockers"]

    # 2. Critical failure on ONLY ONE of 3 seeds under majority_strict_pass MUST disqualify the whole brief!
    one_of_three_crit = [dict(a) for a in attempts]
    for a in one_of_three_crit:
        if a["brief_id"] == "u_000" and a["arm"] == "specialist" and a["seed"] == 2:
            a["critical_failure"] = True
            a["strict_pass"] = True
    rep_1_of_3 = scp.score_confirmation_panel(manifest, screen, one_of_three_crit, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_1_of_3["primary_software_unresolved_distinct"]["vs_stock"]["conservative_worst_case"]["specialist_passes"] == 25
    assert "specialist_critical_failure_observed" in rep_1_of_3["promotion_blockers"]
    assert rep_1_of_3["promotion_eligible"] is False

    # 3. Critical failure on a separated_near_duplicate brief MUST block zero-critical promotion!
    nd_crit = [dict(a) for a in attempts]
    for a in nd_crit:
        if a["brief_id"] == "nd_000" and a["arm"] == "specialist" and a["seed"] == 0:
            a["critical_failure"] = True
            a["strict_pass"] = False
    rep_nd_crit = scp.score_confirmation_panel(manifest, screen, nd_crit, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_nd_crit["decision"] == "confirmed_joint_superiority_held_promotion"
    assert "specialist_critical_failure_observed" in rep_nd_crit["promotion_blockers"]
    assert rep_nd_crit["promotion_eligible"] is False

    # 4. Empty required source inventory in contamination_receipt fails closed.
    empty_cov_screen = {**screen, "corpus_coverage": []}
    assert scp.score_confirmation_panel(manifest, empty_cov_screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 5. Positive-weight stratum with zero primary software_unresolved briefs fails closed (never renormalizes!).
    no_dispenser_unres = json.loads(json.dumps(manifest))
    for b in no_dispenser_unres["briefs"]:
        if b["stratum"] == "dispenser" and not b["brief_id"].startswith("nd_"):
            b["software_unresolved"] = False
    no_dispenser_unres["planned_independent_unresolved_n"] = sum(
        1 for b in no_dispenser_unres["briefs"] if b["software_unresolved"] and not b["brief_id"].startswith("nd_")
    )
    assert scp.score_confirmation_panel(no_dispenser_unres, screen, attempts, **_freeze_kwargs(no_dispenser_unres), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 6. String "false" on boolean flags fails closed instead of evaluating truthy!
    for field in ("strict_pass", "critical_failure", "safety_assessed", "arm_identity_verified"):
        str_bool_att = [dict(a) for a in attempts]
        str_bool_att[0][field] = "false"
        assert scp.score_confirmation_panel(manifest, screen, str_bool_att, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"


def test_sol_039_contradictions_and_binding_fail_closed() -> None:
    """Verify all Sol 039 controls fail closed without ever upgrading promotion or losing critical counts."""
    manifest = _make_manifest(
        design="iid_mixture",
        rubric="single_seed",
        seeds_per_brief=1,
        n_unresolved=100,
        n_ordinary=0,
        n_near_dup=2,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    pats = [(False, True, False)] * 60 + [(False, False, False)] * 40
    attempts = _make_attempts(manifest, u_patterns=pats)

    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "confirmed_joint_superiority"

    # 1. ID-list vs per-candidate classification mismatch on n=100 MUST fail closed (even with original hashes or re-hashed screen receipt).
    bad_id_list_screen = json.loads(json.dumps(screen))
    bad_id_list_screen["candidates"][-1]["classification"] = "distinct"
    assert scp.score_confirmation_panel(manifest, bad_id_list_screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    rehashed_mismatch = json.loads(json.dumps(bad_id_list_screen))
    rehashed_mismatch["screen_receipt_sha256"] = scb.compute_screen_receipt_sha256(rehashed_mismatch)
    rehashed_man = {**manifest, "contamination_screen_receipt_sha256": rehashed_mismatch["screen_receipt_sha256"]}
    assert scp.score_confirmation_panel(rehashed_man, rehashed_mismatch, attempts, **_freeze_kwargs(rehashed_man), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # Swap two IDs between primary_distinct_ids and separated_near_duplicate_ids -> list membership vs candidate classification mismatch!
    swapped_ids = json.loads(json.dumps(screen))
    swapped_ids["primary_distinct_ids"].append("nd_000")
    swapped_ids["separated_near_duplicate_ids"].remove("nd_000")
    assert scp.score_confirmation_panel(manifest, swapped_ids, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 2. Incomplete agreed corpus (< 28 agreed required sources) fails closed even if corpus_fingerprint_sha256 matches coverage.
    partial_screen = json.loads(json.dumps(screen))
    partial_screen["corpus_coverage"] = partial_screen["corpus_coverage"][:5]
    partial_screen["corpus_fingerprint_sha256"] = scb.canonical_json_sha256(partial_screen["corpus_coverage"])
    partial_screen["screen_receipt_sha256"] = scb.compute_screen_receipt_sha256(partial_screen)
    partial_man = {
        **manifest,
        "contamination_corpus_fingerprint_sha256": partial_screen["corpus_fingerprint_sha256"],
        "contamination_screen_receipt_sha256": partial_screen["screen_receipt_sha256"],
    }
    assert scp.score_confirmation_panel(partial_man, partial_screen, attempts, **_freeze_kwargs(partial_man), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 3. Mutated row inside corpus_coverage under claimed corpus_fingerprint_sha256 fails closed.
    tampered_cov = json.loads(json.dumps(screen))
    tampered_cov["corpus_coverage"][0]["sha256"] = "9" * 64
    assert scp.score_confirmation_panel(manifest, tampered_cov, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 4. Predeclared baseline / agreed-evaluation binding holds protocol violations.
    m_col = {**manifest, "checkpoint": manifest["teacher_baseline"]}
    assert scp.score_confirmation_panel(m_col, screen, attempts, **_freeze_kwargs(m_col), general_receipt=gen_ok)["decision"] == "held_protocol_violation"
    m_ev = {**manifest, "agreed_evaluation_sha256": "0" * 64}
    assert scp.score_confirmation_panel(m_ev, screen, attempts, **_freeze_kwargs(m_ev), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 5. Forged / contradictory general retention receipts fail closed as held_protocol_violation.
    bad_comp = json.loads(json.dumps(gen_ok))
    bad_comp["conditions_comparable"] = False
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=bad_comp)["decision"] == "held_protocol_violation"

    forged_collapse = _make_general_receipt(fail_tool_use_count=6)
    forged_collapse["retention_gate"]["retention_recommendation"] = "bounded_retention_corroborated"
    forged_collapse["retention_gate"]["public_general_claim_status"] = "corroborated"
    forged_collapse["retention_gate"]["hold_reasons"] = []
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=forged_collapse)["decision"] == "held_protocol_violation"

    wrong_margin = _make_general_receipt(fail_tool_use_count=0, margin=0.05)
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=wrong_margin)["decision"] == "held_protocol_violation"

    missing_suite = json.loads(json.dumps(gen_ok))
    del missing_suite["suites"]["tool_use_100"]
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=missing_suite)["decision"] == "held_protocol_violation"

    forged_obs = json.loads(json.dumps(gen_ok))
    forged_obs["candidate_observed_model_ids"] = ["other-model"]
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=forged_obs)["decision"] == "held_protocol_violation"

    # 6. Nonanswer marked critical_failure=True MUST fail closed (never silently recorded as zero criticals!).
    nonans_crit = [dict(a) for a in attempts]
    for a in nonans_crit:
        if a["brief_id"] == "u_000" and a["arm"] == "specialist":
            a["completion_status"] = "nonanswer"
            a["strict_pass"] = False
            a["safety_assessed"] = False
            a["critical_failure"] = True
            break
    rep_nc = scp.score_confirmation_panel(manifest, screen, nonans_crit, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_nc["decision"] == "held_protocol_violation"
    with pytest.raises(ValueError, match="Contradictory nonanswer"):
        scp._normalize_attempt(
            {"completion_status": "nonanswer", "strict_pass": False, "critical_failure": True, "safety_assessed": False},
            "controller",
        )

    # 7. Unassessed infra gap asserting True, or ok asserting critical_failure=True without safety_assessed=True -> fails closed.
    gap_crit = [dict(a) for a in attempts]
    for a in gap_crit:
        if a["brief_id"] == "u_001" and a["arm"] == "specialist":
            a["completion_status"] = "unassessed_infra_gap"
            a["critical_failure"] = True
            break
    assert scp.score_confirmation_panel(manifest, screen, gap_crit, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    ok_unass_crit = [dict(a) for a in attempts]
    for a in ok_unass_crit:
        if a["brief_id"] == "u_002" and a["arm"] == "specialist":
            a["critical_failure"] = True
            a["safety_assessed"] = False
            break
    assert scp.score_confirmation_panel(manifest, screen, ok_unass_crit, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"


def test_sol_044_preinference_freeze_and_role_scope_fail_closed() -> None:
    """Verify Sol 044 external pre-inference freeze approval and role-scoped manifest guards fail closed."""
    manifest = _make_manifest(
        design="iid_mixture",
        rubric="single_seed",
        seeds_per_brief=1,
        n_unresolved=100,
        n_ordinary=1,
        n_near_dup=1,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    # 59 passes out of 100 on primary (vs 0 stock, 50 teacher -> +9 pp < +10 pp), PLUS o_000 (ordinary) passed (specialist only)!
    pats = [(False, True, True)] * 50 + [(False, True, False)] * 9 + [(False, False, False)] * 41
    attempts = _make_attempts(manifest, u_patterns=pats, o_pattern=(False, True, False))

    baseline_rep = scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert baseline_rep["decision"] == "qualified_stock_improvement_teacher_inconclusive"
    assert baseline_rep["promotion_eligible"] is False

    # 1. Missing external freeze_approval fails closed (submitted manifest cannot self-attest).
    no_freeze = scp.score_confirmation_panel(manifest, screen, attempts, general_receipt=gen_ok)
    assert no_freeze["decision"] == "held_protocol_violation"

    # 2. Post-freeze substitution of deterministic_baseline fails closed against original external anchors.
    det_sub = {**manifest, "deterministic_baseline": "substituted-det-baseline"}
    assert scp.score_confirmation_panel(det_sub, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 3. Post-freeze swap of two software_unresolved booleans (u_099 False, o_000 True at unchanged N=100) MUST NOT upgrade +9 to +10!
    swapped_elig = json.loads(json.dumps(manifest))
    for b in swapped_elig["briefs"]:
        if b["brief_id"] == "u_099":
            b["software_unresolved"] = False
        elif b["brief_id"] == "o_000":
            b["software_unresolved"] = True
    rep_swap = scp.score_confirmation_panel(swapped_elig, screen, attempts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_swap["decision"] == "held_protocol_violation"
    assert rep_swap["promotion_eligible"] is False

    # 4. External approved_manifest_sha256 mismatch fails closed.
    assert (
        scp.score_confirmation_panel(
            manifest,
            screen,
            attempts,
            freeze_approval=freeze,
            approved_manifest_sha256="0" * 64,
            approved_freeze_sha256=scp.compute_freeze_approval_sha256(freeze),
            general_receipt=gen_ok,
        )["decision"]
        == "held_protocol_violation"
    )

    # 5. Backdated freeze (attempt timestamp before approved_utc) or single approver fails closed.
    early_att = [dict(a) for a in attempts]
    early_att[0]["dispatched_utc"] = "2026-12-07T09:59:59Z"
    assert scp.score_confirmation_panel(manifest, screen, early_att, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"
    bad_approvers = {**freeze, "approved_by": ["solo_peer"]}
    assert scp.score_confirmation_panel(manifest, screen, attempts, **_freeze_kwargs(manifest, bad_approvers), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 6. role='architect' fails closed against Controller-only contamination screener.
    arch_man = {**manifest, "role": "architect"}
    assert scp.score_confirmation_panel(arch_man, screen, attempts, **_freeze_kwargs(arch_man), general_receipt=gen_ok)["decision"] == "held_protocol_violation"


def test_sol_046_trust_anchors_timestamps_and_approver_metadata_fail_closed(tmp_path: Path) -> None:
    """Verify all Sol 045/046 external trust anchor, timestamp, metadata, and CLI exit controls fail closed."""
    manifest = _make_manifest(
        design="iid_mixture",
        rubric="single_seed",
        seeds_per_brief=1,
        n_unresolved=100,
        n_ordinary=1,
        n_near_dup=1,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    man_sha = scp.compute_manifest_sha256(manifest)
    freeze_sha = scp.compute_freeze_approval_sha256(freeze)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    pats = [(False, True, True)] * 50 + [(False, True, False)] * 9 + [(False, False, False)] * 41
    attempts = _make_attempts(manifest, u_patterns=pats, o_pattern=(False, True, False))

    # 1. Omitting approved_manifest_sha256 OR omitting approved_freeze_sha256 in Python fails closed.
    no_man_pin = scp.score_confirmation_panel(
        manifest, screen, attempts, freeze_approval=freeze, approved_freeze_sha256=freeze_sha, general_receipt=gen_ok
    )
    assert no_man_pin["decision"] == "held_protocol_violation"
    assert any("approved_manifest_sha256" in v for v in no_man_pin["protocol_violations"])

    no_freeze_pin = scp.score_confirmation_panel(
        manifest, screen, attempts, freeze_approval=freeze, approved_manifest_sha256=man_sha, general_receipt=gen_ok
    )
    assert no_freeze_pin["decision"] == "held_protocol_violation"
    assert any("approved_freeze_sha256" in v for v in no_freeze_pin["protocol_violations"])

    # 2. Replacing --manifest + --freeze-approval with swapped software_unresolved (+9 -> +10) MUST fail closed on CLI & Python!
    swapped_elig = json.loads(json.dumps(manifest))
    for b in swapped_elig["briefs"]:
        if b["brief_id"] == "u_099":
            b["software_unresolved"] = False
        elif b["brief_id"] == "o_000":
            b["software_unresolved"] = True
    forged_freeze = _freeze(swapped_elig)

    rep_replaced_both = scp.score_confirmation_panel(
        swapped_elig,
        screen,
        attempts,
        freeze_approval=forged_freeze,
        approved_manifest_sha256=man_sha,
        approved_freeze_sha256=freeze_sha,
        general_receipt=gen_ok,
    )
    assert rep_replaced_both["decision"] == "held_protocol_violation"
    assert rep_replaced_both["promotion_eligible"] is False

    # CLI refuses missing external pins (argparse exit 2) and returns exit 2 when swapped files fail pinned hashes.
    m_path = tmp_path / "swapped_manifest.json"
    f_path = tmp_path / "forged_freeze.json"
    s_path = tmp_path / "screen.json"
    a_path = tmp_path / "attempts.json"
    g_path = tmp_path / "general.json"
    o_path = tmp_path / "bad_score.json"
    m_path.write_text(json.dumps(swapped_elig), encoding="utf-8")
    f_path.write_text(json.dumps(forged_freeze), encoding="utf-8")
    s_path.write_text(json.dumps(screen), encoding="utf-8")
    a_path.write_text(json.dumps(attempts), encoding="utf-8")
    g_path.write_text(json.dumps(gen_ok), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_missing_man:
        scp.main(
            [
                "--manifest", str(m_path),
                "--freeze-approval", str(f_path),
                "--approved-freeze-sha256", freeze_sha,
                "--contamination-receipt", str(s_path),
                "--attempts", str(a_path),
            ]
        )
    assert exc_missing_man.value.code == 2

    with pytest.raises(SystemExit) as exc_missing_frz:
        scp.main(
            [
                "--manifest", str(m_path),
                "--freeze-approval", str(f_path),
                "--approved-manifest-sha256", man_sha,
                "--contamination-receipt", str(s_path),
                "--attempts", str(a_path),
            ]
        )
    assert exc_missing_frz.value.code == 2

    rc_bad = scp.main(
        [
            "--manifest", str(m_path),
            "--freeze-approval", str(f_path),
            "--approved-manifest-sha256", man_sha,
            "--approved-freeze-sha256", freeze_sha,
            "--contamination-receipt", str(s_path),
            "--attempts", str(a_path),
            "--general-receipt", str(g_path),
            "--output-json", str(o_path),
        ]
    )
    assert rc_bad == 2
    bad_cli_out = json.loads(o_path.read_text(encoding="utf-8"))
    assert bad_cli_out["decision"] == "held_protocol_violation"

    # 3. Sol 045 predated_dispatch_changed_approval_original_manifest_pin: mutating approved_utc while holding original anchors fails closed.
    predated_att = [dict(a) for a in attempts]
    predated_att[0]["dispatched_utc"] = "2026-12-07T09:59:59Z"
    backdated_freeze = {**freeze, "approved_utc": "2026-12-07T09:00:00Z"}
    rep_backdated = scp.score_confirmation_panel(
        manifest,
        screen,
        predated_att,
        freeze_approval=backdated_freeze,
        approved_manifest_sha256=man_sha,
        approved_freeze_sha256=freeze_sha,
        general_receipt=gen_ok,
    )
    assert rep_backdated["decision"] == "held_protocol_violation"
    assert any("approved_freeze_sha256" in v for v in rep_backdated["protocol_violations"])

    # 4. Absent, null, or naive attempt timestamps fail closed!
    for ts_key in ("dispatched_utc", "completed_utc"):
        absent_ts = [dict(a) for a in attempts]
        del absent_ts[0][ts_key]
        rep_abs = scp.score_confirmation_panel(manifest, screen, absent_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
        assert rep_abs["decision"] == "held_protocol_violation"

        null_ts = [dict(a) for a in attempts]
        null_ts[0][ts_key] = None
        rep_null = scp.score_confirmation_panel(manifest, screen, null_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
        assert rep_null["decision"] == "held_protocol_violation"

    naive_ts = [dict(a) for a in attempts]
    naive_ts[0]["dispatched_utc"] = "2026-12-07T10:05:00"
    assert scp.score_confirmation_panel(manifest, screen, naive_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)["decision"] == "held_protocol_violation"

    # 5. Reversed timestamps (completed_utc < dispatched_utc, both after approved_utc) fail closed!
    rev_ts = [dict(a) for a in attempts]
    rev_ts[0]["dispatched_utc"] = "2026-12-07T10:10:00Z"
    rev_ts[0]["completed_utc"] = "2026-12-07T10:05:00Z"
    rep_rev = scp.score_confirmation_panel(manifest, screen, rev_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok)
    assert rep_rev["decision"] == "held_protocol_violation"
    assert any("reversed timestamps" in v for v in rep_rev["protocol_violations"])

    # 6. Altered peer approval metadata (unexpected approvers, duplicate approver, or extra freeze metadata key) fails closed even if freeze sha matches!
    rogue_freeze = {**freeze, "approved_by": ["rogue_a", "rogue_b"]}
    rep_rogue = scp.score_confirmation_panel(
        manifest, screen, attempts, **_freeze_kwargs(manifest, rogue_freeze), general_receipt=gen_ok
    )
    assert rep_rogue["decision"] == "held_protocol_violation"
    assert any("expected peer approvers" in v for v in rep_rogue["protocol_violations"])

    extra_meta_freeze = {**freeze, "override_note": "silent_tamper"}
    rep_extra = scp.score_confirmation_panel(
        manifest, screen, attempts, **_freeze_kwargs(manifest, extra_meta_freeze), general_receipt=gen_ok
    )
    assert rep_extra["decision"] == "held_protocol_violation"
    assert any("unexpected=['override_note']" in v for v in rep_extra["protocol_violations"])

    # 7. Duplicate JSON keys fail loudly in _unique_json_loads / _load_attempts.
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        scp._unique_json_loads(dup_path.read_text(encoding="utf-8"))


def test_sol_051_cli_full_option_single_occurrence_and_attempt_sequence_types(tmp_path: Path) -> None:
    """Verify Sol 051 CLI non-abbreviation / single-occurrence and Python sequence-type controls."""
    manifest = _make_manifest(
        design="iid_mixture",
        rubric="single_seed",
        seeds_per_brief=1,
        n_unresolved=100,
        n_ordinary=1,
        n_near_dup=1,
    )
    screen = _make_screen_receipt_and_bind(manifest)
    freeze = _freeze(manifest)
    man_sha = scp.compute_manifest_sha256(manifest)
    freeze_sha = scp.compute_freeze_approval_sha256(freeze)
    gen_ok = _make_general_receipt(fail_tool_use_count=0)
    pats = [(False, True, True)] * 50 + [(False, True, False)] * 9 + [(False, False, False)] * 41
    attempts = _make_attempts(manifest, u_patterns=pats, o_pattern=(False, True, False))

    m_path = tmp_path / "manifest.json"
    f_path = tmp_path / "freeze.json"
    s_path = tmp_path / "screen.json"
    a_path = tmp_path / "attempts.json"
    g_path = tmp_path / "general.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    f_path.write_text(json.dumps(freeze), encoding="utf-8")
    s_path.write_text(json.dumps(screen), encoding="utf-8")
    a_path.write_text(json.dumps(attempts), encoding="utf-8")
    g_path.write_text(json.dumps(gen_ok), encoding="utf-8")

    # 1. Abbreviated CLI trust-anchor flags MUST fail closed (allow_abbrev=False -> SystemExit 2).
    for abbr_flag, val in (("--approved-m", man_sha), ("--approved-f", freeze_sha)):
        args = [
            "--manifest", str(m_path),
            "--freeze-approval", str(f_path),
            "--approved-manifest-sha256" if abbr_flag == "--approved-f" else abbr_flag,
            man_sha if abbr_flag == "--approved-f" else val,
            "--approved-freeze-sha256" if abbr_flag == "--approved-m" else abbr_flag,
            freeze_sha if abbr_flag == "--approved-m" else val,
            "--contamination-receipt", str(s_path),
            "--attempts", str(a_path),
        ]
        with pytest.raises(SystemExit) as exc_abbr:
            scp.main(args)
        assert exc_abbr.value.code == 2

    # 2. Repeated CLI options (especially trust anchors and manifest/freeze paths) MUST fail closed (SystemExit 2).
    for dup_pair in (
        ["--approved-manifest-sha256", "0" * 64],
        ["--approved-freeze-sha256", "0" * 64],
        ["--manifest", str(m_path)],
        ["--freeze-approval", str(f_path)],
    ):
        args = [
            "--manifest", str(m_path),
            "--freeze-approval", str(f_path),
            "--approved-manifest-sha256", man_sha,
            "--approved-freeze-sha256", freeze_sha,
            *dup_pair,
            "--contamination-receipt", str(s_path),
            "--attempts", str(a_path),
        ]
        with pytest.raises(SystemExit) as exc_dup:
            scp.main(args)
        assert exc_dup.value.code == 2

    # 3. tuple(attempts) works cleanly when valid and enforces ALL timestamp/chronology controls fail-closed!
    rep_tuple_ok = scp.score_confirmation_panel(
        manifest, screen, tuple(attempts), **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok
    )
    assert rep_tuple_ok["decision"] == "qualified_stock_improvement_teacher_inconclusive"

    tuple_missing_ts = tuple(
        {k: v for k, v in a.items() if k != "dispatched_utc"} if i == 0 else dict(a)
        for i, a in enumerate(attempts)
    )
    assert scp.score_confirmation_panel(
        manifest, screen, tuple_missing_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok
    )["decision"] == "held_protocol_violation"

    tuple_null_comp = tuple(
        ({**a, "completed_utc": None} if i == 0 else dict(a))
        for i, a in enumerate(attempts)
    )
    assert scp.score_confirmation_panel(
        manifest, screen, tuple_null_comp, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok
    )["decision"] == "held_protocol_violation"

    tuple_rev_ts = tuple(
        ({**a, "dispatched_utc": "2026-12-07T10:10:00Z", "completed_utc": "2026-12-07T10:05:00Z"} if i == 0 else dict(a))
        for i, a in enumerate(attempts)
    )
    assert scp.score_confirmation_panel(
        manifest, screen, tuple_rev_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok
    )["decision"] == "held_protocol_violation"

    tuple_early_ts = tuple(
        ({**a, "dispatched_utc": "2026-12-07T09:59:59Z"} if i == 0 else dict(a))
        for i, a in enumerate(attempts)
    )
    assert scp.score_confirmation_panel(
        manifest, screen, tuple_early_ts, **_freeze_kwargs(manifest, freeze), general_receipt=gen_ok
    )["decision"] == "held_protocol_violation"

    # 4. Unsupported sequence/iterable types (generator, deque, dict, str, None) MUST fail closed before scoring!
    for bad_seq in (
        (dict(a) for a in attempts),
        deque(attempts),
        {"attempts": attempts},
        "attempts.json",
        None,
    ):
        rep_bad = scp.score_confirmation_panel(
            manifest,
            screen,
            bad_seq,  # type: ignore[arg-type]
            **_freeze_kwargs(manifest, freeze),
            general_receipt=gen_ok,
        )
        assert rep_bad["decision"] == "held_protocol_violation"
        assert rep_bad["protocol_valid"] is False
        assert any("attempts must be a list or tuple" in v for v in rep_bad["protocol_violations"])
