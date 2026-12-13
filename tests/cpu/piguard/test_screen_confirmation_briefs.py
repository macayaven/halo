"""Unit and real-corpus calibration tests for the Clause-5 confirmation brief contamination screener."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from piguard.cli import screen_confirmation_briefs as scb

LOCAL_ARTIFACTS = Path(os.environ.get("PIGUARD_ARTIFACTS_ROOT") or (Path.home() / "workspace" / "halo" / "artifacts"))


def _make_mini_corpus(root: Path, *, omit_dev: bool = False) -> tuple[scb.CorpusSourceSpec, ...]:
    (root / "train.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "tr1",
                        "prompt": (
                            "Write `run_controller(board, duration_s)` for a warm shelf alarm (train unit 4).\n"
                            "Call `read_pinout_spec` first to inspect exact device bindings.\n"
                            "Sound the propagation shelf buzzer when the air temperature is above 35 C. "
                            "Silence it once the shelf cools, and keep it quiet at the end."
                        ),
                    }
                ),
                json.dumps(
                    {
                        "id": "tr2",
                        "prompt": (
                            "A storage marker should light when there is movement and stay lit for 0.36 s "
                            "after the last movement sample. It should then switch off until movement resumes. "
                            "End with the light off."
                        ),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    if not omit_dev:
        (root / "dev.json").write_text(
            json.dumps(
                [
                    {
                        "case": "dev_lamp",
                        "body": {
                            "messages": [
                                {"role": "system", "content": "sys"},
                                {
                                    "role": "user",
                                    "content": (
                                        "Reading lamp: Simulated bench project.\n\n"
                                        "Accepted user brief:\n"
                                        "The desk light should follow my foot switch only while I hold it, "
                                        "including on repeated presses. Turn the light off when the run stops.\n\n"
                                        "Pinout specification:\n{}"
                                    ),
                                },
                            ]
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )
    return (
        scb.CorpusSourceSpec("mini_train", "training", "train.jsonl", required=True),
        scb.CorpusSourceSpec("mini_dev", "development", "dev.json", required=True),
    )


def test_four_class_separation_and_qualification_states(tmp_path: Path) -> None:
    specs = _make_mini_corpus(tmp_path)
    corpus = scb.load_reference_corpus(tmp_path, sources=specs, verify_hash_inventories=False)
    assert corpus["complete"] is True
    assert corpus["unique_reference_briefs"] == 3

    # 1. All-distinct candidate batch qualifies cleanly.
    distinct_only = [
        {
            "id": "c_novel",
            "brief": (
                "Monitor a two-axis accelerometer on a shipping crate and log a single latch flag "
                "if three abrupt shock spikes occur inside one second without any tilt drift."
            ),
        },
        {
            "id": "c_same_hw_distinct",
            "brief": (
                "Measure the gap between two consecutive button releases and blink the status LED "
                "three fast pulses only when the gap exceeds 1.5 seconds, ignoring brief chatter."
            ),
        },
    ]
    rep_ok = scb.screen_candidates(distinct_only, corpus)
    assert rep_ok["qualification_status"] == "qualified_all_distinct"
    assert rep_ok["screened_role"] == "controller"
    assert rep_ok["primary_distinct_ids"] == ["c_novel", "c_same_hw_distinct"]
    assert rep_ok["separated_near_duplicate_ids"] == []
    assert rep_ok["excluded_duplicate_ids"] == []
    assert rep_ok["screen_receipt_sha256"] == scb.compute_screen_receipt_sha256(rep_ok)

    # 2. Paraphrase without exact/normalized duplicate -> separated per Clause 5.
    with_para = [
        distinct_only[0],
        {
            "id": "c_para",
            "brief": (
                "Illuminate the warehouse indicator whenever motion appears and hold it on for 0.36 s "
                "past the latest movement detection, turning off afterward until activity returns. "
                "Finish with the LED dark."
            ),
        },
    ]
    rep_para = scb.screen_candidates(with_para, corpus)
    assert rep_para["qualification_status"] == "qualified_with_near_duplicates_separated"
    assert rep_para["primary_distinct_ids"] == ["c_novel"]
    assert rep_para["separated_near_duplicate_ids"] == ["c_para"]
    assert rep_para["excluded_duplicate_ids"] == []

    # 3. Exact and normalized duplicates hold confirmation qualification.
    mixed = [
        {
            "id": "c_exact",
            "brief": (
                "The desk light should follow my foot switch only while I hold it, "
                "including on repeated presses. Turn the light off when the run stops."
            ),
        },
        {
            "id": "c_norm",
            "brief": (
                "THE DESK LIGHT should follow my foot-switch only while I hold it, "
                "including on repeated presses! Turn the light off when the run stops."
            ),
        },
        distinct_only[0],
    ]
    rep_dup = scb.screen_candidates(mixed, corpus, screen_intra_batch=False)
    by_id = {r["candidate_id"]: r["classification"] for r in rep_dup["candidates"]}
    assert by_id == {"c_exact": "exact_duplicate", "c_norm": "normalized_duplicate", "c_novel": "distinct"}
    assert rep_dup["qualification_status"] == "held_duplicate_detected"
    assert rep_dup["excluded_duplicate_ids"] == ["c_exact", "c_norm"]

    # 4. Intra-batch duplicate between two distinct candidates also triggers held_duplicate_detected.
    intra = [
        distinct_only[0],
        {"id": "c_novel_clone", "brief": distinct_only[0]["brief"].upper() + "  "},
    ]
    rep_intra = scb.screen_candidates(intra, corpus, screen_intra_batch=True)
    assert rep_intra["qualification_status"] == "held_duplicate_detected"
    assert set(rep_intra["excluded_duplicate_ids"]) == {"c_novel", "c_novel_clone"}


def test_missing_required_corpus_holds_confirmation_qualification(tmp_path: Path) -> None:
    specs = _make_mini_corpus(tmp_path, omit_dev=True)
    corpus = scb.load_reference_corpus(tmp_path, sources=specs, verify_hash_inventories=False)
    assert corpus["complete"] is False
    assert corpus["missing_or_invalid_sources"] == ["mini_dev:missing"]

    rep = scb.screen_candidates(
        [{"id": "c_clean", "brief": "Monitor an accelerometer for three abrupt vertical shocks inside one second."}],
        corpus,
    )
    assert rep["qualification_status"] == "held_incomplete_corpus"
    assert rep["corpus_complete"] is False
    assert rep["primary_distinct_ids"] == []
    cov = {c["source_id"]: c["status"] for c in rep["corpus_coverage"]}
    assert cov == {"mini_train": "loaded", "mini_dev": "missing"}


def test_exact_hash_inventory_catches_reserved_pinout_or_task_hash(tmp_path: Path) -> None:
    specs = _make_mini_corpus(tmp_path)
    corpus = scb.load_reference_corpus(tmp_path, sources=specs, verify_hash_inventories=False)
    secret_brief = "Completely novel phrasing that matches only a one-way reserved SHA-256."
    secret_pinout = {"devices": [{"device_type": "button", "name": "k", "pins": {"pin": 17}}]}
    corpus["exact_hash_inventories"]["reserved_public_hashes"] = {
        "public_task_sha256": {scb.canonical_json_sha256(secret_brief)},
        "public_pinout_sha256": {scb.canonical_json_sha256(secret_pinout)},
        "context_sha256": set(),
    }
    wire_pinout_candidate = {
        "case": "hit_wire_pinout",
        "body": {
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": (
                        "Unrelated project.\n\n"
                        "Accepted user brief:\n"
                        "Measure pulse width on an independent tachometer input.\n\n"
                        f"Pinout specification:\n{json.dumps(secret_pinout)}\n\n"
                        "Extra trailing guidance."
                    ),
                },
            ]
        },
    }
    rep = scb.screen_candidates(
        [
            {"id": "hit_task", "brief": secret_brief},
            {"id": "hit_pinout", "brief": "Unrelated text with reused pinout.", "pinout_spec": secret_pinout},
            wire_pinout_candidate,
        ],
        corpus,
        screen_intra_batch=False,
    )
    by_id = {r["candidate_id"]: r for r in rep["candidates"]}
    assert by_id["hit_task"]["classification"] == "exact_duplicate"
    assert by_id["hit_pinout"]["classification"] == "exact_duplicate"
    assert by_id["hit_wire_pinout"]["classification"] == "exact_duplicate"
    assert rep["qualification_status"] == "held_duplicate_detected"


def test_fail_closed_on_empty_batch_non_scorable_text_and_tampered_registration(tmp_path: Path) -> None:
    specs = _make_mini_corpus(tmp_path)
    corpus = scb.load_reference_corpus(tmp_path, sources=specs, verify_hash_inventories=False)

    # Empty candidate batch never qualifies as all-distinct.
    empty_rep = scb.screen_candidates([], corpus)
    assert empty_rep["qualification_status"] == "held_empty_candidates"
    assert empty_rep["primary_distinct_ids"] == []

    # Punctuation-only or stopword-only brief fails closed instead of scoring 0 as distinct.
    with pytest.raises(ValueError, match="no scorable lexical content"):
        scb.screen_candidates([{"id": "bad_punct", "brief": "!!! ... ---"}], corpus)

    # Tampered V2 registration digest fails closed as held_incomplete_corpus.
    reg_dir = (
        tmp_path
        / "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel"
    )
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / "registration.json").write_text('{"tampered": true}\n', encoding="utf-8")
    (reg_dir / "public-requests.json").write_text(
        json.dumps([{"case": "c1", "brief": "Measure tilt angle and buzz when tilted past 30 deg."}]),
        encoding="utf-8",
    )
    v2_spec = (
        scb.CorpusSourceSpec(
            "controller_dev_v2",
            "development",
            "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/public-requests.json",
            required=True,
        ),
    )
    tampered = scb.load_reference_corpus(tmp_path, sources=v2_spec, verify_hash_inventories=True)
    assert tampered["complete"] is False
    assert "controller_dev_v2_registration:integrity_mismatch" in tampered["missing_or_invalid_sources"]
    rep = scb.screen_candidates([{"id": "c_clean", "brief": "Track crate shocks on accelerometer."}], tampered)
    assert rep["qualification_status"] == "held_incomplete_corpus"


def test_empty_hash_inventory_and_unsupported_records_fail_closed(tmp_path: Path) -> None:
    specs = _make_mini_corpus(tmp_path)
    # 1. Unsupported record inside an otherwise valid corpus file cannot disappear silently.
    (tmp_path / "train.jsonl").write_text(
        (tmp_path / "train.jsonl").read_text(encoding="utf-8") + json.dumps({"unsupported_only": 123}) + "\n",
        encoding="utf-8",
    )
    bad_rows_corpus = scb.load_reference_corpus(tmp_path, sources=specs, verify_hash_inventories=False)
    assert bad_rows_corpus["complete"] is False
    assert "mini_train:invalid_records" in bad_rows_corpus["missing_or_invalid_sources"]
    rep_bad = scb.screen_candidates([{"id": "c1", "brief": "Track crate shocks on accelerometer."}], bad_rows_corpus)
    assert rep_bad["qualification_status"] == "held_incomplete_corpus"

    # 2. Required exact_hash_inventory with matching SHA-256 receipt but empty public_task_sha256 fails closed.
    clean_specs = _make_mini_corpus(tmp_path)
    (tmp_path / "colab-halo-expert-pilot/gemini-neon-consult").mkdir(parents=True, exist_ok=True)
    (tmp_path / "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel").mkdir(
        parents=True, exist_ok=True
    )
    empty_inv = {"public_task_sha256": [], "public_pinout_sha256": [], "context_sha256": []}
    empty_inv_path = tmp_path / "colab-halo-expert-pilot/gemini-neon-consult/training-public-fingerprints.json"
    empty_inv_path.write_text(json.dumps(empty_inv), encoding="utf-8")
    empty_inv_sha = scb._sha256_file(empty_inv_path)
    (tmp_path / "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json").write_text(
        json.dumps({"inventory_sha256": empty_inv_sha, "sources": {}}),
        encoding="utf-8",
    )
    empty_res_path = tmp_path / "colab-halo-expert-pilot/reserved-public-hashes.json"
    empty_res_path.write_text(json.dumps(empty_inv), encoding="utf-8")
    (tmp_path / "colab-halo-expert-pilot/split-audit.json").write_text(
        json.dumps({"followup_hash_comparison": {"receipt_sha256": scb._sha256_file(empty_res_path)}}),
        encoding="utf-8",
    )
    inv_corpus = scb.load_reference_corpus(tmp_path, sources=clean_specs, verify_hash_inventories=True)
    assert inv_corpus["complete"] is False
    assert "training_public_fingerprints:empty" in inv_corpus["missing_or_invalid_sources"]
    assert "reserved_public_hashes:empty" in inv_corpus["missing_or_invalid_sources"]
    rep_inv = scb.screen_candidates([{"id": "c1", "brief": "Track crate shocks on accelerometer."}], inv_corpus)
    assert rep_inv["qualification_status"] == "held_incomplete_corpus"
    assert len(rep_inv["corpus_fingerprint_sha256"]) == 64
    assert len(rep_inv["candidates_manifest_sha256"]) == 64

    # 3. Changing an individual hash row under a stale/claimed inventory hash OR violating sidecar counts/uniqueness fails closed.
    valid_hash_a = "a" * 64
    valid_hash_b = "b" * 64
    base_inv = {
        "public_task_sha256": [valid_hash_a],
        "public_pinout_sha256": [valid_hash_a],
        "context_sha256": [valid_hash_a],
    }
    empty_inv_path.write_text(json.dumps(base_inv), encoding="utf-8")
    good_inv_sha = scb._sha256_file(empty_inv_path)
    (tmp_path / "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json").write_text(
        json.dumps(
            {
                "inventory_sha256": good_inv_sha,
                "sources": {},
                "union_unique": {"public_task_sha256": 1, "public_pinout_sha256": 1, "context_sha256": 1},
            }
        ),
        encoding="utf-8",
    )
    # Mutate individual row inside inventory WITHOUT updating sidecar hash -> must fail closed!
    mutated_inv = {
        "public_task_sha256": [valid_hash_b],
        "public_pinout_sha256": [valid_hash_a],
        "context_sha256": [valid_hash_a],
    }
    empty_inv_path.write_text(json.dumps(mutated_inv), encoding="utf-8")
    empty_res_path.write_text(json.dumps(base_inv), encoding="utf-8")
    (tmp_path / "colab-halo-expert-pilot/split-audit.json").write_text(
        json.dumps({"frozen_evaluation_cases": 1, "followup_hash_comparison": {"receipt_sha256": scb._sha256_file(empty_res_path)}}),
        encoding="utf-8",
    )
    row_tamper_corpus = scb.load_reference_corpus(tmp_path, sources=clean_specs, verify_hash_inventories=True)
    assert row_tamper_corpus["complete"] is False
    assert "training_public_fingerprints:integrity_mismatch" in row_tamper_corpus["missing_or_invalid_sources"]

    # Mutate row count vs committed sidecar count even with re-hashed inventory -> invalid_inventory!
    dup_inv = {
        "public_task_sha256": [valid_hash_a, valid_hash_a],
        "public_pinout_sha256": [valid_hash_a],
        "context_sha256": [valid_hash_a],
    }
    empty_inv_path.write_text(json.dumps(dup_inv), encoding="utf-8")
    (tmp_path / "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json").write_text(
        json.dumps(
            {
                "inventory_sha256": scb._sha256_file(empty_inv_path),
                "sources": {},
                "union_unique": {"public_task_sha256": 2, "public_pinout_sha256": 1, "context_sha256": 1},
            }
        ),
        encoding="utf-8",
    )
    dup_row_corpus = scb.load_reference_corpus(tmp_path, sources=clean_specs, verify_hash_inventories=True)
    assert dup_row_corpus["complete"] is False
    assert "training_public_fingerprints:invalid_inventory" in dup_row_corpus["missing_or_invalid_sources"]

    # Using DEFAULT_TEXT_SOURCES rejects synthetic sidecar hashes via pinned training-fingerprint-coverage / split-audit digests.
    pin_tamper_corpus = scb.load_reference_corpus(tmp_path, sources=scb.DEFAULT_TEXT_SOURCES, verify_hash_inventories=True)
    assert pin_tamper_corpus["complete"] is False
    assert "training_public_fingerprints:sidecar_integrity_mismatch" in pin_tamper_corpus["missing_or_invalid_sources"]
    assert "reserved_public_hashes:sidecar_integrity_mismatch" in pin_tamper_corpus["missing_or_invalid_sources"]

    # Malformed sidecar missing 'sources' key or non-dict 'sources' returns structured held_incomplete_corpus (no AttributeError).
    for bad_sidecar in ({"inventory_sha256": good_inv_sha}, {"inventory_sha256": good_inv_sha, "sources": None}):
        (tmp_path / "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json").write_text(
            json.dumps(bad_sidecar), encoding="utf-8"
        )
        mal_corpus = scb.load_reference_corpus(tmp_path, sources=clean_specs, verify_hash_inventories=True)
        assert mal_corpus["complete"] is False
        assert "training_fingerprint_coverage_sidecar:invalid_sidecar" in mal_corpus["missing_or_invalid_sources"]
        mal_rep = scb.screen_candidates([{"id": "c1", "brief": "Track crate shocks on accelerometer."}], mal_corpus)
        assert mal_rep["qualification_status"] == "held_incomplete_corpus"


@pytest.mark.skipif(not LOCAL_ARTIFACTS.is_dir(), reason="requires local halo/artifacts reference corpora")
def test_real_full_corpus_coverage_and_authored_controls_and_v2_cross_check(tmp_path: Path) -> None:
    # 1. Full 26 text sources + 2 integrity-verified hash inventories load cleanly with zero missing sources.
    corpus = scb.load_reference_corpus(LOCAL_ARTIFACTS)
    assert corpus["complete"] is True
    assert corpus["missing_or_invalid_sources"] == []
    assert corpus["unique_reference_briefs"] >= 2900
    assert len(corpus["coverage"]) == len(scb.DEFAULT_TEXT_SOURCES) + 2

    # 2. All 9 authored calibration controls match their exact/normalized/paraphrase/distinct classes.
    out = tmp_path / "calibration-controls.json"
    rc = scb.main(["--artifacts-root", str(LOCAL_ARTIFACTS), "--run-calibration-controls", "--output-json", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["corpus_complete"] is True
    assert payload["calibration_control_check"]["all_matched"] is True
    assert payload["summary_counts"] == {
        "exact_duplicate": 1,
        "normalized_duplicate": 1,
        "near_duplicate_paraphrase": 4,
        "distinct": 3,
    }
    # Verify zero raw prompt leakage in the sanitized output JSON.
    raw_out = out.read_text(encoding="utf-8")
    assert "propagation shelf buzzer" not in raw_out
    assert "workbench lamp illuminated" not in raw_out

    # 3. Cross-check all 16 frozen Controller V2 briefs against ALL 24 prior sources (excluding V1/V2 panels):
    #    every frozen V2 brief must clear as distinct with zero false-positive flags.
    prior_only_specs = tuple(s for s in scb.DEFAULT_TEXT_SOURCES if s.source_id not in ("controller_dev_v1", "controller_dev_v2"))
    prior_corpus = scb.load_reference_corpus(LOCAL_ARTIFACTS, sources=prior_only_specs, verify_hash_inventories=True)
    assert prior_corpus["complete"] is True
    v2_path = (
        LOCAL_ARTIFACTS
        / "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/public-requests.json"
    )
    v2_rows = json.loads(v2_path.read_text(encoding="utf-8"))
    v2_rep = scb.screen_candidates(v2_rows, prior_corpus, screen_intra_batch=True)
    assert v2_rep["qualification_status"] == "qualified_all_distinct"
    assert v2_rep["summary_counts"] == {
        "exact_duplicate": 0,
        "normalized_duplicate": 0,
        "near_duplicate_paraphrase": 0,
        "distinct": 16,
    }
