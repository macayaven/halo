"""Automated tests enforcing all Halo Fine-Tuning Competition submission guidelines."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from piguard.cli.verify_submission_guidelines import (
    DEFAULT_REPO_ROOT,
    audit_random_training_sample,
    check_contamination_sets,
    evaluate_guidelines,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_compliant_repo(root: Path, *, mode: str = "final") -> tuple[Path, Path, Path, Path, Path, Path]:
    """Create a synthetic repo fixture passing all 14 submission guideline checks."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Carlos Crespo Macaya"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "macayaven@gmail.com"], check=True)

    (root / "competition").mkdir(parents=True, exist_ok=True)
    (root / "piguard" / "configs").mkdir(parents=True, exist_ok=True)
    (root / "piguard" / "cli").mkdir(parents=True, exist_ok=True)
    (root / "piguard" / "bench").mkdir(parents=True, exist_ok=True)
    (root / "piguard" / "results").mkdir(parents=True, exist_ok=True)

    (root / "piguard" / "cli" / "dataset_gen.py").write_text("# generator\n", encoding="utf-8")
    (root / "piguard" / "cli" / "repro_eval.py").write_text(
        "def build_vllm_serve_command():\n"
        "    return ['vllm', 'serve', '--moe-backend', 'triton', '--max-num-seqs', '24', '--enable-prefix-caching']\n"
        "def preflight_sandbox():\n"
        "    return resolve_sandbox()\n"
        "if not args.dry_run:\n"
        "    preflight_sandbox()\n",
        encoding="utf-8",
    )
    (root / "piguard" / "bench" / "_isolation.py").write_text(
        "class SubprocessSandbox:\n    pass\ndef resolve_sandbox():\n    return SubprocessSandbox()\nPIGUARD_ISOLATION_MODE = 'auto'\n",
        encoding="utf-8",
    )
    (root / "piguard" / "bench" / "runner.py").write_text(
        "def evaluate_controller():\n    return resolve_sandbox()\n",
        encoding="utf-8",
    )
    (root / "competition" / "setup.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        payload = b'{"event": "clean_trace"}\n'
        info = tarfile.TarInfo("trace.jsonl")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    (root / "piguard" / "results" / "trajs.tar.gz").write_bytes(tar_buf.getvalue())
    (root / "piguard" / "results" / "report.json").write_text("{}\n", encoding="utf-8")

    stage_cfg = {
        "seed": 42,
        "report_to": "none",
        "num_train_epochs": 1.0,
    }
    (root / "piguard" / "configs" / "sft_clean.yaml").write_text(yaml.safe_dump(stage_cfg), encoding="utf-8")
    recipe = {
        "base": "unsloth/gpt-oss-20b-BF16",
        "base_revision": "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e",
        "stages": [
            {
                "name": "clean-sft",
                "trainer": "scripts.training.sft",
                "config": "piguard/configs/sft_clean.yaml",
                "revision": "a" * 40,
                "file": "train.jsonl",
                "sha256": "b" * 64,
            }
        ],
    }
    (root / "piguard" / "configs" / "controller_clean.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")

    _write_json(
        root / "piguard" / "configs" / "general-public-input-lock.json",
        {
            "fixtures": {
                "humaneval.jsonl": {"rows": 164, "source": "https://example.org/he", "source_sha256": "1" * 64},
                "mbpp_sanitized.jsonl": {"rows": 257, "source": "https://example.org/mbpp", "source_sha256": "2" * 64},
                "gsm8k_test.jsonl": {"rows": 1319, "source": "https://example.org/gsm8k", "source_sha256": "3" * 64},
                "mmlu_400.jsonl": {"rows": 400, "source": "https://example.org/mmlu", "source_sha256": "4" * 64},
                "ifeval_det.jsonl": {"rows": 326, "source": "https://example.org/ifeval", "source_sha256": "5" * 64},
                "tool_use_100.jsonl": {"rows": 100, "source": "https://example.org/tool", "source_sha256": "6" * 64},
            }
        },
    )

    is_final = mode == "final"
    manifest = {
        "schema": 1,
        "track": "ft-gpt-oss",
        "partner_tracks": ["white-circle", "nebius"],
        "title": "PiGuard clean synthetic test submission",
        "description": "Clean synthetic test fixture.",
        "base_commit": "db5cca3f2f529557a50dc9c76d116469dfbbdb32",
        "run": {
            "command": "python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean.yaml",
            "config": "piguard/configs/controller_clean.yaml",
            "gpus": 1,
            "hardware": "RTX 6000 PRO",
            "minutes": 95.0 if is_final else None,
        },
        "result": {
            "metric": "VirtualPiBench Blind objective",
            "unit": "mean objective [0, 1]",
            "baseline": 0.30,
            "value": 0.90,
            "repeats": 3,
            "seed": 42,
            "conditions": "Matched 3-seed BF16 vLLM",
            "points": [{"label": "Clean v2", "baseline": 0.30, "value": 0.90}],
        },
        "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
        "finetune": {
            "checkpoint": "https://huggingface.co/macayaven/piguard-clean" if is_final else "",
            "recipe": "piguard/configs/controller_clean.yaml",
            "command": "python3 -m piguard.cli.train_controller_champion piguard/configs/controller_clean.yaml",
            "dataset": "https://huggingface.co/datasets/macayaven/piguard-clean-data",
            "dataset_code": "piguard/cli/dataset_gen.py",
            "generated_with": ["openai/gpt-oss-120b"],
            "eval_command": "python3 -m piguard.cli.repro_eval --model $MODEL --benchmark blind --seeds 42,43,44",
            "eval_data": "https://huggingface.co/datasets/macayaven/piguard-eval-data" if is_final else "",
            "post": "https://x.com/macayaven/status/123456" if is_final else "",
        },
        "partner": {"used": "Nebius and White Circle", "url": "", "video": ""},
        "final_review": is_final,
        "trajectories": ["piguard/results/trajs.tar.gz"],
        "builds_on": ["https://github.com/whitecircle/halo"],
        "writeup": "https://huggingface.co/spaces/macayaven/piguard" if is_final else "",
        "artifacts": ["piguard/results/report.json"],
        "agents": [{"name": "Antigravity", "model": "Gemini"}],
        "notes": "Synthetic fixture",
        "limitations": "Synthetic fixture",
        "extra": {"model": "unsloth/gpt-oss-20b-BF16"},
    }
    (root / "competition" / "submission.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (root / "competition" / "SUBMISSION.md").write_text(
        "# PiGuard\n- Team lead: @macayaven\n- Intended submission branch in the public fork: work\n"
        "Rules read and accepted by: @macayaven, 2026-12-02\n",
        encoding="utf-8",
    )

    train_jsonl = root / "train.jsonl"
    eval_jsonl = root / "eval.jsonl"
    fresh_jsonl = root / "fresh.jsonl"
    train_rows = [
        {"messages": [{"role": "user", "content": f"Train controller board scenario alpha_{i}"}, {"role": "assistant", "content": "done"}], "source": "nebius-120b", "task_id": f"tr_{i}"}
        for i in range(120)
    ]
    eval_rows = [{"prompt": f"Eval dispenser scenario beta_{i}"} for i in range(16)]
    fresh_rows = [{"prompt": f"Fresh heldout scenario gamma_{i}"} for i in range(16)]
    train_jsonl.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    eval_jsonl.write_text("".join(json.dumps(r) + "\n" for r in eval_rows), encoding="utf-8")
    fresh_jsonl.write_text("".join(json.dumps(r) + "\n" for r in fresh_rows), encoding="utf-8")

    gen_cmp = root / "general_compare.json"
    _write_json(
        gen_cmp,
        {
            "conditions_comparable": True,
            "fixture_coverage": {"status": "complete_locked"},
            "pooled": {"unassessed": {"total": 0}},
            "retention_gate": {"retention_recommendation": "bounded_retention_corroborated"},
        },
    )
    eff_rec = root / "efficiency.json"
    _write_json(
        eff_rec,
        {
            "conditions_comparable": True,
            "baseline": {"serving_engine": "vllm-0.32.0", "precision": "bfloat16", "hardware": "RTX 6000 PRO"},
            "candidate": {"serving_engine": "vllm-0.32.0", "precision": "bfloat16", "hardware": "RTX 6000 PRO"},
        },
    )
    return root, train_jsonl, eval_jsonl, fresh_jsonl, gen_cmp, eff_rec


def _by_id(scorecard: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in scorecard["checks"]}


def test_compliant_fixture_passes_all_14_guidelines_in_draft_and_final(tmp_path: Path) -> None:
    assert (DEFAULT_REPO_ROOT / "competition" / "submission.yaml").is_file()
    for mode in ("draft", "final"):
        repo = tmp_path / mode
        _, train_p, eval_p, fresh_p, gen_p, eff_p = _build_compliant_repo(repo, mode=mode)
        sc = evaluate_guidelines(
            repo,
            mode=mode,
            train_jsonl=train_p,
            eval_jsonl=eval_p,
            fresh_jsonl=fresh_p,
            general_compare_json=gen_p,
            efficiency_receipt_json=eff_p,
        )
        assert sc["all_passed"] is True, f"{mode} failed: {sc['failed_checks']}"
        assert sc["total_checks"] == 14
        if mode == "draft":
            assert _by_id(sc)["G13_public_open_source_cutover"]["status"] == "pending_final_cutover"


def test_missing_seed_and_wandb_report_to_fail_g2(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    sft_cfg = repo / "piguard" / "configs" / "sft_clean.yaml"
    sft_cfg.write_text(yaml.safe_dump({"report_to": "wandb", "num_train_epochs": 1.0}), encoding="utf-8")
    sc = evaluate_guidelines(repo, mode="draft")
    g2 = _by_id(sc)["G2_recipe_seed_and_retrain"]
    assert g2["passed"] is False
    assert any("seed" in msg for msg in g2["detail"])
    assert any("report_to" in msg for msg in g2["detail"])


def test_private_tool_use_gap_fails_g3(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    lock_p = repo / "piguard" / "configs" / "general-public-input-lock.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    lock["fixtures"]["tool_use_100.jsonl"] = {"rows": 100, "gap": "Private copy only"}
    _write_json(lock_p, lock)
    sc = evaluate_guidelines(repo, mode="draft")
    assert _by_id(sc)["G3_open_source_dataset_and_code"]["passed"] is False


def test_eval_seeds_below_three_or_non_improving_score_fails_g5(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    mpath = repo / "competition" / "submission.yaml"
    m = yaml.safe_load(mpath.read_text(encoding="utf-8"))
    m["finetune"]["eval_command"] = "python3 -m piguard.cli.repro_eval --seeds 42,43"
    m["result"]["value"] = 0.25
    mpath.write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")
    sc = evaluate_guidelines(repo, mode="draft")
    assert _by_id(sc)["G5_eval_command_three_seeds_and_scores"]["passed"] is False


def test_contamination_detects_exact_near_duplicate_and_val_overlap(tmp_path: Path) -> None:
    repo, train_p, eval_p, fresh_p, *_ = _build_compliant_repo(tmp_path, mode="draft")
    exact = check_contamination_sets(["one gpio pin problem"], ["one gpio pin problem"])
    assert exact["passed"] is False and exact["eval_exact_overlaps"] == 1

    near = check_contamination_sets(
        ["design a raspberry pi stepper motor dispenser controller with emergency stop safety"],
        ["design a raspberry pi stepper motor dispenser controller with emergency stop"],
        max_jaccard=0.85,
    )
    assert near["passed"] is False and near["eval_near_overlaps"] == 1

    val_dup = check_contamination_sets(["prompt alpha"], ["prompt beta"], val_texts=["prompt alpha"])
    assert val_dup["passed"] is False and val_dup["val_exact_overlaps"] == 1

    with eval_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"prompt": "Train controller board scenario alpha_0"}) + "\n")
    sc = evaluate_guidelines(repo, mode="draft", train_jsonl=train_p, eval_jsonl=eval_p, fresh_jsonl=fresh_p)
    assert _by_id(sc)["G7_contamination_check"]["passed"] is False


def test_general_check_rejects_partial_or_regressed_receipt(tmp_path: Path) -> None:
    repo, _, _, _, gen_p, _ = _build_compliant_repo(tmp_path, mode="draft")
    _write_json(
        gen_p,
        {
            "conditions_comparable": True,
            "fixture_coverage": {"status": "limited_locked"},
            "pooled": {"unassessed": {"total": 0}},
            "retention_gate": {"retention_recommendation": "withheld_incomplete_locked_fixture_coverage"},
        },
    )
    sc = evaluate_guidelines(repo, mode="draft", general_compare_json=gen_p)
    assert _by_id(sc)["G8_general_check"]["passed"] is False


def test_data_review_100_rows_rejects_missing_provenance_and_secrets(tmp_path: Path) -> None:
    repo, train_p, *_ = _build_compliant_repo(tmp_path, mode="draft")
    bad_rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]} for _ in range(105)]
    bad_rows[0]["messages"][0]["content"] = "token /Users/alice/private/key"
    audit = audit_random_training_sample(bad_rows, sample_size=100, require_min_rows=100)
    assert audit["passed"] is False
    assert audit["missing_provenance"] == 100
    assert audit["privacy_hits"]

    train_p.write_text("".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8")
    sc = evaluate_guidelines(repo, mode="draft", train_jsonl=train_p)
    assert _by_id(sc)["G9_data_review_100_rows"]["passed"] is False


def test_efficiency_claim_without_matched_receipt_fails_g10(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    (repo / "competition" / "SUBMISSION.md").write_text(
        "- Team lead: @macayaven\nRules read and accepted by: @macayaven\nWe achieve lower latency and fewer tokens!\n",
        encoding="utf-8",
    )
    sc = evaluate_guidelines(repo, mode="draft")
    assert _by_id(sc)["G10_efficiency_claims_same_setup"]["passed"] is False


def test_docker_only_repro_eval_and_compile_heavy_setup_fail_g11_g12(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    (repo / "piguard" / "cli" / "repro_eval.py").write_text(
        "def preflight_sandbox():\n    PythonSandbox()\nif not args.dry_run:\n    preflight_sandbox()\n    return 2\n",
        encoding="utf-8",
    )
    (repo / "competition" / "setup.sh").write_text("pip install flash-attn --no-build-isolation\n", encoding="utf-8")
    sc = evaluate_guidelines(repo, mode="draft")
    by_id = _by_id(sc)
    assert by_id["G11_public_halo_image_no_docker_eval"]["passed"] is False
    assert by_id["G12_thirty_minute_setup_budget"]["passed"] is False


def test_final_mode_requires_cutover_links_and_final_review_true(tmp_path: Path) -> None:
    repo, *_ = _build_compliant_repo(tmp_path, mode="draft")
    sc_final = evaluate_guidelines(repo, mode="final")
    assert _by_id(sc_final)["G13_public_open_source_cutover"]["passed"] is False
    assert _by_id(sc_final)["G2_recipe_seed_and_retrain"]["passed"] is False


def test_g13_checks_all_extra_hf_repos_and_g14_inspects_commit_history(tmp_path: Path, monkeypatch) -> None:
    import piguard.cli.verify_submission_guidelines as vsg

    repo, train_p, eval_p, fresh_p, gen_p, eff_p = _build_compliant_repo(tmp_path / "repo", mode="final")
    mpath = repo / "competition" / "submission.yaml"
    manifest = yaml.safe_load(mpath.read_text(encoding="utf-8"))
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    manifest["base_commit"] = base_sha
    manifest["partner"]["url"] = "https://huggingface.co/spaces/macayaven/piguard-studio"
    manifest["extra"].update({
        "controller_sft_dataset": "https://huggingface.co/datasets/macayaven/ctrl-sft",
        "architect_checkpoint": "https://huggingface.co/macayaven/arch",
        "architect_sft_dataset": "https://huggingface.co/datasets/macayaven/arch-sft",
        "architect_grpo_dataset": "https://huggingface.co/datasets/macayaven/arch-grpo",
        "handoff_cotrain_dataset": "https://huggingface.co/datasets/macayaven/cotrain",
        "controller_handoff_polish_dataset": "https://huggingface.co/datasets/macayaven/polish",
    })
    mpath.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "carlos change"], check=True)

    seen_urls: list[str] = []

    def _fake_check(url: str, timeout_s: float = 8.0):
        seen_urls.append(url)
        return (False, "HTTP 401") if "arch-grpo" in url else (True, "HTTP 200")

    monkeypatch.setattr(vsg, "_check_url_public", _fake_check)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Judge")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "judge@example.org")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Judge")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "judge@example.org")

    sc = evaluate_guidelines(
        repo,
        mode="final",
        train_jsonl=train_p,
        eval_jsonl=eval_p,
        fresh_jsonl=fresh_p,
        general_compare_json=gen_p,
        efficiency_receipt_json=eff_p,
        check_network=True,
    )
    by_id = _by_id(sc)
    assert by_id["G14_git_sole_attribution"]["passed"] is True
    assert by_id["G13_public_open_source_cutover"]["passed"] is False
    assert len(seen_urls) == 12
    assert any("arch-grpo" in msg for msg in by_id["G13_public_open_source_cutover"]["detail"])

    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-qm", "foreign"], check=True)
    sc_bad_author = evaluate_guidelines(repo, mode="draft")
    assert _by_id(sc_bad_author)["G14_git_sole_attribution"]["passed"] is False


@pytest.mark.submission_gate
def test_live_repo_strict_hackathon_guidelines_draft() -> None:
    sc = evaluate_guidelines(DEFAULT_REPO_ROOT, mode="draft")
    assert sc["all_passed"] is True, f"Live draft guideline blockers: {sc['failed_checks']}\n{json.dumps(sc, indent=2)}"


@pytest.mark.submission_gate
def test_live_repo_strict_hackathon_guidelines_final() -> None:
    sc = evaluate_guidelines(DEFAULT_REPO_ROOT, mode="final")
    assert sc["all_passed"] is True, f"Live final guideline blockers: {sc['failed_checks']}\n{json.dumps(sc, indent=2)}"
