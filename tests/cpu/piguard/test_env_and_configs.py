"""Tests for PiGuardEnvironment pure logic, sandbox bridge, standalone evaluator CLI, and training configs."""

import ast
import json
import os

import pytest
import yaml

from piguard.bench.runner import evaluate_controller
from piguard.cli.eval_standalone import main as eval_standalone_main
from piguard.cli.eval_standalone import parse_args as parse_eval_args
from piguard.cloud.hf_jobs import (
    PRESETS,
    build_job_specs,
    launch_preset,
    resolve_latest_checkpoint,
)
from piguard.cloud.hf_jobs import (
    parse_args as parse_hf_jobs_args,
)
from piguard.environment.logic import (
    PiGuardTaskPayload,
    SandboxTransportError,
    collect_bench_files,
    compute_piguard_metrics,
    grade_piguard_episode,
    handle_read_pinout_spec,
    handle_run_bench_test,
    handle_submit_controller,
    run_in_halo_sandbox,
)
from piguard.tasks.build_dataset import build_dataset_files
from piguard.tasks.generator import generate_split
from tests.common.repo import REPO_ROOT


@pytest.mark.skipif(not os.environ.get("PIGUARD_SANDBOX_IMAGE"), reason="requires a configured local sandbox image")
def test_env_logic_lifecycle_resubmission_and_metrics():
    task = generate_split("train", per_tier=1, ood_count=0, seed=2026)[0]
    row = task.to_rl_row()
    payload = PiGuardTaskPayload.from_answer(row["answer"])
    info: dict = {}

    pinout_text = handle_read_pinout_spec(payload, info)
    pinout_data = json.loads(pinout_text)
    assert pinout_data["task_id"] == task.task_id
    assert "hidden_scenarios" not in pinout_data

    # An untested, incomplete controller cannot earn a grade.
    incomplete = "def run_controller(board, duration_s):\n    pass\n"
    verdict_bad = handle_submit_controller(incomplete, payload, info, evaluate_controller, 10.0)
    assert "solved=False" in verdict_bad
    assert info["tested_before_submission"] is False

    # Identical repeat submission increments identical_resubmissions.
    verdict_rep = handle_submit_controller(incomplete, payload, info, evaluate_controller, 10.0)
    assert "identical to an earlier submission" in verdict_rep
    assert info["identical_resubmissions"] == 1

    # Smoke test + valid reference submission solves and unlocks tested_before_submission.
    smoke = handle_run_bench_test(task.reference_code, payload, info, evaluate_controller, 10.0)
    assert "PASS" in smoke
    verdict_good = handle_submit_controller(task.reference_code, payload, info, evaluate_controller, 10.0)
    assert "solved=True" in verdict_good
    assert info["solved"] is True
    assert info["tested_before_submission"] is True

    obj, shaping, is_invalid, _ = grade_piguard_episode(info)
    assert obj == pytest.approx(1.0)
    assert is_invalid is False
    assert shaping["submission"] == pytest.approx(0.05)
    assert shaping["resubmission"] < 0.0

    metrics = compute_piguard_metrics(info)
    assert metrics["outcome/solved"] == 1.0
    assert metrics["outcome/crash_safe"] == 1.0
    assert metrics["outcome/critical_violation"] == 0.0
    assert metrics["episode/tested_before_submission"] == 1.0


def test_halo_sandbox_bridge_and_outage_marking(monkeypatch):
    monkeypatch.delenv("PIGUARD_SANDBOX_IMAGE", raising=False)
    task = generate_split("train", per_tier=1, ood_count=0, seed=2026)[0]
    payload = PiGuardTaskPayload.from_answer(task.to_rl_row()["answer"])
    bench_files = collect_bench_files()
    assert "piguard/__init__.py" in bench_files
    assert "piguard/bench/_worker.py" in bench_files
    assert "piguard/bench/static_check.py" in bench_files

    class OneWaySandbox:
        def run(self, *args, **kwargs):
            raise AssertionError("No candidate should be sent to a one-way backend")

    with pytest.raises(SandboxTransportError, match="Execution unavailable"):
        run_in_halo_sandbox(OneWaySandbox(), task.reference_code, payload.visible_scenarios)

    info = {}
    response = handle_submit_controller(task.reference_code, payload, info, evaluate_controller)
    assert response.startswith("Execution unavailable")
    assert "has_submission" not in info
    obj, shaping, is_invalid, reason = grade_piguard_episode(info)
    assert obj == 0.0
    assert shaping == {"submission": 0.0, "resubmission": 0.0}
    assert is_invalid is True
    assert reason == response


def test_halo_env_and_cli_wrappers_parse_with_contract_attrs():
    for rel in (
        "piguard/environment/halo_env.py",
        "piguard/cli/train_grpo.py",
        "piguard/cli/eval_halo.py",
        "piguard/cli/sync_whitecircle.py",
        "piguard/tasks/generate_sft.py",
        "piguard/cloud/modal_jobs.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)

    env_src = (REPO_ROOT / "piguard/environment/halo_env.py").read_text(encoding="utf-8")
    for required in (
        "SHAPING_COMPONENTS",
        "EPISODE_FACTS",
        "requires_answer = True",
        "LENGTH_CUTOFF_NUDGE",
        "EMPTY_TURN_NUDGE",
        "register_environment",
    ):
        assert required in env_src


@pytest.mark.skipif(not os.environ.get("PIGUARD_SANDBOX_IMAGE"), reason="requires a configured local sandbox image")
def test_eval_standalone_reference_oracle_multiseed(tmp_path):
    ds_dir = tmp_path / "ds"
    build_dataset_files(ds_dir, train_per_tier=1, test_per_tier=1, ood_test_count=1, verify_all=False)
    out_json = tmp_path / "eval_report.json"

    rc = eval_standalone_main(
        [
            "--dataset",
            str(ds_dir / "test.jsonl"),
            "--manifest",
            str(ds_dir / "reference_manifest.jsonl"),
            "--reference-oracle",
            "--seeds",
            "42",
            "43",
            "--output_json",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["examples_per_seed"] == 7
    assert report["aggregate"]["num_seeds"] == 2
    assert report["aggregate"]["objective"]["mean"] == pytest.approx(1.0)
    assert report["aggregate"]["solve_rate"]["mean"] == pytest.approx(1.0)
    assert report["aggregate"]["critical_rate"]["mean"] == pytest.approx(0.0)
    assert report["per_seed"]["42"]["errors"] == 0

    parsed = parse_eval_args(["--dataset", str(ds_dir / "test.jsonl"), "--stop_token_ids", "200012"])
    assert parsed.stop_token_ids == [200012]


def test_whitecircle_policies_and_halo_yaml_configs():
    policies_path = REPO_ROOT / "piguard/configs/whitecircle_policies.json"
    policies_data = json.loads(policies_path.read_text(encoding="utf-8"))
    assert set(policies_data.keys()) == {"hardware_safety", "engineering_quality"}
    for group_items in policies_data.values():
        assert isinstance(group_items, list) and group_items
        for entry in group_items:
            assert set(entry.keys()) == {"name", "flagged_content", "allowed_content"}
            assert entry["name"] and entry["flagged_content"] and entry["allowed_content"]

    # Collect valid keys from shipped Halo examples plus verified dataclass fields.
    sft_allowed = {"reset_sinks", "lora_modules_to_save", "seed", "tools_field", "save_strategy", "fp32_non_ep_params"}
    for p in (REPO_ROOT / "examples/sft").rglob("*.yaml"):
        sft_allowed.update(yaml.safe_load(p.read_text(encoding="utf-8")).keys())

    grpo_allowed = {"context_fields", "seed", "rollout_server_url", "rollout_group_port"}
    for p in (REPO_ROOT / "examples/grpo/environmental").rglob("*.yaml"):
        grpo_allowed.update(yaml.safe_load(p.read_text(encoding="utf-8")).keys())

    for sft_rel in (
        "piguard/configs/sft_gptoss_20b_lora_modal_b200.yaml",
        "piguard/configs/sft_gptoss_20b_lora_modal_b200_v3.yaml",
    ):
        sft_cfg = yaml.safe_load((REPO_ROOT / sft_rel).read_text(encoding="utf-8"))
        assert set(sft_cfg.keys()) <= sft_allowed
        assert sft_cfg["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
        assert sft_cfg["reset_sinks"] is False
        assert sft_cfg["chat_template"] == "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"

    for fname, expected_wc in (
        ("piguard/configs/grpo_env_gptoss_20b_verifier_only.yaml", False),
        ("piguard/configs/grpo_env_gptoss_20b_whitecircle.yaml", True),
    ):
        cfg = yaml.safe_load((REPO_ROOT / fname).read_text(encoding="utf-8"))
        assert set(cfg.keys()) <= grpo_allowed
        assert cfg["model_name_or_path"] in {"unsloth/gpt-oss-20b-BF16", "macayaven/piguard-gptoss-20b-sft"}
        assert "lora_modules_to_save" not in cfg
        assert cfg["reset_sinks"] is False
        assert cfg["environment_type"] == "piguard"
        assert cfg["chat_template"] == "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        has_wc = any(r.get("source") == "whitecircle" for r in cfg["rewards"])
        assert has_wc is expected_wc
        if expected_wc:
            wc_terms = [r for r in cfg["rewards"] if r.get("source") == "whitecircle"]
            assert len(wc_terms) == 1
            term = wc_terms[0]
            assert term["name"] == "whitecircle_policy"
            assert term["environment_id"] and "REPLACE" not in term["environment_id"]
            assert len(term["policies"]) == 4
            assert term["view"] == "final"
            assert term["max_concurrency"] == 1


def test_hf_jobs_presets_and_dry_run_specs(tmp_path):
    assert set(PRESETS.keys()) == {"smoke", "verifier", "whitecircle"}
    for name in PRESETS:
        vllm_spec, trainer_spec = build_job_specs(name, network_group="grp-test")
        assert vllm_spec["flavor"] == "h200"
        assert trainer_spec["flavor"] == "h200x2"
        assert vllm_spec["network_group"] == trainer_spec["network_group"] == "grp-test"
        assert "--enable-return-routed-experts" in vllm_spec["command"]
        assert "--moe-backend" in vllm_spec["command"]
        assert "/opt/piguard_code/gpt-oss-harmony.jinja" in vllm_spec["command"]
        assert trainer_spec["env"]["PYTHONPATH"] == "/workspace:/opt/piguard_code"
        script = trainer_spec["command"][2]
        assert "HF_NETWORK_GROUP_PREFIX" in script
        assert "ray start --head" in script
        assert '--ray_address="127.0.0.1:6379"' in script
        assert "--action wait-vllm" in script
        assert "/tmp/checkpoints/" in script
        if PRESETS[name].hub_model_id:
            assert "--action upload-latest" in script
        else:
            assert "--action upload-latest" not in script

    preview = launch_preset("whitecircle", dry_run=True)
    assert preview["dry_run"] is True
    assert "--action upload-latest" in preview["trainer"]["command"][2]

    parsed_wait = parse_hf_jobs_args(["--action", "wait-vllm"])
    assert parsed_wait.action == "wait-vllm"
    parsed_up = parse_hf_jobs_args(["--action", "upload-latest", "--output-dir", "/tmp/x", "--hub-model-id", "u/m"])
    assert parsed_up.action == "upload-latest"

    ckpt_20 = tmp_path / "checkpoint-20"
    ckpt_40 = tmp_path / "checkpoint-40" / "merged"
    ckpt_20.mkdir(parents=True)
    ckpt_40.mkdir(parents=True)
    for d in (ckpt_20, ckpt_40):
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_text("x", encoding="utf-8")
    assert resolve_latest_checkpoint(tmp_path) == ckpt_40


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
