import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

GENERATOR = Path(__file__).resolve().parents[1] / "deploy" / "baseten" / "render_config.py"
DIGEST = "abc01234" * 8


def render(role, volume, *options):
    return subprocess.run(
        [sys.executable, "-I", str(GENERATOR), role, volume, *options],
        env={},
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


@pytest.mark.parametrize(
    "role,model_id,revision",
    [
        ("architect", "macayaven/piguard-architect-clean-v2", "45055d389f63b728aa80cd2da724f4e97c916346"),
        ("controller", "macayaven/piguard-controller-clean-v2", "41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7"),
    ],
)
def test_role_config_uses_immutable_organization_mount_and_evaluated_vllm_settings(role, model_id, revision):
    volume = f"bdn:piguard-review/{role}@b3:{DIGEST}"
    result = render(role, volume)
    assert result.returncode == 0, result.stderr
    assert result.stdout == render(role, volume).stdout
    config = json.loads(result.stdout)
    assert config["model_name"] == f"piguard-review-{role}"
    assert config["model_metadata"] == {"huggingface_model_id": model_id, "huggingface_revision": revision}
    assert config["bdn"] == {"mounts": [{"source": volume, "path": "/mnt/piguard"}]}
    assert config["base_image"]["image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert config["resources"]["accelerator"] == "H100"
    assert config["runtime"]["health_checks"]["startup_threshold_seconds"] == 900
    assert config["environment_variables"]["PYTHONPATH"] == "/opt/vllm_patches:/opt/nccl_compat"
    assert config["environment_variables"]["VLLM_ENFORCE_STRICT_TOOL_CALLING"] == "0"
    assert config["environment_variables"]["XDG_CACHE_HOME"] == "/tmp/piguard/cache"
    assert config["environment_variables"]["TRITON_CACHE_DIR"] == "/tmp/piguard/triton"
    server = config["docker_server"]
    assert server["predict_endpoint"] == "/v1/chat/completions"
    assert server["readiness_endpoint"] == server["liveness_endpoint"] == "/health"
    assert server["server_port"] == 8000
    assert server["no_build_with_start_script"] is True
    assert shlex.split(server["start_command"]) == [
        "vllm",
        "serve",
        "/mnt/piguard",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--served-model-name",
        model_id,
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        "/mnt/piguard/chat_template.jinja",
        "--max-model-len",
        "32768",
    ]
    assert {"weight", "weights", "model_cache", "external_data", "secrets", "public"}.isdisjoint(config)


def test_full_immutable_bdn_digest_spellings_render_the_same_config():
    short_syntax = render("architect", f"bdn:piguard-review/architect@{DIGEST}")
    canonical = render("architect", f"bdn:piguard-review/architect@b3:{DIGEST}")
    assert short_syntax.returncode == canonical.returncode == 0
    assert short_syntax.stdout == canonical.stdout


@pytest.mark.parametrize(
    "wrong_ref",
    [
        f"bdn:piguard-review/controller@b3:{DIGEST}",
        f"bdn:public/architect@b3:{DIGEST}",
        "bdn:piguard-review/architect:prod",
        "bdn:piguard-review/architect",
        f"bdn:piguard-review/architect@sha256:{DIGEST}",
        f"bdn:piguard-review/architect@b3:{DIGEST[:-1]}",
        f"bdn:piguard-review/architect@{DIGEST[:12]}",
        f"bdn:piguard-review/architect@b3:{DIGEST}\n",
    ],
)
def test_rejects_nonmatching_or_mutable_input_without_emitting_config(wrong_ref):
    result = render("architect", wrong_ref)
    assert result.returncode == 2
    assert "immutable" in result.stderr
    assert result.stdout == ""


def test_cli_has_no_public_access_option():
    result = render("architect", f"bdn:piguard-review/architect@b3:{DIGEST}", "--public")
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert result.stdout == ""


def test_clean_v2_retrain_benchmarks_match_pinned_champions():
    studio_root = Path(__file__).resolve().parents[1]
    benchmarks_raw = (studio_root / "data" / "benchmarks.json").read_text(encoding="utf-8")
    assert "\u2014" not in benchmarks_raw
    benchmarks = json.loads(benchmarks_raw)
    clean = benchmarks["clean_v2_retrain"]
    assert clean["controller"]["revision"] == "41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7"
    assert clean["architect"]["revision"] == "45055d389f63b728aa80cd2da724f4e97c916346"
    assert len(clean["controller"]["models"]) == 6
    assert len(clean["architect"]["models"]) == 5
    assert len(clean["e2e_handoff"]["pairs"]) == 5
    assert clean["stock_efficiency_h200"]["batch1_decode_tok_s"] == 323.68
    kept_pair = next(
        p for p in clean["e2e_handoff"]["pairs"] if p["name"] == "Clean v2 Arch -> Clean v2.1 Ctrl [Kept]"
    )
    assert kept_pair["e2e_solve"] == 0.673333
    assert kept_pair["e2e_crit"] == 0.0
    html = (studio_root / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="benchmark-clean-v2"' in html
    assert 'id="benchmark-architecture"' in html
    cases = benchmarks["architect"]["slices"]
    refusals = [cases[category]["architect"] for category in ("hazard_refusal", "infeasible_refusal")]
    assert [(round(row["pass_rate"] * row["count"]), row["count"]) for row in refusals] == [(30, 30), (26, 30)]
    assert "99/100 refusals" not in html
    assert "check_code_integrity" in html
    assert "ast_check_source" not in html
    assert "goal_fit(0..40)" in html
    assert "45 + 25 * fit_ratio" not in html
    assert "HF ZeroGPU Spaces" in html
    assert "HF ZeroGPU BF16 Spaces" not in html
    assert "Concurrency was 16 for stock and 24 for each specialist" in html
    assert "\u2014" not in html.split('id="benchmark-clean-v2"', 1)[1].split('id="panel-res-arena"', 1)[0]
    evidence_js = (studio_root / "static" / "benchmark-evidence.js").read_text(encoding="utf-8")
    assert "\u2014" not in evidence_js

    h2 = json.loads(benchmarks_raw)["harness2_mem2_benchmark"]
    assert h2["selected_arm"] == "Arm B: Harness^2 Repair Only [Kept]"
    assert len(h2["arms"]) == 5
    arm_labels = {arm["label"] for arm in h2["arms"]}
    assert h2["selected_arm"] in arm_labels
    assert h2["dataset_tasks"] == 56
    assert h2["docker_sandbox"] is True

    dockerfile = (studio_root / "Dockerfile").read_text(encoding="utf-8")
    for mod in (
        "app.py",
        "harness2.py",
        "verifier_engine.py",
        "project_requirements.py",
        "project_behavior.py",
        "pdf_export.py",
        "mcp_codegen.py",
        "mcp_runtime.py",
        "studio_authority.py",
    ):
        assert mod in dockerfile

    annex = (studio_root / "docs" / "architecture-annex.md").read_text(encoding="utf-8")
    assert "\u2014" not in annex
    assert "2610.14224" in annex
    assert "2611.18856" in annex
