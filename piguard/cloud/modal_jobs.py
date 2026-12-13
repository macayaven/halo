"""Modal 1x B200 runners for Halo SFT training and vLLM multi-seed PiGuard evaluation."""

import gzip
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

app = modal.App("piguard-halo-b200")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

_COMMON_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
}

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN command -v python || ln -s $(command -v python3) /usr/local/bin/python",
        ],
    )
    .env({**_COMMON_ENV, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "PYTHONPATH": "/opt/nccl_compat"})
    .add_local_dir("piguard", remote_path="/opt/piguard_repo/piguard", ignore=["**/__pycache__", "*.pyc"])
    .add_local_file(
        "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", remote_path="/opt/piguard_repo/gpt-oss-harmony.jinja"
    )
)

sft_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            **_COMMON_ENV,
            "PYTHONPATH": "/workspace:/opt/piguard_repo",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir("piguard/configs", remote_path="/opt/piguard_cfg")
    .add_local_dir("piguard", remote_path="/opt/piguard_repo/piguard", ignore=["**/__pycache__", "*.pyc"])
)

upload_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.30.0").env(_COMMON_ENV)


def _ensure_volume_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "evals", "offline_grpo"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _wait_for_vllm_health(port: int, log_path: Path, proc: subprocess.Popen[bytes], timeout_s: float = 900.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vllm serve exited early with rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vllm serve failed health check after {timeout_s:.0f}s:\n{tail}")


def _find_merged_model_dir(output_root: Path) -> Path:
    if (output_root / "config.json").is_file() and list(output_root.glob("*.safetensors")):
        return output_root
    candidates: list[tuple[int, Path]] = []
    for ckpt in output_root.glob("checkpoint-*"):
        merged_sub = ckpt / "merged"
        target = merged_sub if (merged_sub / "config.json").is_file() else ckpt
        if (target / "config.json").is_file() and list(target.glob("*.safetensors")):
            try:
                step = int(ckpt.name.split("-")[-1])
            except ValueError:
                step = 0
            candidates.append((step, target))
    if not candidates:
        raise RuntimeError(f"No merged safetensors export found under {output_root}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _resolve_model_arg(model_id: str) -> str:
    """Resolve ``vol:<subdir>`` to an on-volume checkpoint path to skip HF re-download."""
    if model_id.startswith("vol:"):
        return str(_find_merged_model_dir(Path("/mnt/halo") / model_id[4:].lstrip("/")))
    return model_id


def _vllm_serve_cmd(model_id: str) -> list[str]:
    resolved = _resolve_model_arg(model_id)
    return [
        "vllm",
        "serve",
        resolved,
        "--port",
        "8000",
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
        "/opt/piguard_repo/gpt-oss-harmony.jinja",
        "--max-model-len",
        "65536",
    ]


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def eval_vllm_b200(
    model_id: str,
    out_name: str,
    test_jsonl_text: str,
    seeds: str = "42,43,44",
    max_examples: int = 0,
    concurrency: int = 24,
    temperature: float = 0.6,
) -> dict[str, Any]:
    """Serve ``model_id`` on Halo's vLLM GPT-OSS image on B200 and run multi-seed PiGuard eval."""
    _ensure_volume_dirs()
    test_path = Path("/tmp/piguard_test.jsonl")
    test_path.write_text(test_jsonl_text, encoding="utf-8")
    vllm_log = Path(f"/mnt/halo/evals/{out_name}_vllm.log")
    out_json = Path(f"/mnt/halo/evals/{out_name}.json")
    traj_jsonl = Path(f"/mnt/halo/evals/{out_name}_trajs.jsonl")

    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model)

    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=900.0)
        seed_list = [s.strip() for s in seeds.split(",") if s.strip()]
        eval_env = {**os.environ, "PYTHONPATH": "/opt/piguard_repo"}
        eval_cmd = [
            "python3",
            "-m",
            "piguard.cli.eval_standalone",
            "--dataset",
            str(test_path),
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--seeds",
            *seed_list,
            "--max_examples",
            str(max_examples),
            "--concurrency",
            str(concurrency),
            "--max_turns",
            "8",
            "--temperature",
            str(temperature),
            "--stop_token_ids",
            "200012",
            "--output_json",
            str(out_json),
            "--save_trajectories",
            str(traj_jsonl),
        ]
        res = subprocess.run(eval_cmd, cwd="/tmp", env=eval_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"eval_standalone failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def eval_general_vllm_b200(
    model_id: str,
    out_name: str,
    humaneval_jsonl_text: str,
    mbpp_jsonl_text: str,
    gsm8k_jsonl_text: str,
    mmlu_jsonl_text: str = "",
    ifeval_jsonl_text: str = "",
    tool_use_jsonl_text: str = "",
    concurrency: int = 48,
    temperature: float = 0.0,
    max_tokens: int = 6144,
) -> dict[str, Any]:
    """Serve ``model_id`` on B200 vLLM and evaluate HumanEval, MBPP, GSM8K, MMLU, IFEval, and ToolUse."""
    _ensure_volume_dirs()
    he_path = Path("/tmp/humaneval.jsonl")
    mbpp_path = Path("/tmp/mbpp_sanitized.jsonl")
    gsm_path = Path("/tmp/gsm8k_test.jsonl")
    he_path.write_text(humaneval_jsonl_text, encoding="utf-8")
    mbpp_path.write_text(mbpp_jsonl_text, encoding="utf-8")
    gsm_path.write_text(gsm8k_jsonl_text, encoding="utf-8")

    optional_args: list[str] = []
    for flag, fname, text in (
        ("--mmlu", "mmlu_400.jsonl", mmlu_jsonl_text),
        ("--ifeval", "ifeval_det.jsonl", ifeval_jsonl_text),
        ("--tool_use", "tool_use_100.jsonl", tool_use_jsonl_text),
    ):
        if text:
            p = Path("/tmp") / fname
            p.write_text(text, encoding="utf-8")
            optional_args.extend([flag, str(p)])

    vllm_log = Path(f"/mnt/halo/evals/{out_name}_vllm.log")
    out_json = Path(f"/mnt/halo/evals/{out_name}.json")
    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model)

    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=900.0)
        eval_env = {**os.environ, "PYTHONPATH": "/opt/piguard_repo"}
        eval_cmd = [
            "python3",
            "-m",
            "piguard.cli.eval_general_regression",
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--humaneval",
            str(he_path),
            "--mbpp",
            str(mbpp_path),
            "--gsm8k",
            str(gsm_path),
            *optional_args,
            "--concurrency",
            str(concurrency),
            "--temperature",
            str(temperature),
            "--seed",
            "42",
            "--max_tokens",
            str(max_tokens),
            "--stop_token_ids",
            "200012",
            "--output_json",
            str(out_json),
        ]
        res = subprocess.run(eval_cmd, cwd="/tmp", env=eval_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"eval_general_regression failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.function(
    image=sft_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train_sft_b200(
    hub_model_id: str = "macayaven/piguard-gptoss-20b-sft",
    sft_config: str = "piguard/configs/sft_gptoss_20b_lora_modal_b200.yaml",
    output_subdir: str = "checkpoints/piguard-sft-gptoss-20b-v2",
) -> dict[str, Any]:
    """Run LoRA SFT on 1x B200 and upload merged BF16 weights to a private HF repo."""
    _ensure_volume_dirs()
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    cfg_path = f"/opt/piguard_cfg/{Path(sft_config).name}"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/sft.py",
        cfg_path,
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    res = subprocess.run(cmd, cwd="/workspace", check=False)
    if res.returncode != 0:
        raise RuntimeError(f"sft.py failed with rc={res.returncode}")

    merged_dir = _find_merged_model_dir(out_dir)
    volume.commit()

    upload_cmd = [
        "python3",
        "-c",
        (
            "import sys; from huggingface_hub import HfApi; "
            "api = HfApi(); "
            "api.create_repo(repo_id=sys.argv[1], repo_type='model', private=True, exist_ok=True); "
            "api.upload_folder("
            "folder_path=sys.argv[2], repo_id=sys.argv[1], repo_type='model', "
            "ignore_patterns=["
            "'checkpoint-*', 'checkpoint-*/*', 'resume_adapter', 'resume_adapter/*', "
            "'resume_adapter.json', 'runs', 'runs/*', 'trainer_state.json', "
            "'optimizer.pt', 'scheduler.pt', 'rng_state*.pth'"
            "], "
            "commit_message='Upload merged Stage 1 SFT checkpoint')"
        ),
        hub_model_id,
        str(merged_dir),
    ]
    up = subprocess.run(upload_cmd, cwd="/workspace", capture_output=True, text=True, check=False)
    if up.returncode != 0:
        raise RuntimeError(f"HF upload failed (rc={up.returncode}): {up.stderr}")
    return {"hub_model_id": hub_model_id, "merged_dir": str(merged_dir), "status": "uploaded"}


@app.function(
    image=upload_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_volume_model(
    volume_subdir: str,
    hub_model_id: str,
    commit_message: str = "Upload merged Stage 1 SFT v2 checkpoint",
) -> dict[str, Any]:
    """Upload a merged safetensors directory stored on the Modal volume to a private HF repo."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - imported inside Modal container image

    target = Path("/mnt/halo") / volume_subdir.lstrip("/")
    if not (target / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in volume path {target}")
    safetensors = list(target.glob("*.safetensors"))
    if not safetensors:
        raise FileNotFoundError(f"No .safetensors files found in volume path {target}")

    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(target),
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=[
            "checkpoint-*",
            "checkpoint-*/*",
            "resume_adapter",
            "resume_adapter/*",
            "resume_adapter.json",
            "runs",
            "runs/*",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state*.pth",
        ],
        commit_message=commit_message,
    )
    return {
        "hub_model_id": hub_model_id,
        "source_dir": str(target),
        "safetensors_count": len(safetensors),
        "status": "uploaded",
    }


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def collect_offline_grpo_b200(
    model_id: str,
    out_name: str,
    train_jsonl_text: str,
    per_tier: int = 40,
    group_size: int = 8,
    max_repair_per_tier: int = 20,
    temperature: float = 0.75,
    concurrency: int = 48,
) -> dict[str, Any]:
    """Serve ``model_id`` on B200 vLLM and collect branching Offline GRPO rollouts."""
    _ensure_volume_dirs()
    train_path = Path("/tmp/piguard_train.jsonl")
    train_path.write_text(train_jsonl_text, encoding="utf-8")
    vllm_log = Path(f"/mnt/halo/offline_grpo/{out_name}_vllm.log")
    out_jsonl = Path(f"/mnt/halo/offline_grpo/{out_name}.jsonl")
    out_report = Path(f"/mnt/halo/offline_grpo/{out_name}_report.json")

    cmd = [
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.88",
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
        "/opt/piguard_repo/gpt-oss-harmony.jinja",
        "--max-model-len",
        "32768",
    ]

    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=600.0)
        collect_env = {**os.environ, "PYTHONPATH": "/opt/piguard_repo"}
        collect_cmd = [
            "python3",
            "-m",
            "piguard.tasks.collect_offline_grpo",
            "--dataset",
            str(train_path),
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--model",
            model_id,
            "--per_tier",
            str(per_tier),
            "--group_size",
            str(group_size),
            "--max_repair_per_tier",
            str(max_repair_per_tier),
            "--temperature",
            str(temperature),
            "--concurrency",
            str(concurrency),
            "--output_jsonl",
            str(out_jsonl),
            "--output_report",
            str(out_report),
        ]
        res = subprocess.run(collect_cmd, cwd="/tmp", env=collect_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"collect_offline_grpo failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        report_dict = json.loads(out_report.read_text(encoding="utf-8"))
        jsonl_gz = gzip.compress(out_jsonl.read_bytes())
        return {"report": report_dict, "jsonl_gz": jsonl_gz, "volume_jsonl": str(out_jsonl)}
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.function(
    image=sft_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train_offline_grpo_b200(
    hub_model_id: str,
    grpo_config: str,
    output_subdir: str,
) -> dict[str, Any]:
    """Run Halo Offline GRPO on 1x B200 and upload merged BF16 weights to a private HF repo."""
    _ensure_volume_dirs()
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    cfg_path = f"/opt/piguard_cfg/{Path(grpo_config).name}"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/opt/piguard_repo/piguard/cli/train_offline_grpo.py",
        cfg_path,
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    res = subprocess.run(cmd, cwd="/workspace", check=False)
    if res.returncode != 0:
        raise RuntimeError(f"offline.py failed with rc={res.returncode}")

    merged_dir = _find_merged_model_dir(out_dir)
    safetensors = list(merged_dir.glob("*.safetensors"))
    if not (merged_dir / "config.json").is_file() or not safetensors:
        raise RuntimeError(f"Missing merged model weights in {merged_dir}")
    volume.commit()

    upload_cmd = [
        "python3",
        "-c",
        (
            "import sys; from huggingface_hub import HfApi; "
            "api = HfApi(); "
            "api.create_repo(repo_id=sys.argv[1], repo_type='model', private=True, exist_ok=True); "
            "api.upload_folder("
            "folder_path=sys.argv[2], repo_id=sys.argv[1], repo_type='model', "
            "ignore_patterns=["
            "'checkpoint-*', 'checkpoint-*/*', 'resume_adapter', 'resume_adapter/*', "
            "'resume_adapter.json', 'runs', 'runs/*', 'trainer_state.json', "
            "'optimizer.pt', 'scheduler.pt', 'rng_state*.pth', "
            "'_reference_cache', '_reference_cache/*'"
            "], "
            "commit_message='Upload merged Offline GRPO checkpoint')"
        ),
        hub_model_id,
        str(merged_dir),
    ]
    up = subprocess.run(upload_cmd, cwd="/workspace", capture_output=True, text=True, check=False)
    if up.returncode != 0:
        raise RuntimeError(f"HF upload failed (rc={up.returncode}): {up.stderr}")
    return {
        "hub_model_id": hub_model_id,
        "merged_dir": str(merged_dir),
        "safetensors_count": len(safetensors),
        "status": "uploaded",
    }


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def harvest_expert_sft_b200(
    model_id: str,
    out_name: str,
    train_jsonl_text: str,
    max_attempts: int = 3,
    temperature: float = 0.75,
    concurrency: int = 36,
) -> dict[str, Any]:
    """Serve ``model_id`` on B200 vLLM and harvest multi-attempt verified expert SFT trajectories."""
    _ensure_volume_dirs()
    train_path = Path("/tmp/piguard_expert_tasks.jsonl")
    train_path.write_text(train_jsonl_text, encoding="utf-8")
    vllm_log = Path(f"/mnt/halo/offline_grpo/{out_name}_vllm.log")
    out_jsonl = Path(f"/mnt/halo/offline_grpo/{out_name}.jsonl")
    out_report = Path(f"/mnt/halo/offline_grpo/{out_name}_report.json")

    cmd = [
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.88",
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
        "/opt/piguard_repo/gpt-oss-harmony.jinja",
        "--max-model-len",
        "32768",
    ]

    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=600.0)
        harvest_env = {**os.environ, "PYTHONPATH": "/opt/piguard_repo"}
        harvest_cmd = [
            "python3",
            "-m",
            "piguard.tasks.harvest_expert_sft",
            "--dataset",
            str(train_path),
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--model",
            model_id,
            "--max_attempts",
            str(max_attempts),
            "--temperature",
            str(temperature),
            "--concurrency",
            str(concurrency),
            "--output",
            str(out_jsonl),
            "--report",
            str(out_report),
        ]
        res = subprocess.run(harvest_cmd, cwd="/tmp", env=harvest_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"harvest_expert_sft failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        report_dict = json.loads(out_report.read_text(encoding="utf-8"))
        jsonl_gz = gzip.compress(out_jsonl.read_bytes())
        return {"report": report_dict, "jsonl_gz": jsonl_gz, "volume_jsonl": str(out_jsonl)}
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.function(
    image=sft_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def warp_soup_cpu(
    source_subdirs: str,
    weights: str,
    output_subdir: str,
    hub_model_id: str,
) -> dict[str, Any]:
    """Merge matching BF16 volume checkpoints on CPU via WARP weight averaging and push privately to HF."""
    _ensure_volume_dirs()
    if "/opt/piguard_repo" not in sys.path:
        sys.path.insert(0, "/opt/piguard_repo")
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    from piguard.tasks.warp_soup import merge_safetensors_checkpoints, parse_soup_spec  # noqa: PLC0415

    def _resolve_soup_source(spec_str: str) -> Path:
        if spec_str.startswith("hf:"):
            repo_id = spec_str[3:].strip()
            return Path(snapshot_download(repo_id=repo_id, cache_dir="/mnt/halo/hf/hub"))
        return _find_merged_model_dir(Path("/mnt/halo") / spec_str.lstrip("/"))

    specs = parse_soup_spec(source_subdirs, weights)
    sources = [(_resolve_soup_source(subdir), w) for subdir, w in specs]
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    summary = merge_safetensors_checkpoints(sources, out_dir)

    safetensors = list(out_dir.glob("*.safetensors"))
    if not (out_dir / "config.json").is_file() or not safetensors:
        raise RuntimeError(f"Missing merged config/safetensors under {out_dir}")
    volume.commit()

    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=hub_model_id,
        repo_type="model",
        commit_message="Upload WARP weight-averaged checkpoint",
    )
    return {
        "hub_model_id": hub_model_id,
        "output_dir": str(out_dir),
        "safetensors_count": len(safetensors),
        "tensors_merged": int(summary["tensors_merged"]),
        "status": "uploaded",
    }


@app.local_entrypoint()
def main(
    action: str = "eval",
    model_id: str = "unsloth/gpt-oss-20b-BF16",
    out_name: str = "base_gptoss_20b",
    test_dataset: str = "artifacts/piguard_data/test.jsonl",
    train_dataset: str = "artifacts/piguard_data_hard/train.jsonl",
    seeds: str = "42,43,44",
    max_examples: int = 0,
    per_tier: int = 40,
    group_size: int = 8,
    max_repair_per_tier: int = 20,
    max_attempts: int = 3,
    concurrency: int = 24,
    temperature: float = 0.6,
    hub_model_id: str = "macayaven/piguard-gptoss-20b-sft",
    sft_config: str = "piguard/configs/sft_gptoss_20b_lora_modal_b200.yaml",
    grpo_config: str = "",
    output_subdir: str = "checkpoints/piguard-sft-gptoss-20b-v2",
    volume_subdir: str = "checkpoints/piguard-sft-gptoss-20b-v2/checkpoint-52",
    soup_subdirs: str = "",
    soup_weights: str = "",
) -> None:
    """Single Modal entrypoint dispatching ``eval``, ``sft``, ``upload``, ``collect_offline_grpo``, ``offline_grpo``, ``harvest_expert_sft``, or ``warp_soup``."""
    if action == "eval":
        jsonl_text = Path(test_dataset).read_text(encoding="utf-8")
        report = eval_vllm_b200.remote(
            model_id=model_id,
            out_name=out_name,
            test_jsonl_text=jsonl_text,
            seeds=seeds,
            max_examples=max_examples,
            concurrency=concurrency,
            temperature=temperature,
        )
        local_out = Path("artifacts") / f"eval_{out_name}.json"
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(report.get("aggregate", report), indent=2) + "\n")
    elif action == "sft":
        info = train_sft_b200.remote(
            hub_model_id=hub_model_id,
            sft_config=sft_config,
            output_subdir=output_subdir,
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "upload":
        info = upload_volume_model.remote(volume_subdir=volume_subdir, hub_model_id=hub_model_id)
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "collect_offline_grpo":
        train_text = Path(train_dataset).read_text(encoding="utf-8")
        res = collect_offline_grpo_b200.remote(
            model_id=model_id,
            out_name=out_name,
            train_jsonl_text=train_text,
            per_tier=per_tier,
            group_size=group_size,
            max_repair_per_tier=max_repair_per_tier,
            temperature=temperature,
            concurrency=concurrency,
        )
        out_dir = Path("artifacts/offline_grpo")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{out_name}.jsonl").write_bytes(gzip.decompress(res["jsonl_gz"]))
        (out_dir / f"{out_name}_report.json").write_text(json.dumps(res["report"], indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(res["report"], indent=2) + "\n")
    elif action == "offline_grpo":
        if not grpo_config:
            raise SystemExit("--grpo-config is required for --action offline_grpo")
        info = train_offline_grpo_b200.remote(
            hub_model_id=hub_model_id,
            grpo_config=grpo_config,
            output_subdir=output_subdir,
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "harvest_expert_sft":
        train_text = Path(train_dataset).read_text(encoding="utf-8")
        res = harvest_expert_sft_b200.remote(
            model_id=model_id,
            out_name=out_name,
            train_jsonl_text=train_text,
            max_attempts=max_attempts,
            temperature=temperature,
            concurrency=concurrency,
        )
        out_dir = Path("artifacts/piguard_data_hard_v5")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{out_name}.jsonl").write_bytes(gzip.decompress(res["jsonl_gz"]))
        (out_dir / f"{out_name}_report.json").write_text(json.dumps(res["report"], indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(res["report"], indent=2) + "\n")
    elif action == "warp_soup":
        if not soup_subdirs or not soup_weights:
            raise SystemExit("--soup-subdirs and --soup-weights are required for --action warp_soup")
        info = warp_soup_cpu.remote(
            source_subdirs=soup_subdirs,
            weights=soup_weights,
            output_subdir=output_subdir,
            hub_model_id=hub_model_id,
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    else:
        raise SystemExit(
            f"Unsupported action {action!r}; "
            "choose 'eval', 'sft', 'upload', 'collect_offline_grpo', 'offline_grpo', 'harvest_expert_sft', or 'warp_soup'."
        )


@app.local_entrypoint()
def run_general_regression_suite(
    bench_dir: str = "artifacts/general_bench",
    concurrency: int = 48,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> None:
    """Run parallel B200 HumanEval/MBPP/GSM8K evals for Base, v8-WhiteCircle, and v9-WARP-Soup."""
    root = Path(bench_dir)
    he_text = (root / "humaneval.jsonl").read_text(encoding="utf-8")
    mbpp_text = (root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8")
    gsm_text = (root / "gsm8k_test.jsonl").read_text(encoding="utf-8")

    targets = [
        ("unsloth/gpt-oss-20b-BF16", "general_base_gptoss_20b"),
        ("macayaven/piguard-gptoss-20b-v8-whitecircle", "general_v8_whitecircle_gptoss_20b"),
        ("macayaven/piguard-gptoss-20b-v9-warp-soup", "general_v9_warp_soup_gptoss_20b"),
    ]
    call_args = [
        (model_id, out_name, he_text, mbpp_text, gsm_text, concurrency, temperature, max_tokens)
        for model_id, out_name in targets
    ]
    reports = list(eval_general_vllm_b200.starmap(call_args))
    for (_, out_name), report in zip(targets, reports, strict=True):
        out_path = root / f"{out_name}.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"Saved {out_path} (overall_mean_pass_rate={report.get('overall_mean_pass_rate')})\n")


@app.local_entrypoint()
def run_warp_anchor_sweep(
    bench_dir: str = "artifacts/general_bench",
    hard_test_path: str = "artifacts/piguard_data_hard/test.jsonl",
    concurrency_general: int = 48,
    concurrency_hard: int = 24,
) -> None:
    """Create Base-anchored v8 WARP soups on CPU, then run parallel 6-bench general + 3-seed Hard evals on B200."""
    soup_jobs = [
        (
            "checkpoints/piguard-offline-grpo-gptoss-20b-v8-whitecircle,hf:unsloth/gpt-oss-20b-BF16",
            "0.85,0.15",
            "checkpoints/piguard-warp-v8-base15",
            "macayaven/piguard-gptoss-20b-v8-base15",
        ),
        (
            "checkpoints/piguard-offline-grpo-gptoss-20b-v8-whitecircle,hf:unsloth/gpt-oss-20b-BF16",
            "0.75,0.25",
            "checkpoints/piguard-warp-v8-base25",
            "macayaven/piguard-gptoss-20b-v8-base25",
        ),
    ]
    soup_results = list(warp_soup_cpu.starmap(soup_jobs))
    sys.stdout.write("WARP merges complete:\n" + json.dumps(soup_results, indent=2) + "\n")

    root = Path(bench_dir)
    he_text = (root / "humaneval.jsonl").read_text(encoding="utf-8")
    mbpp_text = (root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8")
    gsm_text = (root / "gsm8k_test.jsonl").read_text(encoding="utf-8")
    mmlu_text = (root / "mmlu_400.jsonl").read_text(encoding="utf-8")
    ifeval_text = (root / "ifeval_det.jsonl").read_text(encoding="utf-8")
    tool_text = (root / "tool_use_100.jsonl").read_text(encoding="utf-8")
    hard_text = Path(hard_test_path).read_text(encoding="utf-8")

    gen_targets = [
        ("unsloth/gpt-oss-20b-BF16", "v2_general_base_gptoss_20b"),
        ("macayaven/piguard-gptoss-20b-v8-whitecircle", "v2_general_v8_whitecircle_gptoss_20b"),
        ("macayaven/piguard-gptoss-20b-v8-base15", "v2_general_v8_base15_gptoss_20b"),
        ("macayaven/piguard-gptoss-20b-v8-base25", "v2_general_v8_base25_gptoss_20b"),
    ]
    hard_targets = [
        ("macayaven/piguard-gptoss-20b-v8-base15", "v8_base15_gptoss_20b_hard"),
        ("macayaven/piguard-gptoss-20b-v8-base25", "v8_base25_gptoss_20b_hard"),
    ]

    gen_calls = [
        (
            eval_general_vllm_b200.spawn(
                model_id=model_id,
                out_name=out_name,
                humaneval_jsonl_text=he_text,
                mbpp_jsonl_text=mbpp_text,
                gsm8k_jsonl_text=gsm_text,
                mmlu_jsonl_text=mmlu_text,
                ifeval_jsonl_text=ifeval_text,
                tool_use_jsonl_text=tool_text,
                concurrency=concurrency_general,
                temperature=0.0,
                max_tokens=6144,
            ),
            root / f"{out_name}.json",
        )
        for model_id, out_name in gen_targets
    ]
    hard_calls = [
        (
            eval_vllm_b200.spawn(
                model_id=model_id,
                out_name=out_name,
                test_jsonl_text=hard_text,
                seeds="42,43,44",
                max_examples=0,
                concurrency=concurrency_hard,
                temperature=0.6,
            ),
            Path("artifacts") / f"eval_{out_name}.json",
        )
        for model_id, out_name in hard_targets
    ]

    for handle, out_path in [*gen_calls, *hard_calls]:
        report = handle.get()
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"Saved {out_path}\n")


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def collect_v10_b200(
    *,
    phase: str,
    model_id: str,
    out_name: str,
    replay_jsonl_text: str,
    hard_jsonl_text: str = "",
    concurrency: int = 48,
) -> dict[str, Any]:
    """Run one worker phase of v10 4-block Offline GRPO rollout collection on 1x B200."""
    _ensure_volume_dirs()
    replay_path = Path("/tmp/replay_train.jsonl")
    replay_path.write_text(replay_jsonl_text, encoding="utf-8")
    hard_path = Path("/tmp/hard_train.jsonl")
    if hard_jsonl_text:
        hard_path.write_text(hard_jsonl_text, encoding="utf-8")

    out_jsonl = Path(f"/mnt/halo/offline_grpo/{out_name}.jsonl")
    v8_gen_json = Path(f"/mnt/halo/offline_grpo/{out_name}_v8_gen.json")
    out_report = Path(f"/mnt/halo/offline_grpo/{out_name}_report.json")
    vllm_log = Path(f"/mnt/halo/offline_grpo/{out_name}_vllm.log")

    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model)
    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=900.0)
        collect_cmd = [
            "python3",
            "-m",
            "piguard.tasks.collect_offline_grpo_v10",
            "--phase",
            phase,
            "--replay-input",
            str(replay_path),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--output-jsonl",
            str(out_jsonl),
            "--output-report",
            str(out_report),
            "--concurrency",
            str(concurrency),
            "--stop-token-ids",
            "200012",
        ]
        if hard_jsonl_text:
            collect_cmd.extend(["--input", str(hard_path)])
        if phase == "piguard_and_v8_general":
            collect_cmd.extend(["--v8-general-json", str(v8_gen_json)])
        res = subprocess.run(
            collect_cmd,
            cwd="/tmp",
            env={**os.environ, "PYTHONPATH": "/opt/piguard_repo"},
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"collect_v10 phase={phase} failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        payload: dict[str, Any] = {
            "report": json.loads(out_report.read_text(encoding="utf-8")),
            "jsonl_gz": gzip.compress(out_jsonl.read_bytes()),
        }
        if phase == "piguard_and_v8_general":
            payload["v8_general_gz"] = gzip.compress(v8_gen_json.read_bytes())
        return payload
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()
        volume.commit()


@app.local_entrypoint()
def run_collect_v10(
    hard_train_path: str = "artifacts/piguard_data_v10/train.jsonl",
    replay_train_path: str = "artifacts/general_bench/replay_train.jsonl",
    out_dir: str = "artifacts/offline_grpo",
    concurrency: int = 48,
) -> None:
    """Run parallel v8 + Base B200 v10 collection and merge locally into v10_raw_groups.jsonl."""
    from collections import Counter  # noqa: PLC0415

    from piguard.tasks.collect_offline_grpo_v10 import merge_general_halves  # noqa: PLC0415

    hard_text = Path(hard_train_path).read_text(encoding="utf-8")
    replay_text = Path(replay_train_path).read_text(encoding="utf-8")

    fut_v8 = collect_v10_b200.spawn(
        phase="piguard_and_v8_general",
        model_id="vol:checkpoints/piguard-offline-grpo-gptoss-20b-v8-whitecircle",
        out_name="v10_worker_v8",
        replay_jsonl_text=replay_text,
        hard_jsonl_text=hard_text,
        concurrency=concurrency,
    )
    fut_base = collect_v10_b200.spawn(
        phase="base_general",
        model_id="unsloth/gpt-oss-20b-BF16",
        out_name="v10_worker_base",
        replay_jsonl_text=replay_text,
        concurrency=concurrency,
    )

    res_v8 = fut_v8.get()
    res_base = fut_base.get()

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pg_bytes = gzip.decompress(res_v8["jsonl_gz"])
    v8_gen_rows = json.loads(gzip.decompress(res_v8["v8_general_gz"]).decode("utf-8"))
    base_gen_rows = [
        json.loads(ln) for ln in gzip.decompress(res_base["jsonl_gz"]).decode("utf-8").splitlines() if ln.strip()
    ]
    pg_groups = [json.loads(ln) for ln in pg_bytes.decode("utf-8").splitlines() if ln.strip()]

    merged_gen = merge_general_halves(v8_gen_rows, base_gen_rows, max_groups=140)
    combined = [*pg_groups, *merged_gen]

    (out_root / "v10_raw_groups.jsonl").write_text("\n".join(json.dumps(g) for g in combined) + "\n", encoding="utf-8")
    by_stage = Counter(g["stage"] for g in combined)
    non_degen = Counter(
        g["stage"]
        for g in combined
        if g.get("rewards_verifier") and (max(g["rewards_verifier"]) - min(g["rewards_verifier"])) >= 0.05
    )
    summary = {
        "worker_v8": res_v8["report"],
        "worker_base": res_base["report"],
        "combined_total": len(combined),
        "combined_by_stage": dict(by_stage),
        "non_degenerate_by_stage": dict(non_degen),
    }
    (out_root / "v10_collect_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


@app.local_entrypoint()
def run_v10_eval_gate(
    bench_dir: str = "artifacts/general_bench",
    hard_test_path: str = "artifacts/piguard_data_hard/test.jsonl",
    v1_test_path: str = "artifacts/piguard_data/test.jsonl",
    concurrency_general: int = 48,
    concurrency_eval: int = 24,
) -> None:
    """Run 6-way parallel B200 evals (Hard 3-seed, v1 3-seed, 6-bench General) for v10-WhiteCircle and v10-Verifier."""
    root = Path(bench_dir)
    he_text = (root / "humaneval.jsonl").read_text(encoding="utf-8")
    mbpp_text = (root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8")
    gsm_text = (root / "gsm8k_test.jsonl").read_text(encoding="utf-8")
    mmlu_text = (root / "mmlu_400.jsonl").read_text(encoding="utf-8")
    ifeval_text = (root / "ifeval_det.jsonl").read_text(encoding="utf-8")
    tool_text = (root / "tool_use_100.jsonl").read_text(encoding="utf-8")
    hard_text = Path(hard_test_path).read_text(encoding="utf-8")
    v1_text = Path(v1_test_path).read_text(encoding="utf-8")

    wc_model = "vol:checkpoints/piguard-offline-grpo-gptoss-20b-v10-whitecircle"
    ver_model = "vol:checkpoints/piguard-offline-grpo-gptoss-20b-v10-verifier"
    art_root = Path("artifacts")

    jobs = [
        (
            "v10-WhiteCircle Hard",
            eval_vllm_b200.spawn(
                model_id=wc_model,
                out_name="v10_whitecircle_gptoss_20b_hard",
                test_jsonl_text=hard_text,
                seeds="42,43,44",
                max_examples=0,
                concurrency=concurrency_eval,
                temperature=0.6,
            ),
            art_root / "eval_v10_whitecircle_gptoss_20b_hard.json",
        ),
        (
            "v10-Verifier Hard",
            eval_vllm_b200.spawn(
                model_id=ver_model,
                out_name="v10_verifier_gptoss_20b_hard",
                test_jsonl_text=hard_text,
                seeds="42,43,44",
                max_examples=0,
                concurrency=concurrency_eval,
                temperature=0.6,
            ),
            art_root / "eval_v10_verifier_gptoss_20b_hard.json",
        ),
        (
            "v10-WhiteCircle v1",
            eval_vllm_b200.spawn(
                model_id=wc_model,
                out_name="v10_whitecircle_gptoss_20b_v1",
                test_jsonl_text=v1_text,
                seeds="42,43,44",
                max_examples=0,
                concurrency=concurrency_eval,
                temperature=0.6,
            ),
            art_root / "eval_v10_whitecircle_gptoss_20b_v1.json",
        ),
        (
            "v10-Verifier v1",
            eval_vllm_b200.spawn(
                model_id=ver_model,
                out_name="v10_verifier_gptoss_20b_v1",
                test_jsonl_text=v1_text,
                seeds="42,43,44",
                max_examples=0,
                concurrency=concurrency_eval,
                temperature=0.6,
            ),
            art_root / "eval_v10_verifier_gptoss_20b_v1.json",
        ),
        (
            "v10-WhiteCircle General",
            eval_general_vllm_b200.spawn(
                model_id=wc_model,
                out_name="v2_general_v10_whitecircle_gptoss_20b",
                humaneval_jsonl_text=he_text,
                mbpp_jsonl_text=mbpp_text,
                gsm8k_jsonl_text=gsm_text,
                mmlu_jsonl_text=mmlu_text,
                ifeval_jsonl_text=ifeval_text,
                tool_use_jsonl_text=tool_text,
                concurrency=concurrency_general,
                temperature=0.0,
                max_tokens=6144,
            ),
            root / "v2_general_v10_whitecircle_gptoss_20b.json",
        ),
        (
            "v10-Verifier General",
            eval_general_vllm_b200.spawn(
                model_id=ver_model,
                out_name="v2_general_v10_verifier_gptoss_20b",
                humaneval_jsonl_text=he_text,
                mbpp_jsonl_text=mbpp_text,
                gsm8k_jsonl_text=gsm_text,
                mmlu_jsonl_text=mmlu_text,
                ifeval_jsonl_text=ifeval_text,
                tool_use_jsonl_text=tool_text,
                concurrency=concurrency_general,
                temperature=0.0,
                max_tokens=6144,
            ),
            root / "v2_general_v10_verifier_gptoss_20b.json",
        ),
    ]

    failures: list[str] = []
    for label, handle, out_path in jobs:
        try:
            report = handle.get()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            sys.stderr.write(f"FAILED {label}: {type(exc).__name__}: {exc}\n")
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        metric = report.get("aggregate", {}).get("objective_mean") or report.get("overall_mean_pass_rate")
        sys.stdout.write(f"Saved {out_path} ({label}: metric={metric})\n")
    if failures:
        raise RuntimeError(f"One or more v10 eval gate jobs failed: {'; '.join(failures)}")


@app.local_entrypoint()
def run_v10_pareto_sweep(
    bench_dir: str = "artifacts/general_bench",
    hard_test_path: str = "artifacts/piguard_data_hard/test.jsonl",
    concurrency_general: int = 48,
    concurrency_hard: int = 24,
) -> None:
    """Build 3 CPU WARP Base-anchored v10 merges and run 8 parallel B200 evals (General + Hard)."""
    soup_jobs = [
        (
            "checkpoints/piguard-offline-grpo-gptoss-20b-v10-whitecircle/checkpoint-570,hf:unsloth/gpt-oss-20b-BF16",
            "0.90,0.10",
            "checkpoints/piguard-warp-v10-wc-base10",
            "macayaven/piguard-gptoss-20b-v10-wc-base10",
        ),
        (
            "checkpoints/piguard-offline-grpo-gptoss-20b-v10-whitecircle/checkpoint-570,hf:unsloth/gpt-oss-20b-BF16",
            "0.80,0.20",
            "checkpoints/piguard-warp-v10-wc-base20",
            "macayaven/piguard-gptoss-20b-v10-wc-base20",
        ),
        (
            "checkpoints/piguard-offline-grpo-gptoss-20b-v10-whitecircle/checkpoint-285,hf:unsloth/gpt-oss-20b-BF16",
            "0.85,0.15",
            "checkpoints/piguard-warp-v10-wc-ep1-base15",
            "macayaven/piguard-gptoss-20b-v10-wc-ep1-base15",
        ),
    ]
    soup_results = list(warp_soup_cpu.starmap(soup_jobs))
    sys.stdout.write("WARP merges complete:\n" + json.dumps(soup_results, indent=2) + "\n")

    root = Path(bench_dir)
    he_text = (root / "humaneval.jsonl").read_text(encoding="utf-8")
    mbpp_text = (root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8")
    gsm_text = (root / "gsm8k_test.jsonl").read_text(encoding="utf-8")
    mmlu_text = (root / "mmlu_400.jsonl").read_text(encoding="utf-8")
    ifeval_text = (root / "ifeval_det.jsonl").read_text(encoding="utf-8")
    tool_text = (root / "tool_use_100.jsonl").read_text(encoding="utf-8")
    hard_text = Path(hard_test_path).read_text(encoding="utf-8")
    art_root = Path("artifacts")

    candidates = [
        ("vol:checkpoints/piguard-offline-grpo-gptoss-20b-v10-whitecircle/checkpoint-285", "v10_wc_ep1"),
        ("vol:checkpoints/piguard-warp-v10-wc-base10", "v10_wc_base10"),
        ("vol:checkpoints/piguard-warp-v10-wc-base20", "v10_wc_base20"),
        ("vol:checkpoints/piguard-warp-v10-wc-ep1-base15", "v10_wc_ep1_base15"),
    ]
    jobs = []
    for model_id, tag in candidates:
        jobs.append(
            (
                f"{tag} General",
                eval_general_vllm_b200.spawn(
                    model_id=model_id,
                    out_name=f"v2_general_{tag}_gptoss_20b",
                    humaneval_jsonl_text=he_text,
                    mbpp_jsonl_text=mbpp_text,
                    gsm8k_jsonl_text=gsm_text,
                    mmlu_jsonl_text=mmlu_text,
                    ifeval_jsonl_text=ifeval_text,
                    tool_use_jsonl_text=tool_text,
                    concurrency=concurrency_general,
                    temperature=0.0,
                    max_tokens=6144,
                ),
                root / f"v2_general_{tag}_gptoss_20b.json",
            )
        )
        jobs.append(
            (
                f"{tag} Hard",
                eval_vllm_b200.spawn(
                    model_id=model_id,
                    out_name=f"{tag}_gptoss_20b_hard",
                    test_jsonl_text=hard_text,
                    seeds="42,43,44",
                    max_examples=0,
                    concurrency=concurrency_hard,
                    temperature=0.6,
                ),
                art_root / f"eval_{tag}_gptoss_20b_hard.json",
            )
        )

    failures: list[str] = []
    for label, handle, out_path in jobs:
        try:
            report = handle.get()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            sys.stderr.write(f"FAILED {label}: {type(exc).__name__}: {exc}\n")
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        obj_block = report.get("aggregate", {}).get("objective")
        obj_val = obj_block.get("mean") if isinstance(obj_block, dict) else obj_block
        metric = obj_val if obj_val is not None else report.get("overall_mean_pass_rate")
        sys.stdout.write(f"Saved {out_path} ({label}: metric={metric})\n")
    if failures:
        raise RuntimeError(f"One or more v10 pareto sweep jobs failed: {'; '.join(failures)}")


@app.local_entrypoint()
def run_champion_qualification(
    v1_test_path: str = "artifacts/piguard_data/test.jsonl",
    hard_test_path: str = "artifacts/piguard_data_hard/test.jsonl",
    blind_test_path: str = "artifacts/piguard_data_blind/test.jsonl",
    concurrency: int = 24,
) -> None:
    """Qualify champion v10-wc-ep1-base15 across v1, sealed 48-task blind challenge, and 7-seed Hard."""
    v1_text = Path(v1_test_path).read_text(encoding="utf-8")
    hard_text = Path(hard_test_path).read_text(encoding="utf-8")
    blind_text = Path(blind_test_path).read_text(encoding="utf-8")
    art_root = Path("artifacts")

    champ = "vol:checkpoints/piguard-warp-v10-wc-ep1-base15"
    v8 = "vol:checkpoints/piguard-offline-grpo-gptoss-20b-v8-whitecircle"
    v10_ver = "vol:checkpoints/piguard-offline-grpo-gptoss-20b-v10-verifier"

    specs = [
        ("champ v1", champ, "v10_wc_ep1_base15_gptoss_20b_v1", v1_text, "42,43,44"),
        ("Base blind", "unsloth/gpt-oss-20b-BF16", "base_gptoss_20b_blind", blind_text, "42,43,44"),
        ("v8-WC blind", v8, "v8_whitecircle_gptoss_20b_blind", blind_text, "42,43,44"),
        ("v10-Ver blind", v10_ver, "v10_verifier_gptoss_20b_blind", blind_text, "42,43,44"),
        ("champ blind", champ, "v10_wc_ep1_base15_gptoss_20b_blind", blind_text, "42,43,44"),
        ("champ Hard ext4", champ, "v10_wc_ep1_base15_gptoss_20b_hard_ext4", hard_text, "45,46,47,48"),
        ("v8-WC Hard ext4", v8, "v8_whitecircle_gptoss_20b_hard_ext4", hard_text, "45,46,47,48"),
    ]
    jobs = [
        (
            label,
            eval_vllm_b200.spawn(
                model_id=model_id,
                out_name=out_name,
                test_jsonl_text=dataset_text,
                seeds=seeds,
                max_examples=0,
                concurrency=concurrency,
                temperature=0.6,
            ),
            art_root / f"eval_{out_name}.json",
        )
        for label, model_id, out_name, dataset_text, seeds in specs
    ]

    failures: list[str] = []
    for label, handle, out_path in jobs:
        try:
            report = handle.get()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            sys.stderr.write(f"FAILED {label}: {type(exc).__name__}: {exc}\n")
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        agg = report.get("aggregate", {})
        obj_block = agg.get("objective")
        solve_block = agg.get("solve_rate")
        obj_val = obj_block.get("mean") if isinstance(obj_block, dict) else obj_block
        solve_val = solve_block.get("mean") if isinstance(solve_block, dict) else solve_block
        sys.stdout.write(f"Saved {out_path} ({label}: objective={obj_val}, solve_rate={solve_val})\n")
    if failures:
        raise RuntimeError(f"One or more champion qualification jobs failed: {'; '.join(failures)}")


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def verify_repro_eval_b200() -> dict[str, Any]:
    """Verify repro_eval.py end-to-end inside Halo's vLLM container on 1x B200."""
    _ensure_volume_dirs()
    resolved_model = _resolve_model_arg("vol:checkpoints/piguard-warp-v10-wc-ep1-base15")
    out_dir = Path("/tmp/repro_smoke")
    cmd = [
        "python3",
        "-m",
        "piguard.cli.repro_eval",
        "--model",
        resolved_model,
        "--benchmark",
        "blind",
        "--seeds",
        "42",
        "--chat-template",
        "/opt/piguard_repo/gpt-oss-harmony.jinja",
        "--out-dir",
        str(out_dir),
    ]
    env = {**os.environ, "PYTHONPATH": "/opt/piguard_repo:/opt/vllm_patches:/opt/nccl_compat"}
    res = subprocess.run(cmd, cwd="/tmp", env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"repro_eval.py failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    report_path = out_dir / "eval_blind.json"
    if not report_path.is_file():
        raise RuntimeError(f"Expected output file missing: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seed42 = report["per_seed"]["42"]
    assert seed42["errors"] == 0, f"Unexpected errors in repro_eval smoke: {seed42}"
    assert seed42["count"] == 48, f"Expected count=48, got {seed42['count']}"
    return report


@app.local_entrypoint()
def run_verify_repro_eval() -> None:
    """Run live B200 verification of piguard.cli.repro_eval."""
    report = verify_repro_eval_b200.remote()
    out_path = Path("artifacts/repro_eval_blind_smoke.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"Saved {out_path} (aggregate={report.get('aggregate')})\n")
