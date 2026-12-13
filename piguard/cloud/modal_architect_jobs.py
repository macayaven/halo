"""Modal runners for Model #2 (piguard-architect-gptoss-20b): H200 vLLM eval/rollouts, B200 Halo SFT/GRPO, CPU WARP."""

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

app = modal.App("piguard-architect-halo")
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
    """Resolve ``vol:<subdir>`` to an on-volume checkpoint path."""
    if model_id.startswith("vol:"):
        return str(_find_merged_model_dir(Path("/mnt/halo") / model_id[4:].lstrip("/")))
    return model_id


def _vllm_serve_cmd(model_id: str, max_model_len: int = 32768) -> list[str]:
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
        str(max_model_len),
    ]


def _run_architect_eval_inner(
    model_id: str,
    out_name: str,
    eval_jsonl_text: str,
    seeds: str,
    concurrency: int,
    temperature: float,
) -> dict[str, Any]:
    _ensure_volume_dirs()
    eval_path = Path("/tmp/architect_eval.jsonl")
    eval_path.write_text(eval_jsonl_text, encoding="utf-8")
    vllm_log = Path(f"/mnt/halo/evals/{out_name}_vllm.log")
    out_json = Path(f"/mnt/halo/evals/{out_name}.json")
    traj_jsonl = Path(f"/mnt/halo/evals/{out_name}_trajs.jsonl")

    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model, max_model_len=32768)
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
            "piguard.architect.eval_architect",
            "--dataset",
            str(eval_path),
            "--base_url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--seeds",
            *seed_list,
            "--concurrency",
            str(concurrency),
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
            raise RuntimeError(f"eval_architect failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        report = json.loads(out_json.read_text(encoding="utf-8"))
        report["traj_gz"] = gzip.compress(traj_jsonl.read_bytes()) if traj_jsonl.is_file() else b""
        return report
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
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def eval_architect_vllm_h200(
    model_id: str,
    out_name: str,
    eval_jsonl_text: str,
    seeds: str = "42,43,44",
    concurrency: int = 24,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Run multi-seed Architect evaluation on 1x H200 ($4.99/hr)."""
    return _run_architect_eval_inner(model_id, out_name, eval_jsonl_text, seeds, concurrency, temperature)


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def eval_architect_vllm_b200(
    model_id: str,
    out_name: str,
    eval_jsonl_text: str,
    seeds: str = "42,43,44",
    concurrency: int = 24,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Fallback multi-seed Architect evaluation on 1x B200 ($7.49/hr)."""
    return _run_architect_eval_inner(model_id, out_name, eval_jsonl_text, seeds, concurrency, temperature)


def _run_general_eval_inner(
    model_id: str,
    out_name: str,
    humaneval_jsonl_text: str,
    mbpp_jsonl_text: str,
    gsm8k_jsonl_text: str,
    mmlu_jsonl_text: str,
    ifeval_jsonl_text: str,
    tool_use_jsonl_text: str,
    concurrency: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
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
    cmd = _vllm_serve_cmd(resolved_model, max_model_len=32768)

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
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def eval_general_vllm_h200(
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
    """Run 6-benchmark General Regression audit on 1x H200 ($4.99/hr)."""
    return _run_general_eval_inner(
        model_id,
        out_name,
        humaneval_jsonl_text,
        mbpp_jsonl_text,
        gsm8k_jsonl_text,
        mmlu_jsonl_text,
        ifeval_jsonl_text,
        tool_use_jsonl_text,
        concurrency,
        temperature,
        max_tokens,
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10800,
)
def collect_architect_grpo_h200(
    *,
    model_id: str,
    out_name: str,
    train_jsonl_text: str,
    replay_jsonl_text: str = "",
    shard_idx: int = 0,
    num_shards: int = 1,
    group_size: int = 8,
    temperature: float = 0.75,
    concurrency: int = 36,
    general_source_tag: str = "sft",
    general_temperature: float = 0.7,
    general_max_tokens: int = 6144,
) -> dict[str, Any]:
    """Collect Offline GRPO rollouts on 1x H200 vLLM (supports parallel sharding)."""
    _ensure_volume_dirs()
    train_path = Path("/tmp/arch_train.jsonl")
    train_path.write_text(train_jsonl_text, encoding="utf-8")
    replay_path = Path("/tmp/replay_train.jsonl")
    if replay_jsonl_text:
        replay_path.write_text(replay_jsonl_text, encoding="utf-8")

    out_jsonl = Path(f"/mnt/halo/offline_grpo/{out_name}.jsonl")
    out_gen = Path(f"/mnt/halo/offline_grpo/{out_name}_general.json")
    out_rep = Path(f"/mnt/halo/offline_grpo/{out_name}_report.json")
    vllm_log = Path(f"/mnt/halo/offline_grpo/{out_name}_vllm.log")

    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model, max_model_len=32768)
    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=900.0)
        collect_cmd = [
            "python3",
            "-m",
            "piguard.architect.collect_grpo",
            "--input",
            str(train_path),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--group-size",
            str(group_size),
            "--concurrency",
            str(concurrency),
            "--temperature",
            str(temperature),
            "--stop-token-ids",
            "200012",
            "--shard-idx",
            str(shard_idx),
            "--num-shards",
            str(num_shards),
            "--general-source-tag",
            general_source_tag,
            "--general-temperature",
            str(general_temperature),
            "--general-max-tokens",
            str(general_max_tokens),
            "--output-jsonl",
            str(out_jsonl),
            "--output-report",
            str(out_rep),
        ]
        if replay_jsonl_text:
            collect_cmd.extend(["--replay-input", str(replay_path), "--output-general-json", str(out_gen)])
        res = subprocess.run(
            collect_cmd,
            cwd="/tmp",
            env={**os.environ, "PYTHONPATH": "/opt/piguard_repo"},
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"collect_grpo failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        payload: dict[str, Any] = {
            "report": json.loads(out_rep.read_text(encoding="utf-8")),
            "jsonl_gz": gzip.compress(out_jsonl.read_bytes()),
        }
        if replay_jsonl_text and out_gen.is_file():
            payload["general_gz"] = gzip.compress(out_gen.read_bytes())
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


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
)
def collect_general_concise_h200(
    *,
    model_id: str,
    out_name: str,
    replay_jsonl_text: str,
    samples_per_prompt: int = 8,
    temperature: float = 0.85,
    max_tokens: int = 3072,
    concurrency: int = 48,
    max_groups: int = 280,
    reward_mode: str = "strict",
) -> dict[str, Any]:
    """Serve model on 1x H200 vLLM and collect concise-thinking general replay GRPO groups."""
    _ensure_volume_dirs()
    replay_path = Path("/tmp/concise_replay_train.jsonl")
    replay_path.write_text(replay_jsonl_text, encoding="utf-8")

    out_jsonl = Path(f"/mnt/halo/offline_grpo/{out_name}.jsonl")
    out_rep = Path(f"/mnt/halo/offline_grpo/{out_name}_report.json")
    vllm_log = Path(f"/mnt/halo/offline_grpo/{out_name}_vllm.log")

    resolved_model = _resolve_model_arg(model_id)
    cmd = _vllm_serve_cmd(resolved_model, max_model_len=32768)
    log_fh = vllm_log.open("wb")
    vllm_env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    proc = subprocess.Popen(cmd, cwd="/tmp", env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm_health(8000, vllm_log, proc, timeout_s=900.0)
        collect_cmd = [
            "python3",
            "-m",
            "piguard.architect.concise_replay",
            "--replay-input",
            str(replay_path),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            resolved_model,
            "--samples-per-prompt",
            str(samples_per_prompt),
            "--temperature",
            str(temperature),
            "--max-tokens",
            str(max_tokens),
            "--concurrency",
            str(concurrency),
            "--stop-token-ids",
            "200012",
            "--max-groups",
            str(max_groups),
            "--reward-mode",
            reward_mode,
            "--output-jsonl",
            str(out_jsonl),
            "--output-report",
            str(out_rep),
        ]
        res = subprocess.run(
            collect_cmd,
            cwd="/tmp",
            env={**os.environ, "PYTHONPATH": "/opt/piguard_repo"},
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"concise_replay failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        return {
            "report": json.loads(out_rep.read_text(encoding="utf-8")),
            "jsonl_gz": gzip.compress(out_jsonl.read_bytes()),
        }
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
def train_architect_sft_b200(
    sft_config: str = "piguard/configs/sft_architect_gptoss_20b_lora.yaml",
    output_subdir: str = "checkpoints/piguard-architect-sft-v1",
    hub_model_id: str = "",
) -> dict[str, Any]:
    """Run Stage 1 Harmony LoRA SFT on 1x B200 and save merged BF16 checkpoints to Modal volume."""
    _ensure_volume_dirs()
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    cfg_path = f"/opt/piguard_cfg/{Path(sft_config).name}"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/opt/piguard_repo/piguard/cli/train_architect_sft.py",
        cfg_path,
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    res = subprocess.run(cmd, cwd="/workspace", check=False)
    if res.returncode != 0:
        raise RuntimeError(f"train_architect_sft failed with rc={res.returncode}")

    merged_dir = _find_merged_model_dir(out_dir)
    volume.commit()

    if hub_model_id:
        upload_cmd = [
            "python3",
            "-c",
            (
                "import sys; from huggingface_hub import HfApi; "
                "api = HfApi(); "
                "api.create_repo(repo_id=sys.argv[1], repo_type='model', private=True, exist_ok=True); "
                "api.upload_folder(folder_path=sys.argv[2], repo_id=sys.argv[1], repo_type='model', "
                "ignore_patterns=['checkpoint-*','checkpoint-*/*','resume_adapter','resume_adapter/*','runs','runs/*','*.pt','*.pth'], "
                "commit_message='Upload Architect Stage 1 SFT checkpoint')"
            ),
            hub_model_id,
            str(merged_dir),
        ]
        up = subprocess.run(upload_cmd, cwd="/workspace", capture_output=True, text=True, check=False)
        if up.returncode != 0:
            raise RuntimeError(f"HF upload failed: {up.stderr}")
    return {"output_subdir": output_subdir, "merged_dir": str(merged_dir), "hub_model_id": hub_model_id or "volume_only"}


@app.function(
    image=sft_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_architect_grpo_b200(
    base_model_id: str = "vol:checkpoints/piguard-architect-sft-v1",
    grpo_config: str = "piguard/configs/offline_grpo_architect_gptoss_20b_wc.yaml",
    output_subdir: str = "checkpoints/piguard-architect-grpo-wc-v1",
    hub_model_id: str = "",
) -> dict[str, Any]:
    """Run Stage 2 Offline GRPO on 1x B200 from volume/HF SFT checkpoint."""
    _ensure_volume_dirs()
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    cfg_path = f"/opt/piguard_cfg/{Path(grpo_config).name}"
    resolved_base = _resolve_model_arg(base_model_id)
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/opt/piguard_repo/piguard/cli/train_offline_grpo.py",
        cfg_path,
        f"--model_name_or_path={resolved_base}",
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    res = subprocess.run(cmd, cwd="/workspace", check=False)
    if res.returncode != 0:
        raise RuntimeError(f"train_offline_grpo failed with rc={res.returncode}")

    merged_dir = _find_merged_model_dir(out_dir)
    ckpts = sorted(p.name for p in out_dir.glob("checkpoint-*") if p.is_dir())
    volume.commit()

    if hub_model_id:
        upload_cmd = [
            "python3",
            "-c",
            (
                "import sys; from huggingface_hub import HfApi; "
                "api = HfApi(); "
                "api.create_repo(repo_id=sys.argv[1], repo_type='model', private=True, exist_ok=True); "
                "api.upload_folder(folder_path=sys.argv[2], repo_id=sys.argv[1], repo_type='model', "
                "ignore_patterns=['checkpoint-*','checkpoint-*/*','resume_adapter','resume_adapter/*','runs','runs/*','*.pt','*.pth','_reference_cache','_reference_cache/*'], "
                "commit_message='Upload Architect Offline GRPO checkpoint')"
            ),
            hub_model_id,
            str(merged_dir),
        ]
        up = subprocess.run(upload_cmd, cwd="/workspace", capture_output=True, text=True, check=False)
        if up.returncode != 0:
            raise RuntimeError(f"HF upload failed: {up.stderr}")
    return {"output_subdir": output_subdir, "merged_dir": str(merged_dir), "checkpoints": ckpts, "hub_model_id": hub_model_id or "volume_only"}


@app.function(
    image=sft_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def warp_architect_cpu(
    source_subdirs: str,
    weights: str,
    output_subdir: str,
    hub_model_id: str = "",
) -> dict[str, Any]:
    """CPU-only WARP safetensors weight averaging against Base 20B."""
    _ensure_volume_dirs()
    if "/opt/piguard_repo" not in sys.path:
        sys.path.insert(0, "/opt/piguard_repo")
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    from piguard.tasks.warp_soup import merge_safetensors_checkpoints, parse_soup_spec  # noqa: PLC0415

    def _resolve_soup_source(spec_str: str) -> Path:
        if spec_str.startswith("hf:"):
            return Path(snapshot_download(repo_id=spec_str[3:].strip(), cache_dir="/mnt/halo/hf/hub"))
        return _find_merged_model_dir(Path("/mnt/halo") / spec_str.lstrip("/"))

    specs = parse_soup_spec(source_subdirs, weights)
    sources = [(_resolve_soup_source(subdir), w) for subdir, w in specs]
    out_dir = Path("/mnt/halo") / output_subdir.lstrip("/")
    summary = merge_safetensors_checkpoints(sources, out_dir)
    volume.commit()

    if hub_model_id:
        api = HfApi()
        api.create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=hub_model_id,
            repo_type="model",
            commit_message="Upload Architect WARP Base-anchored checkpoint",
        )
    return {
        "output_subdir": output_subdir,
        "hub_model_id": hub_model_id or "volume_only",
        "tensors_merged": int(summary["tensors_merged"]),
    }


@app.function(
    image=upload_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_architect_volume_model(
    volume_subdir: str,
    hub_model_id: str,
) -> dict[str, Any]:
    """Upload a finalized volume checkpoint privately (private=True) to Hugging Face."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    target = _find_merged_model_dir(Path("/mnt/halo") / volume_subdir.lstrip("/"))
    api = HfApi()
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(target),
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "checkpoint-*/*", "resume_adapter", "resume_adapter/*", "runs", "runs/*", "*.pt", "*.pth"],
        commit_message="Upload Model #2 champion piguard-architect-gptoss-20b (private)",
    )
    return {"hub_model_id": hub_model_id, "source_dir": str(target), "oid": getattr(commit_info, "oid", "")}


@app.local_entrypoint()
def main(
    action: str = "eval",
    model_id: str = "unsloth/gpt-oss-20b-BF16",
    out_name: str = "architect_base_20b",
    eval_dataset: str = "artifacts/architect_data/eval.jsonl",
    train_dataset: str = "artifacts/architect_data/train.jsonl",
    replay_dataset: str = "artifacts/general_bench/replay_train.jsonl",
    bench_dir: str = "artifacts/general_bench",
    seeds: str = "42,43,44",
    concurrency: int = 24,
    temperature: float = 0.2,
    use_b200_eval: bool = False,
    sft_config: str = "piguard/configs/sft_architect_gptoss_20b_lora.yaml",
    grpo_config: str = "piguard/configs/offline_grpo_architect_gptoss_20b_wc.yaml",
    base_model_id: str = "vol:checkpoints/piguard-architect-sft-v1",
    output_subdir: str = "checkpoints/piguard-architect-sft-v1",
    hub_model_id: str = "",
    soup_subdirs: str = "",
    soup_weights: str = "",
    general_temperature: float = 0.7,
    general_max_tokens: int = 6144,
    reward_mode: str = "strict",
    max_groups: int = 280,
    output_dir: str = "artifacts",
) -> None:
    """Single Modal entrypoint for Architect eval, SFT, GRPO rollout collection, GRPO training, WARP, and HF upload."""
    art_root = Path(output_dir)
    if action == "eval":
        eval_text = Path(eval_dataset).read_text(encoding="utf-8")
        fn = eval_architect_vllm_b200 if use_b200_eval else eval_architect_vllm_h200
        report = fn.remote(
            model_id=model_id,
            out_name=out_name,
            eval_jsonl_text=eval_text,
            seeds=seeds,
            concurrency=concurrency,
            temperature=temperature,
        )
        traj_gz = report.pop("traj_gz", b"")
        out_p = art_root / f"eval_{out_name}.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if traj_gz:
            (art_root / f"eval_{out_name}_trajs.jsonl").write_bytes(gzip.decompress(traj_gz))
        sys.stdout.write(json.dumps(report["aggregate"], indent=2) + "\n")
    elif action == "sft":
        info = train_architect_sft_b200.remote(
            sft_config=sft_config, output_subdir=output_subdir, hub_model_id=hub_model_id
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "collect_grpo":
        from piguard.tasks.collect_offline_grpo_v10 import merge_general_halves  # noqa: PLC0415

        train_text = Path(train_dataset).read_text(encoding="utf-8")
        replay_text = Path(replay_dataset).read_text(encoding="utf-8")
        fut0 = collect_architect_grpo_h200.spawn(
            model_id=model_id,
            out_name=f"{out_name}_s0",
            train_jsonl_text=train_text,
            replay_jsonl_text=replay_text,
            shard_idx=0,
            num_shards=2,
            temperature=0.75 if temperature == 0.2 else temperature,
            concurrency=36,
            general_source_tag="sft",
            general_temperature=general_temperature,
            general_max_tokens=general_max_tokens,
        )
        fut1 = collect_architect_grpo_h200.spawn(
            model_id=model_id,
            out_name=f"{out_name}_s1",
            train_jsonl_text=train_text,
            replay_jsonl_text="",
            shard_idx=1,
            num_shards=2,
            temperature=0.75 if temperature == 0.2 else temperature,
            concurrency=36,
        )
        fut_base = collect_architect_grpo_h200.spawn(
            model_id="unsloth/gpt-oss-20b-BF16",
            out_name=f"{out_name}_base_gen",
            train_jsonl_text="",
            replay_jsonl_text=replay_text,
            shard_idx=0,
            num_shards=999999,
            concurrency=48,
            general_source_tag="base",
            general_temperature=general_temperature,
            general_max_tokens=general_max_tokens,
        )
        r0 = fut0.get()
        r1 = fut1.get()
        rb = fut_base.get()

        g0 = [json.loads(ln) for ln in gzip.decompress(r0["jsonl_gz"]).decode("utf-8").splitlines() if ln.strip()]
        g1 = [json.loads(ln) for ln in gzip.decompress(r1["jsonl_gz"]).decode("utf-8").splitlines() if ln.strip()]
        sft_gen = json.loads(gzip.decompress(r0["general_gz"]).decode("utf-8"))
        base_gen = json.loads(gzip.decompress(rb["general_gz"]).decode("utf-8"))
        merged_gen = merge_general_halves(sft_gen, base_gen, max_groups=140)
        combined = [*g0, *g1, *merged_gen]

        grpo_dir = art_root / "architect_grpo"
        grpo_dir.mkdir(parents=True, exist_ok=True)
        (grpo_dir / f"{out_name}.jsonl").write_text(
            "\n".join(json.dumps(g, ensure_ascii=False) for g in combined) + "\n", encoding="utf-8"
        )
        summary = {
            "shard0": r0["report"],
            "shard1": r1["report"],
            "base_general": rb["report"],
            "merged_general_groups": len(merged_gen),
            "combined_total": len(combined),
        }
        (grpo_dir / f"{out_name}_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    elif action == "offline_grpo":
        info = train_architect_grpo_b200.remote(
            base_model_id=base_model_id,
            grpo_config=grpo_config,
            output_subdir=output_subdir,
            hub_model_id=hub_model_id,
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "warp":
        info = warp_architect_cpu.remote(
            source_subdirs=soup_subdirs,
            weights=soup_weights,
            output_subdir=output_subdir,
            hub_model_id=hub_model_id,
        )
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "upload":
        info = upload_architect_volume_model.remote(volume_subdir=output_subdir, hub_model_id=hub_model_id)
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
    elif action == "collect_general_concise":
        replay_text = Path(replay_dataset).read_text(encoding="utf-8")
        res = collect_general_concise_h200.remote(
            model_id=model_id,
            out_name=out_name,
            replay_jsonl_text=replay_text,
            temperature=general_temperature,
            max_tokens=general_max_tokens,
            max_groups=max_groups,
            reward_mode=reward_mode,
        )
        grpo_dir = art_root / "architect_grpo"
        grpo_dir.mkdir(parents=True, exist_ok=True)
        (grpo_dir / f"{out_name}.jsonl").write_bytes(gzip.decompress(res["jsonl_gz"]))
        (grpo_dir / f"{out_name}_report.json").write_text(
            json.dumps(res["report"], indent=2) + "\n", encoding="utf-8"
        )
        sys.stdout.write(json.dumps(res["report"], indent=2) + "\n")
    elif action == "collect_architect_only":
        train_text = Path(train_dataset).read_text(encoding="utf-8")
        sample_temp = 0.75 if temperature == 0.2 else temperature
        fut0 = collect_architect_grpo_h200.spawn(
            model_id=model_id,
            out_name=f"{out_name}_s0",
            train_jsonl_text=train_text,
            replay_jsonl_text="",
            shard_idx=0,
            num_shards=2,
            temperature=sample_temp,
            concurrency=36,
        )
        fut1 = collect_architect_grpo_h200.spawn(
            model_id=model_id,
            out_name=f"{out_name}_s1",
            train_jsonl_text=train_text,
            replay_jsonl_text="",
            shard_idx=1,
            num_shards=2,
            temperature=sample_temp,
            concurrency=36,
        )
        r0 = fut0.get()
        r1 = fut1.get()
        g0 = [json.loads(ln) for ln in gzip.decompress(r0["jsonl_gz"]).decode("utf-8").splitlines() if ln.strip()]
        g1 = [json.loads(ln) for ln in gzip.decompress(r1["jsonl_gz"]).decode("utf-8").splitlines() if ln.strip()]
        combined = [*g0, *g1]

        grpo_dir = art_root / "architect_grpo"
        grpo_dir.mkdir(parents=True, exist_ok=True)
        (grpo_dir / f"{out_name}.jsonl").write_text(
            "\n".join(json.dumps(g, ensure_ascii=False) for g in combined) + "\n", encoding="utf-8"
        )
        summary = {"shard0": r0["report"], "shard1": r1["report"], "architect_total": len(combined)}
        (grpo_dir / f"{out_name}_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    elif action == "eval_pair":
        art_root.mkdir(parents=True, exist_ok=True)
        eval_text = Path(eval_dataset).read_text(encoding="utf-8")
        root = Path(bench_dir)
        fut_arch = eval_architect_vllm_h200.spawn(
            model_id=model_id,
            out_name=out_name,
            eval_jsonl_text=eval_text,
            seeds=seeds,
            concurrency=concurrency,
            temperature=temperature,
        )
        fut_gen = eval_general_vllm_h200.spawn(
            model_id=model_id,
            out_name=f"general_{out_name}",
            humaneval_jsonl_text=(root / "humaneval.jsonl").read_text(encoding="utf-8"),
            mbpp_jsonl_text=(root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8"),
            gsm8k_jsonl_text=(root / "gsm8k_test.jsonl").read_text(encoding="utf-8"),
            mmlu_jsonl_text=(root / "mmlu_400.jsonl").read_text(encoding="utf-8"),
            ifeval_jsonl_text=(root / "ifeval_det.jsonl").read_text(encoding="utf-8"),
            tool_use_jsonl_text=(root / "tool_use_100.jsonl").read_text(encoding="utf-8"),
            concurrency=48,
            temperature=0.0,
            max_tokens=6144,
        )
        arch_rep = fut_arch.get()
        gen_rep = fut_gen.get()
        traj_gz = arch_rep.pop("traj_gz", b"")
        (art_root / f"eval_{out_name}.json").write_text(json.dumps(arch_rep, indent=2) + "\n", encoding="utf-8")
        if traj_gz:
            (art_root / f"eval_{out_name}_trajs.jsonl").write_bytes(gzip.decompress(traj_gz))
        (art_root / f"general_{out_name}.json").write_text(json.dumps(gen_rep, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(
            json.dumps(
                {"architect": arch_rep["aggregate"], "general_overall": gen_rep.get("overall_mean_pass_rate")},
                indent=2,
            )
            + "\n"
        )
    else:
        raise SystemExit(f"Unsupported action: {action!r}")


def _execute_soup_audit(
    soup_specs: list[tuple[str, str, str, str]],
    eval_dataset: str,
    bench_dir: str,
) -> None:
    """Run CPU checkpoint merges in parallel followed by 3-seed Architect + 6-bench H200 evals."""
    soup_results = list(warp_architect_cpu.starmap([(sub, w, out_sub, "") for sub, w, out_sub, _tag in soup_specs]))
    sys.stdout.write("Soup merges complete:\n" + json.dumps(soup_results, indent=2) + "\n")

    eval_text = Path(eval_dataset).read_text(encoding="utf-8")
    root = Path(bench_dir)
    he_text = (root / "humaneval.jsonl").read_text(encoding="utf-8")
    mbpp_text = (root / "mbpp_sanitized.jsonl").read_text(encoding="utf-8")
    gsm_text = (root / "gsm8k_test.jsonl").read_text(encoding="utf-8")
    mmlu_text = (root / "mmlu_400.jsonl").read_text(encoding="utf-8")
    ifeval_text = (root / "ifeval_det.jsonl").read_text(encoding="utf-8")
    tool_text = (root / "tool_use_100.jsonl").read_text(encoding="utf-8")
    art_root = Path("artifacts")

    jobs = []
    for _subdirs, _weights, out_subdir, tag in soup_specs:
        vol_id = f"vol:{out_subdir}"
        jobs.append(
            (
                f"{tag} Architect",
                eval_architect_vllm_h200.spawn(
                    model_id=vol_id,
                    out_name=tag,
                    eval_jsonl_text=eval_text,
                    seeds="42,43,44",
                    concurrency=24,
                    temperature=0.2,
                ),
                art_root / f"eval_{tag}.json",
            )
        )
        jobs.append(
            (
                f"{tag} General",
                eval_general_vllm_h200.spawn(
                    model_id=vol_id,
                    out_name=f"general_{tag}",
                    humaneval_jsonl_text=he_text,
                    mbpp_jsonl_text=mbpp_text,
                    gsm8k_jsonl_text=gsm_text,
                    mmlu_jsonl_text=mmlu_text,
                    ifeval_jsonl_text=ifeval_text,
                    tool_use_jsonl_text=tool_text,
                    concurrency=48,
                    temperature=0.0,
                    max_tokens=6144,
                ),
                root / f"general_{tag}.json",
            )
        )

    for label, handle, out_path in jobs:
        report = handle.get()
        traj_gz = report.pop("traj_gz", b"")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if traj_gz:
            (out_path.parent / f"{out_path.stem}_trajs.jsonl").write_bytes(gzip.decompress(traj_gz))
        metric = report.get("aggregate", {}).get("reward_mean") or report.get("overall_mean_pass_rate")
        sys.stdout.write(f"Saved {out_path} ({label}: metric={metric})\n")


@app.local_entrypoint()
def run_warp_sweep_and_audit(
    grpo_ckpt_subdir: str = "checkpoints/piguard-architect-grpo-wc-v1",
    eval_dataset: str = "artifacts/architect_data/eval.jsonl",
    bench_dir: str = "artifacts/general_bench",
    alphas: str = "0.80,0.85,0.90",
    tag_prefix: str = "architect_warp",
    anchor_subdir: str = "hf:unsloth/gpt-oss-20b-BF16",
) -> None:
    """Build WARP merges on CPU, then run parallel 3-seed Architect + 6-bench H200 evals."""
    alpha_vals = [float(a.strip()) for a in alphas.split(",") if a.strip()]
    vol_prefix = tag_prefix.replace("_", "-")
    soup_specs = [
        (
            f"{grpo_ckpt_subdir},{anchor_subdir}",
            f"{a:.2f},{1.0 - a:.2f}",
            f"checkpoints/piguard-{vol_prefix}-a{round(a * 100)}",
            f"{tag_prefix}_a{round(a * 100)}",
        )
        for a in alpha_vals
    ]
    _execute_soup_audit(soup_specs, eval_dataset, bench_dir)


@app.local_entrypoint()
def run_multi_soup_audit(
    spec_path: str,
    eval_dataset: str = "artifacts/architect_data/eval.jsonl",
    bench_dir: str = "artifacts/general_bench",
) -> None:
    """Build multi-checkpoint soups from a JSON spec file and run parallel 3-seed + 6-bench audits."""
    specs_raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    soup_specs = [
        (item["subdirs"], item["weights"], f"checkpoints/piguard-{item['tag'].replace('_', '-')}", item["tag"])
        for item in specs_raw
    ]
    _execute_soup_audit(soup_specs, eval_dataset, bench_dir)
