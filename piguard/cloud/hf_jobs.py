"""Hugging Face Jobs (--network-group Hopper H200) orchestration for Stage 2 PiGuard GRPO."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from piguard.environment.logic import load_env_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT.parent / ".halo.env"

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_BUCKET = "macayaven/halo-runs"
DEFAULT_CODE_REPO = "macayaven/piguard-code"
CODE_MOUNT_PATH = "/opt/piguard_code"
DEFAULT_SFT_MODEL = "macayaven/piguard-gptoss-20b-sft"


@dataclass(frozen=True, slots=True)
class RunPreset:
    """Named Stage 2 GRPO run configuration."""

    config_rel: str
    run_name: str
    hub_model_id: str
    max_steps: int
    save_steps: int
    timeout: str
    needs_whitecircle: bool


PRESETS: dict[str, RunPreset] = {
    "smoke": RunPreset(
        config_rel="piguard/configs/grpo_env_gptoss_20b_whitecircle.yaml",
        run_name="piguard-grpo-smoke",
        hub_model_id="",
        max_steps=3,
        save_steps=3,
        timeout="45m",
        needs_whitecircle=True,
    ),
    "verifier": RunPreset(
        config_rel="piguard/configs/grpo_env_gptoss_20b_verifier_only.yaml",
        run_name="piguard-grpo-gptoss-20b-verifier",
        hub_model_id="macayaven/piguard-gptoss-20b-grpo-verifier",
        max_steps=50,
        save_steps=25,
        timeout="6h",
        needs_whitecircle=False,
    ),
    "whitecircle": RunPreset(
        config_rel="piguard/configs/grpo_env_gptoss_20b_whitecircle.yaml",
        run_name="piguard-grpo-gptoss-20b-whitecircle",
        hub_model_id="macayaven/piguard-gptoss-20b-grpo-whitecircle",
        max_steps=50,
        save_steps=25,
        timeout="6h",
        needs_whitecircle=True,
    ),
}


def sync_code_to_dataset_repo(repo_id: str = DEFAULT_CODE_REPO, repo_root: Path = REPO_ROOT) -> list[str]:
    """Commit ``piguard/`` source, configs, and GPT-OSS chat template to private HF dataset ``repo_id``."""
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415 - optional outside HF orchestration env

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    operations: list[Any] = []
    piguard_dir = repo_root / "piguard"
    for path in sorted(piguard_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(repo_root).as_posix()
        operations.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(path)))

    template_path = repo_root / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    operations.append(CommitOperationAdd(path_in_repo="gpt-oss-harmony.jinja", path_or_fileobj=str(template_path)))

    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message="Sync piguard runtime code and configs",
    )
    return [op.path_in_repo for op in operations]


def build_vllm_command(model_id: str, max_model_len: int = 32768) -> list[str]:
    """Build the vLLM server command matching Halo environmental GRPO preflights."""
    return [
        "vllm",
        "serve",
        model_id,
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
        "--enable-return-routed-experts",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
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
        f"{CODE_MOUNT_PATH}/gpt-oss-harmony.jinja",
        "--max-model-len",
        str(max_model_len),
    ]


def build_trainer_shell_script(
    config_rel: str,
    run_name: str,
    max_steps: int,
    save_steps: int,
    hub_model_id: str = "",
    nproc: int = 2,
) -> str:
    """Build the bash -lc command saving checkpoints to local NVMe SSD and uploading to HF Hub."""
    out_dir = f"/tmp/checkpoints/{run_name}"
    log_dir = f"/outputs/logs/{run_name}"
    cfg_path = f"{CODE_MOUNT_PATH}/{config_rel}"
    train_cmd = (
        f"torchrun --nproc_per_node={nproc} -m piguard.cli.train_grpo {shlex.quote(cfg_path)} "
        '--rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" '
        '--ray_address="127.0.0.1:6379" '
        f"--output_dir={shlex.quote(out_dir)} "
        f"--max_steps={max_steps} "
        f"--save_steps={save_steps}"
    )
    parts = [
        "set -euo pipefail",
        "ray start --head --port=6379 --include-dashboard=false --object-store-memory=2000000000",
        "trap 'ray stop --force || true' EXIT",
        "python3 -m piguard.cloud.hf_jobs --action wait-vllm",
        "TRAIN_RC=0",
        f"{train_cmd} || TRAIN_RC=$?",
        f"mkdir -p {shlex.quote(log_dir)}",
        f"cp -r {shlex.quote(out_dir)}/completions {shlex.quote(log_dir)}/ 2>/dev/null || true",
        f"cp {shlex.quote(out_dir)}/README.md {shlex.quote(log_dir)}/ 2>/dev/null || true",
    ]
    if hub_model_id:
        parts.extend(
            [
                "UPLOAD_RC=0",
                f"if [ -d {shlex.quote(out_dir)} ]; then",
                f"  python3 -m piguard.cloud.hf_jobs --action upload-latest "
                f"--output-dir {shlex.quote(out_dir)} --hub-model-id {shlex.quote(hub_model_id)} || UPLOAD_RC=$?",
                "fi",
                'if [ "$TRAIN_RC" -ne 0 ]; then exit "$TRAIN_RC"; fi',
                'exit "$UPLOAD_RC"',
            ]
        )
    else:
        parts.append('exit "$TRAIN_RC"')
    return "\n".join(parts)


def wait_for_vllm_health(timeout_s: float = 900.0) -> None:
    """Poll the network-group vLLM server /health endpoint until HTTP 200 or deadline."""
    prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
    url = f"http://{prefix}vllm:8000/health"
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    sys.stdout.write(f"vLLM server healthy at {url}\n")
                    sys.stdout.flush()
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        now = time.monotonic()
        if now - last_log >= 30.0:
            sys.stdout.write(f"Waiting for vLLM health at {url}...\n")
            sys.stdout.flush()
            last_log = now
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for {url} after {timeout_s:.0f}s")


def resolve_latest_checkpoint(output_dir: Path) -> Path:
    """Return the latest merged ``checkpoint-*`` directory containing config.json and safetensors."""
    candidates: list[tuple[int, Path]] = []
    for ckpt in output_dir.glob("checkpoint-*"):
        merged = ckpt / "merged"
        target = merged if (merged / "config.json").is_file() else ckpt
        if (target / "config.json").is_file() and list(target.glob("*.safetensors")):
            try:
                step = int(ckpt.name.split("-")[-1])
            except ValueError:
                step = 0
            candidates.append((step, target))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[-1][1]
    if (output_dir / "config.json").is_file() and list(output_dir.glob("*.safetensors")):
        return output_dir
    raise FileNotFoundError(f"No merged checkpoint with config.json and .safetensors found in {output_dir}")


def upload_latest_checkpoint(output_dir: Path, hub_model_id: str) -> dict[str, Any]:
    """Upload the latest merged GRPO checkpoint from ``output_dir`` to a private HF model repo."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - optional outside HF orchestration env

    target = resolve_latest_checkpoint(output_dir)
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
        commit_message="Upload Stage 2 Environmental GRPO merged checkpoint",
    )
    files = api.list_repo_files(repo_id=hub_model_id, repo_type="model")
    if "config.json" not in files:
        raise RuntimeError(f"Uploaded repo {hub_model_id} is missing config.json: {files}")
    safetensors_files = [f for f in files if f.endswith(".safetensors")]
    if not safetensors_files:
        raise RuntimeError(f"Uploaded repo {hub_model_id} has no .safetensors files: {files}")
    return {
        "hub_model_id": hub_model_id,
        "source_dir": str(target),
        "safetensors_count": len(safetensors_files),
        "file_count": len(files),
        "status": "uploaded",
    }


def _resolve_tokens(env_file: Path, *, need_whitecircle: bool) -> dict[str, str]:
    from huggingface_hub import get_token  # noqa: PLC0415 - optional outside HF orchestration env

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("Missing HF token; run `hf auth login` first.")
    secrets: dict[str, str] = {"HF_TOKEN": hf_token}
    if need_whitecircle:
        file_env = load_env_file(env_file)
        wc_key = os.environ.get("WHITECIRCLE_API_KEY") or file_env.get("WHITECIRCLE_API_KEY")
        if not wc_key:
            raise RuntimeError(f"Missing WHITECIRCLE_API_KEY in environment or {env_file}")
        secrets["WHITECIRCLE_API_KEY"] = wc_key
    return secrets


def build_job_specs(
    preset_name: str,
    *,
    bucket_id: str = DEFAULT_BUCKET,
    code_repo: str = DEFAULT_CODE_REPO,
    model_id: str = DEFAULT_SFT_MODEL,
    network_group: str | None = None,
    max_steps: int | None = None,
    save_steps: int | None = None,
    timeout: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct pure job parameter dictionaries for vLLM and trainer HF Jobs."""
    preset = PRESETS[preset_name]
    run_suffix = uuid.uuid4().hex[:6]
    group = network_group or f"piguard-{preset_name}-{run_suffix}"
    run_name = f"{preset.run_name}-{group.rsplit('-', 1)[-1] if network_group else run_suffix}"
    steps = max_steps if max_steps is not None else preset.max_steps
    s_steps = save_steps if save_steps is not None else preset.save_steps
    tmo = timeout or preset.timeout
    vllm_spec: dict[str, Any] = {
        "image": VLLM_IMAGE,
        "command": build_vllm_command(model_id=model_id),
        "flavor": "h200",
        "timeout": tmo,
        "name": f"{preset.run_name}-vllm",
        "network_group": group,
        "network_aliases": ["vllm"],
        "volume_bucket": bucket_id,
        "code_repo": code_repo,
        "env": {
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/outputs/hf",
            "NCCL_DEBUG": "WARN",
        },
    }
    trainer_spec: dict[str, Any] = {
        "image": HOPPER_IMAGE,
        "command": [
            "bash",
            "-lc",
            build_trainer_shell_script(
                config_rel=preset.config_rel,
                run_name=run_name,
                max_steps=steps,
                save_steps=s_steps,
                hub_model_id=preset.hub_model_id,
            ),
        ],
        "flavor": "h200x2",
        "timeout": tmo,
        "name": f"{preset.run_name}-trainer",
        "network_group": group,
        "volume_bucket": bucket_id,
        "code_repo": code_repo,
        "env": {
            "PYTHONPATH": f"/workspace:{CODE_MOUNT_PATH}",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/outputs/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            "RAY_TMPDIR": "/tmp",
            "NCCL_DEBUG": "WARN",
        },
    }
    return vllm_spec, trainer_spec


def launch_preset(
    preset_name: str,
    *,
    bucket_id: str = DEFAULT_BUCKET,
    code_repo: str = DEFAULT_CODE_REPO,
    model_id: str = DEFAULT_SFT_MODEL,
    env_file: Path = DEFAULT_ENV_FILE,
    max_steps: int | None = None,
    save_steps: int | None = None,
    timeout: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Sync code to private HF dataset repo and launch (or preview) vLLM + trainer jobs."""
    preset = PRESETS[preset_name]
    vllm_spec, trainer_spec = build_job_specs(
        preset_name,
        bucket_id=bucket_id,
        code_repo=code_repo,
        model_id=model_id,
        max_steps=max_steps,
        save_steps=save_steps,
        timeout=timeout,
    )
    if dry_run:
        return {
            "dry_run": True,
            "preset": preset_name,
            "bucket_id": bucket_id,
            "code_repo": code_repo,
            "vllm": vllm_spec,
            "trainer": trainer_spec,
        }

    from huggingface_hub import Volume, run_job  # noqa: PLC0415 - optional outside HF orchestration env

    mounts = [
        Volume(type="bucket", source=bucket_id, mount_path="/outputs"),
        Volume(type="dataset", source=code_repo, mount_path=CODE_MOUNT_PATH, read_only=True),
    ]
    vllm_run_args = {k: v for k, v in vllm_spec.items() if k not in ("volume_bucket", "code_repo")} | {
        "volumes": mounts
    }
    trainer_run_args = {k: v for k, v in trainer_spec.items() if k not in ("volume_bucket", "code_repo")} | {
        "volumes": mounts
    }

    secrets = _resolve_tokens(env_file, need_whitecircle=preset.needs_whitecircle)
    synced = sync_code_to_dataset_repo(repo_id=code_repo)
    vllm_job = run_job(**vllm_run_args, secrets={"HF_TOKEN": secrets["HF_TOKEN"]})
    trainer_job = run_job(**trainer_run_args, secrets=secrets)
    return {
        "dry_run": False,
        "preset": preset_name,
        "code_repo": code_repo,
        "synced_files": len(synced),
        "network_group": vllm_spec["network_group"],
        "vllm_job_id": vllm_job.id,
        "vllm_job_url": vllm_job.url,
        "trainer_job_id": trainer_job.id,
        "trainer_job_url": trainer_job.url,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for HF Jobs orchestration."""
    parser = argparse.ArgumentParser(description="Launch Stage 2 PiGuard Environmental GRPO on HF Jobs.")
    parser.add_argument(
        "--action",
        choices=("smoke", "verifier", "whitecircle", "cancel", "wait-vllm", "upload-latest"),
        required=True,
    )
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--code-repo", default=DEFAULT_CODE_REPO)
    parser.add_argument("--model-id", default=DEFAULT_SFT_MODEL)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--timeout", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--job-ids", nargs="*", default=[], help="Job IDs to cancel for --action cancel.")
    parser.add_argument("--output-dir", default="", help="Checkpoint root directory for --action upload-latest.")
    parser.add_argument("--hub-model-id", default="", help="Target HF repo ID for --action upload-latest.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.action == "wait-vllm":
        wait_for_vllm_health()
        return 0
    if args.action == "upload-latest":
        import json  # noqa: PLC0415

        if not args.output_dir or not args.hub_model_id:
            raise SystemExit("--output-dir and --hub-model-id are required for --action upload-latest")
        info = upload_latest_checkpoint(Path(args.output_dir), args.hub_model_id)
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
        return 0
    if args.action == "cancel":
        from huggingface_hub import HfApi  # noqa: PLC0415 - optional outside HF orchestration env

        api = HfApi()
        for jid in args.job_ids:
            api.cancel_job(jid)
        sys.stdout.write(f"Cancelled jobs: {args.job_ids}\n")
        return 0

    import json  # noqa: PLC0415

    result = launch_preset(
        args.action,
        bucket_id=args.bucket,
        code_repo=args.code_repo,
        model_id=args.model_id,
        env_file=Path(args.env_file),
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
