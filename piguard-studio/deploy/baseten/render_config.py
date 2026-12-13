"""Render a config-only Truss for a private PiGuard review deployment."""

import argparse
import json
import re
import shlex
import sys

CHECKPOINTS = {
    "architect": ("macayaven/piguard-architect-clean-v2", "45055d389f63b728aa80cd2da724f4e97c916346"),
    "controller": ("macayaven/piguard-controller-clean-v2", "41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7"),
}
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MOUNT = "/mnt/piguard"
PORT = 8000


def build_config(role: str, volume: str) -> dict:
    model_id, revision = CHECKPOINTS[role]
    prefix = f"bdn:piguard-review/{role}@"
    digest = re.fullmatch(re.escape(prefix) + r"(?:b3:)?([0-9a-f]{64})", volume)
    if not digest:
        raise ValueError(f"Expected an immutable {prefix}b3:<64 lowercase hex characters> volume reference.")

    # Keep the loader and Harmony parsers aligned with the evaluated vLLM runtime.
    serve = [
        "vllm",
        "serve",
        MOUNT,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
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
        f"{MOUNT}/chat_template.jinja",
        "--max-model-len",
        "32768",
    ]
    return {
        "model_name": f"piguard-review-{role}",
        "model_metadata": {"huggingface_model_id": model_id, "huggingface_revision": revision},
        "base_image": {"image": IMAGE},
        "bdn": {"mounts": [{"source": f"{prefix}b3:{digest[1]}", "path": MOUNT}]},
        "resources": {"accelerator": "H100", "use_gpu": True},
        "runtime": {"health_checks": {"startup_threshold_seconds": 900}},
        "environment_variables": {
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "XDG_CACHE_HOME": "/tmp/piguard/cache",
            "TRITON_CACHE_DIR": "/tmp/piguard/triton",
        },
        "docker_server": {
            "no_build_with_start_script": True,
            "start_command": shlex.join(serve),
            "server_port": PORT,
            "predict_endpoint": "/v1/chat/completions",
            "readiness_endpoint": "/health",
            "liveness_endpoint": "/health",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("role", choices=CHECKPOINTS)
    parser.add_argument("volume", help="Immutable BDN volume reference for this role")
    args = parser.parse_args()
    try:
        config = build_config(args.role, args.volume)
    except ValueError as exc:
        parser.error(str(exc))
    # JSON is a YAML subset and keeps this helper independent of third-party packages.
    sys.stdout.write(json.dumps(config, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
