"""Optional Modal B200 OpenAI-compatible vLLM server for live PiGuard Studio generation."""

import subprocess

import modal

app = modal.App("piguard-studio-vllm")

vllm_image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").pip_install("vllm")


@app.function(
    image=vllm_image,
    gpu="B200",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=300,
)
@modal.web_server(port=8000, startup_timeout=600)
def serve_v10_champion():
    subprocess.Popen(
        [
            "vllm",
            "serve",
            "macayaven/piguard-controller-clean-v2",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--dtype",
            "auto",
            "--moe-backend",
            "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "openai",
            "--max-model-len",
            "32768",
        ]
    )
