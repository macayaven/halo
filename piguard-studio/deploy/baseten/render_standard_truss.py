"""Package an authenticated standard Baseten Truss for one private PiGuard checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from .render_config import CHECKPOINTS, build_config

_MODEL_SOURCE = Path(__file__).with_name("standard_truss") / "model"
_RUNTIME_FILES = ("prepare_vllm.py", "gpt_oss_text_tool_parser.py", "gpt_oss_reasoning_parser.py")
_RUNTIME_DIRECTORIES = ("halo", "vllm_patches", "halo-license")

# vLLM and Torch must match the Halo patch and CUDA wheel ABI.
_REQUIREMENTS = [
    "--extra-index-url https://download.pytorch.org/whl/cu130",
    "vllm==0.32.0",
    "torch==2.13.0+cu130",
    "torchaudio==2.11.0+cu130",
    "torchvision==0.28.0+cu130",
    "transformers==5.19.0",
    # Override Truss's older default within the supported server constraint.
    "fastapi[standard]==0.136.3",
]


def build_standard_config(role: str, volume: str) -> dict:
    config = build_config(role, volume)
    del config["base_image"], config["docker_server"], config["environment_variables"]["PYTHONPATH"]
    config["python_version"] = "py312"
    config["requirements"] = list(_REQUIREMENTS)
    return config


def _validate_bundle(assets: Path) -> None:
    for name in _RUNTIME_FILES:
        candidate = assets / name
        if not candidate.is_file() or candidate.is_symlink():
            raise ValueError(f"Required runtime asset is missing or not a regular file: {name}")
    for name in _RUNTIME_DIRECTORIES:
        directory = assets / name
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Required runtime asset directory is missing: {name}")
        if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in directory.rglob("*")):
            raise ValueError(f"Runtime asset directory must contain regular files: {name}")


def package_truss(role: str, volume: str, runtime_assets: Path, truss_dir: Path) -> Path:
    config = build_standard_config(role, volume)
    runtime_assets = runtime_assets.resolve(strict=True)
    truss_dir = truss_dir.absolute()
    _validate_bundle(runtime_assets)
    if truss_dir.exists() or truss_dir.is_symlink():
        raise ValueError("Choose a new Truss output directory.")
    with tempfile.TemporaryDirectory(prefix=".piguard-truss-", dir=truss_dir.parent) as temp:
        staging = Path(temp) / "truss"
        shutil.copytree(_MODEL_SOURCE, staging / "model", ignore=shutil.ignore_patterns("__pycache__"))
        bundled = staging / "data" / "runtime"
        bundled.mkdir(parents=True)
        for name in _RUNTIME_FILES:
            shutil.copyfile(runtime_assets / name, bundled / name)
        for name in _RUNTIME_DIRECTORIES:
            shutil.copytree(runtime_assets / name, bundled / name, ignore=shutil.ignore_patterns("__pycache__"))
        (staging / "config.yaml").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Archive members must be accessible to Truss's serving user even when
        # the verified source bundle was staged with owner-only permissions.
        for path in (staging, *staging.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)
        staging.rename(truss_dir)
    return truss_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("role", choices=CHECKPOINTS)
    parser.add_argument("volume", help="Immutable BDN volume reference for this role")
    parser.add_argument("--runtime-assets", required=True, type=Path, help="Verified Halo inference bundle")
    parser.add_argument("--truss-dir", required=True, type=Path, help="New directory for the packaged Truss")
    args = parser.parse_args()
    try:
        output = package_truss(args.role, args.volume, args.runtime_assets, args.truss_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(f"{output}\n")


if __name__ == "__main__":
    main()
