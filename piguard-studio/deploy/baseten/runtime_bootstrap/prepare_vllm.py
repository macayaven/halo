"""Apply the official Halo source patch to the matching vLLM runtime."""

import argparse
import fcntl
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_DISTRIBUTIONS = {
    "vllm": "0.32.0",
    "torch": "2.13.0+cu130",
}
_RUN_OVERLAY_PATCH = """
import runpy
import sys
from pathlib import Path

overlay, script, *args = sys.argv[1:]
sys.path[:0] = [overlay, str(Path(script).parent)]
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
"""


def patch_command(patch, overlay=None):
    python = [sys.executable, "-B"]
    if overlay is None:
        return [*python, "-E", "-s", str(patch)]
    return [*python, "-I", "-c", _RUN_OVERLAY_PATCH, str(overlay), str(patch)]


def prepare_overlay(patch, overlay):
    destination = overlay / "vllm"
    if destination.exists():
        subprocess.run([*patch_command(patch, overlay), "--verify"], check=True)
        return

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The vLLM source package is unavailable in this interpreter")
    source = Path(next(iter(spec.submodule_search_locations))).resolve(strict=True)
    sys.path.insert(0, str(patch.parent))
    try:
        # The verified runtime bundle supplies this module at the selected patch path.
        from patch_vllm_source import EDITS  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    source_files = {source / edit.path for edit in EDITS}

    def copy_or_link(path, target):
        if Path(path) in source_files:
            return shutil.copyfile(path, target)
        return os.symlink(path, target)

    with tempfile.TemporaryDirectory(prefix="prepare-halo-", dir=overlay) as temporary:
        staging = Path(temporary)
        shutil.copytree(
            source, staging / "vllm", copy_function=copy_or_link, ignore=shutil.ignore_patterns("__pycache__")
        )
        command = patch_command(patch, staging)
        subprocess.run(command, check=True)
        subprocess.run([*command, "--verify"], check=True)
        (staging / "vllm").rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, help="Existing writable directory for a patched vLLM package overlay")
    args = parser.parse_args()
    for name, expected in REQUIRED_DISTRIBUTIONS.items():
        installed = importlib.metadata.version(name)
        if installed != expected:
            raise SystemExit(f"Halo inference requires {name}=={expected}. Installed: {installed}")

    patch = Path(__file__).resolve().parent / "halo" / "patch_vllm_source.py"
    lock_path = Path(tempfile.gettempdir()) / f"piguard-halo-vllm-patch-{os.getuid()}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.overlay is not None:
            overlay = args.overlay.resolve(strict=True)
            if not overlay.is_dir():
                raise SystemExit(f"vLLM overlay path is not a directory: {overlay}")
            prepare_overlay(patch, overlay)
            return

        command = patch_command(patch)
        verify = subprocess.run([*command, "--verify"], capture_output=True, text=True, check=False)
        if verify.returncode == 0:
            sys.stdout.write(verify.stdout)
            return
        subprocess.run(command, check=True)
        subprocess.run([*command, "--verify"], check=True)


if __name__ == "__main__":
    main()
