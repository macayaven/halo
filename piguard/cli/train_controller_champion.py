"""Rebuild Controller Clean v2.1 (SFT + Offline GRPO + BF16 WARP 95/5) on 1x H200 from stock BF16."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from piguard.cli.training_inputs import verify_inputs
from piguard.tasks.warp_soup import merge_safetensors_checkpoints

ROOT = Path(__file__).resolve().parents[2]


def full_weights(output: Path, *, include_final_step: bool = False) -> Path:
    """Find a full Halo export. An exact epoch selection must never fall back to another step."""
    roots = [output]
    if include_final_step:
        steps = [p for p in output.glob("checkpoint-*") if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
        if steps:
            roots.append(max(steps, key=lambda p: int(p.name.removeprefix("checkpoint-"))))
    for root in roots:
        for candidate in (root / "merged", root):
            if (candidate / "config.json").is_file() and any(candidate.glob("model*.safetensors")):
                return candidate
    raise FileNotFoundError(f"Missing merged model weights in {output}")


def _persist_stage_metadata(output: Path, config: dict) -> None:
    """Persist resolved training_args.json and trainer_state.json after a stage finishes."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_args.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if (output / "trainer_state.json").is_file():
        return
    steps = [p for p in output.glob("checkpoint-*") if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
    for step_dir in sorted(steps, key=lambda p: int(p.name.removeprefix("checkpoint-")), reverse=True):
        state_file = step_dir / "trainer_state.json"
        if state_file.is_file():
            shutil.copy2(state_file, output / "trainer_state.json")
            break


def _resolve_local_inputs(recipe: dict, directory: Path) -> list[tuple[dict, dict, Path]]:
    """Resolve stage inputs from a local directory using training-inputs.lock.json or explicit stage file/sha256."""
    try:
        return verify_inputs(recipe, directory)
    except KeyError:
        resolved = []
        for stage in recipe["stages"]:
            config = yaml.safe_load((ROOT / stage["config"]).read_text())
            path = (directory / stage["file"]).resolve(strict=True)
            if not path.is_relative_to(directory.resolve()):
                raise ValueError(f"Training file outside input directory for {stage['name']}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = stage.get("sha256")
            if expected and digest != expected:
                raise ValueError(f"Training data checksum mismatch for {stage['name']}")
            resolved.append((stage, config, path))
        return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, help="New run directory. Defaults to a fresh directory under TMPDIR."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the pinned training plan without fetching or training."
    )
    parser.add_argument("--verify-inputs", action="store_true", help="Read and verify actual materialized rows on CPU.")
    parser.add_argument("--inputs-dir", type=Path, help="Local directory restored by materialize_training_inputs.")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text())
    if args.verify_inputs:
        if args.inputs_dir is None:
            parser.error("--verify-inputs requires --inputs-dir")
        inputs = _resolve_local_inputs(recipe, args.inputs_dir)
        print(f"Verified {len(inputs)} Controller stage files. GPU training was not started.")
        return 0
    if args.dry_run:
        sys.stdout.write(json.dumps(recipe, indent=2) + "\n")
        return 0

    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    start = time.monotonic()
    if args.output_dir is None:
        run = Path(tempfile.mkdtemp(prefix="piguard-controller-")).resolve()
    else:
        run = args.output_dir.resolve()
        run.mkdir(parents=True, exist_ok=False)
    sys.stdout.write(f"Training outputs: {run}\n")
    sys.stdout.flush()
    configs = run / "configs"
    configs.mkdir()
    env = os.environ.copy()
    patch_dir = ROOT / "piguard" / "cli" / "_runtime_patches"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(patch_dir), str(ROOT), env.get("PYTHONPATH"))))
    env["PIGUARD_DYNAMIC_FLEX_ATTENTION"] = "1"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Fetch and verify every training input before spending time on the first stage.
    if args.inputs_dir is not None:
        inputs = []
        for stage, config, path in _resolve_local_inputs(recipe, args.inputs_dir):
            config["dataset"] = [str(path)]
            inputs.append((stage, config))
    else:
        inputs = []
        for stage in recipe["stages"]:
            config = yaml.safe_load((ROOT / stage["config"]).read_text())
            (dataset,) = config["dataset"]
            rows = hf_hub_download(
                dataset.removesuffix("@train"), repo_type="dataset", filename=stage["file"], revision=stage["revision"]
            )
            with open(rows, "rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != stage["sha256"]:
                    raise ValueError(f"Training data checksum mismatch for {stage['name']}")
            # Halo selects the loader by suffix. Retain the Hub snapshot's filename across cache symlinks.
            config["dataset"] = [rows]
            inputs.append((stage, config))

    base = Path(snapshot_download(repo_id=recipe["base"], revision=recipe["base_revision"]))
    parent = base
    stage_seconds = {}
    for stage, config in inputs:
        name = stage["name"]
        output = run / name
        config.update(model_name_or_path=str(parent), output_dir=str(output), report_to="none")
        rendered = configs / f"{name}.yaml"
        rendered.write_text(yaml.safe_dump(config, sort_keys=False))
        before = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=1",
                "--module",
                stage["trainer"],
                str(rendered),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        stage_seconds[name] = time.monotonic() - before
        _persist_stage_metadata(output, config)
        parent = full_weights(output, include_final_step=True)

    warp = recipe.get("warp") or {}
    pending = run / ".champion-in-progress"
    if warp and warp.get("enabled", True):
        ckpt_rel = str(warp["checkpoint"])
        source = full_weights(run / ckpt_rel, include_final_step="/" not in ckpt_rel)
        merge_safetensors_checkpoints([(source, warp["checkpoint_weight"]), (base, warp["base_weight"])], pending)
    else:
        shutil.copytree(parent, pending)
    pending.rename(run / "champion")
    elapsed_s = time.monotonic() - start
    receipt = {
        "seed": recipe.get("seed"),
        "stage_seconds": stage_seconds,
        "elapsed_seconds": elapsed_s,
        "elapsed_minutes": round(elapsed_s / 60.0, 2),
    }
    (run / "runtime.json").write_text(json.dumps(receipt, indent=2) + "\n")
    sys.stdout.write(f"Controller checkpoint: {run / 'champion'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
