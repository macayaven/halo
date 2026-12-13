"""Rebuild Architect Clean v2 (SFT + Offline GRPO + BF16 WARP 90/10) on 1x H200 from stock BF16."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import yaml

from piguard.cli import train_controller_champion as controller
from piguard.cli.materialize_training_inputs import DEFAULT_LOCK, materialize, parse_lock
from piguard.cli.training_inputs import ROOT, verify_inputs
from piguard.tasks.warp_soup import merge_safetensors_checkpoints


def _resolve_local_inputs(recipe, directory: Path):
    base = str(recipe.get("base_revision") or "")
    if not re.fullmatch(r"[a-f0-9]{40}", base):
        raise ValueError("A pinned base revision is required")
    inputs = []
    for stage in recipe["stages"]:
        trainer = ROOT / (stage["trainer"].replace(".", "/") + ".py")
        if not trainer.is_file():
            raise FileNotFoundError(trainer)
        config = yaml.safe_load((ROOT / stage["config"]).read_text())
        ds_spec = stage["dataset"]
        path = (directory / ds_spec["file"]).resolve(strict=True)
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Training file outside input directory for {stage['name']}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = ds_spec.get("sha256")
        if expected and digest != expected:
            raise ValueError(f"Input digest mismatch for {stage['name']}: got {digest}, expected {expected}")
        inputs.append((stage, config, path))
    return inputs


def _has_hub_stage_datasets(recipe) -> bool:
    return bool(recipe.get("stages")) and all(
        isinstance(stage.get("dataset"), dict)
        and "repo" in stage["dataset"]
        and "file" in stage["dataset"]
        and "revision" in stage["dataset"]
        for stage in recipe["stages"]
    )


def _download_stage_inputs(recipe):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    base = str(recipe.get("base_revision") or "")
    if not re.fullmatch(r"[a-f0-9]{40}", base):
        raise ValueError("A pinned base revision is required")
    inputs = []
    for stage in recipe["stages"]:
        trainer = ROOT / (stage["trainer"].replace(".", "/") + ".py")
        if not trainer.is_file():
            raise FileNotFoundError(trainer)
        config = yaml.safe_load((ROOT / stage["config"]).read_text())
        ds_spec = stage["dataset"]
        rows = Path(
            hf_hub_download(
                ds_spec["repo"],
                repo_type="dataset",
                filename=ds_spec["file"],
                revision=ds_spec["revision"],
            )
        )
        with rows.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = ds_spec.get("sha256")
        if expected and digest != expected:
            raise ValueError(f"Input digest mismatch for {stage['name']}: got {digest}, expected {expected}")
        inputs.append((stage, config, rows))
    return inputs


def _resolve_stage_inputs(recipe, directory: Path):
    if all(isinstance(stage.get("dataset"), dict) and "file" in stage["dataset"] for stage in recipe["stages"]):
        return _resolve_local_inputs(recipe, directory)
    return verify_inputs(recipe, directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New run directory")
    parser.add_argument("--inputs-dir", type=Path, help="Directory holding the stage training files")
    parser.add_argument("--controller-weights", type=Path, help="Existing completed Controller export from the companion recipe")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text())
    if args.dry_run:
        print(json.dumps(recipe, indent=2))
        return 0
    if args.verify_inputs:
        if not args.inputs_dir:
            parser.error("--verify-inputs requires --inputs-dir")
        verified = _resolve_stage_inputs(recipe, args.inputs_dir)
        controller_recipe = recipe.get("controller_recipe")
        if controller_recipe and not args.controller_weights:
            parent_recipe = yaml.safe_load((ROOT / controller_recipe).read_text())
            verify_inputs(parent_recipe, args.inputs_dir)
        elif controller_recipe and args.controller_weights:
            controller.full_weights(args.controller_weights)
        suffix = " and the Controller dependency" if controller_recipe else ""
        print(f"Verified {len(verified)} Architect stage files{suffix}.")
        return 0

    from huggingface_hub import snapshot_download
    start = time.monotonic()
    run = args.output_dir.resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="piguard-architect-"))
    if args.output_dir:
        run.mkdir(parents=True, exist_ok=False)
    directory = args.inputs_dir
    if directory is None:
        if _has_hub_stage_datasets(recipe):
            checked = _download_stage_inputs(recipe)
        else:
            directory = run / "inputs"
            materialize(parse_lock(json.loads(DEFAULT_LOCK.read_bytes())), directory)
            checked = _resolve_stage_inputs(recipe, directory)
    else:
        checked = _resolve_stage_inputs(recipe, directory)
    controller_recipe = recipe.get("controller_recipe")
    frozen_controller = None
    if args.controller_weights:
        frozen_controller = controller.full_weights(args.controller_weights.resolve())
    elif controller_recipe:
        controller_run = run / "controller"
        controller.main([str(ROOT / controller_recipe), "--inputs-dir", str(directory), "--output-dir", str(controller_run)])
        frozen_controller = controller_run / "champion"
    stock = Path(snapshot_download(repo_id=recipe["base"], revision=recipe["base_revision"]))
    parent = stock
    configs = run / "configs"
    configs.mkdir()
    env = os.environ.copy()
    py_paths = [str(ROOT)]
    if os.environ.get("PIGUARD_DYNAMIC_FLEX_ATTENTION") == "1":
        py_paths.insert(0, str(ROOT / "piguard" / "cli" / "_runtime_patches"))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env.update(PYTHONPATH=os.pathsep.join(py_paths), CUDA_DEVICE_MAX_CONNECTIONS="1")
    elapsed = {}
    for stage, config, rows in checked:
        before = time.monotonic()
        name = stage["name"]
        output = run / name
        config.update(model_name_or_path=str(parent), dataset=[str(rows)], output_dir=str(output), report_to="none")
        rendered = configs / (name + ".yaml")
        rendered.write_text(yaml.safe_dump(config, sort_keys=False))
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1", "--module", stage["trainer"], str(rendered)], cwd=ROOT, env=env, check=True)
        controller._persist_stage_metadata(output, config)
        if stage.get("select_step") is not None:
            selected = controller.full_weights(output / f"checkpoint-{stage['select_step']}")
        else:
            selected = controller.full_weights(output, include_final_step=True)
        if merge := stage.get("merge"):
            anchors = {"stock": stock, "initializer": parent}
            if frozen_controller is not None:
                anchors["controller"] = frozen_controller
            fraction = merge["selected"]
            pending = run / (".merging-" + name)
            merge_safetensors_checkpoints([(selected, fraction), (anchors[merge["other"]], 1 - fraction)], pending)
            parent = run / (name + "-merged")
            pending.rename(parent)
        else:
            parent = selected
        elapsed[name] = time.monotonic() - before
    parent.rename(run / "champion")
    (run / "runtime.json").write_text(json.dumps({"stage_seconds": elapsed, "elapsed_seconds": time.monotonic() - start}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
