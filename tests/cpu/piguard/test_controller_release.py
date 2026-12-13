"""The submitted commands must rebuild the Controller and score either side of the comparison."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from torch.distributed.run import get_args_parser

from piguard.cli import train_controller_champion as train

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "competition/submission.yaml"


def test_manifest_trains_and_uses_one_scorer_for_both_models(tmp_path):
    submission = yaml.safe_load(MANIFEST.read_text())
    train = submission["run"]["command"]
    score = submission["finetune"]["eval_command"]
    assert train == submission["finetune"]["command"]
    assert submission["finetune"]["recipe"] == submission["run"]["config"] == shlex.split(train)[-1]
    assert train != score
    plan = subprocess.check_output([sys.executable, *shlex.split(train)[1:], "--dry-run"], cwd=ROOT, text=True)
    assert [stage["name"] for stage in json.loads(plan)["stages"]] == ["clean-sft-v2", "clean-grpo-v2"]

    outputs = []
    for model in ["unsloth/gpt-oss-20b-BF16", "macayaven/piguard-controller-clean-v2"]:
        env = dict(os.environ, MODEL=model, PIGUARD_EVAL_ROOT=str(tmp_path), VLLM_SERVER_URL="")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
        report = json.loads(subprocess.check_output(["bash", "-c", score + " --dry-run"], cwd=ROOT, env=env))
        assert report["serve_cmd"][2] == model
        args = report["eval_cmd"]
        assert args[args.index("--seeds") + 1 : args.index("--seeds") + 4] == ["42", "43", "44"]
        outputs.append(Path(report["dataset"]))
    assert outputs[0] != outputs[1]
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert len(outputs[0].read_text().splitlines()) == 48


def test_training_chain_uses_epoch_one_and_stock_weights(tmp_path, monkeypatch):
    def weights(directory, value):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}")
        save_file({"weight": torch.tensor([value], dtype=torch.bfloat16)}, str(directory / "model.safetensors"))

    base = tmp_path / "base"
    weights(base, 2)
    calls = []

    def fake_fit(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "torch.distributed.run"]
        args = get_args_parser().parse_args(command[3:])
        assert args.module and args.standalone and args.nproc_per_node == "1"
        cfg = yaml.safe_load(Path(command[-1]).read_text())
        out = Path(cfg["output_dir"])
        calls.append((command, cfg))
        if out.name == "clean-grpo-v2":
            weights(out / "checkpoint-12" / "merged", 6)
            (out / "checkpoint-12" / "trainer_state.json").write_text('{"global_step": 12}\n')
        else:
            weights(out / "checkpoint-3" / "merged", 15)
            weights(out / "checkpoint-12", 8)
            (out / "checkpoint-12" / "trainer_state.json").write_text('{"global_step": 12}\n')

    def fixture_input(repo_id, *, filename, revision, repo_type):
        assert repo_type == "dataset" and len(revision) == 40
        file = tmp_path / repo_id / filename
        file.parent.mkdir(parents=True)
        file.write_bytes(b"fixture")
        return str(file)

    recipe_path = ROOT / yaml.safe_load(MANIFEST.read_text())["run"]["config"]
    recipe = yaml.safe_load(recipe_path.read_text())
    for stage in recipe["stages"]:
        stage["sha256"] = hashlib.sha256(b"fixture").hexdigest()
    recipe_file = tmp_path / "recipe.yaml"
    recipe_file.write_text(yaml.safe_dump(recipe))
    out = tmp_path / "run"
    monkeypatch.setattr(train.subprocess, "run", fake_fit)
    with patch("huggingface_hub.snapshot_download", return_value=str(base)) as base_fetch:
        with patch("huggingface_hub.hf_hub_download", side_effect=fixture_input):
            train.main([str(recipe_file), "--output-dir", str(out)])
    assert base_fetch.call_args.kwargs["revision"] == "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
    assert [Path(cfg["output_dir"]).name for _, cfg in calls] == ["clean-sft-v2", "clean-grpo-v2"]
    assert [cmd[-2] for cmd, _ in calls] == ["scripts.training.sft", "piguard.cli.train_offline_grpo"]
    assert all(cfg["report_to"] == "none" and cfg["seed"] == 42 for _, cfg in calls)
    assert calls[0][1]["model_name_or_path"] == str(base)
    assert Path(calls[1][1]["model_name_or_path"]) == Path(calls[0][1]["output_dir"]) / "checkpoint-12"
    assert [Path(cfg["dataset"][0]).suffix for _, cfg in calls] == [".jsonl", ".jsonl"]
    assert calls[-1][1]["num_train_epochs"] == 1.5 and calls[-1][1]["learning_rate"] == 4e-6
    expected = torch.tensor([6 * 0.95 + 2 * 0.05], dtype=torch.bfloat16)
    assert torch.equal(load_file(str(out / "champion" / "model.safetensors"))["weight"], expected)
    runtime = json.loads((out / "runtime.json").read_text())
    assert runtime["elapsed_seconds"] > 0 and runtime["seed"] == 42
    assert (out / "clean-sft-v2" / "training_args.json").is_file()
    assert (out / "clean-grpo-v2" / "trainer_state.json").is_file()
    with pytest.raises(FileExistsError):
        train.main([str(recipe_file), "--output-dir", str(out)])


def test_corrupt_training_input_stops_before_model_fetch(tmp_path):
    rows = tmp_path / "train.jsonl"
    rows.write_bytes(b"corrupt")
    recipe = ROOT / yaml.safe_load(MANIFEST.read_text())["run"]["config"]
    with patch("huggingface_hub.hf_hub_download", return_value=str(rows)):
        with patch("huggingface_hub.snapshot_download") as download, patch.object(train.subprocess, "run") as fit:
            with pytest.raises(ValueError, match="checksum mismatch for clean-sft-v2"):
                train.main([str(recipe), "--output-dir", str(tmp_path / "bad-input")])
    download.assert_not_called()
    fit.assert_not_called()


def test_selected_checkpoint_must_exist_even_if_the_final_epoch_is_available(tmp_path):
    later_epoch = tmp_path / "checkpoint-570"
    later_epoch.mkdir()
    (later_epoch / "config.json").write_text("{}")
    (later_epoch / "model.safetensors").touch()
    with pytest.raises(FileNotFoundError, match="checkpoint-285"):
        train.full_weights(tmp_path / "checkpoint-285")
