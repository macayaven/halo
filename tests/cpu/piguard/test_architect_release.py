"""Both portable post-training recipes must use the exact locked parents and rows."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from piguard.cli import train_architect_champion as train
from piguard.cli.training_inputs import verify_inputs

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "piguard/configs/architect_champion.yaml"


def weight(path, number):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    save_file({"weight": torch.tensor([number], dtype=torch.bfloat16)}, str(path / "model.safetensors"))


def read_weight(path):
    return load_file(str(Path(path) / "model.safetensors"))["weight"].item()


def test_architect_three_merges_consume_selected_steps_and_controller(tmp_path, monkeypatch):
    recipe = yaml.safe_load(RECIPE.read_text())
    base, controller, run = [tmp_path / name for name in ("stock", "controller", "run")]
    weight(base, 2)
    weight(controller, 20)
    seen = []
    def fit(cmd, **kwargs):
        config = yaml.safe_load(Path(cmd[-1]).read_text())
        output = Path(config["output_dir"])
        stage = recipe["stages"][len(seen)]
        assert cmd[-2] == stage["trainer"]
        seen.append(read_weight(config["model_name_or_path"]))
        weight(output / f"checkpoint-{stage['select_step']}" / "merged", 4 + 2 * len(seen))
    monkeypatch.setattr(train.subprocess, "run", fit)
    monkeypatch.setattr(train, "verify_inputs", lambda r, d: [(s, {"dataset":["unused"]}, d / "input.jsonl") for s in r["stages"]])
    with patch("huggingface_hub.snapshot_download", return_value=str(base)):
        assert train.main([str(RECIPE), "--inputs-dir", str(tmp_path), "--controller-weights", str(controller), "--output-dir", str(run)]) == 0
    def bf(number):
        return torch.tensor(number, dtype=torch.bfloat16).item()
    assert seen == [2,6,8,bf(10*.9+2*.1),bf(12*.8+20*.2)]
    assert read_weight(run/"champion") == bf((14+seen[-1])/2)
    assert len(json.loads((run/"runtime.json").read_text())["stage_seconds"]) == 5
    with pytest.raises(FileExistsError):
        train.main([str(RECIPE), "--inputs-dir", str(tmp_path), "--controller-weights", str(controller), "--output-dir", str(run)])


def test_archive_input_is_required_and_checked_before_gpu(tmp_path):
    recipe = yaml.safe_load(RECIPE.read_text())
    with pytest.raises(FileNotFoundError):
        verify_inputs(recipe, tmp_path)
    path = tmp_path / "architect_data/sft_train_v2.jsonl"
    path.parent.mkdir()
    path.write_text('{"sample":"unrelated"}\n')
    with pytest.raises(ValueError, match="mismatch"):
        verify_inputs(recipe, tmp_path)
