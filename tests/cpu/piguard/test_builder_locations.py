"""Portable Clean v2 inputs. These tests never need to contact a provider."""

import runpy
from pathlib import Path

import pytest

from piguard.cli import build_architect_clean_v2_dataset as architect
from piguard.cli import build_clean_v2_dataset as initial
from piguard.cli import build_controller_clean_v21_dataset as controller


def test_live_generation_only_reads_an_explicit_file(tmp_path, capsys, monkeypatch):
    def unexpected_work(*args, **kwargs):
        pytest.fail("The builder started before checking its online inputs")

    monkeypatch.setattr(initial, "materialize_test_split", unexpected_work)
    monkeypatch.setenv("PIGUARD_ISOLATION_MODE", "subprocess")
    target = tmp_path / "output"
    with pytest.raises(SystemExit) as exc:
        initial.main(["--out-dir", str(target)])
    assert exc.value.code == 2
    assert "--env-file" in capsys.readouterr().err
    assert not target.exists()


def test_clean_builders_use_one_local_artifact_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[4] / "artifacts"
    assert initial._DEFAULT_OUT_DIR == controller.DEFAULT_IN_DIR == root / "clean_retrain_v2/data"
    assert root / "clean_retrain_v2/data_v21" == controller.DEFAULT_OUT_DIR
    assert architect.DEFAULT_EVAL_REFS_DIR == controller.DEFAULT_IN_DIR / "_eval_refs"
    assert root / "clean_retrain_v2/architect_data" == architect.DEFAULT_OUT_DIR


def test_defaults_follow_a_relocated_checkout(tmp_path):
    source = Path(initial.__file__).with_name("build_controller_clean_v21_dataset.py")
    target = tmp_path / "checkout" / "piguard" / "cli" / source.name
    target.parent.mkdir(parents=True)
    target.write_bytes(source.read_bytes())
    loaded = runpy.run_path(str(target))
    assert loaded["DEFAULT_IN_DIR"] == tmp_path.resolve() / "artifacts/clean_retrain_v2/data"
