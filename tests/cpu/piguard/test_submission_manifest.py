"""Strict schema, type, artifact, and safety tests for competition/submission.yaml and SUBMISSION.md."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MANIFEST_PATH = _REPO_ROOT / "competition" / "submission.yaml"
_SUBMISSION_MD_PATH = _REPO_ROOT / "competition" / "SUBMISSION.md"

_REQUIRED_TOP_KEYS = {
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
}

_REQUIRED_NESTED_KEYS = {
    "run": {"command", "config", "gpus", "hardware", "minutes"},
    "result": {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"},
    "optimization": {"category", "dataset", "subset", "dataset_reason", "post"},
    "finetune": {
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    },
    "partner": {"used", "url", "video"},
}

_ALLOWED_HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
_SECRET_RE = re.compile(r"(?:hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}|\.ts\.net)")


def test_submission_yaml_exact_schema_types_and_artifacts() -> None:
    data: dict[str, Any] = yaml.safe_load(_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert set(data.keys()) == _REQUIRED_TOP_KEYS

    for section, keys in _REQUIRED_NESTED_KEYS.items():
        assert isinstance(data[section], dict)
        assert set(data[section].keys()) == keys

    # Also cross-check against upstream base template if halo remote exists.
    base_res = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "show", "halo/competition:competition/submission.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    if base_res.returncode == 0 and base_res.stdout.strip():
        template = yaml.safe_load(base_res.stdout)
        assert set(data.keys()) == set(template.keys())
        for sec in _REQUIRED_NESTED_KEYS:
            assert set(data[sec].keys()) == set(template[sec].keys())

    assert data["schema"] == 1
    assert data["track"] == "ft-gpt-oss"
    assert isinstance(data["partner_tracks"], list)
    assert re.fullmatch(r"[0-9a-f]{40}", str(data["base_commit"]))
    assert isinstance(data["final_review"], bool)
    assert data["run"]["hardware"] in _ALLOWED_HARDWARE
    assert isinstance(data["run"]["gpus"], int) and 1 <= data["run"]["gpus"] <= 8
    assert isinstance(data["result"]["baseline"], (int, float))
    assert isinstance(data["result"]["value"], (int, float))
    assert isinstance(data["result"]["repeats"], int) and data["result"]["repeats"] >= 3
    assert isinstance(data["result"]["seed"], int)

    for k, v in data["extra"].items():
        assert isinstance(k, str) and isinstance(v, str)

    for rel_path in [*data["artifacts"], *data["trajectories"]]:
        if str(rel_path).startswith("https://"):
            continue
        full = _REPO_ROOT / str(rel_path)
        assert full.is_file(), f"Missing manifest file: {full}"
        assert full.stat().st_size < 10 * 1024 * 1024, f"File exceeds 10MB limit: {full}"


def test_submission_files_free_of_secrets_and_em_dashes() -> None:
    for path in (_MANIFEST_PATH, _SUBMISSION_MD_PATH):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Unexpected em-dash in {path}"
        assert not _SECRET_RE.search(text), f"Potential secret pattern in {path}"

    md = _SUBMISSION_MD_PATH.read_text(encoding="utf-8")
    assert "Team lead: @macayaven" in md
    assert "Intended submission branch in the public fork: work" in md
    assert "Rules read and accepted by: @macayaven, 2026-12-02" in md
