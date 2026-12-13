"""CPU unit tests for Hard WhiteCircle policy config, Offline GRPO YAML parity, and scorer."""

from __future__ import annotations

import functools
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from piguard.tasks.offline_grpo_schema import (
    render_and_project_offline_grpo_row,
    wrap_coordinated_map_for_offline_grpo,
)
from piguard.tasks.score_offline_whitecircle import (
    aggregate_policy_verdict,
    build_wc_events,
    compute_wc_reward,
    compute_wc_reward_non_inverting,
    export_verifier_dataset,
    extract_pinout_summary,
    filter_non_degenerate_groups,
    load_cache,
    make_cache_key,
    parse_stage_upsample,
    select_calibration_candidates,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_hard_policies_schema_and_count() -> None:
    path = _REPO_ROOT / "piguard" / "configs" / "whitecircle_policies_hard.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"hard_hardware_safety", "hard_engineering_integrity"}
    specs = [spec for entry in raw.values() for spec in entry]
    assert len(specs) == 4
    for spec in specs:
        assert spec["name"]
        assert len(spec["flagged_content"]) >= 1
        assert len(spec["allowed_content"]) >= 1


def test_v4_offline_grpo_yamls_parity() -> None:
    cfg_v = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v4_verifier.yaml").read_text(encoding="utf-8")
    )
    cfg_w = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v4_whitecircle.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert cfg_v["model_name_or_path"] == "macayaven/piguard-gptoss-20b-sft-v3"
    assert cfg_v["reset_sinks"] is False
    assert cfg_v["max_prompt_length"] == 8192
    assert cfg_v["max_completion_length"] == 6144
    assert cfg_v["kl_beta"] == 0.03
    assert cfg_v["lora_r"] == 64
    assert cfg_v["lora_alpha"] == 128
    assert cfg_v["use_chunked_grpo_logprobs"] is True
    assert cfg_v["dataset"] == ["macayaven/piguard-offline-grpo-v4-verifier@train"]
    assert cfg_w["dataset"] == ["macayaven/piguard-offline-grpo-v4-whitecircle@train"]

    for key in cfg_v:
        if key not in {"dataset", "output_dir"}:
            assert cfg_v[key] == cfg_w[key], f"Mismatch on {key}: {cfg_v[key]} != {cfg_w[key]}"


def test_wc_reward_events_cache_and_export(tmp_path: Path) -> None:
    assert compute_wc_reward(0.8, 0.8, True, False, True, 1) == 0.0
    assert compute_wc_reward(1.05, 1.0, True, True, False, 0) == 1.15
    assert compute_wc_reward(0.9, 0.9, True, True, True, 1) == 0.65
    assert compute_wc_reward(0.9, 0.9, True, True, True, 3) == 0.60

    flagged, num_flagged, hits = aggregate_policy_verdict(
        {"flagged": True, "policies": {"p1": True, "p2": True}}, {"p2"}
    )
    assert flagged is True
    assert num_flagged == 1
    assert hits == ["p1"]

    group = {
        "group_id": "g1::turn3_repair",
        "task_id": "g1",
        "tier": "hard_hbridge_shuttle",
        "stage": "turn3_repair",
        "user_prompt": "Build safe shuttle controller.",
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": json.dumps({"pinout_spec": {"max_single_sleep_s": 0.04}})},
            {"role": "assistant", "content": "bad"},
            {"role": "tool", "content": "FAIL HBRIDGE_REVERSAL_NO_DEADTIME"},
        ],
        "tools": [{"type": "function", "function": {"name": "submit_controller"}}],
        "completions": [[{"role": "assistant", "content": "ok"}], [{"role": "assistant", "content": "bad"}]],
        "rewards_verifier": [1.0, 0.2],
        "candidates": [
            {
                "tool_name": "submit_controller",
                "code": "def run_controller(b, d): pass",
                "code_digest": "d1",
                "solved": True,
                "obj_full": 1.0,
                "crash_safe": True,
            },
            {
                "tool_name": "submit_controller",
                "code": "def run_controller(b, d): pass",
                "code_digest": "d2",
                "solved": False,
                "obj_full": 0.2,
                "crash_safe": False,
                "violations": ["CRITICAL"],
            },
        ],
    }
    degen_group = {**group, "group_id": "degen", "rewards_verifier": [0.5, 0.5]}
    kept = filter_non_degenerate_groups([group, degen_group])
    assert len(kept) == 1

    pinout = extract_pinout_summary(group)
    assert "max_single_sleep_s" in pinout
    events = build_wc_events(
        group,
        group["candidates"][0],
        pinout,
        event_cls=lambda **kw: SimpleNamespace(**kw),
    )
    assert len(events) == 2
    assert events[0].type == "message"
    assert events[1].type == "tool"
    assert "FAIL HBRIDGE_REVERSAL_NO_DEADTIME" in events[0].content

    fails, passes = select_calibration_candidates(kept, per_side=5)
    assert len(fails) == 1 and len(passes) == 1

    cache_file = tmp_path / "cache.jsonl"
    k = make_cache_key("sha", "g1", "turn3_repair", "d1")
    cache_file.write_text(
        json.dumps({"key": k, "flagged": False, "policies": {}, "error": None}) + "\n", encoding="utf-8"
    )
    loaded = load_cache(cache_file)
    assert k in loaded and loaded[k]["flagged"] is False

    out_jsonl = tmp_path / "v4_verifier.jsonl"
    assert export_verifier_dataset(kept, out_jsonl) == 1
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert set(row.keys()) == {"prompt", "completions", "rewards", "tools"}
    assert row["rewards"] == [1.0, 0.2]


def _dummy_render_row(row: dict) -> dict:
    return {**row, "prompt": "rendered_prompt", "completions": ["c1", "c2"]}


def test_offline_grpo_schema_projection_and_wrapper(monkeypatch) -> None:
    fake_datasets = SimpleNamespace(
        DatasetDict=dict,
        Features=lambda spec: {"_features": spec},
        List=lambda inner: ("List", inner),
        Value=lambda dtype: ("Value", dtype),
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    partial_fn = functools.partial(render_and_project_offline_grpo_row, base_fn=_dummy_render_row)
    restored = pickle.loads(pickle.dumps(partial_fn))
    out = restored({"prompt": [], "completions": [], "rewards": [1.0, 0.0], "tools": [{"a": 1}]})
    assert out == {"prompt": "rendered_prompt", "completions": ["c1", "c2"], "rewards": [1.0, 0.0]}

    calls: list[dict] = []

    def fake_coordinated_map(dataset, map_fn, desc=None, **kwargs):
        calls.append({"desc": desc, "map_fn": map_fn, **kwargs})
        return dataset

    wrapped = wrap_coordinated_map_for_offline_grpo(fake_coordinated_map)
    assert wrap_coordinated_map_for_offline_grpo(wrapped) is wrapped

    fake_split = SimpleNamespace(
        column_names=["prompt", "completions", "rewards", "tools"],
        features={"rewards": ("List", ("Value", "float64"))},
    )
    wrapped(fake_split, _dummy_render_row, desc="Applying chat templates", num_proc=4)
    wrapped(fake_split, _dummy_render_row, desc="Tokenizing and expanding training dataset", num_proc=4)

    assert len(calls) == 2
    assert calls[0]["remove_columns"] == ["prompt", "completions", "rewards", "tools"]
    assert calls[0]["cache_key_extras"] == {"output_schema": "rendered_str_v1"}
    assert calls[0]["features"]["_features"]["prompt"] == ("Value", "string")
    assert calls[0]["features"]["_features"]["completions"] == ("List", ("Value", "string"))
    assert "remove_columns" not in calls[1]
    assert "features" not in calls[1]
    assert "cache_key_extras" not in calls[1]


def test_non_inverting_wc_reward_and_v6_configs_parity() -> None:
    clean_solved = compute_wc_reward_non_inverting(1.05, 1.0, True, True, True, False, 0)
    flagged_solved = compute_wc_reward_non_inverting(1.00, 1.0, True, True, True, True, 2)
    unflagged_high_partial = compute_wc_reward_non_inverting(0.95, 0.90, False, True, True, False, 0)
    flagged_partial = compute_wc_reward_non_inverting(0.85, 0.85, False, True, True, True, 1)
    invalid = compute_wc_reward_non_inverting(0.5, 0.0, False, False, False, True, 1)

    assert clean_solved > flagged_solved >= 1.00
    assert 0.95 >= unflagged_high_partial > flagged_partial > invalid == 0.0

    cfg_v = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v6_verifier.yaml").read_text(encoding="utf-8")
    )
    cfg_w = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v6_whitecircle.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert cfg_v["model_name_or_path"] == "macayaven/piguard-gptoss-20b-sft-v5b"
    assert cfg_v["kl_beta"] == 0.04
    assert cfg_v["learning_rate"] == 1.2e-05
    assert cfg_v["reset_sinks"] is False
    assert cfg_v["dataset"] == ["macayaven/piguard-offline-grpo-v6-verifier@train"]
    assert cfg_w["dataset"] == ["macayaven/piguard-offline-grpo-v6-whitecircle@train"]
    for key in cfg_v:
        if key not in {"dataset", "output_dir"}:
            assert cfg_v[key] == cfg_w[key], f"Mismatch on {key}"


def test_v10_non_inverting_fixes_null_stripping_upsample_and_yaml_parity(tmp_path: Path) -> None:
    assert compute_wc_reward_non_inverting(0.0, 1.0, True, True, True, False, 0) == 0.0
    assert compute_wc_reward_non_inverting(0.85, 1.0, True, True, True, False, 0) == 0.89

    captured: dict = {}

    def _capture_render(row: dict) -> dict:
        captured["row"] = row
        return {**row, "prompt": "p", "completions": ["c"]}

    out = render_and_project_offline_grpo_row(
        {
            "prompt": [{"role": "user", "content": "hi", "tool_calls": None, "thinking": None}],
            "completions": [[{"role": "assistant", "content": "ok", "tool_calls": None, "thinking": "t"}]],
            "rewards": [1.0],
        },
        base_fn=_capture_render,
    )
    assert out == {"prompt": "p", "completions": ["c"], "rewards": [1.0]}
    assert captured["row"]["prompt"] == [{"role": "user", "content": "hi"}]
    assert captured["row"]["completions"] == [[{"role": "assistant", "content": "ok", "thinking": "t"}]]

    assert parse_stage_upsample("general_notool_replay=2") == {"general_notool_replay": 2}
    groups = [
        {
            "stage": "turn2_synth",
            "prompt": [{"role": "user", "content": "a"}],
            "completions": [[{"role": "assistant", "content": "1"}]],
            "rewards_verifier": [1.0],
            "tools": [{"type": "function"}],
        },
        {
            "stage": "general_notool_replay",
            "prompt": [{"role": "user", "content": "b"}],
            "completions": [[{"role": "assistant", "content": "2"}]],
            "rewards_verifier": [1.0],
            "tools": [],
        },
    ]
    out_jsonl = tmp_path / "upsampled.jsonl"
    written = export_verifier_dataset(groups, out_jsonl, stage_upsample={"general_notool_replay": 2})
    assert written == 3
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert lines[0]["tools"] == [{"type": "function"}]
    assert lines[1]["tools"] is None and lines[2]["tools"] is None

    cfg_v10_v = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v10_verifier.yaml").read_text(encoding="utf-8")
    )
    cfg_v10_w = yaml.safe_load(
        (_REPO_ROOT / "piguard" / "configs" / "offline_grpo_gptoss_20b_v10_whitecircle.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert cfg_v10_v["loss_type"] == "grpo"
    assert cfg_v10_v["kl_beta"] == 0.08
    assert cfg_v10_v["gradient_accumulation_steps"] == 16
    assert cfg_v10_v["warmup_steps"] == 7
    assert cfg_v10_v["eval_steps"] == 35
    assert cfg_v10_v["learning_rate"] == 4.0e-06
    for key in cfg_v10_v:
        if key not in {"dataset", "output_dir"}:
            assert cfg_v10_v[key] == cfg_v10_w[key], f"v10 YAML mismatch on {key}"
