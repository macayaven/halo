"""Config, SFT schema sanitizer, and protected-path hygiene tests for Model #2."""

from pathlib import Path

import yaml

from piguard.architect.sft_schema import strip_null_message_fields


def test_architect_yaml_configs_match_gpt_oss_invariants() -> None:
    sft_cfg = yaml.safe_load(Path("piguard/configs/sft_architect_gptoss_20b_lora.yaml").read_text(encoding="utf-8"))
    assert sft_cfg["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
    assert sft_cfg["reset_sinks"] is False
    assert sft_cfg["attn_implementation"] == "flash_attention_4"
    assert "lora_modules_to_save" not in sft_cfg
    assert sft_cfg["lora_r"] == 64
    assert sft_cfg["lora_alpha"] == 64
    assert sft_cfg["packing"] is True
    assert sft_cfg["max_length"] in (8192, 16384)

    grpo_cfg = yaml.safe_load(
        Path("piguard/configs/offline_grpo_architect_gptoss_20b_wc.yaml").read_text(encoding="utf-8")
    )
    assert grpo_cfg["reset_sinks"] is False
    assert grpo_cfg["attn_implementation"] == "flash_attention_4"
    assert "lora_modules_to_save" not in grpo_cfg
    assert grpo_cfg["lora_r"] == 64
    assert grpo_cfg["lora_alpha"] == 128
    assert grpo_cfg["loss_type"] == "grpo"
    assert grpo_cfg["policy_gradient_formulation"] == "prob_weighted"
    assert grpo_cfg["kl_beta"] == 0.08
    assert grpo_cfg["drop_degenerate_groups"] is True

    sub_cfg = yaml.safe_load(Path("competition/submission.yaml").read_text(encoding="utf-8"))
    assert isinstance(sub_cfg["final_review"], bool)


def test_sft_schema_strips_arrow_null_keys() -> None:
    arrow_padded = [
        {"role": "system", "content": "sys", "tool_calls": None, "thinking": None},
        {"role": "user", "content": "goal", "tool_calls": None, "thinking": None},
        {"role": "assistant", "content": "check", "tool_calls": [{"id": "1"}], "thinking": None},
        {"role": "assistant", "content": "{}", "tool_calls": None, "thinking": "reason"},
    ]
    cleaned = strip_null_message_fields(arrow_padded)
    assert "tool_calls" not in cleaned[0]
    assert "tool_calls" in cleaned[2]
    assert "tool_calls" not in cleaned[3]
    assert "thinking" in cleaned[3]


def test_architect_clean_v2_downloads_stage_inputs_from_hub(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import pytest
    from piguard.cli import train_architect_champion as tac

    recipe = yaml.safe_load(Path("piguard/configs/architect_clean_v2.yaml").read_text(encoding="utf-8"))
    assert tac._has_hub_stage_datasets(recipe)

    sft_file = tmp_path / "train_sft.jsonl"
    grpo_file = tmp_path / "train_grpo.jsonl"
    sft_file.write_text('{"messages": []}\n', encoding="utf-8")
    grpo_file.write_text('{"prompt": []}\n', encoding="utf-8")

    recipe["stages"][0]["dataset"]["sha256"] = hashlib.sha256(sft_file.read_bytes()).hexdigest()
    recipe["stages"][1]["dataset"]["sha256"] = hashlib.sha256(grpo_file.read_bytes()).hexdigest()

    seen = []

    def _fake_download(repo_id, *, repo_type, filename, revision):
        seen.append((repo_id, repo_type, filename, revision))
        return str(sft_file if filename == "train_sft.jsonl" else grpo_file)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
    resolved = tac._download_stage_inputs(recipe)
    assert len(resolved) == 2
    assert resolved[0][2] == sft_file
    assert resolved[1][2] == grpo_file
    assert seen == [
        ("macayaven/piguard-architect-clean-v2-sft", "dataset", "train_sft.jsonl", recipe["stages"][0]["dataset"]["revision"]),
        ("macayaven/piguard-architect-clean-v2-grpo", "dataset", "train_grpo.jsonl", recipe["stages"][1]["dataset"]["revision"]),
    ]

    recipe["stages"][0]["dataset"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Input digest mismatch"):
        tac._download_stage_inputs(recipe)


def test_architect_clean_v2_configs_match_h200_training_schedule() -> None:
    sft_cfg = yaml.safe_load(Path("piguard/configs/sft_architect_clean_v2.yaml").read_text(encoding="utf-8"))
    grpo_cfg = yaml.safe_load(Path("piguard/configs/offline_grpo_architect_clean_v2.yaml").read_text(encoding="utf-8"))

    assert sft_cfg["per_device_train_batch_size"] == 1
    assert sft_cfg["gradient_accumulation_steps"] == 8
    assert sft_cfg["num_train_epochs"] == 2.0
    assert sft_cfg["learning_rate"] == 2.5e-05
    assert sft_cfg["eval_steps"] == 50

    assert grpo_cfg["per_device_train_batch_size"] == 1
    assert grpo_cfg["gradient_accumulation_steps"] == 16
    assert grpo_cfg["num_train_epochs"] == 1.0
    assert grpo_cfg["learning_rate"] == 4.0e-06
    assert grpo_cfg["eval_steps"] == 35
