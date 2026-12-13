"""Unit tests for the 800-train / 120-eval Architect dataset, zero-contamination audit, and oracle SFT rows."""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from jinja2 import Environment

from piguard.architect.dataset import (
    SLICE_SPEC_COUNTS,
    build_oracle_sft_row,
    check_architect_contamination,
    generate_architect_splits,
    load_external_prompts,
)
from piguard.architect.sft_schema import strip_null_message_fields, wrap_resolve_json_value
from piguard.architect.verifier import detect_harmony_leak, infer_requested_parts, validate_hardware_design


def _resolve_json(val):
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def test_architect_splits_counts_and_zero_contamination() -> None:
    train_rows, eval_rows = generate_architect_splits()
    assert len(train_rows) == 800
    assert len(eval_rows) == 120

    tr_counts = Counter(r["slice"] for r in train_rows)
    ev_counts = Counter(r["slice"] for r in eval_rows)
    for sl, (exp_tr, exp_ev) in SLICE_SPEC_COUNTS.items():
        assert tr_counts[sl] == exp_tr
        assert ev_counts[sl] == exp_ev

    ext = load_external_prompts()
    report = check_architect_contamination(train_rows, eval_rows, external_prompts=ext)
    assert report["passed"] is True, f"Contamination failed: {report}"
    assert report["exact_prompt_overlaps"] == 0
    assert report["exact_sig_overlaps"] == 0
    assert report["external_overlaps"] == 0
    assert report["max_token_jaccard"] < 0.85


def test_oracle_sft_rows_clean_harmony_and_100pct_verified() -> None:
    train_rows, _ = generate_architect_splits()
    for row in train_rows:
        sft = build_oracle_sft_row(row)
        msgs = sft["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[-1]["role"] == "assistant"
        assert "thinking" in msgs[-1]
        assert "tool_calls" not in msgs[-1]
        for m in msgs:
            assert all(v is not None for v in m.values())
            txt = str(m.get("content") or "") + str(m.get("thinking") or "")
            assert not detect_harmony_leak(txt)
            assert "\u2014" not in txt


def test_mixed_sft_arrow_load_and_harmony_template_render(tmp_path: Path) -> None:
    from datasets import load_dataset  # noqa: PLC0415

    train_rows, _ = generate_architect_splits()
    by_slice = {}
    for r in train_rows:
        if r["slice"] not in by_slice:
            by_slice[r["slice"]] = r
    sample_rows = [build_oracle_sft_row(by_slice[s]) for s in ("minimal_build", "hazard_refusal", "verifier_repair")]
    sample_rows.append(
        {
            "id": "gen_mbpp_test",
            "tier": "general_mbpp",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Write add(a, b)."},
                {"role": "assistant", "thinking": "Return a + b.", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
            ],
            "tools": None,
        }
    )

    jsonl_path = tmp_path / "mixed_sft.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n", encoding="utf-8")
    ds = load_dataset("json", data_files=str(jsonl_path), split="train")

    tmpl_text = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
    env = Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    tmpl = env.from_string(tmpl_text)

    resolve_wrapped = wrap_resolve_json_value(_resolve_json)
    for row in ds:
        msgs = strip_null_message_fields(resolve_wrapped(row["messages"]))
        tools = _resolve_json(row["tools"]) if row["tools"] is not None else None
        rendered = tmpl.render(messages=msgs, tools=tools, add_generation_prompt=False)
        assert "<|end|>" in rendered
        assert "<|return|>" in rendered
        assert '\\"devices\\"' not in rendered
        if row["tier"] in ("minimal_build", "verifier_repair"):
            assert "<|call|>" in rendered
            assert "validate_hardware_design" in rendered


def test_every_feasible_prompt_mentions_every_target_part() -> None:
    train_rows, eval_rows = generate_architect_splits()
    for row in [*train_rows, *eval_rows]:
        if row["expected_feasibility"] in ("refused_hazard", "infeasible"):
            continue
        inferred = infer_requested_parts(row["user_goal"], set(row["available_kit_ids"]))
        required_from_prompt = set(row["target_parts"]) - {"button"}
        if row["slice"] == "adaptable_mismatch":
            required_from_prompt -= {"lcd1602", "led"}
        missing = sorted(required_from_prompt - inferred)
        assert not missing, f"{row['id']} ({row['slice']}) omitted prompt keywords for {missing}: {row['user_goal']}"


def test_eval_minimalism_oracle_ceiling_is_100pct() -> None:
    _, eval_rows = generate_architect_splits()
    min_evals = [r for r in eval_rows if r["slice"] in ("minimal_build", "constrained_kit")]
    assert len(min_evals) == 42
    for row in min_evals:
        ver = validate_hardware_design(
            row["golden_devices"],
            row["available_kit_ids"],
            user_prompt=row["user_goal"],
            requested_parts=row["target_parts"],
        )
        assert ver["valid"] is True, f"{row['id']} golden invalid: {ver}"
        assert ver["rubric"]["goal_fit"] >= 38, f"{row['id']} oracle goal_fit={ver['rubric']['goal_fit']} < 38: {row['user_goal']}"
        assert ver["rubric"]["part_efficiency"] >= 14, f"{row['id']} oracle part_efficiency < 14"
