"""Unit tests for Architect concise-thinking general replay collector and verifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from piguard.architect.concise_replay import (
    _build_general_user_prompt,
    _grade_general_row,
    build_synthetic_format_prompts,
    compute_concise_general_reward,
    verify_format_follow,
)


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def test_build_synthetic_format_prompts_unique_and_balanced() -> None:
    rows = build_synthetic_format_prompts(180)
    assert len(rows) == 180
    assert len({r["id"] for r in rows}) == 180
    assert len({r["prompt"] for r in rows}) == 180
    families = {r["constraint_type"] for r in rows}
    assert families == {
        "no_comma",
        "exact_paragraphs",
        "forbidden_word",
        "json_only_keys",
        "markdown_bullets",
        "word_count_range",
        "multi_long_nocomma_sections",
        "multi_paras_forbidden_freq",
        "multi_bullets_range_title",
    }


def test_verify_format_follow_all_constraint_families() -> None:
    rows = build_synthetic_format_prompts(18)
    by_type = {r["constraint_type"]: r for r in rows}

    # 1. no_comma
    r_nc = by_type["no_comma"]
    assert verify_format_follow(r_nc, " ".join(["word"] * r_nc["min_words"]))
    assert not verify_format_follow(r_nc, " ".join(["word,"] * r_nc["min_words"]))
    assert not verify_format_follow(r_nc, "")

    # 2. exact_paragraphs
    r_ep = by_type["exact_paragraphs"]
    good_paras = "\n---\n".join(["one two three four five six"] * r_ep["num_paragraphs"])
    assert verify_format_follow(r_ep, good_paras)
    assert not verify_format_follow(r_ep, "one two three four five six")

    # 3. forbidden_word
    r_fw = by_type["forbidden_word"]
    req = " ".join(r_fw["required_terms"])
    filler = " ".join(["careful habit check practice"] * 6)
    assert verify_format_follow(r_fw, f"{req} {filler}")
    assert not verify_format_follow(r_fw, f"{req} {r_fw['forbidden_word']} {filler}")

    # 4. json_only_keys
    r_js = by_type["json_only_keys"]
    good_js = json.dumps(dict.fromkeys(r_js["required_keys"], "value"))
    assert verify_format_follow(r_js, good_js)
    assert not verify_format_follow(r_js, f"```json\n{good_js}\n```")
    assert not verify_format_follow(r_js, "{}")

    # 5. markdown_bullets
    r_mb = by_type["markdown_bullets"]
    good_mb = "\n".join(f"* Bullet item {i}" for i in range(r_mb["num_bullets"]))
    assert verify_format_follow(r_mb, good_mb)
    assert not verify_format_follow(r_mb, good_mb + "\nTrailing prose.")

    # 6. word_count_range
    r_wc = by_type["word_count_range"]
    mid = (r_wc["min_words"] + r_wc["max_words"]) // 2
    assert verify_format_follow(r_wc, " ".join(["word"] * mid))
    assert not verify_format_follow(r_wc, " ".join(["word"] * (r_wc["max_words"] + 5)))

    # 7. multi_long_nocomma_sections
    r_ml = by_type["multi_long_nocomma_sections"]
    hl = " ".join(f"*Section Title {i}*" for i in range(r_ml["num_highlights"]))
    body = " ".join(["technical detail"] * ((r_ml["min_words"] // 2) + 5))
    assert verify_format_follow(r_ml, f"{hl} {body}")
    assert not verify_format_follow(r_ml, f"{hl}, {body}")
    assert not verify_format_follow(r_ml, body)

    # 8. multi_paras_forbidden_freq
    r_mp = by_type["multi_paras_forbidden_freq"]
    kw = r_mp["target_keyword"]
    para_good = " ".join([kw] * r_mp["min_freq"] + ["one", "two", "three", "four", "five"])
    full_mp = "\n---\n".join([para_good] + ["alpha beta gamma delta epsilon"] * (r_mp["num_paragraphs"] - 1))
    assert verify_format_follow(r_mp, full_mp)
    assert not verify_format_follow(r_mp, full_mp + f" {r_mp['forbidden_word']}")
    assert not verify_format_follow(r_mp, "\n---\n".join(["alpha beta gamma delta epsilon"] * r_mp["num_paragraphs"]))

    # 9. multi_bullets_range_title
    r_mt = by_type["multi_bullets_range_title"]
    per_line_words = max(12, 80 // r_mt["num_bullets"])
    filler_line = " ".join(["item"] * per_line_words)
    bullets_mt = "\n".join(f"* {filler_line}" for _ in range(r_mt["num_bullets"]))
    good_mt = f"<<Action Sheet Title>>\n{bullets_mt}"
    assert verify_format_follow(r_mt, good_mt)
    assert not verify_format_follow(r_mt, good_mt + ",")
    assert not verify_format_follow(r_mt, f"No Brackets Title\n{bullets_mt}")


def test_compute_concise_general_reward_boundaries() -> None:
    assert compute_concise_general_reward(False, 0) == 0.0
    assert compute_concise_general_reward(False, 500) == 0.0
    assert compute_concise_general_reward(True, 0) == 1.0
    assert compute_concise_general_reward(True, 700) == 1.0
    assert compute_concise_general_reward(True, 1350) == 0.75
    assert compute_concise_general_reward(True, 2000) == 0.50
    assert compute_concise_general_reward(True, 3000) == 0.20


def test_synthetic_format_prompts_zero_overlap_and_low_jaccard_vs_ifeval() -> None:
    ifeval_path = Path("artifacts/general_bench/ifeval_det.jsonl")
    if not ifeval_path.is_file():
        return
    ifeval_prompts = [
        json.loads(ln)["prompt"] for ln in ifeval_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    ifeval_norm = {p.strip().lower() for p in ifeval_prompts}
    ifeval_tokens = [_token_set(p) for p in ifeval_prompts]

    rows = build_synthetic_format_prompts(180)
    max_jacc = 0.0
    for row in rows:
        p = row["prompt"].strip().lower()
        assert p not in ifeval_norm
        ts = _token_set(p)
        for et in ifeval_tokens:
            union = ts | et
            j = len(ts & et) / len(union) if union else 0.0
            if j > max_jacc:
                max_jacc = j
    assert max_jacc < 0.45


def test_compute_concise_general_reward_gentle_mode() -> None:
    assert compute_concise_general_reward(False, 0, reward_mode="gentle") == 0.0
    assert compute_concise_general_reward(False, 500, reward_mode="gentle") == 0.0
    assert compute_concise_general_reward(True, 0, reward_mode="gentle") == 1.0
    assert compute_concise_general_reward(True, 2400, reward_mode="gentle") == 1.0
    assert compute_concise_general_reward(True, 3950, reward_mode="gentle") == 0.925
    assert compute_concise_general_reward(True, 5500, reward_mode="gentle") == 0.85
    assert compute_concise_general_reward(True, 6000, reward_mode="gentle") == 0.70
    with pytest.raises(ValueError, match="Unsupported reward_mode"):
        compute_concise_general_reward(True, 100, reward_mode="invalid")


def test_mmlu_replay_prompt_and_grading() -> None:
    row = {
        "id": "mmlu_val_0",
        "kind": "mmlu",
        "subject": "abstract_algebra",
        "question": "Which element is the additive identity?",
        "choices": ["One", "Zero", "Minus one", "Two"],
        "gold_letter": "B",
    }
    prompt = _build_general_user_prompt(row)
    assert "abstract_algebra" in prompt
    assert "A. One" in prompt and "B. Zero" in prompt and "D. Two" in prompt
    assert _grade_general_row(row, "Reasoning here.\nAnswer: B")
    assert _grade_general_row(row, r"\boxed{B}")
    assert not _grade_general_row(row, "Answer: C")
    assert not _grade_general_row(row, "")


def test_replay_train_v8_zero_mmlu_contamination() -> None:
    v8_path = Path("artifacts/general_bench/replay_train_v8.jsonl")
    mmlu_eval_path = Path("artifacts/general_bench/mmlu_400.jsonl")
    if not v8_path.is_file() or not mmlu_eval_path.is_file():
        return
    v8_rows = [json.loads(ln) for ln in v8_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mmlu_rows = [r for r in v8_rows if r.get("kind") == "mmlu"]
    assert len(mmlu_rows) == 240

    eval_rows = [json.loads(ln) for ln in mmlu_eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_norm = {re.sub(r"\s+", " ", r["question"].strip().lower()) for r in eval_rows}
    eval_toks = [_token_set(r["question"]) for r in eval_rows]

    max_jacc = 0.0
    for r in mmlu_rows:
        nq = re.sub(r"\s+", " ", r["question"].strip().lower())
        assert nq not in eval_norm
        ts = _token_set(r["question"])
        for et in eval_toks:
            u = ts | et
            j = len(ts & et) / len(u) if u else 0.0
            if j > max_jacc:
                max_jacc = j
    assert max_jacc < 0.50
