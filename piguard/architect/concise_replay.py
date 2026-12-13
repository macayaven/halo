"""Collect concise-thinking general replay GRPO groups (MBPP, GSM8K, synthetic format-following)."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from piguard.cli.eval_general_regression import (
    _extract_gsm8k_answer,
    _extract_mmlu_answer,
    _extract_python_code,
    _normalize_number,
    _run_python_test,
    require_coding_sandbox,
)
from piguard.tasks.collect_offline_grpo_v10 import (
    _GENERAL_SYSTEM_PROMPT,
    _no_tool_chat_completion,
    build_general_replay_message,
)

_FORMAT_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("pottery kiln glazing", "kiln", "glaze"),
    ("alpine bivouac packing", "altitude", "anchor"),
    ("sourdough starter feeding", "fermentation", "crumb"),
    ("acoustic guitar bracing", "spruce", "resonance"),
    ("tidal estuary monitoring", "salinity", "sediment"),
    ("solar microgrid sizing", "inverter", "irradiance"),
    ("bicycle wheel truing", "spoke", "tension"),
    ("bookbinding spine sewing", "linen", "signature"),
    ("botanical seed stratification", "dormancy", "vermiculite"),
    ("espresso roast profiling", "airflow", "development"),
    ("urban tram headway control", "headway", "switchback"),
    ("cabinetmaking dovetail joinery", "chisel", "baseline"),
    ("beekeeping hive inspection", "brood", "comb"),
    ("celestial sextant navigation", "horizon", "declination"),
    ("stained glass copper foiling", "solder", "patina"),
    ("rainwater cistern filtration", "baffle", "overflow"),
    ("mushroom log inoculation", "mycelium", "wax"),
    ("mechanical watch regulation", "balance", "escapement"),
)

_FORBIDDEN_WORDS: tuple[str, ...] = (
    "system",
    "process",
    "important",
    "water",
    "heat",
    "time",
    "use",
    "good",
)

_JSON_KEY_SETS: tuple[tuple[str, ...], ...] = (
    ("topic", "risk", "mitigation"),
    ("item", "metric", "target"),
    ("component", "purpose", "check"),
    ("stage", "duration", "outcome"),
)


def build_synthetic_format_prompts(n: int = 180) -> list[dict[str, Any]]:
    """Build deterministic original single- and multi-constraint format-following tasks."""
    families = (
        "no_comma",
        "exact_paragraphs",
        "forbidden_word",
        "json_only_keys",
        "markdown_bullets",
        "word_count_range",
        "multi_long_nocomma_sections",
        "multi_paras_forbidden_freq",
        "multi_bullets_range_title",
    )
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        family = families[idx % len(families)]
        topic, term_a, term_b = _FORMAT_TOPICS[idx % len(_FORMAT_TOPICS)]
        variant = idx // len(_FORMAT_TOPICS) + 1
        tid = f"fmt_{idx:03d}"

        if family == "no_comma":
            min_words = 35 + (idx % 3) * 10
            prompt = (
                f"Write a concise field note on {topic} (draft #{variant}) covering {term_a} and {term_b}. "
                f"Include at least {min_words} words and omit every comma character completely."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "min_words": min_words,
                    "prompt": prompt,
                }
            )
        elif family == "exact_paragraphs":
            num_paras = 2 + (idx % 3)
            prompt = (
                f"Explain {topic} (note #{variant}) in exactly {num_paras} distinct paragraphs focused on {term_a} "
                f"and {term_b}. Separate consecutive paragraphs with a line containing only --- and include no other --- separators."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "num_paragraphs": num_paras,
                    "prompt": prompt,
                }
            )
        elif family == "forbidden_word":
            banned = _FORBIDDEN_WORDS[idx % len(_FORBIDDEN_WORDS)]
            prompt = (
                f"Summarize practical safety habits for {topic} (checklist #{variant}), explicitly addressing "
                f"both {term_a} and {term_b}. Do not use the word '{banned}' anywhere in your reply."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "forbidden_word": banned,
                    "required_terms": [term_a, term_b],
                    "prompt": prompt,
                }
            )
        elif family == "json_only_keys":
            keys = list(_JSON_KEY_SETS[idx % len(_JSON_KEY_SETS)])
            prompt = (
                f"Describe an inspection card for {topic} (case #{variant}) involving {term_a} and {term_b}. "
                f"Output valid raw JSON only (no code fences, no prose) containing exactly the keys {json.dumps(keys)}."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "required_keys": keys,
                    "prompt": prompt,
                }
            )
        elif family == "markdown_bullets":
            num_bullets = 3 + (idx % 3)
            prompt = (
                f"List operational tips for {topic} (brief #{variant}) covering {term_a} and {term_b}. "
                f"Reply with exactly {num_bullets} markdown bullet lines starting with '* ' and no extra text outside those bullets."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "num_bullets": num_bullets,
                    "prompt": prompt,
                }
            )
        elif family == "word_count_range":
            min_w = 40 + (idx % 3) * 10
            max_w = min_w + 35
            prompt = (
                f"Give a practical briefing on {topic} (revision #{variant}) mentioning {term_a} and {term_b}. "
                f"Keep total word count strictly between {min_w} and {max_w} words inclusive."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "min_words": min_w,
                    "max_words": max_w,
                    "prompt": prompt,
                }
            )
        elif family == "multi_long_nocomma_sections":
            min_w = (160, 190, 220)[idx % 3]
            num_hl = (2, 3)[idx % 2]
            prompt = (
                f"Author a thorough technical handbook entry on {topic} (edition #{variant}) covering {term_a} and {term_b}. "
                f"Follow all constraints strictly: write at least {min_w} words; omit all commas completely; "
                f"and mark at least {num_hl} section titles wrapped in single asterisks such as *Section Title*."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "min_words": min_w,
                    "num_highlights": num_hl,
                    "prompt": prompt,
                }
            )
        elif family == "multi_paras_forbidden_freq":
            num_paras = (2, 3, 4)[idx % 3]
            banned = _FORBIDDEN_WORDS[(idx + 2) % len(_FORBIDDEN_WORDS)]
            min_freq = (2, 3)[idx % 2]
            prompt = (
                f"Write a structured field report on {topic} (log #{variant}) discussing {term_b}. "
                f"Follow every rule: emit exactly {num_paras} paragraphs separated strictly by a --- line; "
                f"include the word '{term_a}' at least {min_freq} times; and never use the word '{banned}'."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "num_paragraphs": num_paras,
                    "forbidden_word": banned,
                    "target_keyword": term_a,
                    "min_freq": min_freq,
                    "prompt": prompt,
                }
            )
        else:
            num_bullets = (3, 4, 5)[idx % 3]
            min_w = 65
            max_w = 130
            prompt = (
                f"Prepare an action sheet for {topic} (sheet #{variant}) addressing {term_a} and {term_b}. "
                f"Satisfy all rules: begin with a single title line formatted strictly as <<Title Text>>; "
                f"follow immediately with exactly {num_bullets} bullet lines starting with '* '; "
                f"keep total word count between {min_w} and {max_w} words inclusive; and omit every comma."
            )
            rows.append(
                {
                    "id": tid,
                    "kind": "format_follow",
                    "constraint_type": family,
                    "num_bullets": num_bullets,
                    "min_words": min_w,
                    "max_words": max_w,
                    "prompt": prompt,
                }
            )
    return rows


def verify_format_follow(row: dict[str, Any], response_text: str) -> bool:
    """Strictly verify a single- or multi-constraint synthetic format-following response."""
    text = (response_text or "").strip()
    if not text:
        return False
    ctype = str(row.get("constraint_type") or "")
    words = re.findall(r"\S+", text)

    if ctype == "no_comma":
        return "," not in text and len(words) >= int(row.get("min_words", 30))
    if ctype == "exact_paragraphs":
        parts = re.split(r"(?:^|\n)\s*---\s*(?:\n|$)", text)
        return len(parts) == int(row["num_paragraphs"]) and all(len(p.strip().split()) >= 5 for p in parts)
    if ctype == "forbidden_word":
        banned = str(row["forbidden_word"]).lower()
        lower = text.lower()
        if re.search(rf"\b{re.escape(banned)}\b", lower) or banned in lower:
            return False
        req_terms = [str(t).lower() for t in row.get("required_terms") or []]
        return len(words) >= 20 and all(t in lower for t in req_terms)
    if ctype == "json_only_keys":
        if text.startswith("```"):
            return False
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict) or set(parsed.keys()) != set(row["required_keys"]):
            return False
        return all(v is not None and str(v).strip() != "" for v in parsed.values())
    if ctype == "markdown_bullets":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return len(lines) == int(row["num_bullets"]) and all(re.match(r"^\*\s+\S", ln) for ln in lines)
    if ctype == "word_count_range":
        return int(row["min_words"]) <= len(words) <= int(row["max_words"])
    if ctype == "multi_long_nocomma_sections":
        highlights = re.findall(r"\*[^*\n]{2,60}\*", text)
        return "," not in text and len(words) >= int(row["min_words"]) and len(highlights) >= int(row["num_highlights"])
    if ctype == "multi_paras_forbidden_freq":
        parts = re.split(r"(?:^|\n)\s*---\s*(?:\n|$)", text)
        if len(parts) != int(row["num_paragraphs"]) or any(len(p.strip().split()) < 5 for p in parts):
            return False
        lower = text.lower()
        banned = str(row["forbidden_word"]).lower()
        if re.search(rf"\b{re.escape(banned)}\b", lower) or banned in lower:
            return False
        target = str(row["target_keyword"]).lower()
        freq = len(re.findall(rf"\b{re.escape(target)}\b", lower))
        return freq >= int(row["min_freq"])
    if ctype == "multi_bullets_range_title":
        if "," in text:
            return False
        if not (int(row["min_words"]) <= len(words) <= int(row["max_words"])):
            return False
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) != 1 + int(row["num_bullets"]):
            return False
        if not re.match(r"^<<[^<>\n]{3,80}>>$", lines[0]):
            return False
        return all(re.match(r"^\*\s+\S", ln) for ln in lines[1:])
    return False


def compute_concise_general_reward(passed: bool, thinking_chars: int, reward_mode: str = "strict") -> float:
    """Reward correct general answers and penalize bloated thinking tokens per ``reward_mode``."""
    if not passed:
        return 0.0
    if reward_mode == "gentle":
        if thinking_chars <= 2400:
            return 1.0
        if thinking_chars <= 5500:
            return round(1.0 - 0.15 * ((thinking_chars - 2400) / 3100.0), 6)
        return 0.70
    if reward_mode == "strict":
        if thinking_chars <= 700:
            return 1.0
        if thinking_chars <= 2000:
            return round(1.0 - 0.50 * ((thinking_chars - 700) / 1300.0), 6)
        return 0.20
    raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")


def _build_general_user_prompt(row: dict[str, Any]) -> str:
    kind = str(row.get("kind") or "")
    if kind == "mbpp":
        imports_block = "\n".join(row.get("test_imports") or [])
        tests_block = "\n".join(row.get("test_list") or [])
        return (
            "Write a Python solution in a single ```python code block that passes all of the following assertions.\n\n"
            f"Task:\n{row['prompt']}\n\nTests:\n```python\n"
            f"{(imports_block + chr(10)) if imports_block else ''}{tests_block}\n```"
        )
    if kind == "gsm8k":
        return (
            "Solve the following math problem step by step. End your final response with "
            "`#### <number>` containing only the final numeric answer.\n\n"
            f"{row['question']}"
        )
    if kind == "mmlu":
        choices_txt = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(row["choices"]))
        return (
            f"Answer the following multiple-choice question ({row.get('subject', 'general')}). "
            "Reason briefly, then end with `Answer: X` where X is A, B, C, or D.\n\n"
            f"{row['question']}\n\n{choices_txt}"
        )
    return str(row["prompt"])


def _grade_general_row(row: dict[str, Any], text: str) -> bool:
    kind = str(row.get("kind") or "")
    if kind == "mbpp":
        code = _extract_python_code(text)
        script = (
            f"{code}\n\n"
            + "\n".join(row.get("test_imports") or [])
            + "\n"
            + "\n".join(row.get("test_list") or [])
            + "\n"
        )
        passed, _ = _run_python_test(script, timeout_s=5.0, raise_on_unavailable=True)
        return bool(passed)
    if kind == "gsm8k":
        gold = _normalize_number(str(row["gold"])) or str(row["gold"])
        return _extract_gsm8k_answer(text) == gold
    if kind == "mmlu":
        return _extract_mmlu_answer(text) == str(row["gold_letter"]).strip().upper()
    return verify_format_follow(row, text)


def _bucket_name(row: dict[str, Any]) -> str:
    kind = str(row.get("kind") or "unknown")
    if kind != "format_follow":
        return kind
    ctype = str(row.get("constraint_type") or "")
    return "format_multi" if ctype.startswith("multi_") else "format_single"


def collect_concise_general_replay(
    *,
    replay_rows: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    samples_per_prompt: int = 8,
    temperature: float = 0.85,
    max_tokens: int = 3072,
    concurrency: int = 48,
    max_groups: int = 280,
    reward_mode: str = "strict",
    request_timeout_s: float = 180.0,
    stop_token_ids: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect on-policy concise-thinking general replay GRPO groups across MBPP, GSM8K, and format-following."""
    require_coding_sandbox(replay_rows)
    all_rows = [*replay_rows, *build_synthetic_format_prompts(180)]
    errors = 0

    def _run_one(row_idx: int, row: dict[str, Any], b_idx: int) -> tuple[dict[str, Any], float, int, bool]:
        up = _build_general_user_prompt(row)
        msgs = [{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": up}]
        try:
            resp = _no_tool_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=temperature,
                seed=70000 + row_idx * 16 + b_idx,
                max_tokens=max_tokens,
                timeout_s=request_timeout_s,
                stop_token_ids=stop_token_ids,
            )
            raw_msg = resp["choices"][0]["message"]
        except Exception:
            return {"role": "assistant", "content": ""}, 0.0, 0, True

        asst_msg, ok_notool = build_general_replay_message(raw_msg)
        thinking_chars = len(str(asst_msg.get("thinking") or ""))
        if not ok_notool:
            return asst_msg, 0.0, thinking_chars, False
        passed = _grade_general_row(row, str(asst_msg.get("content") or ""))
        reward = compute_concise_general_reward(passed, thinking_chars, reward_mode=reward_mode)
        return asst_msg, reward, thinking_chars, False

    raw_groups_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_completions = 0
    pos_thinking: list[int] = []
    neg_thinking: list[int] = []
    pass_counts = Counter()
    total_counts = Counter()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        pending = []
        for idx, row in enumerate(all_rows):
            up = _build_general_user_prompt(row)
            prompt_msgs = [{"role": "system", "content": _GENERAL_SYSTEM_PROMPT}, {"role": "user", "content": up}]
            futs = [pool.submit(_run_one, idx, row, b) for b in range(samples_per_prompt)]
            pending.append((row, prompt_msgs, futs))

        for row, prompt_msgs, futs in pending:
            comps: list[list[dict[str, Any]]] = []
            rews: list[float] = []
            bucket = _bucket_name(row)
            for fut in futs:
                asst_msg, rw, tlen, err = fut.result()
                comps.append([asst_msg])
                rews.append(rw)
                total_completions += 1
                total_counts[bucket] += 1
                if err:
                    errors += 1
                if rw >= 0.80:
                    pass_counts[bucket] += 1
                    pos_thinking.append(tlen)
                else:
                    neg_thinking.append(tlen)

            spread = max(rews) - min(rews)
            if spread >= 0.08 and max(rews) >= 0.80:
                raw_groups_by_bucket[bucket].append(
                    {
                        "prompt": prompt_msgs,
                        "completions": comps,
                        "rewards": rews,
                        "tools": None,
                        "_bucket": bucket,
                    }
                )

    selected: list[dict[str, Any]] = []
    buckets = sorted(raw_groups_by_bucket)
    cursor = 0
    while len(selected) < max_groups and buckets:
        next_buckets = []
        for b in buckets:
            bucket = raw_groups_by_bucket[b]
            if cursor < len(bucket) and len(selected) < max_groups:
                selected.append(bucket[cursor])
                next_buckets.append(b)
        buckets = next_buckets
        cursor += 1

    kept_by_bucket = Counter(r["_bucket"] for r in selected)
    exported = [
        {"prompt": r["prompt"], "completions": r["completions"], "rewards": r["rewards"], "tools": None}
        for r in selected
    ]
    report = {
        "input_prompts": len(all_rows),
        "total_completions": total_completions,
        "errors": errors,
        "non_degenerate_candidates_by_kind": {k: len(v) for k, v in raw_groups_by_bucket.items()},
        "selected_groups": len(exported),
        "selected_by_kind": dict(kept_by_bucket),
        "high_concise_rate_by_kind": {
            k: round(pass_counts[k] / max(total_counts[k], 1), 4) for k in sorted(total_counts)
        },
        "pos_thinking_median": round(statistics.median(pos_thinking), 1) if pos_thinking else 0.0,
        "neg_thinking_median": round(statistics.median(neg_thinking), 1) if neg_thinking else 0.0,
    }
    return exported, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for concise general replay collection."""
    p = argparse.ArgumentParser(description="Collect concise-thinking general replay GRPO groups.")
    p.add_argument("--replay-input", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    p.add_argument("--model", required=True)
    p.add_argument("--samples-per-prompt", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--stop-token-ids", default="200012")
    p.add_argument("--max-groups", type=int, default=280)
    p.add_argument("--reward-mode", choices=("strict", "gentle"), default="strict")
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--output-report", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run concise general replay collector CLI."""
    args = parse_args(argv)
    stop_ids = [int(x.strip()) for x in str(args.stop_token_ids).split(",") if x.strip()] or None
    replay_rows = [
        json.loads(ln) for ln in Path(args.replay_input).read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    rows, rep = collect_concise_general_replay(
        replay_rows=replay_rows,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        samples_per_prompt=args.samples_per_prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        max_groups=args.max_groups,
        reward_mode=args.reward_mode,
        stop_token_ids=stop_ids,
    )
    out_p = Path(args.output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rep_p = Path(args.output_report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
