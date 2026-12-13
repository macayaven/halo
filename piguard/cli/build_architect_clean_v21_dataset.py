"""Build, deduplicate, audit, and validate Clean Architect v2.1 SFT and Offline GRPO datasets."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from piguard.cli.build_architect_clean_v2_dataset import (
    DEFAULT_ARCH_EVAL,
    DEFAULT_EVAL_REFS_DIR,
    DEFAULT_GEN_DIR,
    DEFAULT_GRPO_GEN_V8,
    DEFAULT_GRPO_V1,
    DEFAULT_GRPO_V8_ARCH,
    DEFAULT_SFT_SRC,
    DEFAULT_TEMPLATE,
    _compile_harmony_template,
    _extract_goal,
    _extract_user_raw,
    _load_refs,
    _norm,
    _overlaps,
    _sha256_file,
    _simulate_split_overlap,
    _validate_harmony_grpo,
    _validate_harmony_sft,
)

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
DEFAULT_ARCH_TRAIN = _ARTIFACTS / "architect_data/train.jsonl"
DEFAULT_GRPO_WC_V6 = _ARTIFACTS / "architect_grpo/grpo_wc_v6.jsonl"
DEFAULT_GRPO_WC_V4 = _ARTIFACTS / "architect_grpo/grpo_wc_v4.jsonl"
DEFAULT_GRPO_GEN_V4 = _ARTIFACTS / "architect_grpo/general_concise_v4.jsonl"
DEFAULT_OUT_DIR = _ARTIFACTS / "clean_retrain_v2/architect_data_v21"

TARGET_SECONDARY_TURN1_SLICES = {
    "adaptable_mismatch",
    "multi_actuator",
    "infeasible_refusal",
    "mcp_embodiment",
    "hazard_refusal",
}


def _prompt_signature(row: dict[str, Any]) -> str:
    """Canonical full-prompt signature distinguishing turn1 vs turn2_plus tool trajectories."""
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        parts = []
        for msg in prompt:
            if isinstance(msg, dict):
                parts.append(
                    json.dumps(
                        {
                            "role": msg.get("role"),
                            "content": _norm(str(msg.get("content") or "")),
                            "tool_calls": msg.get("tool_calls") or [],
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )
        return "|".join(parts)
    return _norm(_extract_user_raw(row))


def _load_goal_to_slice(arch_train: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not arch_train.is_file():
        return mapping
    for ln in arch_train.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        sl = str(row.get("slice") or row.get("tier") or "")
        if not sl:
            continue
        goal = str(row.get("user_goal") or _extract_goal(_extract_user_raw(row)) or "")
        ng = _norm(goal)
        if ng:
            mapping[ng] = sl
    return mapping


def _simulate_grpo_prompt_split_overlap(
    rows: list[dict[str, Any]], test_size: float = 0.05, seed: int = 42
) -> dict[str, int]:
    """Verify zero full-prompt overlap between train and 95/5 dev splits (allowing turn1+turn2 stages)."""
    n_test = max(1, int(round(len(rows) * test_size))) if rows else 0
    idxs = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    test_set = set(idxs[:n_test])
    train_sigs: set[str] = set()
    train_goals: set[str] = set()
    dev_sigs: list[str] = []
    dev_goals: list[str] = []
    for i, row in enumerate(rows):
        sig = _prompt_signature(row)
        goal = _norm(_extract_goal(_extract_user_raw(row)))
        if i in test_set:
            dev_sigs.append(sig)
            dev_goals.append(goal)
        else:
            train_sigs.add(sig)
            train_goals.add(goal)
    return {
        "train_rows": len(rows) - len(test_set),
        "dev_rows": len(test_set),
        "dev_prompt_overlap": sum(1 for s in dev_sigs if s in train_sigs),
        "dev_goal_cross_stage_count": sum(1 for g in dev_goals if g in train_goals),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-src", type=Path, default=DEFAULT_SFT_SRC)
    parser.add_argument("--arch-train", type=Path, default=DEFAULT_ARCH_TRAIN)
    parser.add_argument("--grpo-v8-arch", type=Path, default=DEFAULT_GRPO_V8_ARCH)
    parser.add_argument("--grpo-wc-v6", type=Path, default=DEFAULT_GRPO_WC_V6)
    parser.add_argument("--grpo-wc-v4", type=Path, default=DEFAULT_GRPO_WC_V4)
    parser.add_argument("--grpo-v1", type=Path, default=DEFAULT_GRPO_V1)
    parser.add_argument("--grpo-gen-v8", type=Path, default=DEFAULT_GRPO_GEN_V8)
    parser.add_argument("--grpo-gen-v4", type=Path, default=DEFAULT_GRPO_GEN_V4)
    parser.add_argument("--arch-eval", type=Path, default=DEFAULT_ARCH_EVAL)
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--eval-refs-dir", type=Path, default=DEFAULT_EVAL_REFS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--max-general-groups", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_items, gen_items, vpb_items = _load_refs(args.arch_eval, args.gen_dir, args.eval_refs_dir)
    tpl = _compile_harmony_template(args.template)
    goal_to_slice = _load_goal_to_slice(args.arch_train)

    # --- 1. Stage 1 SFT (preserve exact Clean v2 960-row SHA) ---
    sft_kept: list[dict[str, Any]] = []
    sft_seen_goals: set[str] = set()
    sft_seen_users: set[str] = set()
    sft_dropped: list[str] = []
    sft_max_eval_3g = 0.0
    sft_max_gen_3g = 0.0
    sft_max_gen_1g = 0.0
    for ln in args.sft_src.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        user_raw = _extract_user_raw(row)
        goal = _extract_goal(user_raw)
        ng, nu = _norm(goal), _norm(user_raw)
        if ng in sft_seen_goals or nu in sft_seen_users:
            sft_dropped.append("duplicate")
            continue
        reason, e3, g3, g1 = _overlaps(goal, user_raw, eval_items, gen_items, vpb_items)
        sft_max_eval_3g = max(sft_max_eval_3g, e3)
        sft_max_gen_3g = max(sft_max_gen_3g, g3)
        sft_max_gen_1g = max(sft_max_gen_1g, g1)
        if reason:
            sft_dropped.append(reason)
            continue
        sft_seen_goals.add(ng)
        sft_seen_users.add(nu)
        sft_kept.append(row)

    random.Random(args.seed).shuffle(sft_kept)
    sft_out = args.out_dir / "train_sft.jsonl"
    sft_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_kept), encoding="utf-8")
    _validate_harmony_sft(sft_kept, tpl)
    sft_split = _simulate_split_overlap(sft_kept, test_size=0.05, seed=args.seed)
    if sft_split["dev_goal_overlap"] or sft_split["dev_prompt_overlap"]:
        raise AssertionError(f"SFT 95/5 dev overlap detected: {sft_split}")

    # --- 2. Stage 2 Offline GRPO (stage-aware turn1 + turn2_plus, winner>=1.0, zero MBPP #104 leak) ---
    # (label, path, is_tools_source, is_primary_source)
    grpo_sources: list[tuple[str, Path, bool, bool]] = [
        ("grpo_v8_arch_wc", args.grpo_v8_arch, True, True),
        ("grpo_wc_v6", args.grpo_wc_v6, True, False),
        ("grpo_wc_v4_tools_only", args.grpo_wc_v4, True, False),
        ("grpo_wc_v1_arch", args.grpo_v1, True, False),
        ("general_concise_v8", args.grpo_gen_v8, False, False),
        ("general_concise_v4", args.grpo_gen_v4, False, False),
    ]
    grpo_kept: list[dict[str, Any]] = []
    seen_stage_keys: set[tuple[str, ...]] = set()
    seen_prompt_sigs: set[str] = set()
    grpo_source_counts: Counter[str] = Counter()
    grpo_stage_slice_counts: Counter[str] = Counter()
    grpo_dropped: list[str] = []
    grpo_max_eval_3g = 0.0
    grpo_max_gen_3g = 0.0
    grpo_max_gen_1g = 0.0
    general_kept_count = 0

    for src_label, src_path, is_tools_source, is_primary_source in grpo_sources:
        for ln in src_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            has_tools = bool(row.get("tools"))
            if is_tools_source and not has_tools:
                continue
            if not is_tools_source and has_tools:
                continue
            if not is_tools_source and general_kept_count >= args.max_general_groups:
                grpo_dropped.append(f"{src_label}:general_cap")
                continue

            comps = row.get("completions") or []
            rews = row.get("rewards") or []
            if len(comps) < 2 or len(comps) != len(rews):
                grpo_dropped.append(f"{src_label}:bad_len")
                continue
            if len({round(float(x), 6) for x in rews}) <= 1:
                grpo_dropped.append(f"{src_label}:degenerate_rewards")
                continue
            if max(float(x) for x in rews) < 1.0:
                grpo_dropped.append(f"{src_label}:no_passing_winner")
                continue

            user_raw = _extract_user_raw(row)
            goal = _extract_goal(user_raw)
            ng, nu = _norm(goal), _norm(user_raw)
            prompt_sig = _prompt_signature(row)

            if has_tools:
                prompt_msgs = row.get("prompt") if isinstance(row.get("prompt"), list) else []
                stage_tag = "turn2_plus" if any(isinstance(m, dict) and m.get("role") == "tool" for m in prompt_msgs) else "turn1"
                sl = str(row.get("slice") or row.get("tier") or goal_to_slice.get(ng) or "unknown")
                if not is_primary_source and stage_tag == "turn1" and sl not in TARGET_SECONDARY_TURN1_SLICES:
                    grpo_dropped.append(f"{src_label}:redundant_secondary_turn1_{sl}")
                    continue
                stage_key = ("tool", ng, stage_tag)
            else:
                stage_tag = "general"
                sl = "general"
                stage_key = ("general", nu)

            if stage_key in seen_stage_keys or prompt_sig in seen_prompt_sigs:
                grpo_dropped.append(f"{src_label}:duplicate")
                continue

            reason, e3, g3, g1 = _overlaps(goal, user_raw, eval_items, gen_items, vpb_items)
            grpo_max_eval_3g = max(grpo_max_eval_3g, e3)
            grpo_max_gen_3g = max(grpo_max_gen_3g, g3)
            grpo_max_gen_1g = max(grpo_max_gen_1g, g1)
            if reason:
                grpo_dropped.append(f"{src_label}:{reason}")
                continue

            seen_stage_keys.add(stage_key)
            seen_prompt_sigs.add(prompt_sig)
            grpo_kept.append(row)
            grpo_source_counts[src_label] += 1
            grpo_stage_slice_counts[f"{stage_tag}:{sl}"] += 1
            if not has_tools:
                general_kept_count += 1

    random.Random(args.seed).shuffle(grpo_kept)
    grpo_out = args.out_dir / "train_grpo.jsonl"
    grpo_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in grpo_kept), encoding="utf-8")
    grpo_groups, grpo_completions = _validate_harmony_grpo(grpo_kept, tpl)
    grpo_split = _simulate_grpo_prompt_split_overlap(grpo_kept, test_size=0.05, seed=args.seed)
    if grpo_split["dev_prompt_overlap"]:
        raise AssertionError(f"GRPO 95/5 full-prompt dev overlap detected: {grpo_split}")

    eval_out = args.out_dir / "eval.jsonl"
    shutil.copyfile(args.arch_eval, eval_out)

    report = {
        "seed": args.seed,
        "references": {
            "architect_eval_count": len(eval_items),
            "general_fixtures_count": len(gen_items),
            "vpb_eval_refs_count": len(vpb_items),
        },
        "sft": {
            "file": str(sft_out),
            "rows": len(sft_kept),
            "unique_goals": len(sft_seen_goals),
            "unique_prompts": len(sft_seen_users),
            "sha256": _sha256_file(sft_out),
            "harmony_validated_rows": len(sft_kept),
            "dropped_count": len(sft_dropped),
            "max_eval_3gram_jaccard": round(sft_max_eval_3g, 6),
            "max_general_3gram_jaccard": round(sft_max_gen_3g, 6),
            "max_general_word_jaccard": round(sft_max_gen_1g, 6),
            "split_95_5_seed42": sft_split,
        },
        "grpo": {
            "file": str(grpo_out),
            "groups": grpo_groups,
            "completions": grpo_completions,
            "unique_stage_keys": len(seen_stage_keys),
            "unique_prompt_signatures": len(seen_prompt_sigs),
            "sha256": _sha256_file(grpo_out),
            "sources": dict(grpo_source_counts),
            "stage_slices": dict(sorted(grpo_stage_slice_counts.items())),
            "with_tools_groups": sum(1 for r in grpo_kept if r.get("tools")),
            "general_groups": general_kept_count,
            "harmony_validated_groups": grpo_groups,
            "harmony_validated_completions": grpo_completions,
            "dropped_count": len(grpo_dropped),
            "dropped_reasons": dict(Counter(d.split(":")[1] if ":" in d else d for d in grpo_dropped)),
            "excluded_contaminated_streams": [
                "grpo_wc_v4 general rows (MBPP #104 leak)",
                "grpo_wc_v2 (4/28 dev dupes)",
                "any group with max(rewards) < 1.0",
            ],
            "max_eval_3gram_jaccard": round(grpo_max_eval_3g, 6),
            "max_general_3gram_jaccard": round(grpo_max_gen_3g, 6),
            "max_general_word_jaccard": round(grpo_max_gen_1g, 6),
            "split_95_5_seed42": grpo_split,
        },
        "eval": {
            "file": str(eval_out),
            "rows": len(eval_items),
            "sha256": _sha256_file(eval_out),
        },
    }
    report_path = args.out_dir / "dataset_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
