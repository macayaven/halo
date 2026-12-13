"""Build, deduplicate, audit, and validate Clean Architect v2 SFT and Offline GRPO datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment

_ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"
DEFAULT_SFT_SRC = _ARTIFACTS / "architect_data/sft_train_v2.jsonl"
DEFAULT_GRPO_V8_ARCH = _ARTIFACTS / "architect_grpo/grpo_v8_arch_wc.jsonl"
DEFAULT_GRPO_V1 = _ARTIFACTS / "architect_grpo/grpo_wc_v1.jsonl"
DEFAULT_GRPO_GEN_V8 = _ARTIFACTS / "architect_grpo/general_concise_v8.jsonl"
DEFAULT_ARCH_EVAL = _ARTIFACTS / "architect_data/eval.jsonl"
DEFAULT_GEN_DIR = _ARTIFACTS / "clean_retrain_v2/general_fixtures"
DEFAULT_EVAL_REFS_DIR = _ARTIFACTS / "clean_retrain_v2/data/_eval_refs"
DEFAULT_OUT_DIR = _ARTIFACTS / "clean_retrain_v2/architect_data"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (s or "").lower()))


def _tok3(s: str) -> set[Any]:
    w = re.findall(r"[a-z0-9_]+", (s or "").lower())
    return set(zip(w, w[1:], w[2:])) if len(w) >= 3 else set(w)


def _jaccard(a: set[Any], b: set[Any]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_user_raw(row: dict[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        return "\n".join(str(m.get("content", "")) for m in row["messages"] if isinstance(m, dict) and m.get("role") == "user")
    if "prompt" in row and isinstance(row["prompt"], list):
        return "\n".join(str(m.get("content", "")) for m in row["prompt"] if isinstance(m, dict) and m.get("role") == "user")
    return str(row.get("prompt") or "")


def _extract_goal(user_text: str) -> str:
    try:
        parsed = json.loads(user_text)
        if isinstance(parsed, dict) and "user_goal" in parsed:
            return str(parsed["user_goal"])
    except Exception:
        pass
    m = re.search(r'"user_goal"\s*:\s*"([^"]+)"', user_text)
    return m.group(1) if m else user_text


def _strip_none_fields(messages: Any) -> Any:
    if not isinstance(messages, list):
        return messages
    return [{k: v for k, v in m.items() if v is not None} if isinstance(m, dict) else m for m in messages]


def _load_refs(arch_eval: Path, gen_dir: Path, eval_refs_dir: Path) -> tuple[list[tuple[str, str, set[Any]]], list[tuple[str, str, set[Any], set[str]]], list[tuple[str, str, set[Any]]]]:
    eval_items: list[tuple[str, str, set[Any]]] = []
    for ln in arch_eval.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        g = str(r.get("user_goal") or r.get("prompt") or "")
        eval_items.append((str(r.get("id", "")), _norm(g), _tok3(g)))

    gen_items: list[tuple[str, str, set[Any], set[str]]] = []
    for p in sorted(gen_dir.glob("*.jsonl")):
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            t = r.get("prompt") or r.get("question") or r.get("text") or ""
            if not t and isinstance(r.get("messages"), list):
                t = "\n".join(str(m.get("content", "")) for m in r["messages"] if isinstance(m, dict) and m.get("role") == "user")
            t_str = str(t)
            gen_items.append((f"{p.name}:{i}", _norm(t_str), _tok3(t_str), _words(t_str)))

    vpb_items: list[tuple[str, str, set[Any]]] = []
    if eval_refs_dir.is_dir():
        for p in sorted(eval_refs_dir.glob("*/test_blind.jsonl")):
            for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                t = str(r.get("prompt") or _extract_user_raw(r))
                vpb_items.append((f"{p.parent.name}:{i}", _norm(t), _tok3(t)))

    return eval_items, gen_items, vpb_items


def _overlaps(
    goal_or_prompt: str,
    full_user: str,
    eval_items: list[tuple[str, str, set[Any]]],
    gen_items: list[tuple[str, str, set[Any], set[str]]],
    vpb_items: list[tuple[str, str, set[Any]]],
) -> tuple[str | None, float, float, float]:
    ng = _norm(goal_or_prompt)
    t3g = _tok3(goal_or_prompt)
    wg = _words(goal_or_prompt)
    nu = _norm(full_user)
    t3u = _tok3(full_user)
    wu = _words(full_user)

    max_eval_3g = 0.0
    for rid, en, et3 in eval_items:
        j = max(_jaccard(t3g, et3), _jaccard(t3u, et3))
        if j > max_eval_3g:
            max_eval_3g = j
        if (en and en in (ng, nu)) or (len(en) >= 30 and ((en in ng or ng in en) or (en in nu or nu in en))) or j >= 0.50:
            return f"eval_overlap:{rid}:j={j:.3f}", max_eval_3g, 0.0, 0.0

    max_gen_3g = 0.0
    max_gen_1g = 0.0
    for gid, gn, gt3, gw in gen_items:
        j3 = max(_jaccard(t3g, gt3), _jaccard(t3u, gt3))
        j1 = max(_jaccard(wg, gw), _jaccard(wu, gw))
        if j3 > max_gen_3g:
            max_gen_3g = j3
        if j1 > max_gen_1g:
            max_gen_1g = j1
        substr = (len(gn) >= 30 and len(ng) >= 30 and (gn in ng or ng in gn)) or (
            len(gn) >= 30 and len(nu) >= 30 and (gn in nu or nu in gn)
        )
        if gn in (ng, nu) or substr or j3 >= 0.35 or j1 >= 0.60:
            return f"general_overlap:{gid}:j3={j3:.3f}:j1={j1:.3f}", max_eval_3g, max_gen_3g, max_gen_1g

    for vid, vn, vt3 in vpb_items:
        j = max(_jaccard(t3g, vt3), _jaccard(t3u, vt3))
        if vn in (ng, nu) or (len(vn) >= 30 and ((vn in ng or ng in vn) or (vn in nu or nu in vn))) or j >= 0.50:
            return f"vpb_overlap:{vid}:j={j:.3f}", max_eval_3g, max_gen_3g, max_gen_1g

    return None, max_eval_3g, max_gen_3g, max_gen_1g


def _compile_harmony_template(template_path: Path):
    env = Environment(loader=BaseLoader(), autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    env.globals["strftime_now"] = lambda fmt: datetime.now(timezone.utc).strftime(fmt)
    return env.from_string(template_path.read_text(encoding="utf-8"))


def _parse_tools(raw_tools: Any) -> Any:
    if isinstance(raw_tools, str) and raw_tools.strip():
        return json.loads(raw_tools)
    return raw_tools or []


def _validate_harmony_sft(rows: list[dict[str, Any]], tpl: Any) -> int:
    for idx, row in enumerate(rows):
        msgs = _strip_none_fields(row["messages"])
        tools = _parse_tools(row.get("tools"))
        rendered = tpl.render(
            messages=msgs,
            tools=tools,
            add_generation_prompt=False,
            builtin_tools=[],
            reasoning_effort="medium",
        )
        if not rendered or "<|start|>" not in rendered:
            raise ValueError(f"SFT row {idx} rendered invalid Harmony text")
    return len(rows)


def _validate_harmony_grpo(rows: list[dict[str, Any]], tpl: Any) -> tuple[int, int]:
    comp_count = 0
    for idx, row in enumerate(rows):
        prompt = _strip_none_fields(row["prompt"])
        tools = _parse_tools(row.get("tools"))
        p_txt = tpl.render(
            messages=prompt,
            tools=tools,
            add_generation_prompt=True,
            builtin_tools=[],
            reasoning_effort="medium",
        )
        if not p_txt or "<|start|>assistant" not in p_txt:
            raise ValueError(f"GRPO row {idx} prompt rendered invalid Harmony text")
        for c_idx, comp in enumerate(row["completions"]):
            msgs = prompt + _strip_none_fields(comp)
            full_txt = tpl.render(
                messages=msgs,
                tools=tools,
                add_generation_prompt=False,
                builtin_tools=[],
                reasoning_effort="medium",
            )
            if len(full_txt) <= len(p_txt):
                raise ValueError(f"GRPO row {idx} completion {c_idx} produced empty suffix")
            comp_count += 1
    return len(rows), comp_count


def _simulate_split_overlap(rows: list[dict[str, Any]], test_size: float = 0.05, seed: int = 42) -> dict[str, int]:
    n_test = max(1, int(round(len(rows) * test_size))) if rows else 0
    idxs = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    test_set = set(idxs[:n_test])
    train_goals: set[str] = set()
    train_users: set[str] = set()
    dev_goals: list[str] = []
    dev_users: list[str] = []
    for i, row in enumerate(rows):
        u = _norm(_extract_user_raw(row))
        g = _norm(_extract_goal(_extract_user_raw(row)))
        if i in test_set:
            dev_goals.append(g)
            dev_users.append(u)
        else:
            train_goals.add(g)
            train_users.add(u)
    return {
        "train_rows": len(rows) - len(test_set),
        "dev_rows": len(test_set),
        "dev_goal_overlap": sum(1 for g in dev_goals if g in train_goals),
        "dev_prompt_overlap": sum(1 for u in dev_users if u in train_users),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-src", type=Path, default=DEFAULT_SFT_SRC)
    parser.add_argument("--grpo-v8-arch", type=Path, default=DEFAULT_GRPO_V8_ARCH)
    parser.add_argument("--grpo-v1", type=Path, default=DEFAULT_GRPO_V1)
    parser.add_argument("--grpo-gen-v8", type=Path, default=DEFAULT_GRPO_GEN_V8)
    parser.add_argument("--arch-eval", type=Path, default=DEFAULT_ARCH_EVAL)
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--eval-refs-dir", type=Path, default=DEFAULT_EVAL_REFS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_items, gen_items, vpb_items = _load_refs(args.arch_eval, args.gen_dir, args.eval_refs_dir)
    tpl = _compile_harmony_template(args.template)

    # --- 1. Stage 1 SFT ---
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

    # --- 2. Stage 2 Offline GRPO ---
    grpo_sources: list[tuple[str, Path, bool]] = [
        ("grpo_v8_arch_wc", args.grpo_v8_arch, False),
        ("grpo_wc_v1_arch", args.grpo_v1, True),
        ("general_concise_v8", args.grpo_gen_v8, False),
    ]
    grpo_kept: list[dict[str, Any]] = []
    grpo_seen_goals: set[str] = set()
    grpo_seen_prompts: set[str] = set()
    grpo_source_counts: Counter[str] = Counter()
    grpo_dropped: list[str] = []
    grpo_max_eval_3g = 0.0
    grpo_max_gen_3g = 0.0
    grpo_max_gen_1g = 0.0
    for src_label, src_path, require_tools in grpo_sources:
        for ln in src_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if require_tools and not row.get("tools"):
                continue
            comps = row.get("completions") or []
            rews = row.get("rewards") or []
            if len(comps) < 2 or len(comps) != len(rews):
                grpo_dropped.append(f"{src_label}:bad_len")
                continue
            if len({round(float(x), 6) for x in rews}) <= 1:
                grpo_dropped.append(f"{src_label}:degenerate_rewards")
                continue
            user_raw = _extract_user_raw(row)
            goal = _extract_goal(user_raw)
            ng, nu = _norm(goal), _norm(user_raw)
            if ng in grpo_seen_goals or nu in grpo_seen_prompts:
                grpo_dropped.append(f"{src_label}:duplicate")
                continue
            reason, e3, g3, g1 = _overlaps(goal, user_raw, eval_items, gen_items, vpb_items)
            grpo_max_eval_3g = max(grpo_max_eval_3g, e3)
            grpo_max_gen_3g = max(grpo_max_gen_3g, g3)
            grpo_max_gen_1g = max(grpo_max_gen_1g, g1)
            if reason:
                grpo_dropped.append(f"{src_label}:{reason}")
                continue
            grpo_seen_goals.add(ng)
            grpo_seen_prompts.add(nu)
            grpo_kept.append(row)
            grpo_source_counts[src_label] += 1

    random.Random(args.seed).shuffle(grpo_kept)
    grpo_out = args.out_dir / "train_grpo.jsonl"
    grpo_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in grpo_kept), encoding="utf-8")
    grpo_groups, grpo_completions = _validate_harmony_grpo(grpo_kept, tpl)
    grpo_split = _simulate_split_overlap(grpo_kept, test_size=0.05, seed=args.seed)
    if grpo_split["dev_goal_overlap"] or grpo_split["dev_prompt_overlap"]:
        raise AssertionError(f"GRPO 95/5 dev overlap detected: {grpo_split}")

    # --- 3. Copy Eval & Write Audit Report ---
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
            "tiers": dict(Counter(str(r.get("tier", "unknown")) for r in sft_kept)),
            "harmony_validated_rows": len(sft_kept),
            "dropped_count": len(sft_dropped),
            "dropped_reasons": dict(Counter(d.split(":")[0] for d in sft_dropped)),
            "max_eval_3gram_jaccard": round(sft_max_eval_3g, 6),
            "max_general_3gram_jaccard": round(sft_max_gen_3g, 6),
            "max_general_word_jaccard": round(sft_max_gen_1g, 6),
            "split_95_5_seed42": sft_split,
        },
        "grpo": {
            "file": str(grpo_out),
            "groups": grpo_groups,
            "completions": grpo_completions,
            "unique_goals": len(grpo_seen_goals),
            "unique_prompts": len(grpo_seen_prompts),
            "sha256": _sha256_file(grpo_out),
            "sources": dict(grpo_source_counts),
            "with_tools_groups": sum(1 for r in grpo_kept if r.get("tools")),
            "general_groups": sum(1 for r in grpo_kept if not r.get("tools")),
            "harmony_validated_groups": grpo_groups,
            "harmony_validated_completions": grpo_completions,
            "dropped_count": len(grpo_dropped),
            "dropped_reasons": dict(Counter(d.split(":")[1] if ":" in d else d for d in grpo_dropped)),
            "excluded_contaminated_files": ["grpo_wc_v4.jsonl (MBPP #104)", "grpo_wc_v2.jsonl (4/28 dev dupes)"],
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
