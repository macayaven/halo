"""Automated enforcement gate for all Halo Fine-Tuning Competition submission guidelines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from piguard.cli.release_privacy import inspect_content
from piguard.cli.repro_eval import materialize_test_split

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_TOP_KEYS = frozenset({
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
})

REQUIRED_NESTED_KEYS = {
    "run": frozenset({"command", "config", "gpus", "hardware", "minutes"}),
    "result": frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}),
    "optimization": frozenset({"category", "dataset", "subset", "dataset_reason", "post"}),
    "finetune": frozenset({
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    }),
    "partner": frozenset({"used", "url", "video"}),
}

ALLOWED_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
EXPECTED_AUTHOR_SUBSTR = "Carlos Crespo Macaya <macayaven@gmail.com>"
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_EFFICIENCY_CLAIM_RE = re.compile(
    r"\b(?:fewer\s+tokens|fewer\s+tool\s+calls|lower\s+latency|faster\s+inference|speedup|tokens/s|tok/s)\b",
    re.IGNORECASE,
)
_COMPILE_HEAVY_RE = re.compile(
    r"(?:pip\s+install[^\n]*(?:--no-build-isolation[^\n]*flash-attn|flash-attn[^\n]*--no-build-isolation)|cmake\s+--build|\bmake\s+-j|\bnvcc\b)",
    re.IGNORECASE,
)
_UPLOAD_CMD_RE = re.compile(
    r"\b(?:hf\s+upload|huggingface-cli\s+upload|git\s+push)\b",
    re.IGNORECASE,
)


def _check_result(check_id: str, passed: bool, status: str, detail: Any) -> dict[str, Any]:
    return {"id": check_id, "passed": bool(passed), "status": status, "detail": detail}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _row_text(row: dict[str, Any]) -> str:
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    if isinstance(row.get("user_prompt"), str) and row["user_prompt"].strip():
        return row["user_prompt"]
    if isinstance(row.get("prompt"), list):
        return "\n".join(str(m.get("content", "")) for m in row["prompt"] if isinstance(m, dict))
    if isinstance(row.get("messages"), list):
        parts = [
            str(m.get("content", ""))
            for m in row["messages"]
            if isinstance(m, dict) and m.get("role") in ("user", "system")
        ]
        if parts:
            return "\n".join(parts)
    if isinstance(row.get("question"), str):
        return row["question"]
    return json.dumps(row, sort_keys=True)


def _load_jsonl_texts(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [_row_text(row) if isinstance(row, dict) else str(row) for row in rows]


def check_contamination_sets(
    train_texts: list[str] | tuple[str, ...],
    eval_texts: list[str] | tuple[str, ...],
    fresh_texts: list[str] | tuple[str, ...] = (),
    val_texts: list[str] | tuple[str, ...] = (),
    *,
    max_jaccard: float = 0.85,
) -> dict[str, Any]:
    """Detect exact and near-duplicate (token Jaccard >= max_jaccard) overlap across splits."""
    train_norm = [t.strip() for t in train_texts if t.strip()]
    eval_norm = [t.strip() for t in eval_texts if t.strip()]
    fresh_norm = [t.strip() for t in fresh_texts if t.strip()]
    val_norm = [t.strip() for t in val_texts if t.strip()]

    train_set = set(train_norm)
    eval_exact = sum(1 for t in eval_norm if t in train_set)
    fresh_exact = sum(1 for t in fresh_norm if t in train_set)
    val_exact = sum(1 for t in val_norm if t in train_set)

    train_toks = [_tokens(t) for t in train_norm if _tokens(t)]

    def _near_count(targets: list[str]) -> int:
        hits = 0
        for text in targets:
            toks = _tokens(text)
            if not toks:
                continue
            for tr in train_toks:
                union = len(toks | tr)
                if union and (len(toks & tr) / union) >= max_jaccard:
                    hits += 1
                    break
        return hits

    eval_near = _near_count(eval_norm)
    fresh_near = _near_count(fresh_norm)
    passed = (eval_exact + fresh_exact + val_exact + eval_near + fresh_near) == 0
    return {
        "passed": passed,
        "train_count": len(train_norm),
        "eval_count": len(eval_norm),
        "fresh_count": len(fresh_norm),
        "val_count": len(val_norm),
        "eval_exact_overlaps": eval_exact,
        "fresh_exact_overlaps": fresh_exact,
        "val_exact_overlaps": val_exact,
        "eval_near_overlaps": eval_near,
        "fresh_near_overlaps": fresh_near,
        "max_jaccard": max_jaccard,
    }


def audit_random_training_sample(
    rows: list[dict[str, Any]],
    *,
    sample_size: int = 100,
    seed: int = 42,
    require_min_rows: int = 100,
) -> dict[str, Any]:
    """Audit a reproducible random sample of training rows for text, provenance, and privacy."""
    if len(rows) < require_min_rows:
        return {
            "passed": False,
            "reason": f"Expected at least {require_min_rows} training rows, got {len(rows)}",
            "total_rows": len(rows),
            "sampled_rows": 0,
        }
    rng = random.Random(seed)
    count = min(sample_size, len(rows))
    sample = rows if count == len(rows) else rng.sample(rows, count)
    provenance_keys = {"source", "model", "stage", "generator", "task_id", "tier", "origin"}
    missing_text = 0
    missing_provenance = 0
    privacy_hits: dict[str, int] = {}

    for row in sample:
        has_msg = isinstance(row.get("messages"), list) and len(row["messages"]) > 0
        has_pc = bool(row.get("prompt")) and bool(row.get("completion") or row.get("completions") or row.get("answer"))
        if not (has_msg or has_pc):
            missing_text += 1
        if not any(k in row and row[k] not in (None, "", []) for k in provenance_keys):
            missing_provenance += 1
        findings = inspect_content("sample_row.json", json.dumps(row, sort_keys=True).encode("utf-8"))
        for k, v in findings.items():
            privacy_hits[k] = privacy_hits.get(k, 0) + v

    passed = missing_text == 0 and missing_provenance == 0 and not privacy_hits
    return {
        "passed": passed,
        "total_rows": len(rows),
        "sampled_rows": len(sample),
        "missing_text": missing_text,
        "missing_provenance": missing_provenance,
        "privacy_hits": privacy_hits,
    }


def _check_url_public(url: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "piguard-guideline-verifier/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return (200 <= resp.status < 400), f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def _g1_manifest_and_submission_md(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    yaml_path = repo_root / "competition" / "submission.yaml"
    md_path = repo_root / "competition" / "SUBMISSION.md"
    if not yaml_path.is_file() or not md_path.is_file():
        return _check_result("G1_manifest_and_submission_md", False, "fail", "Missing submission.yaml or SUBMISSION.md"), None

    manifest_raw = yaml_path.read_text(encoding="utf-8")
    md_raw = md_path.read_text(encoding="utf-8")
    manifest = yaml.safe_load(manifest_raw)
    errors: list[str] = []

    if not isinstance(manifest, dict) or set(manifest.keys()) != REQUIRED_TOP_KEYS:
        errors.append("Top-level keys mismatch in competition/submission.yaml")
    else:
        for sec, req_keys in REQUIRED_NESTED_KEYS.items():
            if not isinstance(manifest.get(sec), dict) or set(manifest[sec].keys()) != req_keys:
                errors.append(f"Nested keys mismatch in section {sec}")
        if manifest.get("schema") != 1:
            errors.append("schema must equal 1")
        if manifest.get("track") != "ft-gpt-oss":
            errors.append("track must equal 'ft-gpt-oss'")
        if not _HEX40_RE.fullmatch(str(manifest.get("base_commit", ""))):
            errors.append("base_commit must be 40-hex commit hash")
        if not isinstance(manifest.get("final_review"), bool):
            errors.append("final_review must be bool")
        run = manifest.get("run", {})
        if run.get("hardware") not in ALLOWED_HARDWARE:
            errors.append(f"run.hardware {run.get('hardware')!r} not in {sorted(ALLOWED_HARDWARE)}")
        if not isinstance(run.get("gpus"), int) or not (1 <= run["gpus"] <= 8):
            errors.append("run.gpus must be int in [1, 8]")
        for rel in [*manifest.get("artifacts", []), *manifest.get("trajectories", [])]:
            rel_str = str(rel)
            if rel_str.startswith(("http://", "https://")):
                continue
            target = repo_root / rel_str
            if not target.is_file():
                errors.append(f"Missing referenced file: {rel_str}")
            elif target.stat().st_size >= 10 * 1024 * 1024:
                errors.append(f"File >= 10MB limit: {rel_str}")

    for path, raw in ((yaml_path, manifest_raw), (md_path, md_raw)):
        if "\u2014" in raw:
            errors.append(f"Em-dash present in {path.name}")
        priv = dict(inspect_content(path.name, raw.encode("utf-8")))
        if priv:
            errors.append(f"Privacy findings in {path.name}: {priv}")

    if "Team lead: @macayaven" not in md_raw or "Rules read and accepted by: @macayaven" not in md_raw:
        errors.append("SUBMISSION.md missing Team lead or Rules read acceptance")

    return (
        _check_result("G1_manifest_and_submission_md", not errors, "pass" if not errors else "fail", errors or "ok"),
        manifest if isinstance(manifest, dict) else None,
    )


def _g2_recipe_seed_and_retrain(repo_root: Path, manifest: dict[str, Any] | None, *, mode: str) -> dict[str, Any]:
    if manifest is None:
        return _check_result("G2_recipe_seed_and_retrain", False, "fail", "No valid manifest")
    errors: list[str] = []
    run_cfg = manifest.get("run", {})
    ft_cfg = manifest.get("finetune", {})
    if run_cfg.get("command") != ft_cfg.get("command"):
        errors.append("run.command and finetune.command differ")
    recipe_rel = ft_cfg.get("recipe")
    if not recipe_rel or recipe_rel != run_cfg.get("config"):
        errors.append("finetune.recipe must match run.config")
    elif not (repo_root / str(recipe_rel)).is_file():
        errors.append(f"Missing recipe file: {recipe_rel}")
    else:
        recipe = yaml.safe_load((repo_root / str(recipe_rel)).read_text(encoding="utf-8"))
        if not _HEX40_RE.fullmatch(str(recipe.get("base_revision", ""))):
            errors.append("Recipe missing 40-hex base_revision")
        for stage in recipe.get("stages", []):
            sname = stage.get("name", "<unknown>")
            s_cfg_path = repo_root / str(stage.get("config", ""))
            if not s_cfg_path.is_file():
                errors.append(f"Missing stage config for {sname}: {stage.get('config')}")
                continue
            scfg = yaml.safe_load(s_cfg_path.read_text(encoding="utf-8")) or {}
            seed = scfg.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                errors.append(f"Stage {sname} config missing explicit integer seed: {stage.get('config')}")
            if scfg.get("report_to") != "none":
                errors.append(f"Stage {sname} must set report_to: none for sandboxed retrain")
    minutes = run_cfg.get("minutes")
    if mode == "final" and (isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or minutes <= 0):
        errors.append("Final mode requires positive measured run.minutes")
    return _check_result("G2_recipe_seed_and_retrain", not errors, "pass" if not errors else "fail", errors or "ok")


def _g3_open_source_dataset_and_code(repo_root: Path, manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return _check_result("G3_open_source_dataset_and_code", False, "fail", "No valid manifest")
    errors: list[str] = []
    ft = manifest.get("finetune", {})
    ds_url = str(ft.get("dataset", ""))
    if not ds_url.startswith("https://"):
        errors.append("finetune.dataset must be an HTTPS URL")
    ds_code = repo_root / str(ft.get("dataset_code", ""))
    if not ft.get("dataset_code") or not ds_code.is_file():
        errors.append(f"Missing dataset generator code: {ft.get('dataset_code')!r}")
    if not isinstance(ft.get("generated_with"), list) or not ft.get("generated_with"):
        errors.append("finetune.generated_with must list models/harnesses used")

    lock_path = repo_root / "piguard" / "configs" / "general-public-input-lock.json"
    if not lock_path.is_file():
        errors.append("Missing piguard/configs/general-public-input-lock.json")
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        for fname, entry in (lock.get("fixtures") or {}).items():
            if entry.get("gap") or not str(entry.get("source", "")).startswith("https://"):
                errors.append(f"General fixture {fname} is not publicly restorable ({entry.get('gap', 'missing https source')})")
            gen_mod = entry.get("generator")
            if gen_mod:
                gen_path = repo_root / (str(gen_mod).replace(".", "/") + ".py")
                if not gen_path.is_file():
                    errors.append(f"Missing generator module for {fname}: {gen_mod}")
    return _check_result("G3_open_source_dataset_and_code", not errors, "pass" if not errors else "fail", errors or "ok")


def _g4_agent_trajectories(repo_root: Path, manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return _check_result("G4_agent_trajectories", False, "fail", "No valid manifest")
    trajs = manifest.get("trajectories")
    errors: list[str] = []
    if not isinstance(trajs, list) or not trajs:
        errors.append("trajectories must be a non-empty list")
    else:
        for item in trajs:
            path = repo_root / str(item)
            if not path.is_file():
                errors.append(f"Missing trajectory archive: {item}")
                continue
            if path.stat().st_size >= 10 * 1024 * 1024:
                errors.append(f"Trajectory archive exceeds 10MB: {item}")
                continue
            data = path.read_bytes()
            priv = dict(inspect_content(path.name, data))
            if priv:
                errors.append(f"Privacy findings in trajectory archive {item}: {priv}")
    return _check_result("G4_agent_trajectories", not errors, "pass" if not errors else "fail", errors or "ok")


def _parse_eval_seeds(eval_cmd: str) -> list[int]:
    tokens = shlex.split(eval_cmd)
    for idx, tok in enumerate(tokens):
        if tok == "--seeds" and idx + 1 < len(tokens):
            raw = tokens[idx + 1]
            return [int(x.strip()) for x in raw.split(",") if x.strip().lstrip("-").isdigit()]
    return []


def _g5_eval_command_and_scores(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return _check_result("G5_eval_command_three_seeds_and_scores", False, "fail", "No valid manifest")
    errors: list[str] = []
    ft = manifest.get("finetune", {})
    res = manifest.get("result", {})
    eval_cmd = str(ft.get("eval_command", ""))
    if not eval_cmd or eval_cmd == manifest.get("run", {}).get("command"):
        errors.append("finetune.eval_command must be distinct and non-empty")
    if "piguard.cli.repro_eval" not in eval_cmd:
        errors.append("eval_command must invoke piguard.cli.repro_eval")
    seeds = _parse_eval_seeds(eval_cmd)
    if len(seeds) < 3:
        errors.append(f"eval_command must pass at least 3 seeds, found {seeds}")
    repeats = res.get("repeats")
    if not isinstance(repeats, int) or repeats < 3:
        errors.append("result.repeats must be >= 3")
    base = res.get("baseline")
    val = res.get("value")
    if not isinstance(base, (int, float)) or not isinstance(val, (int, float)) or val <= base:
        errors.append(f"result.value ({val!r}) must strictly exceed result.baseline ({base!r})")
    return _check_result("G5_eval_command_three_seeds_and_scores", not errors, "pass" if not errors else "fail", errors or {"seeds": seeds})


def _g6_fresh_items_generator() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="piguard-fresh-gen-") as tmp:
        root = Path(tmp)
        default_a = materialize_test_split("blind", root / "a").read_bytes()
        default_b = materialize_test_split("blind", root / "b", generator_seed=4049).read_bytes()
        fresh = materialize_test_split("blind", root / "fresh", generator_seed=4050).read_bytes()
    prompts = {json.loads(line)["prompt"] for line in fresh.splitlines() if line.strip()}
    ok = default_a == default_b and default_a != fresh and len(prompts) == 48
    detail = {"deterministic_default": default_a == default_b, "fresh_differs": default_a != fresh, "fresh_unique_prompts": len(prompts)}
    return _check_result("G6_fresh_items_generator", ok, "pass" if ok else "fail", detail)


def _g7_contamination(train_jsonl: Path | None, eval_jsonl: Path | None, fresh_jsonl: Path | None) -> dict[str, Any]:
    if train_jsonl is None and eval_jsonl is None and fresh_jsonl is None:
        return _check_result("G7_contamination_check", True, "skipped_no_paths_supplied", "Provide --train-jsonl and --eval-jsonl to verify split overlap")
    if train_jsonl is None or eval_jsonl is None:
        return _check_result("G7_contamination_check", False, "fail", "Both --train-jsonl and --eval-jsonl are required together")
    try:
        train_texts = _load_jsonl_texts(train_jsonl)
        eval_texts = _load_jsonl_texts(eval_jsonl)
        fresh_texts = _load_jsonl_texts(fresh_jsonl) if fresh_jsonl is not None else ()
    except FileNotFoundError as exc:
        return _check_result("G7_contamination_check", False, "fail", str(exc))
    report = check_contamination_sets(train_texts, eval_texts, fresh_texts=fresh_texts)
    return _check_result("G7_contamination_check", report["passed"], "pass" if report["passed"] else "fail", report)


def _g8_general_check(repo_root: Path, general_compare_json: Path | None) -> dict[str, Any]:
    lock_path = repo_root / "piguard" / "configs" / "general-public-input-lock.json"
    if not lock_path.is_file():
        return _check_result("G8_general_check", False, "fail", "Missing general-public-input-lock.json")
    fixtures = json.loads(lock_path.read_text(encoding="utf-8")).get("fixtures", {})
    required_files = {"ifeval_det.jsonl", "mmlu_400.jsonl", "gsm8k_test.jsonl", "tool_use_100.jsonl"}
    missing = sorted(required_files - set(fixtures.keys()))
    if missing:
        return _check_result("G8_general_check", False, "fail", f"Missing required organizer domains in lock: {missing}")
    if general_compare_json is None:
        return _check_result("G8_general_check", True, "domains_locked_no_receipt", {"domains": sorted(fixtures.keys())})
    if not general_compare_json.is_file():
        return _check_result("G8_general_check", False, "fail", f"Missing --general-compare-json: {general_compare_json}")
    cmp_data = json.loads(general_compare_json.read_text(encoding="utf-8"))
    fc = cmp_data.get("fixture_coverage", {})
    rg = cmp_data.get("retention_gate", {})
    unassessed = cmp_data.get("pooled", {}).get("unassessed", {}).get("total")
    ok = (
        fc.get("status") == "complete_locked"
        and cmp_data.get("conditions_comparable") is True
        and unassessed == 0
        and rg.get("retention_recommendation") == "bounded_retention_corroborated"
    )
    return _check_result("G8_general_check", ok, "pass" if ok else "fail", {
        "fixture_status": fc.get("status"),
        "conditions_comparable": cmp_data.get("conditions_comparable"),
        "unassessed_total": unassessed,
        "retention_recommendation": rg.get("retention_recommendation"),
    })


def _g9_data_review(train_jsonl: Path | None) -> dict[str, Any]:
    if train_jsonl is None:
        return _check_result("G9_data_review_100_rows", True, "skipped_no_train_jsonl", "Provide --train-jsonl to audit 100 random training rows")
    if not train_jsonl.is_file():
        return _check_result("G9_data_review_100_rows", False, "fail", f"Missing --train-jsonl: {train_jsonl}")
    rows = [json.loads(line) for line in train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    audit = audit_random_training_sample(rows, sample_size=100, seed=42, require_min_rows=100)
    return _check_result("G9_data_review_100_rows", audit["passed"], "pass" if audit["passed"] else "fail", audit)


def _g10_efficiency_claims(repo_root: Path, efficiency_receipt_json: Path | None) -> dict[str, Any]:
    texts = [
        (repo_root / name).read_text(encoding="utf-8")
        for name in ("competition/SUBMISSION.md", "competition/submission.yaml")
        if (repo_root / name).is_file()
    ]
    claims = [m.group(0) for txt in texts for m in _EFFICIENCY_CLAIM_RE.finditer(txt)]
    if not claims:
        return _check_result("G10_efficiency_claims_same_setup", True, "no_efficiency_claims", [])
    if efficiency_receipt_json is None:
        bundled = repo_root / "piguard" / "results" / "clean_v2" / "controller_v21_efficiency_compare.json"
        if bundled.is_file():
            efficiency_receipt_json = bundled
    if efficiency_receipt_json is None or not efficiency_receipt_json.is_file():
        return _check_result(
            "G10_efficiency_claims_same_setup",
            False,
            "fail",
            f"Efficiency claims {claims} require --efficiency-receipt-json proving identical setup across base and candidate",
        )
    rec = json.loads(efficiency_receipt_json.read_text(encoding="utf-8"))
    base = rec.get("baseline", {})
    cand = rec.get("candidate", {})
    ok = (
        bool(base.get("serving_engine"))
        and base.get("serving_engine") == cand.get("serving_engine")
        and base.get("precision") == cand.get("precision")
        and base.get("hardware") == cand.get("hardware")
        and rec.get("conditions_comparable") is True
    )
    return _check_result("G10_efficiency_claims_same_setup", ok, "pass" if ok else "fail", {"claims": claims, "receipt": rec})


def _g11_public_halo_image_eval(repo_root: Path) -> dict[str, Any]:
    repro_path = repo_root / "piguard" / "cli" / "repro_eval.py"
    iso_path = repo_root / "piguard" / "bench" / "_isolation.py"
    runner_path = repo_root / "piguard" / "bench" / "runner.py"
    errors: list[str] = []
    if not repro_path.is_file() or not iso_path.is_file() or not runner_path.is_file():
        return _check_result("G11_public_halo_image_no_docker_eval", False, "fail", "Missing repro_eval.py, runner.py, or _isolation.py")
    repro_src = repro_path.read_text(encoding="utf-8")
    iso_src = iso_path.read_text(encoding="utf-8")
    runner_src = runner_path.read_text(encoding="utf-8")

    # Inside Halo's public eval container there is no docker CLI or docker.sock; hard-requiring PythonSandbox blocks Step 1.
    has_iso_fallback = "class SubprocessSandbox" in iso_src and "def resolve_sandbox" in iso_src
    repro_uses_resolve = "resolve_sandbox()" in repro_src and "PythonSandbox()" not in repro_src
    runner_uses_resolve = "resolve_sandbox()" in runner_src and "PythonSandbox()" not in runner_src
    if not (has_iso_fallback and repro_uses_resolve and runner_uses_resolve):
        errors.append("repro_eval.py or runner.py hard-requires PythonSandbox instead of resolve_sandbox() container fallback")
    for flag in ("--moe-backend", "triton", "--enable-prefix-caching", "--max-num-seqs"):
        if flag not in repro_src:
            errors.append(f"build_vllm_serve_command missing {flag}")
    if _UPLOAD_CMD_RE.search(repro_src):
        errors.append("Unauthorized upload command found in repro_eval.py")
    return _check_result("G11_public_halo_image_no_docker_eval", not errors, "pass" if not errors else "fail", errors or "ok")


def _g12_thirty_minute_setup_budget(repo_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    comp_dir = repo_root / "competition"
    if comp_dir.is_dir():
        for script in sorted(comp_dir.glob("*.sh")):
            txt = script.read_text(encoding="utf-8")
            if _COMPILE_HEAVY_RE.search(txt):
                errors.append(f"Compile-heavy build detected in {script.name}")
    repro_path = repo_root / "piguard" / "cli" / "repro_eval.py"
    if repro_path.is_file() and _COMPILE_HEAVY_RE.search(repro_path.read_text(encoding="utf-8")):
        errors.append("Compile-heavy build detected in repro_eval.py")
    return _check_result("G12_thirty_minute_setup_budget", not errors, "pass" if not errors else "fail", errors or "ok")


def _g13_public_cutover(manifest: dict[str, Any] | None, *, mode: str, check_network: bool) -> dict[str, Any]:
    if manifest is None:
        return _check_result("G13_public_open_source_cutover", False, "fail", "No valid manifest")
    ft = manifest.get("finetune", {})
    writeup = str(manifest.get("writeup", "")).strip()
    post = str(ft.get("post", "")).strip()
    final_review = manifest.get("final_review")
    missing_or_bad: list[str] = []

    if final_review is not True:
        missing_or_bad.append("final_review is not true")
    if not (writeup.startswith("https://huggingface.co/spaces/") or "lovable" in writeup.lower() and writeup.startswith("https://")):
        missing_or_bad.append("writeup must be public HuggingFace Space or Lovable HTTPS URL")
    if not (post.startswith("https://x.com/") or post.startswith("https://twitter.com/")):
        missing_or_bad.append("finetune.post must be public X post URL")
    for field in ("checkpoint", "dataset", "eval_data"):
        val = str(ft.get(field, "")).strip()
        if not val.startswith("https://"):
            missing_or_bad.append(f"finetune.{field} must be HTTPS URL")

    if mode == "draft":
        return _check_result(
            "G13_public_open_source_cutover",
            True,
            "pending_final_cutover" if missing_or_bad else "ready",
            missing_or_bad or "ready",
        )

    if check_network and not missing_or_bad:
        extra = manifest.get("extra") if isinstance(manifest.get("extra"), dict) else {}
        partner = manifest.get("partner") if isinstance(manifest.get("partner"), dict) else {}
        urls_to_check: list[tuple[str, str]] = [
            ("checkpoint", str(ft["checkpoint"])),
            ("dataset", str(ft["dataset"])),
            ("eval_data", str(ft["eval_data"])),
            ("writeup", writeup),
            ("post", post),
        ]
        for extra_key in (
            "controller_sft_dataset",
            "architect_checkpoint",
            "architect_sft_dataset",
            "architect_grpo_dataset",
            "handoff_cotrain_dataset",
            "controller_handoff_polish_dataset",
        ):
            extra_url = str(extra.get(extra_key, "")).strip()
            if extra_url:
                urls_to_check.append((f"extra.{extra_key}", extra_url))
        partner_url = str(partner.get("url", "")).strip()
        if partner_url:
            urls_to_check.append(("partner.url", partner_url))
        for label, url in urls_to_check:
            ok, msg = _check_url_public(url)
            if not ok:
                missing_or_bad.append(f"{label} unreachable signed-out ({msg}): {url}")
    return _check_result("G13_public_open_source_cutover", not missing_or_bad, "pass" if not missing_or_bad else "fail", missing_or_bad or "ok")


def _g14_git_sole_attribution(repo_root: Path, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    base = str((manifest or {}).get("base_commit", "")).strip()
    if _HEX40_RE.fullmatch(base):
        anc = subprocess.run(
            ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", base, "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if anc.returncode == 0:
            log_res = subprocess.run(
                ["git", "-C", str(repo_root), "log", f"{base}..HEAD", "--format=%H %an <%ae>%n%H %cn <%ce>"],
                capture_output=True,
                text=True,
                check=False,
            )
            if log_res.returncode != 0:
                errors.append(f"Unable to inspect git commits in {base}..HEAD: {log_res.stderr.strip()}")
            else:
                lines = [ln.strip() for ln in log_res.stdout.splitlines() if ln.strip()]
                if lines:
                    bad = [ln for ln in lines if not ln.endswith(EXPECTED_AUTHOR_SUBSTR)]
                    if bad:
                        errors.append(f"Unexpected commit author/committer outside {EXPECTED_AUTHOR_SUBSTR!r}: {bad[:5]}")
                    return _check_result("G14_git_sole_attribution", not errors, "pass" if not errors else "fail", errors or "ok")

    for var in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        res = subprocess.run(["git", "-C", str(repo_root), "var", var], capture_output=True, text=True, check=False)
        if res.returncode != 0 or EXPECTED_AUTHOR_SUBSTR not in res.stdout:
            errors.append(f"{var} is not configured cleanly to {EXPECTED_AUTHOR_SUBSTR!r}: {res.stdout.strip()!r}")
    return _check_result("G14_git_sole_attribution", not errors, "pass" if not errors else "fail", errors or "ok")


def evaluate_guidelines(
    repo_root: Path,
    *,
    mode: str = "draft",
    train_jsonl: Path | None = None,
    eval_jsonl: Path | None = None,
    fresh_jsonl: Path | None = None,
    general_compare_json: Path | None = None,
    efficiency_receipt_json: Path | None = None,
    check_network: bool = False,
) -> dict[str, Any]:
    """Run all 14 Halo competition submission guideline checks and return structured scorecard."""
    g1, manifest = _g1_manifest_and_submission_md(repo_root)
    checks = [
        g1,
        _g2_recipe_seed_and_retrain(repo_root, manifest, mode=mode),
        _g3_open_source_dataset_and_code(repo_root, manifest),
        _g4_agent_trajectories(repo_root, manifest),
        _g5_eval_command_and_scores(manifest),
        _g6_fresh_items_generator(),
        _g7_contamination(train_jsonl, eval_jsonl, fresh_jsonl),
        _g8_general_check(repo_root, general_compare_json),
        _g9_data_review(train_jsonl),
        _g10_efficiency_claims(repo_root, efficiency_receipt_json),
        _g11_public_halo_image_eval(repo_root),
        _g12_thirty_minute_setup_budget(repo_root),
        _g13_public_cutover(manifest, mode=mode, check_network=check_network),
        _g14_git_sole_attribution(repo_root, manifest),
    ]
    failed = [c["id"] for c in checks if not c["passed"]]
    return {
        "schema": "piguard-submission-guideline-scorecard-v1",
        "mode": mode,
        "all_passed": len(failed) == 0,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--mode", choices=("draft", "final"), default="draft")
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--fresh-jsonl", type=Path, default=None)
    parser.add_argument("--general-compare-json", type=Path, default=None)
    parser.add_argument("--efficiency-receipt-json", type=Path, default=None)
    parser.add_argument("--check-network", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    scorecard = evaluate_guidelines(
        args.repo_root.resolve(),
        mode=args.mode,
        train_jsonl=args.train_jsonl,
        eval_jsonl=args.eval_jsonl,
        fresh_jsonl=args.fresh_jsonl,
        general_compare_json=args.general_compare_json,
        efficiency_receipt_json=args.efficiency_receipt_json,
        check_network=args.check_network,
    )
    rendered = json.dumps(scorecard, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if scorecard["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
