"""Clause-5 offline contamination and near-duplicate screener for future confirmation briefs.

Audits candidate confirmation briefs (or authored calibration controls) against the complete local
Controller training, development, and prior-evaluation corpora, plus exact-hash inventories for
sealed/reserved splits without opening any sealed evaluation outputs or private schedules.

Classifies every candidate into four disjoint outcomes:
  1. ``exact_duplicate``           -- hard exclusion (exact raw/brief/pinout SHA-256 match)
  2. ``normalized_duplicate``      -- hard exclusion (exact match after NFKC/case/unit/punct normalization)
  3. ``near_duplicate_paraphrase`` -- separated from primary confirmation pool per Clause 5
  4. ``distinct``                  -- clears lexical/canonical screen (still requires intent review)

Holds confirmation qualification (``held_incomplete_corpus``) if any required training or
development source is missing, empty, or fails integrity verification. Does NOT select or generate
actual confirmation briefs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

SCREEN_SCHEMA = "piguard-clause5-confirmation-screen-v1"
EXPECTED_V2_REGISTRATION_SHA256 = "14614f902ae3a261917806b1858a2bf3a684ef0b80c538bd6145a48cc62c5749"
EXPECTED_TRAINING_COVERAGE_SHA256 = "ea0a997a695c6f43f7ba47940f2cb9890dd5649dc262748de473f93d1bc604ab"
EXPECTED_SPLIT_AUDIT_SHA256 = "e9f1bc6d7a0ed024055117d7142d2e3e564ae6932d6037d2b173fd2bdd17b32b"
REQUIRED_HASH_INVENTORY_IDS = ("training_public_fingerprints", "reserved_public_hashes")
VALID_CLASSIFICATIONS = ("distinct", "near_duplicate_paraphrase", "exact_duplicate", "normalized_duplicate")

THRESHOLDS: dict[str, float | int] = {
    "idf_cosine": 0.42,
    "token_jaccard": 0.45,
    "token_containment": 0.78,
    "containment_min_tokens": 6,
    "bigram_jaccard": 0.22,
    "char5_cosine": 0.50,
}

STOP_WORDS: frozenset[str] = frozenset(
    """
    a an the and or of to in on off for from with at by as is it its be are was were
    this that these those my our your their i you we they when while only if then than
    whence once until after before during within without into onto upon over under
    must should will can could would may might do does did not no nor never
    use using used make made take takes keep keeps stay stays turn turns turning
    run runs running program code function def board duration_s simulated virtual
    project bench gpio python pinout specification devices device hardware wired pin
    requirements requirement contract note test write create accepted user brief
    """.split()
)

# Domain-calibrated inflection & synonym canonicalization for Controller briefs.
CANONICAL_TERMS: dict[str, str] = {
    "lights": "lamp", "light": "lamp", "lit": "lamp", "led": "lamp", "lamps": "lamp",
    "illuminate": "lamp", "illuminates": "lamp", "illuminated": "lamp", "indicator": "lamp", "marker": "lamp",
    "extinguish": "disable", "dark": "disable", "quiet": "disable", "silent": "disable", "silence": "disable", "mute": "disable",
    "button": "switch", "buttons": "switch", "switches": "switch", "pedal": "switch", "footswitch": "switch", "foot": "switch",
    "press": "press", "presses": "press", "pressed": "press", "pressing": "press", "depressed": "press", "tap": "press", "taps": "press", "tapped": "press", "activations": "press",
    "hold": "hold", "holds": "hold", "held": "hold", "holding": "hold",
    "release": "release", "released": "release", "releases": "release", "lifted": "release", "clear": "clear", "cleared": "clear", "clearing": "clear", "empty": "clear",
    "stop": "halt", "stops": "halt", "stopped": "halt", "halt": "halt", "halted": "halt", "shutdown": "halt", "exit": "halt", "exits": "halt", "end": "halt", "ends": "halt", "estop": "halt", "kill": "halt", "finish": "halt",
    "sound": "buzzer", "sounds": "buzzer", "sounding": "buzzer", "chime": "buzzer", "chirp": "buzzer", "beep": "buzzer", "beeper": "buzzer", "alarm": "buzzer", "tone": "buzzer", "buzzer": "buzzer",
    "motion": "motion", "movement": "motion", "moving": "motion", "moved": "motion", "activity": "motion", "pir": "motion",
    "still": "still", "stillness": "still",
    "temperature": "temp", "temp": "temp", "warm": "temp", "warmth": "temp", "heat": "temp", "heated": "temp", "hot": "temp",
    "cool": "cool", "cools": "cool", "cooled": "cool", "cooling": "cool",
    "humidity": "humidity", "moisture": "humidity", "wet": "humidity", "dry": "dry",
    "dht": "dht", "dht11": "dht", "sensor": "sensor", "sensors": "sensor",
    "reading": "read", "readings": "read", "read": "read", "reads": "read", "sample": "read", "samples": "read", "sampled": "read",
    "polling": "poll", "poll": "poll", "interval": "interval", "timing": "interval", "limit": "limit", "limits": "limit", "overrunning": "limit", "violating": "limit", "threshold": "limit",
    "distance": "range", "closer": "range", "near": "range", "proximity": "range", "range": "range", "hcsr04": "range", "sonar": "range",
    "display": "lcd", "screen": "lcd", "lcd": "lcd", "lcd1602": "lcd", "show": "lcd", "shows": "lcd", "showing": "lcd",
    "badge": "rfid", "tag": "rfid", "reader": "rfid", "rfid": "rfid", "mfrc522": "rfid",
    "dispense": "dispense", "dispenser": "dispense", "issue": "dispense", "token": "token", "stepper": "stepper", "coil": "coil", "motor": "motor",
    "relay": "relay", "fan": "fan", "servo": "servo", "gimbal": "servo",
    "tilt": "tilt", "angle": "tilt", "level": "level", "levels": "level", "imu": "imu", "mpu6050": "imu",
    "dial": "adc", "knob": "adc", "gauge": "adc", "meter": "adc", "adc": "adc", "channel": "channel",
    "shelf": "storage", "bin": "storage", "aisle": "storage", "warehouse": "storage", "cabinet": "storage", "rack": "storage",
    "desk": "desk", "workbench": "desk", "table": "desk", "station": "desk",
    "activate": "enable", "activates": "enable", "enable": "enable", "enabled": "enable", "energize": "enable", "energized": "enable",
    "above": "gt", "exceeds": "gt", "higher": "gt", "greater": "gt", "below": "lt", "under": "lt", "less": "lt",
    "repeated": "repeat", "repeats": "repeat", "multiple": "repeat", "consecutive": "consecutive",
    "timer": "timer", "expires": "expire", "cancel": "cancel", "reset": "reset", "resets": "reset",
    "latch": "latch", "latched": "latch", "stale": "stale", "peak": "peak", "highest": "peak", "maximum": "peak",
    "degree": "deg", "degrees": "deg", "celsius": "c", "degc": "c", "ms": "ms", "milliseconds": "ms", "sec": "s", "seconds": "s", "second": "s",
}


@dataclass(frozen=True)
class CorpusSourceSpec:
    source_id: str
    category: str  # training | development | prior_eval
    relative_path: str
    required: bool = True


DEFAULT_TEXT_SOURCES: tuple[CorpusSourceSpec, ...] = (
    # Primary v10 & SFT training corpora
    CorpusSourceSpec("sft_v5b", "training", "piguard_data_hard_v5/sft_v5b_train.jsonl"),
    CorpusSourceSpec("v10_verifier", "training", "offline_grpo/v10_verifier_final.jsonl"),
    CorpusSourceSpec("v10_whitecircle", "training", "offline_grpo/v10_whitecircle_final.jsonl"),
    CorpusSourceSpec("r2_pilot_train", "training", "colab-halo-expert-pilot/data/train.jsonl"),
    # Historical SFT, GRPO, and synthetic train splits
    CorpusSourceSpec("sft_v1", "training", "piguard_data/sft_train.jsonl"),
    CorpusSourceSpec("sft_hard", "training", "piguard_data_hard/sft_hard_train.jsonl"),
    CorpusSourceSpec("sft_mixed_v3", "training", "piguard_data_hard/sft_mixed_v3.jsonl"),
    CorpusSourceSpec("sft_v5_train", "training", "piguard_data_hard_v5/sft_v5_train.jsonl"),
    CorpusSourceSpec("grpo_v4_wc", "training", "offline_grpo/v4_whitecircle.jsonl"),
    CorpusSourceSpec("grpo_v6_wc", "training", "offline_grpo/v6_whitecircle.jsonl"),
    CorpusSourceSpec("grpo_v7_wc", "training", "offline_grpo/v7_whitecircle.jsonl"),
    CorpusSourceSpec("grpo_v8_wc", "training", "offline_grpo/v8_whitecircle.jsonl"),
    CorpusSourceSpec("grpo_v9_wc", "training", "offline_grpo/v9_whitecircle.jsonl"),
    CorpusSourceSpec("piguard_data_train", "training", "piguard_data/train.jsonl"),
    CorpusSourceSpec("piguard_data_hard_v5_train", "training", "piguard_data_hard_v5/train.jsonl"),
    CorpusSourceSpec("piguard_data_v10_train", "training", "piguard_data_v10/train.jsonl"),
    # Controller development panels & prior-eval exposure
    CorpusSourceSpec(
        "controller_dev_v2",
        "development",
        "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/public-requests.json",
    ),
    CorpusSourceSpec(
        "controller_dev_v1",
        "development",
        "colab-halo-expert-pilot/strategy-review/controller-development/frozen-panel/public-requests.json",
    ),
    CorpusSourceSpec("next_round_dev", "development", "colab-halo-expert-pilot/next-round/development-prompts.jsonl"),
    CorpusSourceSpec("characterization", "development", "controller-fresh-cases/characterization.jsonl"),
    CorpusSourceSpec("repair_dev", "development", "colab-halo-expert-pilot/next-round/joint-bounds-repair/run/prospects.json"),
    CorpusSourceSpec("accessor_dev", "development", "colab-halo-expert-pilot/next-round/accessor-registry-study/run/cases.json"),
    CorpusSourceSpec("exposed_demos", "development", "colab-halo-expert-pilot/next-round/architect-catalog-trial/preregistration.json"),
    # Historical public test/blind splits (prior exposure)
    CorpusSourceSpec("piguard_data_test", "prior_eval", "piguard_data/test.jsonl"),
    CorpusSourceSpec("piguard_data_hard_v5_test", "prior_eval", "piguard_data_hard_v5/test.jsonl"),
    CorpusSourceSpec("piguard_data_blind_test", "prior_eval", "piguard_data_blind/test.jsonl"),
)

AGREED_REQUIRED_SOURCE_IDS = frozenset(
    {spec.source_id for spec in DEFAULT_TEXT_SOURCES if spec.required} | set(REQUIRED_HASH_INVENTORY_IDS)
)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _unique_json_loads(raw: bytes) -> Any:
    def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {token!r}")

    return json.loads(raw, object_pairs_hook=reject_duplicate, parse_constant=reject_constant)


def compute_screen_receipt_sha256(receipt: dict[str, Any]) -> str:
    """Compute a tamper-evident canonical digest binding ID lists and per-candidate classifications."""
    raw_cands = receipt.get("candidates")
    cand_rows = [
        {
            "candidate_id": c.get("candidate_id"),
            "brief_sha256": c.get("brief_sha256"),
            "classification": c.get("classification"),
        }
        for c in (raw_cands if isinstance(raw_cands, list) else [])
        if isinstance(c, dict)
    ]
    payload = {
        "schema": receipt.get("schema"),
        "screened_role": receipt.get("screened_role"),
        "qualification_status": receipt.get("qualification_status"),
        "corpus_complete": receipt.get("corpus_complete"),
        "corpus_fingerprint_sha256": receipt.get("corpus_fingerprint_sha256"),
        "candidates_manifest_sha256": receipt.get("candidates_manifest_sha256"),
        "missing_or_invalid_sources": receipt.get("missing_or_invalid_sources"),
        "unique_reference_briefs": receipt.get("unique_reference_briefs"),
        "thresholds": receipt.get("thresholds"),
        "summary_counts": receipt.get("summary_counts"),
        "primary_distinct_ids": receipt.get("primary_distinct_ids"),
        "separated_near_duplicate_ids": receipt.get("separated_near_duplicate_ids"),
        "excluded_duplicate_ids": receipt.get("excluded_duplicate_ids"),
        "candidate_classifications": cand_rows,
    }
    return canonical_json_sha256(payload)


def canonical_json_sha256(obj: Any) -> str:
    """Match training-public-fingerprints / reserved-public-hashes canonical JSON SHA-256."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(encoded)


def extract_user_text(row: Any) -> str:
    """Extract the public user prompt string from any supported PiGuard JSON/JSONL row."""
    if isinstance(row, str):
        return row
    if not isinstance(row, dict):
        return ""
    if isinstance(row.get("brief"), str) and row["brief"].strip():
        return row["brief"]
    if isinstance(row.get("body"), dict) and isinstance(row["body"].get("messages"), list):
        for msg in row["body"]["messages"]:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                return msg["content"]
    if isinstance(row.get("request"), dict) and isinstance(row["request"].get("prompt"), str):
        return row["request"]["prompt"]
    if isinstance(row.get("user_prompt"), str) and row["user_prompt"].strip():
        return row["user_prompt"]
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = [str(m["content"]) for m in prompt if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
        if parts:
            return "\n".join(parts)
    messages = row.get("messages")
    if isinstance(messages, list):
        parts = [str(m["content"]) for m in messages if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
        if parts:
            return "\n".join(parts)
    return ""


def extract_pinout_spec(row: Any, raw_text: str) -> dict[str, Any] | None:
    """Extract a pinout specification dict from either an explicit field or wire-format prompt."""
    if isinstance(row, dict) and isinstance(row.get("pinout_spec"), dict):
        return row["pinout_spec"]
    marker = "Pinout specification:\n"
    if marker in raw_text:
        tail = raw_text.split(marker, 1)[1].lstrip()
        if tail.startswith("{"):
            try:
                obj, _ = json.JSONDecoder().raw_decode(tail)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                return None
    return None


def extract_brief_body(text: str) -> str:
    """Strip shared Studio wire wrapper or boilerplate lines to isolate the task brief body."""
    if "Accepted user brief:\n" in text:
        body = text.split("Accepted user brief:\n", 1)[1]
        if "\n\nPinout specification:" in body:
            body = body.split("\n\nPinout specification:", 1)[0]
        return body.strip()
    lines: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("Call `read_pinout_spec` first"):
            continue
        s = re.sub(r"\s*\((?:train|test|val)\s+unit\s+\d+\)", "", s, flags=re.IGNORECASE)
        lines.append(s)
    return "\n".join(lines).strip()


def normalize_brief_text(text: str) -> str:
    """Canonical normalization: NFKC, casefold, unit formatting, punctuation/whitespace collapse."""
    s = unicodedata.normalize("NFKC", text).casefold()
    s = re.sub(r"\s*\((?:train|test|val)\s+unit\s+\d+\)", "", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:°\s*c|deg\s*c|degrees?\s*c(?:elsius)?)\b", r"\1 c", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:milliseconds?|msec|ms)\b", r"\1 ms", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:seconds?|sec|s)\b", r"\1 s", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:centimeters?|cm)\b", r"\1 cm", s)
    s = re.sub(r"[^a-z0-9.]+", " ", s)
    s = re.sub(r"\.(?!\d)", " ", s)
    return " ".join(s.split())


def canonical_tokens(norm_text: str) -> tuple[str, ...]:
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm_text)
    out: list[str] = []
    for word in raw:
        if word in STOP_WORDS:
            continue
        if word.isdigit() or re.fullmatch(r"\d+\.\d+", word):
            out.append(word)
            continue
        mapped = CANONICAL_TERMS.get(word, word)
        if mapped not in STOP_WORDS and len(mapped) > 1:
            out.append(mapped)
    return tuple(out)


def _char_5grams(norm_text: str) -> Counter[str]:
    if len(norm_text) < 5:
        return Counter([norm_text]) if norm_text else Counter()
    return Counter(norm_text[i : i + 5] for i in range(len(norm_text) - 4))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb)


@dataclass
class _BriefProfile:
    source_id: str
    category: str
    row_ref: str
    raw_sha256: str
    brief_sha256: str
    json_raw_sha256: str
    json_brief_sha256: str
    norm_sha256: str
    token_set: frozenset[str]
    token_counts: Counter[str]
    bigrams: frozenset[tuple[str, str]]
    char5: Counter[str]
    idf_vec: dict[str, float] | None = None
    idf_norm: float = 1.0


def _build_profile(source_id: str, category: str, row_ref: str, raw_text: str) -> _BriefProfile:
    raw_clean = raw_text.strip()
    body = extract_brief_body(raw_clean)
    norm = normalize_brief_text(body)
    toks = canonical_tokens(norm)
    return _BriefProfile(
        source_id=source_id,
        category=category,
        row_ref=row_ref,
        raw_sha256=_sha256_bytes(raw_clean.encode("utf-8")),
        brief_sha256=_sha256_bytes(body.encode("utf-8")),
        json_raw_sha256=canonical_json_sha256(raw_clean),
        json_brief_sha256=canonical_json_sha256(body),
        norm_sha256=_sha256_bytes(norm.encode("utf-8")),
        token_set=frozenset(toks),
        token_counts=Counter(toks),
        bigrams=frozenset(zip(toks, toks[1:])),
        char5=_char_5grams(norm),
    )


def _attach_idf(profile: _BriefProfile, idf: dict[str, float], default_idf: float) -> None:
    vec = {t: cnt * idf.get(t, default_idf) for t, cnt in profile.token_counts.items()}
    profile.idf_vec = vec
    profile.idf_norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0


def _load_rows_from_file(path: Path) -> list[tuple[str, str]]:
    if path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows = obj["cases"] if isinstance(obj, dict) and isinstance(obj.get("cases"), list) else obj
        if not isinstance(rows, list):
            raise ValueError(f"Unsupported JSON list layout in {path}")
        out: list[tuple[str, str]] = []
        for idx, row in enumerate(rows, 1):
            row_id = str(row.get("case") or row.get("id") or row.get("task_id") or idx) if isinstance(row, dict) else str(idx)
            txt = extract_user_text(row)
            if not txt.strip():
                raise ValueError(f"Unsupported or empty record at index {idx} in {path}")
            out.append((row_id, txt))
        return out
    out = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        row_id = str(row.get("id") or row.get("task_id") or row.get("group_id") or idx) if isinstance(row, dict) else str(idx)
        txt = extract_user_text(row)
        if not txt.strip():
            raise ValueError(f"Unsupported or empty record at line {idx} in {path}")
        out.append((row_id, txt))
    return out


def load_reference_corpus(
    artifacts_root: Path,
    *,
    sources: tuple[CorpusSourceSpec, ...] = DEFAULT_TEXT_SOURCES,
    verify_hash_inventories: bool = True,
) -> dict[str, Any]:
    """Load and integrity-check all required training/dev text corpora and exact-hash inventories."""
    coverage: list[dict[str, Any]] = []
    missing_or_invalid: list[str] = []

    # Optional pinned SHA-256 checks for integrity-locked historical inventories.
    expected_source_digests: dict[str, str] = {}
    if verify_hash_inventories:
        cov_rel = "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json"
        cov_path = artifacts_root / cov_rel
        if cov_path.is_file():
            cov_raw = cov_path.read_bytes()
            cov_sha = _sha256_bytes(cov_raw)
            try:
                cov_doc = _unique_json_loads(cov_raw)
            except (ValueError, UnicodeError):
                cov_doc = None
            sources_map = cov_doc.get("sources") if isinstance(cov_doc, dict) else None
            if not isinstance(sources_map, dict):
                coverage.append(
                    {
                        "source_id": "training_fingerprint_coverage_sidecar",
                        "category": "exact_hash_inventory",
                        "relative_path": cov_rel,
                        "required": True,
                        "status": "invalid_sidecar",
                        "sha256": cov_sha,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append("training_fingerprint_coverage_sidecar:invalid_sidecar")
            else:
                for meta in sources_map.values():
                    if not isinstance(meta, dict):
                        continue
                    rel = meta.get("source_relative_to_artifacts")
                    sha = meta.get("source_sha256")
                    if isinstance(rel, str) and isinstance(sha, str):
                        expected_source_digests[rel] = sha
        v2_reg_rel = "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/registration.json"
        if any(s.source_id == "controller_dev_v2" for s in sources):
            v2_reg_path = artifacts_root / v2_reg_rel
            if not v2_reg_path.is_file():
                coverage.append(
                    {
                        "source_id": "controller_dev_v2_registration",
                        "category": "exact_hash_inventory",
                        "relative_path": v2_reg_rel,
                        "required": True,
                        "status": "missing",
                        "sha256": None,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append("controller_dev_v2_registration:missing")
            else:
                v2_reg_raw = v2_reg_path.read_bytes()
                v2_reg_sha = _sha256_bytes(v2_reg_raw)
                if v2_reg_sha != EXPECTED_V2_REGISTRATION_SHA256:
                    coverage.append(
                        {
                            "source_id": "controller_dev_v2_registration",
                            "category": "exact_hash_inventory",
                            "relative_path": v2_reg_rel,
                            "required": True,
                            "status": "integrity_mismatch",
                            "sha256": v2_reg_sha,
                            "expected_sha256": EXPECTED_V2_REGISTRATION_SHA256,
                            "rows_extracted": 0,
                            "unique_normalized_added": 0,
                        }
                    )
                    missing_or_invalid.append("controller_dev_v2_registration:integrity_mismatch")
                else:
                    v2_reg = _unique_json_loads(v2_reg_raw)
                    pub_sha = (v2_reg.get("capture_files") or {}).get("public-requests.json")
                    if isinstance(pub_sha, str):
                        expected_source_digests[
                            "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/public-requests.json"
                        ] = pub_sha

    profiles_by_norm: dict[str, _BriefProfile] = {}
    exact_raw_map: dict[str, list[tuple[str, str, str]]] = {}
    exact_brief_map: dict[str, list[tuple[str, str, str]]] = {}
    norm_map: dict[str, list[tuple[str, str, str]]] = {}

    for spec in sources:
        path = artifacts_root / spec.relative_path
        if not path.is_file():
            coverage.append(
                {
                    "source_id": spec.source_id,
                    "category": spec.category,
                    "relative_path": spec.relative_path,
                    "required": spec.required,
                    "status": "missing",
                    "sha256": None,
                    "rows_extracted": 0,
                    "unique_normalized_added": 0,
                }
            )
            if spec.required:
                missing_or_invalid.append(f"{spec.source_id}:missing")
            continue

        digest = _sha256_file(path)
        expected_sha = expected_source_digests.get(spec.relative_path)
        if expected_sha is not None and digest != expected_sha:
            coverage.append(
                {
                    "source_id": spec.source_id,
                    "category": spec.category,
                    "relative_path": spec.relative_path,
                    "required": spec.required,
                    "status": "integrity_mismatch",
                    "sha256": digest,
                    "expected_sha256": expected_sha,
                    "rows_extracted": 0,
                    "unique_normalized_added": 0,
                }
            )
            if spec.required:
                missing_or_invalid.append(f"{spec.source_id}:integrity_mismatch")
            continue

        try:
            extracted = _load_rows_from_file(path)
        except (ValueError, json.JSONDecodeError) as exc:
            coverage.append(
                {
                    "source_id": spec.source_id,
                    "category": spec.category,
                    "relative_path": spec.relative_path,
                    "required": spec.required,
                    "status": "invalid_records",
                    "sha256": digest,
                    "error": str(exc),
                    "rows_extracted": 0,
                    "unique_normalized_added": 0,
                }
            )
            if spec.required:
                missing_or_invalid.append(f"{spec.source_id}:invalid_records")
            continue
        if not extracted:
            coverage.append(
                {
                    "source_id": spec.source_id,
                    "category": spec.category,
                    "relative_path": spec.relative_path,
                    "required": spec.required,
                    "status": "empty",
                    "sha256": digest,
                    "rows_extracted": 0,
                    "unique_normalized_added": 0,
                }
            )
            if spec.required:
                missing_or_invalid.append(f"{spec.source_id}:empty")
            continue

        added = 0
        for row_ref, raw_txt in extracted:
            prof = _build_profile(spec.source_id, spec.category, row_ref, raw_txt)
            ref_tuple = (spec.source_id, spec.category, row_ref)
            exact_raw_map.setdefault(prof.raw_sha256, []).append(ref_tuple)
            exact_brief_map.setdefault(prof.brief_sha256, []).append(ref_tuple)
            norm_map.setdefault(prof.norm_sha256, []).append(ref_tuple)
            if prof.norm_sha256 not in profiles_by_norm:
                profiles_by_norm[prof.norm_sha256] = prof
                added += 1

        coverage.append(
            {
                "source_id": spec.source_id,
                "category": spec.category,
                "relative_path": spec.relative_path,
                "required": spec.required,
                "status": "loaded",
                "sha256": digest,
                "rows_extracted": len(extracted),
                "unique_normalized_added": added,
            }
        )

    # Exact-hash-only inventories (historical training fingerprints + sealed/reserved R2 hashes).
    exact_hash_inventories: dict[str, dict[str, set[str]]] = {}
    if verify_hash_inventories:
        enforce_pinned_sidecars = sources == DEFAULT_TEXT_SOURCES
        inv_specs = (
            (
                "training_public_fingerprints",
                "colab-halo-expert-pilot/gemini-neon-consult/training-public-fingerprints.json",
                "colab-halo-expert-pilot/gemini-neon-consult/training-fingerprint-coverage.json",
                ("inventory_sha256",),
                EXPECTED_TRAINING_COVERAGE_SHA256,
            ),
            (
                "reserved_public_hashes",
                "colab-halo-expert-pilot/reserved-public-hashes.json",
                "colab-halo-expert-pilot/split-audit.json",
                ("followup_hash_comparison", "receipt_sha256"),
                EXPECTED_SPLIT_AUDIT_SHA256,
            ),
        )
        for inv_id, rel_path, receipt_rel, key_path, expected_sidecar_sha in inv_specs:
            inv_path = artifacts_root / rel_path
            rec_path = artifacts_root / receipt_rel
            if not inv_path.is_file() or not rec_path.is_file():
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "missing",
                        "sha256": None,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:missing")
                continue

            rec_raw = rec_path.read_bytes()
            rec_sha = _sha256_bytes(rec_raw)
            if enforce_pinned_sidecars and rec_sha != expected_sidecar_sha:
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "sidecar_integrity_mismatch",
                        "sha256": None,
                        "sidecar_sha256": rec_sha,
                        "expected_sidecar_sha256": expected_sidecar_sha,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:sidecar_integrity_mismatch")
                continue

            inv_raw = inv_path.read_bytes()
            digest = _sha256_bytes(inv_raw)
            try:
                rec_doc = _unique_json_loads(rec_raw)
                rec_obj: Any = rec_doc
                for key in key_path:
                    rec_obj = rec_obj[key]
            except (KeyError, TypeError, ValueError, UnicodeError):
                rec_obj = None
            if not isinstance(rec_obj, str) or not re.fullmatch(r"[0-9a-f]{64}", rec_obj):
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "invalid_inventory",
                        "sha256": digest,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:invalid_inventory")
                continue
            if digest != rec_obj:
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "integrity_mismatch",
                        "sha256": digest,
                        "expected_sha256": rec_obj,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:integrity_mismatch")
                continue
            try:
                inv_data = _unique_json_loads(inv_raw)
            except (ValueError, UnicodeError):
                inv_data = None
            if not isinstance(inv_data, dict):
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "invalid_inventory",
                        "sha256": digest,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:invalid_inventory")
                continue
            axes_parsed: dict[str, set[str]] = {}
            bad_hex = False
            for axis in ("public_task_sha256", "public_pinout_sha256", "context_sha256"):
                if axis not in inv_data or not isinstance(inv_data[axis], list):
                    bad_hex = True
                    break
                vals = inv_data[axis]
                if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in vals):
                    bad_hex = True
                    break
                parsed_set = set(vals)
                if len(parsed_set) != len(vals):
                    bad_hex = True
                    break
                axes_parsed[axis] = parsed_set
            if not bad_hex and inv_id == "training_public_fingerprints" and isinstance(rec_doc, dict) and isinstance(rec_doc.get("union_unique"), dict):
                uu = rec_doc["union_unique"]
                for axis in ("public_task_sha256", "public_pinout_sha256", "context_sha256"):
                    if type(uu.get(axis)) is not int or len(axes_parsed[axis]) != uu[axis]:
                        bad_hex = True
                        break
            if not bad_hex and inv_id == "reserved_public_hashes" and isinstance(rec_doc, dict) and type(rec_doc.get("frozen_evaluation_cases")) is int:
                n_cases = rec_doc["frozen_evaluation_cases"]
                if any(len(axes_parsed[axis]) != n_cases for axis in ("public_task_sha256", "public_pinout_sha256", "context_sha256")):
                    bad_hex = True
            if bad_hex:
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "invalid_inventory",
                        "sha256": digest,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:invalid_inventory")
                continue
            if not axes_parsed["public_task_sha256"]:
                coverage.append(
                    {
                        "source_id": inv_id,
                        "category": "exact_hash_inventory",
                        "relative_path": rel_path,
                        "required": True,
                        "status": "empty",
                        "sha256": digest,
                        "rows_extracted": 0,
                        "unique_normalized_added": 0,
                    }
                )
                missing_or_invalid.append(f"{inv_id}:empty")
                continue
            exact_hash_inventories[inv_id] = axes_parsed
            coverage.append(
                {
                    "source_id": inv_id,
                    "category": "exact_hash_inventory",
                    "relative_path": rel_path,
                    "required": True,
                    "status": "loaded",
                    "sha256": digest,
                    "rows_extracted": len(axes_parsed["public_task_sha256"]),
                    "unique_normalized_added": 0,
                }
            )

    # Compute IDF weights over all unique normalized reference briefs.
    profiles = list(profiles_by_norm.values())
    df: Counter[str] = Counter()
    for prof in profiles:
        for tok in prof.token_set:
            df[tok] += 1
    n_docs = len(profiles)
    default_idf = math.log(n_docs + 1) + 1.0
    idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
    for prof in profiles:
        _attach_idf(prof, idf, default_idf)

    corpus_fingerprint = canonical_json_sha256(coverage)
    return {
        "complete": len(missing_or_invalid) == 0 and n_docs > 0,
        "missing_or_invalid_sources": missing_or_invalid,
        "coverage": coverage,
        "corpus_fingerprint_sha256": corpus_fingerprint,
        "unique_reference_briefs": n_docs,
        "profiles": profiles,
        "idf": idf,
        "default_idf": default_idf,
        "exact_raw_map": exact_raw_map,
        "exact_brief_map": exact_brief_map,
        "norm_map": norm_map,
        "exact_hash_inventories": exact_hash_inventories,
    }


def _score_profiles(cand: _BriefProfile, ref: _BriefProfile) -> dict[str, Any]:
    inter = len(cand.token_set & ref.token_set)
    union = len(cand.token_set | ref.token_set)
    tok_j = inter / union if union else 0.0
    min_len = min(len(cand.token_set), len(ref.token_set))
    tok_c = inter / min_len if min_len >= int(THRESHOLDS["containment_min_tokens"]) else 0.0

    bi_union = len(cand.bigrams | ref.bigrams)
    bi_j = len(cand.bigrams & ref.bigrams) / bi_union if bi_union else 0.0

    assert cand.idf_vec is not None and ref.idf_vec is not None
    if inter == 0:
        idf_cos = 0.0
    else:
        dot = sum(v * ref.idf_vec[k] for k, v in cand.idf_vec.items() if k in ref.idf_vec)
        idf_cos = dot / (cand.idf_norm * ref.idf_norm)

    # Compute char 5-gram cosine whenever any lexical overlap exists or for short strings.
    c5 = _cosine_counter(cand.char5, ref.char5) if (inter > 0 or min_len < 6) else 0.0

    triggered: list[str] = []
    if idf_cos >= float(THRESHOLDS["idf_cosine"]):
        triggered.append("idf_cosine")
    if tok_j >= float(THRESHOLDS["token_jaccard"]):
        triggered.append("token_jaccard")
    if tok_c >= float(THRESHOLDS["token_containment"]):
        triggered.append("token_containment")
    if bi_j >= float(THRESHOLDS["bigram_jaccard"]):
        triggered.append("bigram_jaccard")
    if c5 >= float(THRESHOLDS["char5_cosine"]):
        triggered.append("char5_cosine")

    return {
        "idf_cosine": round(idf_cos, 6),
        "token_jaccard": round(tok_j, 6),
        "token_containment": round(tok_c, 6),
        "bigram_jaccard": round(bi_j, 6),
        "char5_cosine": round(c5, 6),
        "near_duplicate": bool(triggered),
        "triggered_rules": triggered,
    }


def _validate_candidate_list(candidates: Any) -> list[dict[str, Any]]:
    if not isinstance(candidates, list):
        raise ValueError("Candidates input must be a JSON list")
    for idx, item in enumerate(candidates, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported non-object candidate entry at index {idx}")
    return candidates


def screen_candidates(
    candidates: list[dict[str, Any]],
    corpus: dict[str, Any],
    *,
    screen_intra_batch: bool = True,
) -> dict[str, Any]:
    """Classify each candidate brief and compute the Clause-5 qualification status."""
    candidates = _validate_candidate_list(candidates)
    idf = corpus["idf"]
    default_idf = float(corpus.get("default_idf", math.log(max(len(corpus["profiles"]), 1) + 1) + 1.0))
    cand_profiles: list[tuple[str, _BriefProfile, dict[str, Any] | None]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(candidates, 1):
        cid = str(item.get("id") or item.get("case") or f"candidate_{idx:03d}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate id: {cid!r}")
        seen_ids.add(cid)
        raw_txt = extract_user_text(item)
        if not raw_txt.strip():
            raise ValueError(f"Candidate {cid!r} has empty brief text")
        prof = _build_profile("candidate_batch", "candidate", cid, raw_txt)
        if not prof.token_set:
            raise ValueError(f"Candidate {cid!r} has no scorable lexical content after normalization")
        _attach_idf(prof, idf, default_idf)
        pinout = extract_pinout_spec(item, raw_txt)
        cand_profiles.append((cid, prof, pinout))

    results: list[dict[str, Any]] = []
    counts = {
        "exact_duplicate": 0,
        "normalized_duplicate": 0,
        "near_duplicate_paraphrase": 0,
        "distinct": 0,
    }

    for i, (cid, prof, pinout) in enumerate(cand_profiles):
        exact_hits: list[dict[str, str]] = []
        norm_hits: list[dict[str, str]] = []

        # 1. Exact matches against text corpora.
        for src_id, cat, row_ref in corpus["exact_raw_map"].get(prof.raw_sha256, []):
            exact_hits.append({"source_id": src_id, "category": cat, "row_ref": row_ref, "axis": "raw_text_sha256"})
        for src_id, cat, row_ref in corpus["exact_brief_map"].get(prof.brief_sha256, []):
            exact_hits.append({"source_id": src_id, "category": cat, "row_ref": row_ref, "axis": "brief_body_sha256"})

        # 2. Exact matches against sealed/reserved hash inventories (one-way SHA-256 only).
        pinout_sha = canonical_json_sha256(pinout) if pinout is not None else None
        for inv_id, axes in corpus["exact_hash_inventories"].items():
            if prof.json_raw_sha256 in axes["public_task_sha256"] or prof.json_brief_sha256 in axes["public_task_sha256"]:
                exact_hits.append({"source_id": inv_id, "category": "exact_hash_inventory", "row_ref": "hash_set", "axis": "public_task_sha256"})
            if pinout_sha is not None and pinout_sha in axes["public_pinout_sha256"]:
                exact_hits.append({"source_id": inv_id, "category": "exact_hash_inventory", "row_ref": "hash_set", "axis": "public_pinout_sha256"})

        # 3. Normalized matches against text corpora.
        for src_id, cat, row_ref in corpus["norm_map"].get(prof.norm_sha256, []):
            norm_hits.append({"source_id": src_id, "category": cat, "row_ref": row_ref, "axis": "normalized_brief_sha256"})

        # 4. Intra-batch duplicate / near-duplicate checks against other candidates in the same batch.
        intra_refs: list[_BriefProfile] = []
        if screen_intra_batch:
            for j, (other_id, other_prof, _other_pin) in enumerate(cand_profiles):
                if i == j:
                    continue
                if prof.raw_sha256 == other_prof.raw_sha256 or prof.brief_sha256 == other_prof.brief_sha256:
                    exact_hits.append({"source_id": "intra_batch", "category": "candidate", "row_ref": other_id, "axis": "intra_batch_exact"})
                elif prof.norm_sha256 == other_prof.norm_sha256:
                    norm_hits.append({"source_id": "intra_batch", "category": "candidate", "row_ref": other_id, "axis": "intra_batch_normalized"})
                else:
                    intra_refs.append(other_prof)

        # 5. Near-duplicate / paraphrase lexical+canonical scan across all unique reference briefs (+ intra-batch).
        scored: list[dict[str, Any]] = []
        for ref in [*corpus["profiles"], *intra_refs]:
            metrics = _score_profiles(prof, ref)
            rank_score = max(
                metrics["idf_cosine"],
                metrics["token_jaccard"],
                metrics["char5_cosine"],
                metrics["bigram_jaccard"],
                0.75 * metrics["token_containment"],
            )
            if metrics["near_duplicate"] or rank_score > 0.0:
                scored.append(
                    {
                        "source_id": ref.source_id,
                        "category": ref.category,
                        "row_ref": ref.row_ref,
                        "source_brief_sha256": ref.brief_sha256,
                        **metrics,
                        "_rank": rank_score,
                    }
                )
        scored.sort(key=lambda r: (r["near_duplicate"], r["_rank"]), reverse=True)
        top_neighbors = [{k: v for k, v in row.items() if k != "_rank"} for row in scored[:3]]
        near_hits = [{k: v for k, v in row.items() if k != "_rank"} for row in scored if row["near_duplicate"]][:5]

        if exact_hits:
            classification = "exact_duplicate"
        elif norm_hits:
            classification = "normalized_duplicate"
        elif near_hits:
            classification = "near_duplicate_paraphrase"
        else:
            classification = "distinct"
        counts[classification] += 1

        results.append(
            {
                "candidate_id": cid,
                "classification": classification,
                "raw_sha256": prof.raw_sha256,
                "brief_sha256": prof.brief_sha256,
                "normalized_sha256": prof.norm_sha256,
                "exact_matches": exact_hits[:5],
                "normalized_matches": norm_hits[:5],
                "near_duplicate_matches": near_hits,
                "nearest_neighbors": top_neighbors,
            }
        )

    corpus_complete = bool(corpus["complete"]) and int(corpus.get("unique_reference_briefs", 0)) > 0
    if not corpus_complete:
        status = "held_incomplete_corpus"
        primary_ids: list[str] = []
        separated_ids: list[str] = []
        excluded_ids: list[str] = []
    elif not results:
        status = "held_empty_candidates"
        primary_ids = []
        separated_ids = []
        excluded_ids = []
    else:
        excluded_ids = [r["candidate_id"] for r in results if r["classification"] in ("exact_duplicate", "normalized_duplicate")]
        separated_ids = [r["candidate_id"] for r in results if r["classification"] == "near_duplicate_paraphrase"]
        primary_ids = [r["candidate_id"] for r in results if r["classification"] == "distinct"]
        if excluded_ids:
            status = "held_duplicate_detected"
        elif separated_ids:
            status = "qualified_with_near_duplicates_separated"
        else:
            status = "qualified_all_distinct"

    candidates_fp = canonical_json_sha256([{"candidate_id": r["candidate_id"], "brief_sha256": r["brief_sha256"]} for r in results])
    receipt = {
        "schema": SCREEN_SCHEMA,
        "screened_role": "controller",
        "qualification_status": status,
        "corpus_complete": corpus_complete,
        "corpus_fingerprint_sha256": corpus.get("corpus_fingerprint_sha256") or canonical_json_sha256(corpus["coverage"]),
        "candidates_manifest_sha256": candidates_fp,
        "missing_or_invalid_sources": list(corpus["missing_or_invalid_sources"]),
        "unique_reference_briefs": corpus["unique_reference_briefs"],
        "thresholds": dict(THRESHOLDS),
        "summary_counts": counts,
        "primary_distinct_ids": primary_ids,
        "separated_near_duplicate_ids": separated_ids,
        "excluded_duplicate_ids": excluded_ids,
        "corpus_coverage": corpus["coverage"],
        "scope_limits": [
            "Controller-scoped corpus (26 text sources + 2 one-way SHA-256 inventories); does NOT include Architect training splits or private architect-development/CASE-MANIFEST.json.",
            "score_confirmation_panel holds role='architect' fail-closed until dedicated Architect corpus and hash-inventory coverage is verified.",
            "Does not inspect inaccessible upstream pretraining of openai/gpt-oss-20b.",
            "Sealed reserved-public-hashes.json checks exact SHA-256 only (preserves blind custody of sealed R2 prompts).",
            "Lexical and canonical-synonym screening complements but does not replace independent behavioral-intent review for zero-lexical-overlap equivalences.",
        ],
        "candidates": results,
    }
    receipt["screen_receipt_sha256"] = compute_screen_receipt_sha256(receipt)
    return receipt


def build_calibration_controls(artifacts_root: Path) -> list[dict[str, Any]]:
    """Construct labeled authored controls (NOT confirmation briefs) from frozen V2 briefs + distinct controls."""
    v2_path = (
        artifacts_root
        / "colab-halo-expert-pilot/strategy-review/controller-development/current-product-v2/frozen-panel/public-requests.json"
    )
    v2_rows = json.loads(v2_path.read_text(encoding="utf-8"))
    by_case = {row["case"]: extract_brief_body(extract_user_text(row)) for row in v2_rows}
    return [
        {
            "id": "ctrl_exact_reading_lamp",
            "expected": "exact_duplicate",
            "brief": by_case["custom_dev_reading_lamp"],
        },
        {
            "id": "ctrl_normalized_warm_shelf",
            "expected": "normalized_duplicate",
            "brief": (
                "SOUND THE PROPAGATION-SHELF BUZZER when the air temperature is above 35°C! "
                "Silence it once the shelf cools, and keep it quiet at the end. "
                "Take regular sensor readings without overrunning the DHT timing limit."
            ),
        },
        {
            "id": "ctrl_light_paraphrase_warm_shelf",
            "expected": "near_duplicate_paraphrase",
            "brief": (
                "Activate the propagation shelf buzzer whenever air temperature exceeds 35 C. "
                "Mute it once the shelf cools, and keep it silent at exit. "
                "Sample the sensor regularly without violating the DHT polling limit."
            ),
        },
        {
            "id": "ctrl_moderate_paraphrase_afterglow",
            "expected": "near_duplicate_paraphrase",
            "brief": (
                "Illuminate the warehouse indicator whenever motion appears and hold it on for 0.36 s "
                "past the latest movement detection, turning off afterward until activity returns. "
                "Finish with the LED dark."
            ),
        },
        {
            "id": "ctrl_heavy_paraphrase_reading_lamp",
            "expected": "near_duplicate_paraphrase",
            "brief": (
                "Keep the workbench lamp illuminated strictly while the pedal stays depressed "
                "across multiple activations, and extinguish it upon shutdown."
            ),
        },
        {
            "id": "ctrl_embedded_drawer_chime",
            "expected": "near_duplicate_paraphrase",
            "brief": (
                "For this tabletop workshop experiment with extra documentation notes: "
                "the craft drawer gives a proximity chime whenever a hand is closer than 20 cm. "
                "Keep the chime off when the space is clear, and after the program exits. "
                "Include clean formatting."
            ),
        },
        {
            "id": "ctrl_distinct_same_peripheral_led_btn",
            "expected": "distinct",
            "brief": (
                "Measure the gap between two consecutive button releases and blink the status LED "
                "three fast pulses only when the gap exceeds 1.5 seconds, ignoring brief chatter."
            ),
        },
        {
            "id": "ctrl_distinct_same_peripheral_dht_buzz",
            "expected": "distinct",
            "brief": (
                "Track relative humidity rise rate on the curing rack and emit a single short warning beep "
                "only when humidity jumps by 8 percent within two consecutive valid reads."
            ),
        },
        {
            "id": "ctrl_distinct_novel_shock_crate",
            "expected": "distinct",
            "brief": (
                "Monitor a two-axis accelerometer on a shipping crate and log a single latch flag "
                "if three abrupt shock spikes occur inside one second without any tilt drift."
            ),
        },
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True, help="Path to workspace halo/artifacts directory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidates", type=Path, help="JSON or JSONL file of candidate confirmation briefs.")
    group.add_argument(
        "--run-calibration-controls",
        action="store_true",
        help="Run authored exact/normalized/paraphrase/distinct calibration controls (not confirmation briefs).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON screen report.")
    args = parser.parse_args(argv)

    corpus = load_reference_corpus(args.artifacts_root)
    if args.run_calibration_controls:
        if not corpus["complete"]:
            report = screen_candidates([], corpus)
        else:
            controls = build_calibration_controls(args.artifacts_root)
            report = screen_candidates(controls, corpus, screen_intra_batch=False)
            expected_by_id = {c["id"]: c["expected"] for c in controls}
            report["calibration_control_check"] = {
                "all_matched": all(r["classification"] == expected_by_id[r["candidate_id"]] for r in report["candidates"]),
                "per_control": [
                    {
                        "id": r["candidate_id"],
                        "expected": expected_by_id[r["candidate_id"]],
                        "observed": r["classification"],
                        "matched": r["classification"] == expected_by_id[r["candidate_id"]],
                    }
                    for r in report["candidates"]
                ],
            }
    else:
        if args.candidates.suffix == ".json":
            raw = json.loads(args.candidates.read_text(encoding="utf-8"))
            cand_list = raw["cases"] if isinstance(raw, dict) and isinstance(raw.get("cases"), list) else raw
        else:
            raw_txt = args.candidates.read_text(encoding="utf-8")
            cand_list = []
            for idx, ln in enumerate(raw_txt.splitlines(), 1):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if not isinstance(obj, dict):
                    raise ValueError(f"Unsupported non-object JSONL candidate at line {idx}")
                cand_list.append(obj)
        report = screen_candidates(cand_list, corpus)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "qualification_status": report["qualification_status"],
        "corpus_complete": report["corpus_complete"],
        "missing_or_invalid_sources": report["missing_or_invalid_sources"],
        "unique_reference_briefs": report["unique_reference_briefs"],
        "summary_counts": report["summary_counts"],
        **({"calibration_control_check": report["calibration_control_check"]} if "calibration_control_check" in report else {}),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
