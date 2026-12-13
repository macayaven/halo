"""Pure-stdlib parallel evaluator for general capability regression (HumanEval, MBPP, GSM8K)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from piguard.bench._isolation import (
    IsolationUnavailable,
    WorkerFailed,
    WorkerTimeout,
    resolve_sandbox,
    run_python_script,
)

_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*)$", re.DOTALL)
_HASH_ANSWER_RE = re.compile(r"####\s*\$?\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")
_BOXED_ANSWER_RE = re.compile(r"\\boxed\{\s*\$?\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\}")
_NUMBER_TOKEN_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

_GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, precise software and reasoning assistant. Follow formatting instructions carefully."
)

RECEIPT_SCHEMA = "piguard-general-item-receipts-v1"
NORMALIZED_STATUSES = (
    "passed",
    "failed",
    "truncated_length",
    "empty_response",
    "transport_error",
    "execution_unavailable",
)
CONTENT_SOURCES = ("content", "reasoning_fallback", "reasoning_only", "tool_calls", "none")
_KNOWN_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "function_call", "content_filter"})
_LAST_CALL_META = threading.local()


def _normalize_finish_reason(raw: Any) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return None
    return cleaned if cleaned in _KNOWN_FINISH_REASONS else "other"


def _sanitize_model_id(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 256 or "://" in cleaned or "\n" in cleaned or "\r" in cleaned:
        return None
    return cleaned


def _reset_http_meta() -> None:
    _LAST_CALL_META.http = None


def _read_http_meta() -> dict[str, Any]:
    meta = getattr(_LAST_CALL_META, "http", None)
    return dict(meta) if isinstance(meta, dict) else {"finish_reason": None, "served_model": None}


def _reset_text_meta() -> None:
    _LAST_CALL_META.text = None


def _read_text_meta() -> dict[str, Any]:
    meta = getattr(_LAST_CALL_META, "text", None)
    if isinstance(meta, dict):
        return dict(meta)
    return {"finish_reason": None, "served_model": None, "content_source": None}


def _is_transport_error(error: str | None) -> bool:
    if not error:
        return False
    return (
        error.startswith("http_")
        or error.startswith("request_error:")
        or error in {"empty_choices", "unknown_request_error"}
    )


def _normalize_item_status(passed: bool, error: str | None, finish_reason: str | None) -> str:
    if error == "execution_unavailable":
        return "execution_unavailable"
    if _is_transport_error(error):
        return "transport_error"
    if passed and error is None:
        return "passed"
    if finish_reason == "length" or error == "length_truncated":
        return "truncated_length"
    if error == "empty_response":
        return "empty_response"
    return "failed"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as fh:
        tmp_path = Path(fh.name)
        try:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    os.replace(tmp_path, path)


def _normalize_number(raw: str) -> str | None:
    """Normalize numeric string by removing commas, trailing decimal zeros, and -0."""
    cleaned = raw.strip().replace(",", "").lstrip("$")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return None
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    if cleaned in {"-0", ""}:
        return "0"
    return cleaned


_MMLU_ANSWER_RE = re.compile(r"(?i)Answer\s*:\s*\(?([A-D])\)?\b")
_MMLU_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}")
_MMLU_STANDALONE_RE = re.compile(r"\b([A-D])\b")


def _extract_mmlu_answer(text: str) -> str | None:
    """Extract MMLU multiple-choice answer letter A-D."""
    if not text:
        return None
    for pattern in (_MMLU_ANSWER_RE, _MMLU_BOXED_RE, _MMLU_STANDALONE_RE):
        matches = pattern.findall(text)
        if matches:
            return str(matches[-1]).upper()
    return None


def _check_ifeval_instruction(text: str, inst_id: str, kwargs: dict[str, Any]) -> bool:
    """Verify one deterministic IFEval instruction constraint in pure stdlib Python."""
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "change_case:english_lowercase":
        return not any(ch.isupper() for ch in text)
    if inst_id == "change_case:english_uppercase":
        return not any(ch.islower() for ch in text)
    if inst_id == "keywords:existence":
        low = text.lower()
        return all(str(kw).lower() in low for kw in (kwargs.get("keywords") or []))
    if inst_id == "keywords:forbidden_words":
        return all(
            re.search(rf"(?i)\b{re.escape(str(w))}\b", text) is None for w in (kwargs.get("forbidden_words") or [])
        )
    if inst_id == "keywords:frequency":
        kw = str(kwargs["keyword"])
        freq = int(kwargs["frequency"])
        cnt = len(re.findall(rf"(?i)\b{re.escape(kw)}\b", text))
        return cnt < freq if kwargs.get("relation") == "less than" else cnt >= freq
    if inst_id == "keywords:letter_frequency":
        letter = str(kwargs["letter"]).lower()
        freq = int(kwargs["let_frequency"])
        cnt = text.lower().count(letter)
        return cnt < freq if kwargs.get("let_relation") == "less than" else cnt >= freq
    if inst_id == "length_constraints:number_words":
        cnt = len(re.findall(r"\w+", text))
        nw = int(kwargs["num_words"])
        return cnt < nw if kwargs.get("relation") == "less than" else cnt >= nw
    if inst_id == "length_constraints:number_paragraphs":
        paragraphs = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text) if p.strip()]
        return len(paragraphs) == int(kwargs["num_paragraphs"])
    if inst_id == "detectable_format:json_format":
        cleaned = text.strip()
        m = _FENCED_BLOCK_RE.search(cleaned)
        if m:
            cleaned = m.group(1).strip()
        try:
            json.loads(cleaned)
            return True
        except (ValueError, TypeError):
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*(?!\*)|-(?!-))\s+\S", text)
        return len(bullets) == int(kwargs["num_bullets"])
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:number_highlighted_sections":
        single = re.findall(r"(?:^|[^*])\*([^*\n]+)\*(?:[^*]|$)", text)
        double = re.findall(r"\*\*([^*\n]+)\*\*", text)
        return (len(single) + len(double)) >= int(kwargs["num_highlights"])
    if inst_id == "startend:end_checker":
        phrase = str(kwargs["end_phrase"]).strip().lower()
        return text.strip().rstrip("\"' ").lower().endswith(phrase)
    if inst_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:repeat_prompt":
        target = str(kwargs["prompt_to_repeat"]).strip().lower()
        return text.strip().lower().startswith(target)
    raise ValueError(f"Unsupported IFEval instruction: {inst_id}")


def _extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric GSM8K answer from ####, \\boxed{}, or final numeric fallback."""
    if not text:
        return None
    hash_matches = _HASH_ANSWER_RE.findall(text)
    if hash_matches:
        return _normalize_number(hash_matches[-1])
    boxed_matches = _BOXED_ANSWER_RE.findall(text)
    if boxed_matches:
        return _normalize_number(boxed_matches[-1])
    tokens = _NUMBER_TOKEN_RE.findall(text)
    if tokens:
        return _normalize_number(tokens[-1])
    return None


def _extract_python_code(text: str, prompt_prefix: str = "", entry_point: str = "") -> str:
    """Extract Python code from markdown fences and assemble runnable code with optional HumanEval prefix."""
    raw = (text or "").strip()
    blocks = [b.strip("\r\n") for b in _FENCED_BLOCK_RE.findall(raw) if b.strip()]
    if blocks:
        selected = blocks[-1]
        if entry_point:
            ep_pat = re.compile(rf"(?m)\bdef\s+{re.escape(entry_point)}\s*\(")
            matching = [b for b in blocks if ep_pat.search(b)]
            if matching:
                selected = matching[-1]
    else:
        unclosed = _UNCLOSED_FENCE_RE.search(raw)
        selected = unclosed.group(1).strip("\r\n") if unclosed else raw

    if not prompt_prefix:
        return selected.strip()

    if entry_point:
        ep_def_re = re.compile(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(")
        if ep_def_re.search(selected):
            m = ep_def_re.search(prompt_prefix)
            preamble = prompt_prefix[: m.start()].rstrip() if m else ""
            return f"{preamble}\n\n{selected}".strip() if preamble else selected.strip()
    elif re.search(r"(?m)^def\s+\w+\s*\(", selected):
        return selected.strip()

    body_lines = selected.splitlines()
    first_nonempty = next((ln for ln in body_lines if ln.strip()), "")
    if first_nonempty and not first_nonempty[0].isspace():
        body_lines = [("    " + ln if ln.strip() else "") for ln in body_lines]
    assembled_body = "\n".join(body_lines).rstrip()
    return f"{prompt_prefix.rstrip()}\n{assembled_body}\n"


def require_coding_sandbox(rows: list[dict[str, Any]]) -> None:
    """Stop a data-generation batch before inference if its MBPP rows cannot be graded."""
    if any(row.get("kind") == "mbpp" for row in rows):
        resolve_sandbox()


def _run_python_test(
    script: str,
    timeout_s: float = 5.0,
    *,
    raise_on_unavailable: bool = False,
) -> tuple[bool, str]:
    """Execute a test script in the same disposable runtime used for controller submissions."""
    try:
        run_python_script(script, timeout_s)
    except IsolationUnavailable as exc:
        if raise_on_unavailable:
            raise
        return False, f"execution_unavailable: {exc}"
    except WorkerTimeout:
        return False, f"timeout after {timeout_s:.1f}s"
    except WorkerFailed as exc:
        return False, str(exc)
    return True, ""


def _coding_test_result(
    task_id: str,
    script: str,
    timeout_s: float,
    *,
    finish_reason: str | None = None,
    served_model: str | None = None,
    content_source: str | None = None,
) -> dict[str, Any]:
    passed, detail = _run_python_test(script, timeout_s=timeout_s)
    error = "execution_unavailable" if detail.startswith("execution_unavailable:") else None
    return {
        "id": task_id,
        "passed": passed,
        "error": error,
        "detail": detail,
        "finish_reason": finish_reason,
        "served_model": served_model,
        "content_source": content_source,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _post_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float,
    stop_token_ids: list[int] | None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call OpenAI-compatible /chat/completions and return (message_dict, error_or_none)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: str | None = None
    _reset_http_meta()
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in {"127.0.0.1", "localhost", "::1"}
        else None
    )
    for attempt in range(3):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            resp_cm = opener.open(req, timeout=timeout_s) if opener is not None else urllib.request.urlopen(req, timeout=timeout_s)
            with resp_cm as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                _LAST_CALL_META.http = {
                    "finish_reason": None,
                    "served_model": _sanitize_model_id(data.get("model")),
                }
                return None, "empty_choices"
            first_choice = choices[0] or {}
            _LAST_CALL_META.http = {
                "finish_reason": _normalize_finish_reason(first_choice.get("finish_reason")),
                "served_model": _sanitize_model_id(data.get("model")),
            }
            return (first_choice.get("message") or {}), None
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                detail = exc.read().decode("utf-8", errors="replace")[:240]
                return None, f"http_{exc.code}: {detail}"
            last_err = f"request_error: {exc}"[:240]
            time.sleep(2.0 * (attempt + 1))
    return None, last_err or "unknown_request_error"


def _chat_completion_text(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float,
    stop_token_ids: list[int] | None,
    *,
    allow_reasoning_fallback: bool = True,
) -> tuple[str, str | None]:
    """Call OpenAI-compatible /chat/completions without tools and return (text, error_or_none)."""
    _reset_http_meta()
    _reset_text_meta()
    msg, err = _post_chat_completion(
        base_url, api_key, model, user_prompt, temperature, seed, max_tokens, timeout_s, stop_token_ids
    )
    http_meta = _read_http_meta()
    if err is not None or msg is None:
        _LAST_CALL_META.text = {**http_meta, "content_source": "none"}
        return "", err or "empty_choices"
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        _LAST_CALL_META.text = {**http_meta, "content_source": "content"}
        return content, None
    reasoning = msg.get("reasoning_content")
    if not (isinstance(reasoning, str) and reasoning.strip()):
        reasoning = msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        if allow_reasoning_fallback:
            _LAST_CALL_META.text = {**http_meta, "content_source": "reasoning_fallback"}
            return reasoning, None
        _LAST_CALL_META.text = {**http_meta, "content_source": "reasoning_only"}
        return "", "length_truncated" if http_meta["finish_reason"] == "length" else "empty_response"
    _LAST_CALL_META.text = {**http_meta, "content_source": "none"}
    return "", "length_truncated" if http_meta["finish_reason"] == "length" else "empty_response"


def _request_text_with_meta(
    cfg: argparse.Namespace,
    user_prompt: str,
    stop_ids: list[int] | None,
) -> tuple[str, str | None, dict[str, Any]]:
    _reset_text_meta()
    allow_fallback = bool(getattr(cfg, "allow_reasoning_fallback", True))
    if allow_fallback:
        text, err = _chat_completion_text(
            cfg.base_url,
            cfg.api_key,
            cfg.model,
            user_prompt,
            cfg.temperature,
            cfg.seed,
            cfg.max_tokens,
            cfg.request_timeout_s,
            stop_ids,
        )
    else:
        text, err = _chat_completion_text(
            cfg.base_url,
            cfg.api_key,
            cfg.model,
            user_prompt,
            cfg.temperature,
            cfg.seed,
            cfg.max_tokens,
            cfg.request_timeout_s,
            stop_ids,
            allow_reasoning_fallback=False,
        )
    meta = _read_text_meta()
    if meta["content_source"] is None:
        meta["content_source"] = "content" if err is None and text.strip() else "none"
    return text, err, meta


def _eval_humaneval_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    task_id = str(row["task_id"])
    entry_point = str(row["entry_point"])
    prompt = str(row["prompt"])
    user_prompt = (
        f"Complete the following Python function cleanly inside a ```python code block containing the full "
        f"`def {entry_point}` definition.\n\n```python\n{prompt}```"
    )
    text, err, meta = _request_text_with_meta(cfg, user_prompt, stop_ids)
    if err is not None:
        return {"id": task_id, "passed": False, "error": err, "detail": err, **meta}

    code = _extract_python_code(text, prompt_prefix=prompt, entry_point=entry_point)
    script = f"{code}\n\n{row['test']}\n\ncheck({entry_point})\n"
    return _coding_test_result(task_id, script, cfg.test_timeout_s, **meta)


def _eval_mbpp_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    task_id = str(row["task_id"])
    imports_block = "\n".join(row.get("test_imports") or [])
    tests_block = "\n".join(row.get("test_list") or [])
    user_prompt = (
        "Write a Python solution in a single ```python code block that passes all of the following assertions.\n\n"
        f"Task:\n{row['prompt']}\n\nTests:\n```python\n"
        f"{(imports_block + chr(10)) if imports_block else ''}{tests_block}\n```"
    )
    text, err, meta = _request_text_with_meta(cfg, user_prompt, stop_ids)
    if err is not None:
        return {"id": task_id, "passed": False, "error": err, "detail": err, **meta}

    code = _extract_python_code(text)
    script = f"{code}\n\n{imports_block}\n{tests_block}\n"
    return _coding_test_result(task_id, script, cfg.test_timeout_s, **meta)


def _eval_gsm8k_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    idx = str(row["idx"])
    gold = _normalize_number(str(row["gold"])) or str(row["gold"])
    user_prompt = (
        "Solve the following math problem step by step. End your final response with "
        "`#### <number>` containing only the final numeric answer.\n\n"
        f"{row['question']}"
    )
    text, err, meta = _request_text_with_meta(cfg, user_prompt, stop_ids)
    if err is not None:
        return {"id": idx, "passed": False, "error": err, "detail": err, **meta}

    pred = _extract_gsm8k_answer(text)
    passed = pred is not None and pred == gold
    detail = "" if passed else f"pred={pred!r} gold={gold!r}"
    return {"id": idx, "passed": passed, "error": None, "detail": detail, **meta}


def _eval_mmlu_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    rid = str(row["id"])
    gold = str(row["gold_letter"]).strip().upper()
    choices_txt = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(row["choices"]))
    user_prompt = (
        f"Answer the following multiple-choice question ({row.get('subject', 'general')}). "
        "Reason briefly, then end with `Answer: X` where X is A, B, C, or D.\n\n"
        f"{row['question']}\n\n{choices_txt}"
    )
    text, err, meta = _request_text_with_meta(cfg, user_prompt, stop_ids)
    if err is not None:
        return {"id": rid, "passed": False, "error": err, "detail": err, **meta}
    pred = _extract_mmlu_answer(text)
    passed = pred == gold
    return {"id": rid, "passed": passed, "error": None, "detail": "" if passed else f"pred={pred!r} gold={gold!r}", **meta}


def _eval_ifeval_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    key = str(row["key"])
    text, err, meta = _request_text_with_meta(cfg, str(row["prompt"]), stop_ids)
    if err is not None:
        return {"id": key, "passed": False, "error": err, "detail": err, **meta}

    failed_ids = [
        iid
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"], strict=True)
        if not _check_ifeval_instruction(text, iid, kw)
    ]
    passed = len(failed_ids) == 0
    return {"id": key, "passed": passed, "error": None, "detail": "" if passed else f"failed={failed_ids}", **meta}


def _args_match(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for k, exp_v in expected.items():
        if k not in actual:
            return False
        act_v = actual[k]
        if isinstance(exp_v, bool):
            if not isinstance(act_v, bool) or act_v is not exp_v:
                return False
        elif isinstance(exp_v, (int, float)):
            try:
                if abs(float(act_v) - float(exp_v)) > 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        elif str(act_v).strip().lower() != str(exp_v).strip().lower():
            return False
    return True


def _eval_tool_use_row(row: dict[str, Any], cfg: argparse.Namespace, stop_ids: list[int] | None) -> dict[str, Any]:
    rid = str(row["id"])
    _reset_http_meta()
    msg, err = _post_chat_completion(
        cfg.base_url,
        cfg.api_key,
        cfg.model,
        str(row["prompt"]),
        cfg.temperature,
        cfg.seed,
        cfg.max_tokens,
        cfg.request_timeout_s,
        stop_ids,
        tools=row["tools"],
    )
    http_meta = _read_http_meta()
    if err is not None or msg is None:
        return {
            "id": rid,
            "passed": False,
            "error": err or "empty_choices",
            "detail": err or "empty_choices",
            **http_meta,
            "content_source": "none",
        }

    tool_calls = msg.get("tool_calls") or []
    content = msg.get("content")
    has_content = isinstance(content, str) and bool(content.strip())
    reasoning = msg.get("reasoning_content")
    if not (isinstance(reasoning, str) and reasoning.strip()):
        reasoning = msg.get("reasoning")
    has_reasoning = isinstance(reasoning, str) and bool(reasoning.strip())
    content_source = (
        "tool_calls" if tool_calls else "content" if has_content else "reasoning_only" if has_reasoning else "none"
    )
    meta = {**http_meta, "content_source": content_source}
    expected_tool = row.get("expected_tool")
    empty_err = "length_truncated" if http_meta["finish_reason"] == "length" else "empty_response"

    if expected_tool is None:
        if not tool_calls and not has_content:
            return {"id": rid, "passed": False, "error": empty_err, "detail": empty_err, **meta}
        if tool_calls:
            fn_name = ((tool_calls[0] or {}).get("function") or {}).get("name")
            return {"id": rid, "passed": False, "error": None, "detail": f"unexpected_tool_call={fn_name!r}", **meta}
        return {"id": rid, "passed": True, "error": None, "detail": "", **meta}

    if not tool_calls:
        if not has_content:
            return {"id": rid, "passed": False, "error": empty_err, "detail": empty_err, **meta}
        return {"id": rid, "passed": False, "error": None, "detail": f"missing_tool_call expected={expected_tool!r}", **meta}

    fn = (tool_calls[0] or {}).get("function") or {}
    if fn.get("name") != expected_tool:
        return {"id": rid, "passed": False, "error": None, "detail": f"tool={fn.get('name')!r} != {expected_tool!r}", **meta}
    raw_args = fn.get("arguments")
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
    except (ValueError, TypeError) as exc:
        return {"id": rid, "passed": False, "error": None, "detail": f"bad_json_args: {exc}", **meta}
    expected_args = row.get("expected_args") or {}
    if not isinstance(parsed_args, dict) or not _args_match(parsed_args, expected_args):
        return {
            "id": rid,
            "passed": False,
            "error": None,
            "detail": f"args_mismatch got={parsed_args!r} expected={expected_args!r}",
            **meta,
        }
    return {"id": rid, "passed": True, "error": None, "detail": "", **meta}


def _row_item_id(row: dict[str, Any], fn: Any) -> str:
    if fn in (_eval_humaneval_row, _eval_mbpp_row):
        return str(row["task_id"])
    if fn is _eval_gsm8k_row:
        return str(row["idx"])
    if fn is _eval_ifeval_row:
        return str(row["key"])
    return str(row["id"])


def _run_suite_with_receipts(
    name: str,
    rows: list[dict[str, Any]],
    fn: Any,
    cfg: argparse.Namespace,
    stop_ids: list[int] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    seen_ids: set[str] = set()
    for row in rows:
        item_id = _row_item_id(row, fn)
        if not item_id.strip():
            raise ValueError(f"Suite {name!r} contains an empty item identifier")
        if item_id in seen_ids:
            raise ValueError(f"Suite {name!r} contains duplicate item identifier {item_id!r}")
        seen_ids.add(item_id)

    ordered_results: list[dict[str, Any] | None] = [None] * len(rows)
    if rows and fn in (_eval_humaneval_row, _eval_mbpp_row):
        try:
            resolve_sandbox()
        except IsolationUnavailable as exc:
            ordered_results = [
                {
                    "id": str(row["task_id"]),
                    "passed": False,
                    "error": "execution_unavailable",
                    "detail": str(exc),
                    "finish_reason": None,
                    "served_model": None,
                    "content_source": "none",
                }
                for row in rows
            ]
    if rows and ordered_results[0] is None:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futs = {pool.submit(fn, row, cfg, stop_ids): idx for idx, row in enumerate(rows)}
            for fut in as_completed(futs):
                ordered_results[futs[fut]] = fut.result()

    results = [r for r in ordered_results if r is not None]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    errors = sum(1 for r in results if r["error"] is not None)
    unavailable = sum(1 for r in results if r["error"] == "execution_unavailable")
    sample_failures = [
        {"id": r["id"], "error": r["error"], "detail": r["detail"]} for r in results if not r["passed"]
    ][:10]

    item_receipts: list[dict[str, Any]] = []
    observed_models: set[str] = set()
    for idx, r in enumerate(results):
        finish_reason = _normalize_finish_reason(r.get("finish_reason"))
        served_model = _sanitize_model_id(r.get("served_model"))
        if served_model:
            observed_models.add(served_model)
        raw_source = r.get("content_source")
        content_source = raw_source if raw_source in CONTENT_SOURCES else ("content" if r["passed"] else "none")
        status = _normalize_item_status(bool(r["passed"]), r.get("error"), finish_reason)
        item_receipts.append(
            {
                "suite": name,
                "item_index": idx,
                "item_id": str(r["id"]),
                "passed": status == "passed",
                "status": status,
                "finish_reason": finish_reason,
                "content_source": content_source,
            }
        )

    summary = {
        "benchmark": name,
        "passed": passed,
        "total": total,
        "pass_rate": None if unavailable else round(passed / total, 6) if total else 0.0,
        "execution_unavailable": unavailable,
        "errors": errors,
        "sample_failures": sample_failures,
    }
    return summary, item_receipts, observed_models


def _run_suite(
    name: str,
    rows: list[dict[str, Any]],
    fn: Any,
    cfg: argparse.Namespace,
    stop_ids: list[int] | None,
) -> dict[str, Any]:
    summary, _, _ = _run_suite_with_receipts(name, rows, fn, cfg, stop_ids)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a served OpenAI-compatible model on HumanEval, MBPP, GSM8K."
    )
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--api_key", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--humaneval", required=True)
    parser.add_argument("--mbpp", required=True)
    parser.add_argument("--gsm8k", required=True)
    parser.add_argument("--mmlu", default="")
    parser.add_argument("--ifeval", default="")
    parser.add_argument("--tool_use", default="")
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=6144)
    parser.add_argument("--stop_token_ids", default="200012")
    parser.add_argument("--request_timeout_s", type=float, default=120.0)
    parser.add_argument("--test_timeout_s", type=float, default=5.0)
    parser.add_argument("--max_examples", type=int, default=0)
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--item_receipts_json",
        default="",
        help="Optional local path for sanitized per-item comparable receipts (no prompts, code, responses, credentials, or URLs).",
    )
    parser.add_argument(
        "--no_reasoning_fallback",
        action="store_true",
        help="Do not grade reasoning_content when final content is empty.",
    )
    cfg = parser.parse_args(argv)
    cfg.allow_reasoning_fallback = not cfg.no_reasoning_fallback

    stop_ids = [int(tok.strip()) for tok in cfg.stop_token_ids.split(",") if tok.strip()] or None
    t0 = time.monotonic()

    suite_specs: list[tuple[str, str, Any]] = [
        ("humaneval", cfg.humaneval, _eval_humaneval_row),
        ("mbpp_sanitized", cfg.mbpp, _eval_mbpp_row),
        ("gsm8k", cfg.gsm8k, _eval_gsm8k_row),
        ("mmlu_400", cfg.mmlu, _eval_mmlu_row),
        ("ifeval_det", cfg.ifeval, _eval_ifeval_row),
        ("tool_use_100", cfg.tool_use, _eval_tool_use_row),
    ]
    benchmarks: dict[str, dict[str, Any]] = {}
    receipt_suites: dict[str, dict[str, Any]] = {}
    all_item_receipts: list[dict[str, Any]] = []
    observed_model_ids: set[str] = set()
    for name, path_str, fn in suite_specs:
        if not path_str:
            continue
        fixture_path = Path(path_str)
        all_rows = _load_jsonl(fixture_path)
        rows = all_rows[: cfg.max_examples] if cfg.max_examples > 0 else all_rows
        summary, item_receipts, suite_models = _run_suite_with_receipts(name, rows, fn, cfg, stop_ids)
        benchmarks[name] = summary
        observed_model_ids.update(suite_models)
        if cfg.item_receipts_json:
            status_counts = {status: 0 for status in NORMALIZED_STATUSES}
            source_counts = {source: 0 for source in CONTENT_SOURCES}
            for item in item_receipts:
                status_counts[item["status"]] += 1
                source_counts[item["content_source"]] += 1
            receipt_suites[name] = {
                "fixture_sha256": _file_sha256(fixture_path),
                "fixture_rows_total": len(all_rows),
                "evaluated_rows": len(rows),
                "status_counts": status_counts,
                "content_source_counts": source_counts,
            }
            all_item_receipts.extend(item_receipts)

    rates = [b["pass_rate"] for b in benchmarks.values() if b["pass_rate"] is not None]
    all_rates_available = len(rates) == len(benchmarks)
    total_errors = sum(int(b["errors"]) for b in benchmarks.values())
    report = {
        "model": cfg.model,
        "conditions": {
            "temperature": cfg.temperature,
            "seed": cfg.seed,
            "max_tokens": cfg.max_tokens,
            "stop_token_ids": stop_ids or [],
            "concurrency": cfg.concurrency,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
        "total_errors": total_errors,
        "overall_mean_pass_rate": (round(sum(rates) / len(rates), 6) if rates else 0.0) if all_rates_available else None,
        "benchmarks": benchmarks,
    }
    out_path = Path(cfg.output_json)
    _atomic_write_json(out_path, report)
    if cfg.item_receipts_json:
        receipts_payload = {
            "schema": RECEIPT_SCHEMA,
            "requested_model": _sanitize_model_id(cfg.model) or "",
            "observed_model_ids": sorted(observed_model_ids),
            "conditions": {
                "temperature": cfg.temperature,
                "seed": cfg.seed,
                "max_tokens": cfg.max_tokens,
                "stop_token_ids": stop_ids or [],
                "concurrency": cfg.concurrency,
                "max_examples": cfg.max_examples,
                "allow_reasoning_fallback": cfg.allow_reasoning_fallback,
            },
            "suites": receipt_suites,
            "items": all_item_receipts,
        }
        _atomic_write_json(Path(cfg.item_receipts_json), receipts_payload)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
