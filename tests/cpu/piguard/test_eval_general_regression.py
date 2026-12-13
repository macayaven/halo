"""CPU unit tests for general capability regression evaluation utilities."""

import http.server
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from piguard.cli.compare_general_receipts import (
    COMPARE_SCHEMA,
    compare_receipts,
    exact_mcnemar_two_sided_p,
    main as compare_main,
    tango_paired_ci,
)
from piguard.cli.eval_general_regression import (
    CONTENT_SOURCES,
    NORMALIZED_STATUSES,
    RECEIPT_SCHEMA,
    _check_ifeval_instruction,
    _eval_tool_use_row,
    _extract_gsm8k_answer,
    _extract_mmlu_answer,
    _extract_python_code,
    _run_python_test,
    _run_suite_with_receipts,
    main as eval_main,
)
from piguard.cli.materialize_general_fixtures import LOCK as GENERAL_FIXTURE_LOCK


def test_extract_python_code_full_and_continuation_blocks() -> None:
    prefix = 'from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    """Increment all elements."""\n'
    full_reply = (
        "Here is a draft:\n```python\ndef wrong():\n    return []\n```\n\n"
        "Final answer:\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```\n"
    )
    assembled_full = _extract_python_code(full_reply, prompt_prefix=prefix, entry_point="add_one")
    assert "from typing import List" in assembled_full
    assert assembled_full.count("def add_one(") == 1

    body_reply = "```python\nreturn [x + 1 for x in xs]\n```"
    assembled_body = _extract_python_code(body_reply, prompt_prefix=prefix, entry_point="add_one")
    assert "    return [x + 1 for x in xs]" in assembled_body
    compile(assembled_body, "<assembled>", "exec")


@pytest.mark.skipif(not os.environ.get("PIGUARD_SANDBOX_IMAGE"), reason="requires a configured local sandbox image")
def test_run_python_test_handles_pass_fail_and_timeout() -> None:
    ok, err = _run_python_test("assert 2 + 2 == 4\n", timeout_s=2.0)
    assert ok is True
    assert err == ""

    ok_fail, err_fail = _run_python_test("assert 2 + 2 == 5, 'bad math'\n", timeout_s=2.0)
    assert ok_fail is False
    assert "exited with status" in err_fail

    ok_timeout, err_timeout = _run_python_test("import time\ntime.sleep(3)\n", timeout_s=1)
    assert ok_timeout is False
    assert "timeout" in err_timeout


def test_extract_gsm8k_and_mmlu_answers() -> None:
    assert _extract_gsm8k_answer("Step 1... #### 1,234") == "1234"
    assert _extract_gsm8k_answer("Final result: \\boxed{$42.00}") == "42"
    assert _extract_gsm8k_answer("Net loss is -3.50 dollars.") == "-3.5"
    assert _extract_gsm8k_answer("Nothing numeric here.") is None

    assert _extract_mmlu_answer("By elimination, Answer: C") == "C"
    assert _extract_mmlu_answer("Therefore \\boxed{B}") == "B"
    assert _extract_mmlu_answer("Option D") == "D"
    assert _extract_mmlu_answer("no letter") is None


def test_check_ifeval_instruction_families() -> None:
    assert _check_ifeval_instruction("all lowercase no comma", "punctuation:no_comma", {}) is True
    assert _check_ifeval_instruction("all, lowercase", "punctuation:no_comma", {}) is False
    assert _check_ifeval_instruction("hello world", "change_case:english_lowercase", {}) is True
    assert _check_ifeval_instruction("HELLO WORLD", "change_case:english_uppercase", {}) is True
    assert _check_ifeval_instruction("alpha beta", "keywords:existence", {"keywords": ["Alpha"]}) is True
    assert _check_ifeval_instruction("alpha beta", "keywords:forbidden_words", {"forbidden_words": ["gamma"]}) is True
    assert (
        _check_ifeval_instruction(
            "cat dog cat", "keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}
        )
        is True
    )
    assert (
        _check_ifeval_instruction(
            "apple pie", "keywords:letter_frequency", {"letter": "p", "let_frequency": 3, "let_relation": "at least"}
        )
        is True
    )
    assert (
        _check_ifeval_instruction(
            "one two three", "length_constraints:number_words", {"num_words": 3, "relation": "at least"}
        )
        is True
    )
    assert (
        _check_ifeval_instruction(
            "Para one.\n***\nPara two.", "length_constraints:number_paragraphs", {"num_paragraphs": 2}
        )
        is True
    )
    assert _check_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {}) is True
    assert _check_ifeval_instruction("* a\n* b", "detectable_format:number_bullet_lists", {"num_bullets": 2}) is True
    assert _check_ifeval_instruction("<<My Title>>\nBody", "detectable_format:title", {}) is True
    assert (
        _check_ifeval_instruction(
            "*one* and **two**", "detectable_format:number_highlighted_sections", {"num_highlights": 2}
        )
        is True
    )
    assert _check_ifeval_instruction("All done. Goodbye!", "startend:end_checker", {"end_phrase": "Goodbye!"}) is True
    assert _check_ifeval_instruction('"Quoted"', "startend:quotation", {}) is True
    assert (
        _check_ifeval_instruction(
            "Repeat me. Answer here", "combination:repeat_prompt", {"prompt_to_repeat": "Repeat me."}
        )
        is True
    )


def test_eval_tool_use_row_match_and_abstention() -> None:
    cfg = SimpleNamespace(
        base_url="http://localhost:8000/v1",
        api_key="",
        model="m",
        temperature=0.0,
        seed=42,
        max_tokens=256,
        request_timeout_s=10.0,
    )
    row_call = {
        "id": "t1",
        "prompt": "Weather in Madrid",
        "tools": [],
        "expected_tool": "get_weather",
        "expected_args": {"city": "Madrid", "unit": "celsius"},
    }
    msg_ok = {
        "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "madrid", "unit": "celsius"}'}}]
    }
    with patch("piguard.cli.eval_general_regression._post_chat_completion", return_value=(msg_ok, None)):
        res = _eval_tool_use_row(row_call, cfg, None)
        assert res["passed"] is True

    row_abstain = {
        "id": "t2",
        "prompt": "Capital of Portugal?",
        "tools": [],
        "expected_tool": None,
        "expected_args": None,
    }
    with patch(
        "piguard.cli.eval_general_regression._post_chat_completion", return_value=({"content": "Lisbon"}, None)
    ):
        res_abs = _eval_tool_use_row(row_abstain, cfg, None)
        assert res_abs["passed"] is True
    with patch(
        "piguard.cli.eval_general_regression._post_chat_completion",
        return_value=({"tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}]}, None),
    ):
        res_bad = _eval_tool_use_row(row_abstain, cfg, None)
        assert res_bad["passed"] is False


class _SyntheticChatServer:
    """Minimal local OpenAI-compatible HTTP test server with zero network egress."""

    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        self._server = None
        self._thread = None

    def __enter__(self):
        handler_fn = self._handler_fn

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                status, body = handler_fn(payload, self.headers)
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __exit__(self, exc_type, exc, tb):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_item_receipts_sanitized_deterministic_and_backward_compatible(tmp_path: Path) -> None:
    secret_prompt = "SECRET_PROMPT_CANARY_98123"
    secret_code = "SECRET_CODE_CANARY_77412"
    secret_reply = "SECRET_RESPONSE_CANARY_55109"
    secret_key = "sk-canary-credential-never-log"

    he_path = _write_jsonl(
        tmp_path / "humaneval.jsonl",
        [
            {
                "task_id": "HumanEval/0",
                "entry_point": "add_one",
                "prompt": f"def add_one(x):\n    '''{secret_prompt}'''\n",
                "test": "def check(fn):\n    assert fn(1) == 2\n",
            }
        ],
    )
    mbpp_path = _write_jsonl(
        tmp_path / "mbpp.jsonl",
        [
            {
                "task_id": 11,
                "prompt": f"Return x + 1 ({secret_prompt})",
                "test_imports": [],
                "test_list": ["assert f(1) == 2"],
            }
        ],
    )
    gsm_path = _write_jsonl(
        tmp_path / "gsm8k.jsonl",
        [
            {"idx": 0, "question": f"Q0 {secret_prompt} slow", "gold": "42"},
            {"idx": 1, "question": f"Q1 {secret_prompt} wrong", "gold": "7"},
            {"idx": 2, "question": f"Q2 {secret_prompt} trunc", "gold": "9"},
            {"idx": 3, "question": f"Q3 {secret_prompt} empty", "gold": "11"},
            {"idx": 4, "question": f"Q4 {secret_prompt} err400", "gold": "13"},
            {"idx": 5, "question": f"Q5 {secret_prompt} reasoning_only", "gold": "15"},
        ],
    )
    ifeval_path = _write_jsonl(
        tmp_path / "ifeval.jsonl",
        [
            {
                "key": 1000,
                "prompt": f"IFEVAL_OK {secret_prompt}",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
        ],
    )
    tool_path = _write_jsonl(
        tmp_path / "tool.jsonl",
        [
            {
                "id": "tu_1",
                "prompt": f"TOOL_OK {secret_prompt}",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                "expected_tool": "ping",
                "expected_args": {"host": "a"},
            }
        ],
    )

    def handle(payload: dict, _headers) -> tuple[int, dict]:
        user_msg = payload["messages"][-1]["content"]
        if "Q0" in user_msg:
            time.sleep(0.05)  # finish out of order under concurrency
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "stop", "message": {"content": f"{secret_reply}\n#### 42"}}],
            }
        if "Q1" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "stop", "message": {"content": f"{secret_reply}\n#### 999"}}],
            }
        if "Q2" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "length", "message": {"content": ""}}],
            }
        if "Q3" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "stop", "message": {"content": "   "}}],
            }
        if "Q4" in user_msg:
            return 400, {"error": f"bad request {secret_reply} http://internal.local/secret"}
        if "Q5" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "#### 15"}}],
            }
        if "IFEVAL_OK" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [{"finish_reason": "stop", "message": {"content": "clean answer no punctuation"}}],
            }
        if "TOOL_OK" in user_msg:
            return 200, {
                "model": "served/mock-20b",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [{"function": {"name": "ping", "arguments": '{"host": "a"}'}}],
                        },
                    }
                ],
            }
        return 200, {
            "model": "served/mock-20b",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": f"```python\n# {secret_code}\ndef f(x): return x + 1\n```"},
                }
            ],
        }

    with _SyntheticChatServer(handle) as base_url:
        # 1. Existing invocation without --item_receipts_json stays backward-compatible.
        legacy_out = tmp_path / "legacy.json"
        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}):
            rc = eval_main(
                [
                    "--base_url",
                    base_url,
                    "--api_key",
                    secret_key,
                    "--model",
                    "req/mock-20b",
                    "--humaneval",
                    str(he_path),
                    "--mbpp",
                    str(mbpp_path),
                    "--gsm8k",
                    str(gsm_path),
                    "--ifeval",
                    str(ifeval_path),
                    "--tool_use",
                    str(tool_path),
                    "--concurrency",
                    "4",
                    "--output_json",
                    str(legacy_out),
                ]
            )
        assert rc == 0
        legacy_report = json.loads(legacy_out.read_text(encoding="utf-8"))
        assert set(legacy_report.keys()) == {
            "model",
            "conditions",
            "elapsed_s",
            "total_errors",
            "overall_mean_pass_rate",
            "benchmarks",
        }
        assert legacy_report["benchmarks"]["gsm8k"]["passed"] == 2  # Q0 + Q5 via default reasoning fallback

        # 2. New invocation with --item_receipts_json + --no_reasoning_fallback.
        strict_out = tmp_path / "strict.json"
        receipt_out = tmp_path / "receipts.json"
        with patch.dict(os.environ, {"PIGUARD_SANDBOX_IMAGE": ""}):
            rc = eval_main(
                [
                    "--base_url",
                    base_url,
                    "--api_key",
                    secret_key,
                    "--model",
                    "req/mock-20b",
                    "--humaneval",
                    str(he_path),
                    "--mbpp",
                    str(mbpp_path),
                    "--gsm8k",
                    str(gsm_path),
                    "--ifeval",
                    str(ifeval_path),
                    "--tool_use",
                    str(tool_path),
                    "--concurrency",
                    "4",
                    "--output_json",
                    str(strict_out),
                    "--item_receipts_json",
                    str(receipt_out),
                    "--no_reasoning_fallback",
                ]
            )
        assert rc == 0

    raw_receipt = receipt_out.read_text(encoding="utf-8")
    for forbidden in (secret_prompt, secret_code, secret_reply, secret_key, "http://", "https://", str(tmp_path)):
        assert forbidden not in raw_receipt

    receipt = json.loads(raw_receipt)
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["requested_model"] == "req/mock-20b"
    assert receipt["observed_model_ids"] == ["served/mock-20b"]
    assert receipt["conditions"]["allow_reasoning_fallback"] is False

    gsm_items = [item for item in receipt["items"] if item["suite"] == "gsm8k"]
    assert [(item["item_index"], item["item_id"], item["status"], item["content_source"]) for item in gsm_items] == [
        (0, "0", "passed", "content"),
        (1, "1", "failed", "content"),
        (2, "2", "truncated_length", "none"),
        (3, "3", "empty_response", "none"),
        (4, "4", "transport_error", "none"),
        (5, "5", "empty_response", "reasoning_only"),
    ]
    assert all(item["passed"] == (item["status"] == "passed") for item in receipt["items"])
    assert all(item["status"] in NORMALIZED_STATUSES for item in receipt["items"])
    assert all(item["content_source"] in CONTENT_SOURCES for item in receipt["items"])

    he_items = [item for item in receipt["items"] if item["suite"] == "humaneval"]
    assert he_items[0]["status"] == "execution_unavailable"
    tu_items = [item for item in receipt["items"] if item["suite"] == "tool_use_100"]
    assert tu_items[0]["status"] == "passed"
    assert tu_items[0]["content_source"] == "tool_calls"


def test_duplicate_item_ids_fail_closed() -> None:
    cfg = SimpleNamespace(
        base_url="http://127.0.0.1:1/v1",
        api_key="",
        model="m",
        temperature=0.0,
        seed=42,
        max_tokens=64,
        request_timeout_s=1.0,
        test_timeout_s=1.0,
        concurrency=1,
    )
    rows = [{"id": "dup", "prompt": "a", "tools": [], "expected_tool": None}] * 2
    with pytest.raises(ValueError, match="duplicate item identifier"):
        _run_suite_with_receipts("tool_use_100", rows, _eval_tool_use_row, cfg, None)


def test_tango_paired_ci_and_exact_mcnemar_properties() -> None:
    # Zero discordance at N=100 matches exact Wilson score interval +-z^2/(N+z^2).
    z = statistics.NormalDist().inv_cdf(0.975)
    expected = round((z * z) / (100.0 + z * z), 6)
    lo, hi = tango_paired_ci(100, 0, 0, 0, confidence=0.95)
    assert math.isclose(lo, -expected, abs_tol=1e-5)
    assert math.isclose(hi, expected, abs_tol=1e-5)

    # Anti-symmetry under arm swap.
    lo_a, hi_a = tango_paired_ci(80, 12, 3, 5, confidence=0.95)
    lo_b, hi_b = tango_paired_ci(80, 3, 12, 5, confidence=0.95)
    assert math.isclose(lo_a, -hi_b, abs_tol=1e-5)
    assert math.isclose(hi_a, -lo_b, abs_tol=1e-5)
    assert lo_a < (3 - 12) / 100 < hi_a

    # Extreme boundary counts.
    assert tango_paired_ci(0, 20, 0, 0)[0] == -1.0
    assert tango_paired_ci(0, 0, 20, 0)[1] == 1.0

    # Exact McNemar p-values.
    assert exact_mcnemar_two_sided_p(0, 0) == 1.0
    assert math.isclose(exact_mcnemar_two_sided_p(8, 0), 2.0 / 256.0, abs_tol=1e-12)
    assert math.isclose(exact_mcnemar_two_sided_p(0, 8), 2.0 / 256.0, abs_tol=1e-12)


def _make_receipt(
    *,
    model: str,
    statuses: list[str],
    fixture_sha256: str | None = "a" * 64,
    seed: int | None = 42,
    allow_reasoning_fallback: bool = False,
) -> dict:
    status_counts = {s: 0 for s in NORMALIZED_STATUSES}
    source_counts = {s: 0 for s in CONTENT_SOURCES}
    items = []
    for idx, st in enumerate(statuses):
        status_counts[st] += 1
        src = "content" if st in {"passed", "failed"} else "none"
        source_counts[src] += 1
        items.append(
            {
                "suite": "gsm8k",
                "item_index": idx,
                "item_id": str(idx),
                "passed": st == "passed",
                "status": st,
                "finish_reason": "length" if st == "truncated_length" else "stop" if st in {"passed", "failed"} else None,
                "content_source": src,
            }
        )
    return {
        "schema": RECEIPT_SCHEMA,
        "requested_model": model,
        "observed_model_ids": [model],
        "conditions": {
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": 6144,
            "stop_token_ids": [200012],
            "concurrency": 48,
            "max_examples": 0,
            "allow_reasoning_fallback": allow_reasoning_fallback,
        },
        "suites": {
            "gsm8k": {
                "fixture_sha256": fixture_sha256,
                "fixture_rows_total": len(statuses),
                "evaluated_rows": len(statuses),
                "status_counts": status_counts,
                "content_source_counts": source_counts,
            }
        },
        "items": items,
    }


def test_compare_receipts_conservative_bounds_and_fail_closed(tmp_path: Path) -> None:
    base_statuses = ["passed"] * 95 + ["failed"] * 5
    cand_statuses = ["passed"] * 94 + ["failed"] * 4 + ["truncated_length"] + ["transport_error"]
    base = _make_receipt(model="stock-20b", statuses=base_statuses)
    cand = _make_receipt(model="specialist-20b", statuses=cand_statuses)

    res = compare_receipts(base, cand, confidence=0.95, margin=0.05)
    assert res["schema"] == COMPARE_SCHEMA
    suite = res["suites"]["gsm8k"]
    assert suite["total_items"] == 100
    assert suite["assessable_pairs"] == 99
    assert suite["unassessed"]["total"] == 1
    assert suite["unassessed"]["candidate_only"] == 1
    assert suite["nonanswers"]["candidate"]["truncated_length"] == 1
    # Observed: 94 both_pass, 1 base_only (idx 94), 0 cand_only, 4 both_fail (idx 95..98); idx 99 unassessed.
    assert suite["observed_counts"] == {"both_pass": 94, "baseline_only": 1, "candidate_only": 0, "both_fail": 4}
    # Worst-case imputes idx 99 (base=False, cand=unassessed -> cand=False) as both_fail:
    assert suite["worst_case_counts"] == {"both_pass": 94, "baseline_only": 1, "candidate_only": 0, "both_fail": 5}
    assert suite["worst_case_delta"] == -0.01
    assert suite["best_case_delta"] == 0.0  # idx 99 best case: base=False, cand=True -> cand_only=1, base_only=1

    # When outages occur on baseline-passed items, worst-case must penalize candidate and block noninferiority.
    outage_cand = _make_receipt(model="specialist-20b", statuses=["transport_error"] * 10 + ["passed"] * 85 + ["failed"] * 5)
    outage_res = compare_receipts(base, outage_cand, confidence=0.95, margin=0.05)
    assert outage_res["suites"]["gsm8k"]["delta_assessable"] == 0.0
    assert outage_res["suites"]["gsm8k"]["worst_case_delta"] == -0.1
    assert outage_res["suites"]["gsm8k"]["noninferior_assessable"] is True
    assert outage_res["suites"]["gsm8k"]["noninferior_worst_case"] is False
    assert outage_res["all_suites_noninferior_worst_case"] is False

    # Fail closed on fixture SHA-256 or decoding condition mismatch.
    diff_sha = _make_receipt(model="specialist-20b", statuses=base_statuses, fixture_sha256="b" * 64)
    with pytest.raises(ValueError, match="Fixture SHA-256 mismatch"):
        compare_receipts(base, diff_sha)

    diff_seed = _make_receipt(model="specialist-20b", statuses=base_statuses, seed=43)
    with pytest.raises(ValueError, match="decoding condition mismatch"):
        compare_receipts(base, diff_seed)

    # Codex case 1: cross-condition diagnostics keep counts/CIs but withhold formal noninferiority decisions.
    cross_seed = compare_receipts(
        _make_receipt(model="stock-20b", statuses=["passed"] * 100, seed=42),
        _make_receipt(model="specialist-20b", statuses=["passed"] * 100, seed=43),
        margin=0.05,
        allow_condition_mismatch=True,
    )
    assert cross_seed["conditions_comparable"] is False
    assert cross_seed["noninferiority_decision_status"] == "withheld_incomparable_conditions"
    assert cross_seed["all_suites_noninferior_worst_case"] is None
    assert cross_seed["pooled"]["noninferior_assessable"] is None
    assert cross_seed["pooled"]["noninferior_worst_case"] is None
    assert cross_seed["suites"]["gsm8k"]["noninferior_assessable"] is None
    assert cross_seed["suites"]["gsm8k"]["noninferior_worst_case"] is None
    assert cross_seed["suites"]["gsm8k"]["delta_assessable"] == 0.0

    # Codex case 2: absent/null fixture digest or deleted required condition field fails closed even if equal in both.
    null_sha_a = _make_receipt(model="stock-20b", statuses=["passed"] * 100, fixture_sha256=None)
    null_sha_b = _make_receipt(model="specialist-20b", statuses=["passed"] * 100, fixture_sha256=None)
    with pytest.raises(ValueError, match="64-hex lowercase fixture_sha256"):
        compare_receipts(null_sha_a, null_sha_b, margin=0.05)

    short_sha_a = _make_receipt(model="stock-20b", statuses=["passed"] * 100, fixture_sha256="abc123")
    short_sha_b = _make_receipt(model="specialist-20b", statuses=["passed"] * 100, fixture_sha256="abc123")
    with pytest.raises(ValueError, match="64-hex lowercase fixture_sha256"):
        compare_receipts(short_sha_a, short_sha_b, margin=0.05)

    missing_seed_a = _make_receipt(model="stock-20b", statuses=["passed"] * 100)
    missing_seed_b = _make_receipt(model="specialist-20b", statuses=["passed"] * 100)
    del missing_seed_a["conditions"]["seed"]
    del missing_seed_b["conditions"]["seed"]
    with pytest.raises(ValueError, match="missing required decoding condition"):
        compare_receipts(missing_seed_a, missing_seed_b, margin=0.05)

    # Explicitly declared seed=None in both receipts is distinct from an absent field and remains valid.
    unseeded_a = _make_receipt(model="stock-20b", statuses=["passed"] * 100, seed=None)
    unseeded_b = _make_receipt(model="specialist-20b", statuses=["passed"] * 100, seed=None)
    unseeded_res = compare_receipts(unseeded_a, unseeded_b, margin=0.05)
    assert unseeded_res["conditions_comparable"] is True
    assert unseeded_res["all_suites_noninferior_worst_case"] is True

    # 100% unassessed suite withholds noninferiority instead of granting a decision.
    all_outage_res = compare_receipts(
        base,
        _make_receipt(model="specialist-20b", statuses=["transport_error"] * 100),
        margin=0.05,
    )
    assert all_outage_res["noninferiority_decision_status"] == "withheld_no_assessable_pairs"
    assert all_outage_res["all_suites_noninferior_worst_case"] is None
    assert all_outage_res["suites"]["gsm8k"]["noninferior_worst_case"] is None

    # CLI end-to-end check.
    b_path = tmp_path / "base.json"
    c_path = tmp_path / "cand.json"
    out_path = tmp_path / "cmp.json"
    b_path.write_text(json.dumps(base), encoding="utf-8")
    c_path.write_text(json.dumps(cand), encoding="utf-8")
    assert compare_main(["--baseline", str(b_path), "--candidate", str(c_path), "--margin", "0.05", "--output_json", str(out_path)]) == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["pooled"]["assessable_pairs"] == 99


def test_length_truncated_reasoning_and_tool_use_status_distinction(tmp_path: Path) -> None:
    he_path = _write_jsonl(tmp_path / "he.jsonl", [])
    mbpp_path = _write_jsonl(tmp_path / "mbpp.jsonl", [])
    gsm_path = _write_jsonl(
        tmp_path / "gsm.jsonl",
        [
            {"idx": 0, "question": "Q_VALID_FINAL", "gold": "42"},
            {"idx": 1, "question": "Q_LEN_REASON", "gold": "42"},
            {"idx": 2, "question": "Q_STOP_REASON", "gold": "42"},
        ],
    )
    tool_path = _write_jsonl(
        tmp_path / "tool.jsonl",
        [
            {
                "id": "t_len_empty",
                "prompt": "T_LEN_EMPTY",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                "expected_tool": "ping",
                "expected_args": {},
            },
            {
                "id": "t_len_bad_json",
                "prompt": "T_LEN_BAD_JSON",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                "expected_tool": "ping",
                "expected_args": {"k": "v"},
            },
        ],
    )

    def handle(payload: dict, _headers) -> tuple[int, dict]:
        msg = payload["messages"][-1]["content"]
        if "Q_VALID_FINAL" in msg:
            return 200, {
                "model": "m-test",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "#### 42", "reasoning_content": "compute 6 * 7 = 42"},
                    }
                ],
            }
        if "Q_LEN_REASON" in msg:
            return 200, {
                "model": "m-test",
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "#### 42"}}],
            }
        if "Q_STOP_REASON" in msg:
            return 200, {
                "model": "m-test",
                "choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "#### 42"}}],
            }
        if "T_LEN_EMPTY" in msg:
            return 200, {
                "model": "m-test",
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "thinking..."}}],
            }
        return 200, {
            "model": "m-test",
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "tool_calls": [{"function": {"name": "ping", "arguments": '{"k": '}}],
                    },
                }
            ],
        }

    with _SyntheticChatServer(handle) as base_url:
        # Default mode preserves reasoning_fallback and tags finish_reason/content_source.
        r_default = tmp_path / "r_default.json"
        assert (
            eval_main(
                [
                    "--base_url",
                    base_url,
                    "--model",
                    "m-test",
                    "--humaneval",
                    str(he_path),
                    "--mbpp",
                    str(mbpp_path),
                    "--gsm8k",
                    str(gsm_path),
                    "--tool_use",
                    str(tool_path),
                    "--concurrency",
                    "2",
                    "--output_json",
                    str(tmp_path / "o_default.json"),
                    "--item_receipts_json",
                    str(r_default),
                ]
            )
            == 0
        )
        # Strict final-answer-only mode rejects reasoning_content fallback and distinguishes truncation vs empty stop.
        r_strict = tmp_path / "r_strict.json"
        assert (
            eval_main(
                [
                    "--base_url",
                    base_url,
                    "--model",
                    "m-test",
                    "--humaneval",
                    str(he_path),
                    "--mbpp",
                    str(mbpp_path),
                    "--gsm8k",
                    str(gsm_path),
                    "--tool_use",
                    str(tool_path),
                    "--concurrency",
                    "2",
                    "--output_json",
                    str(tmp_path / "o_strict.json"),
                    "--item_receipts_json",
                    str(r_strict),
                    "--no_reasoning_fallback",
                ]
            )
            == 0
        )

    d_receipt = json.loads(r_default.read_text(encoding="utf-8"))
    s_receipt = json.loads(r_strict.read_text(encoding="utf-8"))
    d_items = {(x["suite"], x["item_id"]): x for x in d_receipt["items"]}
    # Matched valid final answer scores identically under both policies.
    assert d_items[("gsm8k", "0")]["status"] == "passed"
    assert d_items[("gsm8k", "0")]["finish_reason"] == "stop"
    assert d_items[("gsm8k", "0")]["content_source"] == "content"
    # Empty final field with reasoning_content diverges across policies.
    assert d_items[("gsm8k", "1")]["status"] == "passed"
    assert d_items[("gsm8k", "1")]["finish_reason"] == "length"
    assert d_items[("gsm8k", "1")]["content_source"] == "reasoning_fallback"
    assert d_items[("gsm8k", "2")]["status"] == "passed"
    assert d_items[("gsm8k", "2")]["finish_reason"] == "stop"
    assert d_items[("gsm8k", "2")]["content_source"] == "reasoning_fallback"

    s_items = {(x["suite"], x["item_id"]): x for x in s_receipt["items"]}
    assert s_items[("gsm8k", "0")]["status"] == "passed"
    assert s_items[("gsm8k", "0")]["finish_reason"] == "stop"
    assert s_items[("gsm8k", "0")]["content_source"] == "content"
    assert s_items[("gsm8k", "1")]["status"] == "truncated_length"
    assert s_items[("gsm8k", "1")]["content_source"] == "reasoning_only"
    assert s_items[("gsm8k", "2")]["status"] == "empty_response"
    assert s_items[("gsm8k", "2")]["content_source"] == "reasoning_only"
    assert s_items[("tool_use_100", "t_len_empty")]["status"] == "truncated_length"
    assert s_items[("tool_use_100", "t_len_empty")]["content_source"] == "reasoning_only"
    assert s_items[("tool_use_100", "t_len_bad_json")]["status"] == "truncated_length"
    assert s_items[("tool_use_100", "t_len_bad_json")]["content_source"] == "tool_calls"

    # Cross-policy comparison fails closed by default because allow_reasoning_fallback differs.
    with pytest.raises(ValueError, match="allow_reasoning_fallback"):
        compare_receipts(d_receipt, s_receipt)
    policy_diff = compare_receipts(d_receipt, s_receipt, allow_condition_mismatch=True)
    assert policy_diff["conditions_comparable"] is False
    assert policy_diff["suites"]["gsm8k"]["observed_counts"] == {
        "both_pass": 1,
        "baseline_only": 2,
        "candidate_only": 0,
        "both_fail": 0,
    }


@pytest.mark.skipif(not os.environ.get("PIGUARD_SANDBOX_IMAGE"), reason="requires a configured local sandbox image")
def test_sandboxed_coding_receipts_pass_fail_and_redact_code(tmp_path: Path) -> None:
    secret_code = "SECRET_SANDBOX_CODE_TOKEN_31415"
    he_path = _write_jsonl(
        tmp_path / "he.jsonl",
        [
            {
                "task_id": "HumanEval/ok",
                "entry_point": "inc",
                "prompt": "def inc(x):\n",
                "test": "def check(fn):\n    assert fn(2) == 3\n",
            },
            {
                "task_id": "HumanEval/fail",
                "entry_point": "dec",
                "prompt": "def dec(x):\n",
                "test": "def check(fn):\n    assert fn(2) == 1\n",
            },
        ],
    )
    mbpp_path = _write_jsonl(tmp_path / "mbpp.jsonl", [])
    gsm_path = _write_jsonl(tmp_path / "gsm.jsonl", [])

    def handle(payload: dict, _headers) -> tuple[int, dict]:
        msg = payload["messages"][-1]["content"]
        if "def inc" in msg:
            code = f"```python\n# {secret_code}\ndef inc(x):\n    return x + 1\n```"
        else:
            code = f"```python\n# {secret_code}\ndef dec(x):\n    return x + 999\n```"
        return 200, {"model": "sandbox-mock", "choices": [{"finish_reason": "stop", "message": {"content": code}}]}

    receipt_out = tmp_path / "sandbox_receipt.json"
    with _SyntheticChatServer(handle) as base_url:
        rc = eval_main(
            [
                "--base_url",
                base_url,
                "--model",
                "sandbox-mock",
                "--humaneval",
                str(he_path),
                "--mbpp",
                str(mbpp_path),
                "--gsm8k",
                str(gsm_path),
                "--concurrency",
                "2",
                "--output_json",
                str(tmp_path / "sandbox_out.json"),
                "--item_receipts_json",
                str(receipt_out),
            ]
        )
    assert rc == 0
    raw = receipt_out.read_text(encoding="utf-8")
    assert secret_code not in raw
    assert "AssertionError" not in raw
    items = json.loads(raw)["items"]
    assert [(i["item_id"], i["passed"], i["status"]) for i in items] == [
        ("HumanEval/ok", True, "passed"),
        ("HumanEval/fail", False, "failed"),
    ]


def _locked_fixture_metadata_for_controls() -> dict:
    fixtures = json.loads(GENERAL_FIXTURE_LOCK.read_bytes())["fixtures"]
    return {
        ("gsm8k" if name == "gsm8k_test.jsonl" else name.removesuffix(".jsonl")): meta
        for name, meta in fixtures.items()
    }


def test_macro_average_mover_tango_equal_suite_ci() -> None:
    # Single suite: MOVER-Tango macro CI must equal the suite's Tango CI identically.
    single_base = _make_receipt(model="stock-20b", statuses=["passed"] * 90 + ["failed"] * 10)
    single_cand = _make_receipt(model="specialist-20b", statuses=["passed"] * 88 + ["failed"] * 12)
    single_res = compare_receipts(single_base, single_cand, confidence=0.95, margin=0.05)
    assert single_res["macro_average"]["mover_tango_ci_assessable"] == single_res["suites"]["gsm8k"]["tango_ci_assessable"]
    assert single_res["macro_average"]["worst_case_mover_tango_ci"] == single_res["suites"]["gsm8k"]["worst_case_tango_ci"]

    # Six-suite equal-weight check at actual locked sizes (164, 257, 1319, 400, 326, 100) with zero discordance.
    fixtures = _locked_fixture_metadata_for_controls()

    def make_multi(model: str, extra_fail_suite: str | None = None, seed: int = 42) -> dict:
        suites = {}
        items = []
        for sname, meta in fixtures.items():
            n = meta["rows"]
            statuses = ["passed"] * n
            if sname == extra_fail_suite:
                statuses[0] = "failed"
                statuses[1] = "failed"
            sc = {s: 0 for s in NORMALIZED_STATUSES}
            src_c = {s: 0 for s in CONTENT_SOURCES}
            for i, st in enumerate(statuses):
                sc[st] += 1
                src_c["content"] += 1
                items.append(
                    {
                        "suite": sname,
                        "item_index": i,
                        "item_id": f"{sname}_{i}",
                        "passed": st == "passed",
                        "status": st,
                        "finish_reason": "stop",
                        "content_source": "content",
                    }
                )
            suites[sname] = {
                "fixture_sha256": meta["sha256"],
                "fixture_rows_total": n,
                "evaluated_rows": n,
                "status_counts": sc,
                "content_source_counts": src_c,
            }
        return {
            "schema": RECEIPT_SCHEMA,
            "requested_model": model,
            "observed_model_ids": [model],
            "conditions": {
                "temperature": 0.0,
                "seed": seed,
                "max_tokens": 6144,
                "stop_token_ids": [200012],
                "concurrency": 48,
                "max_examples": 0,
                "allow_reasoning_fallback": False,
            },
            "suites": suites,
            "items": items,
        }

    perfect_res = compare_receipts(make_multi("stock"), make_multi("cand"), confidence=0.95, margin=0.02)
    macro_ci = perfect_res["macro_average"]["worst_case_mover_tango_ci"]
    assert macro_ci is not None
    assert math.isclose(macro_ci[0], -macro_ci[1], abs_tol=1e-6)
    assert -0.009 < macro_ci[0] < -0.007  # ~ -0.0081 (-0.81 pp)
    assert perfect_res["macro_average"]["noninferior_worst_case"] is True

    # Anti-symmetry under arm swap with discordant small suite.
    fwd = compare_receipts(make_multi("stock"), make_multi("cand", extra_fail_suite="tool_use_100"), confidence=0.95)
    rev = compare_receipts(make_multi("cand", extra_fail_suite="tool_use_100"), make_multi("stock"), confidence=0.95)
    f_ci = fwd["macro_average"]["mover_tango_ci_assessable"]
    r_ci = rev["macro_average"]["mover_tango_ci_assessable"]
    assert math.isclose(f_ci[0], -r_ci[1], abs_tol=1e-5)
    assert math.isclose(f_ci[1], -r_ci[0], abs_tol=1e-5)

    # Withhold macro noninferiority when conditions are incomparable.
    incomp = compare_receipts(
        make_multi("stock", seed=42),
        make_multi("cand", seed=43),
        confidence=0.95,
        margin=0.02,
        allow_condition_mismatch=True,
    )
    assert incomp["macro_average"]["noninferiority_decision_status"] == "withheld_incomparable_conditions"
    assert incomp["macro_average"]["noninferior_assessable"] is None
    assert incomp["macro_average"]["noninferior_worst_case"] is None
    assert incomp["retention_gate"]["retention_recommendation"] == "withheld_incomparable_conditions"
    assert incomp["retention_gate"]["six_suite_primary_passed"] is None
    assert incomp["retention_gate"]["public_origin_sensitivity_passed"] is None
    assert incomp["retention_gate"]["per_suite_anticollapse_passed"] is None


@pytest.mark.parametrize(
    ("missing", "extra"),
    [
        (None, None),
        ("tool_use_100", None),
        ("ifeval_det", None),
        (None, "extra_general"),
        ("ifeval_det", "extra_general"),
    ],
    ids=["canonical-six", "five-public", "missing-public", "extra-suite", "wrong-six"],
)
def test_six_suite_claim_requires_exact_canonical_roster(missing: str | None, extra: str | None) -> None:
    roster = ["humaneval", "mbpp_sanitized", "gsm8k", "mmlu_400", "ifeval_det", "tool_use_100"]
    if missing:
        roster.remove(missing)
    if extra:
        roster.append(extra)
    fixtures = _locked_fixture_metadata_for_controls()

    def receipt(model: str, names: list[str]) -> dict:
        result = _make_receipt(model=model, statuses=[])
        result["suites"].clear()
        for name in names:
            meta = fixtures.get(name, {"rows": 200, "sha256": "a" * 64})
            suite = _make_receipt(model=model, statuses=["passed"] * meta["rows"], fixture_sha256=meta["sha256"])
            result["suites"][name] = suite["suites"]["gsm8k"]
            result["items"].extend({**item, "suite": name} for item in suite["items"])
        return result

    report = compare_receipts(receipt("stock", roster), receipt("candidate", roster[::-1]), margin=0.025)
    assert set(report["suites"]) == set(roster)
    assert report["macro_average"]["suite_count"] == len(roster)
    assert report["macro_average"]["noninferior_worst_case"] is True
    public = report["public_origin_macro_average"]
    assert public["noninferior_worst_case"] is True
    assert public["excluded_suites"] == (["tool_use_100"] if missing != "tool_use_100" else [])
    assert report["per_suite_anticollapse_diagnostic"]["passed_worst_case"] is True

    gate = report["retention_gate"]
    if missing or extra:
        assert gate["six_suite_primary_passed"] is None
        assert gate["public_general_claim_status"] == "withheld_noncanonical_suite_roster"
        assert gate["retention_recommendation"] == "withheld_noncanonical_suite_roster"
        expected_reasons = ["noncanonical_suite_roster"]
        if missing:
            expected_reasons.append(f"missing_canonical_suite:{missing}")
        if extra:
            expected_reasons.append(f"unexpected_suite:{extra}")
        assert gate["hold_reasons"] == expected_reasons
    else:
        assert gate["six_suite_primary_passed"] is True
        assert gate["retention_recommendation"] == "bounded_retention_corroborated"


def test_retention_gate_public_divergence_directional_gain_and_pause_semantics() -> None:
    fixtures = _locked_fixture_metadata_for_controls()

    def build_six(
        model: str,
        *,
        base_only_counts: dict[str, int] | None = None,
        cand_only_counts: dict[str, int] | None = None,
        transport_err_counts: dict[str, int] | None = None,
        role: str,
    ) -> dict:
        base_only_counts = base_only_counts or {}
        cand_only_counts = cand_only_counts or {}
        transport_err_counts = transport_err_counts or {}
        suites = {}
        items = []
        for sname, meta in fixtures.items():
            n = meta["rows"]
            bo = base_only_counts.get(sname, 0)
            co = cand_only_counts.get(sname, 0)
            te = transport_err_counts.get(sname, 0)
            assert bo + co + te <= n
            statuses = ["passed"] * n
            for i in range(bo):
                statuses[i] = "passed" if role == "base" else "failed"
            for i in range(bo, bo + co):
                statuses[i] = "failed" if role == "base" else "passed"
            for i in range(bo + co, bo + co + te):
                statuses[i] = "passed" if role == "base" else "transport_error"
            sc = {s: 0 for s in NORMALIZED_STATUSES}
            src_c = {s: 0 for s in CONTENT_SOURCES}
            for i, st in enumerate(statuses):
                sc[st] += 1
                src = "none" if st == "transport_error" else "content"
                src_c[src] += 1
                items.append(
                    {
                        "suite": sname,
                        "item_index": i,
                        "item_id": f"{sname}_{i}",
                        "passed": st == "passed",
                        "status": st,
                        "finish_reason": None if st == "transport_error" else "stop",
                        "content_source": src,
                    }
                )
            suites[sname] = {
                "fixture_sha256": meta["sha256"],
                "fixture_rows_total": n,
                "evaluated_rows": n,
                "status_counts": sc,
                "content_source_counts": src_c,
            }
        return {
            "schema": RECEIPT_SCHEMA,
            "requested_model": model,
            "observed_model_ids": [model],
            "conditions": {
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 6144,
                "stop_token_ids": [200012],
                "concurrency": 48,
                "max_examples": 0,
                "allow_reasoning_fallback": False,
            },
            "suites": suites,
            "items": items,
        }

    # 1. Directional-gain case on N=100 (tool_use_100):
    #    - 0/0 flips -> Tango 95% lower bound is -3.6993 pp (cannot clear -2.5 pp)
    #    - 0 base_only / 1 cand_only -> -2.7363 pp (cannot clear -2.5 pp)
    #    - 0 base_only / 2 cand_only -> -1.7733 pp (DOES clear -2.5 pp)
    for co, expected_lo, expected_clear in (
        (0, -0.036993, False),
        (1, -0.027363, False),
        (2, -0.017733, True),
    ):
        b = build_six("stock", cand_only_counts={"tool_use_100": co}, role="base")
        c = build_six("cand", cand_only_counts={"tool_use_100": co}, role="cand")
        rep = compare_receipts(b, c, confidence=0.95, margin=0.025)
        tu = rep["suites"]["tool_use_100"]
        assert tu["worst_case_tango_ci"][0] == expected_lo
        assert tu["noninferior_worst_case"] is expected_clear
        # All three corroborate bounded macro retention without certifying per-suite noninferiority.
        gate = rep["retention_gate"]
        assert gate["retention_recommendation"] == "bounded_retention_corroborated"
        assert gate["public_general_claim_status"] == "corroborated"
        assert gate["certifies_per_suite_noninferiority"] is False
        assert rep["per_suite_anticollapse_diagnostic"]["certifies_per_suite_noninferiority"] is False

    # 2. Public-only divergence:
    #    Public 5 suites each suffer a ~1.5-2.0 pp net loss (no suite breaches -5.0 pp),
    #    while private tool_use_100 has +12/100 directional gains pulling the 6-suite composite above -2.5 pp.
    #    Must NOT be called corroborated; must withhold public-general claim explicitly.
    div_bo = {"humaneval": 4, "mbpp_sanitized": 5, "gsm8k": 24, "mmlu_400": 9, "ifeval_det": 7}
    div_co = {"humaneval": 1, "mbpp_sanitized": 1, "gsm8k": 4, "mmlu_400": 1, "ifeval_det": 1, "tool_use_100": 12}
    rep_div = compare_receipts(
        build_six("stock", base_only_counts=div_bo, cand_only_counts=div_co, role="base"),
        build_six("cand", base_only_counts=div_bo, cand_only_counts=div_co, role="cand"),
        confidence=0.95,
        margin=0.025,
    )
    assert rep_div["macro_average"]["noninferior_worst_case"] is True
    assert rep_div["public_origin_macro_average"]["excluded_suites"] == ["tool_use_100"]
    assert rep_div["public_origin_macro_average"]["noninferior_worst_case"] is False
    assert rep_div["per_suite_anticollapse_diagnostic"]["passed_worst_case"] is True
    gate_div = rep_div["retention_gate"]
    assert gate_div["six_suite_primary_passed"] is True
    assert gate_div["public_origin_sensitivity_passed"] is False
    assert gate_div["per_suite_anticollapse_passed"] is True
    assert gate_div["retention_recommendation"] == "bounded_six_suite_only_public_claim_withheld"
    assert gate_div["public_general_claim_status"] == "withheld_public_sensitivity_missed"
    assert gate_div["hold_reasons"] == ["public_sensitivity_missed"]
    assert gate_div["certifies_per_suite_noninferiority"] is False

    # 3. Anti-collapse pause semantics:
    #    Primary 6-suite AND 5-public-suite BOTH clear -2.5 pp, but humaneval has a -6.10 pp drop (10/164)
    #    (or missing-data worst-case drop below -5.0 pp). Must pause overall retention recommendation.
    rep_pause = compare_receipts(
        build_six("stock", base_only_counts={"humaneval": 10}, cand_only_counts={"gsm8k": 25}, role="base"),
        build_six("cand", base_only_counts={"humaneval": 10}, cand_only_counts={"gsm8k": 25}, role="cand"),
        confidence=0.95,
        margin=0.025,
    )
    assert rep_pause["macro_average"]["noninferior_worst_case"] is True
    assert rep_pause["public_origin_macro_average"]["noninferior_worst_case"] is True
    diag = rep_pause["per_suite_anticollapse_diagnostic"]
    assert diag["passed_worst_case"] is False
    assert diag["breached_suites"] == ["humaneval"]
    assert diag["certifies_per_suite_noninferiority"] is False
    gate_pause = rep_pause["retention_gate"]
    assert gate_pause["retention_recommendation"] == "hold_suite_anticollapse_triggered"
    assert gate_pause["public_general_claim_status"] == "withheld_suite_anticollapse_triggered"
    assert gate_pause["hold_reasons"] == ["suite_anticollapse_triggered"]

    # Missing items pushing worst-case delta on tool_use_100 to -6.0 pp also pause via worst-case diagnostic.
    rep_miss_pause = compare_receipts(
        build_six("stock", transport_err_counts={"tool_use_100": 6}, role="base"),
        build_six("cand", transport_err_counts={"tool_use_100": 6}, role="cand"),
        confidence=0.95,
        margin=0.025,
    )
    assert rep_miss_pause["macro_average"]["noninferior_worst_case"] is True
    assert rep_miss_pause["public_origin_macro_average"]["noninferior_worst_case"] is True
    assert rep_miss_pause["per_suite_anticollapse_diagnostic"]["breached_suites"] == ["tool_use_100"]
    assert rep_miss_pause["retention_gate"]["six_suite_primary_passed"] is True
    assert rep_miss_pause["retention_gate"]["retention_recommendation"] == "hold_suite_anticollapse_triggered"

    # 4. Primary missed margin holds even if public sensitivity passes.
    rep_miss_primary = compare_receipts(
        build_six("stock", base_only_counts={"tool_use_100": 15}, role="base"),
        build_six("cand", base_only_counts={"tool_use_100": 15}, role="cand"),
        confidence=0.95,
        margin=0.025,
    )
    assert rep_miss_primary["macro_average"]["noninferior_worst_case"] is False
    assert rep_miss_primary["public_origin_macro_average"]["noninferior_worst_case"] is True
    assert rep_miss_primary["retention_gate"]["retention_recommendation"] == "hold_primary_missed_margin"
    assert rep_miss_primary["retention_gate"]["public_general_claim_status"] == "withheld_primary_missed_margin"
    assert rep_miss_primary["retention_gate"]["hold_reasons"] == ["primary_missed_margin", "suite_anticollapse_triggered"]


def test_open_tool_use_generator_and_locked_materializer(tmp_path: Path, monkeypatch, capsys) -> None:
    import hashlib
    from piguard.cli import materialize_general_fixtures as mgf
    from piguard.cli.generate_open_tool_use import generate_open_tool_use_bytes

    raw = generate_open_tool_use_bytes(seed=42)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == 100
    assert sum(1 for r in rows if r["expected_tool"] is not None) == 80
    assert sum(1 for r in rows if r["expected_tool"] is None) == 20
    lock = json.loads(GENERAL_FIXTURE_LOCK.read_text(encoding="utf-8"))
    tu_entry = lock["fixtures"]["tool_use_100.jsonl"]
    assert hashlib.sha256(raw).hexdigest() == tu_entry["sha256"]
    assert "gap" not in tu_entry

    # Verify materialize_general_fixtures restores tool_use_100.jsonl with 0 withheld when upstream mocks respond.
    monkeypatch.setattr(mgf, "get_source", lambda _url: b"stub")
    monkeypatch.setattr(
        mgf,
        "build",
        lambda name, _raw, entry: b"".join(
            json.dumps({"id": i}).encode("utf-8") + b"\n" for i in range(entry["rows"])
        ),
    )
    orig_check = mgf.check
    monkeypatch.setattr(
        mgf,
        "check",
        lambda name, contents, entry: orig_check(name, contents, entry)
        if name == mgf.TOOL_USE
        else None,
    )
    out_dir = tmp_path / "gen_out"
    rc = mgf.main(["--output", str(out_dir)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "complete"
    assert summary["withheld"] == {}
    assert summary["verified_items"] == 2566

