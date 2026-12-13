"""Pure-CPU tests for the GPT-OSS vLLM parser plugin check and downstream general-eval handling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from piguard.cli import check_gptoss_parsers as parser_check
from piguard.cli import eval_general_regression as egr


def test_exact_plugins_run_all_15_fixtures_and_separate_paired_vs_missing_effects() -> None:
    report = parser_check.run_parser_check()
    assert report["schema"] == "piguard-gptoss-parser-check-v1"
    assert len(report["fixtures"]) == 15
    assert report["plugins"]["reasoning_parser_name"] == "openai_gptoss"
    assert report["plugins"]["tool_parser_name"] == "gpt_oss_text"
    assert len(report["plugins"]["reasoning_plugin_sha256"]) == 64
    assert len(report["plugins"]["tool_plugin_sha256"]) == 64

    # All token-level and streaming parity checks pass on the exact repo plugins.
    assert all(report["token_checks"].values())

    findings = report["findings"]
    assert all(findings["paired_plugins_baseline_pass"].values())

    # Effects that SURVIVE even when BOTH plugins are paired:
    surv = findings["survives_with_paired_plugins"]
    assert surv["plain_answer_without_channel_marker_dropped_to_reasoning_only"] is True
    assert surv["leading_final_word_stripped_in_paired_with_tools_only"] == {
        "paired_no_tools_preserves_identifier": True,
        "paired_with_tools_strips_final_prefix_from_identifier": True,
        "paired_with_tools_strips_final_prefix_from_finally_prose": True,
    }
    assert surv["cot_mentioning_to_functions_corrupts_both_paired_modes"] == {
        "paired_no_tools_leaks_to_functions_into_content": True,
        "paired_with_tools_fabricates_tool_call_from_final_code_braces": True,
    }
    assert surv["hallucinated_tool_name_prefix_rewritten_to_declared_tool"] is True

    # Effects that ONLY occur when one plugin is missing:
    missing = findings["only_when_one_plugin_missing"]
    assert missing["tool_only_leaks_incomplete_cot_into_content"] is True
    assert missing["tool_only_preserves_plain_answer_without_channel_marker"] is True
    assert missing["reasoning_only_drops_tool_extraction_and_leaks_raw_call_in_content"] is True


def test_paired_plugin_outputs_into_eval_general_regression_handle_reasoning_and_reasoning_content() -> None:
    report = parser_check.run_parser_check()
    by_id = {row["id"]: row["modes"] for row in report["fixtures"]}

    # 1. Valid final channel passes cleanly under --no_reasoning_fallback.
    valid_out = by_id["valid_final_channel_math_answer"]["paired_no_tools"]
    for key in ("reasoning", "reasoning_content"):
        msg = {"content": valid_out["content"], key: valid_out["reasoning"]}
        with patch.object(egr, "_post_chat_completion") as mock_post:
            def _fake_valid(*_args, _m=msg, **_kwargs):
                egr._LAST_CALL_META.http = {"finish_reason": "stop", "served_model": "gpt-oss-20b"}
                return _m, None

            mock_post.side_effect = _fake_valid
            text, err = egr._chat_completion_text(
                "http://127.0.0.1:8000/v1", "", "gpt-oss-20b", "6*7?", 0.0, 42, 6144, 30.0, None,
                allow_reasoning_fallback=False,
            )
            meta = egr._read_text_meta()
        assert err is None
        assert text == "#### 42"
        assert meta["content_source"] == "content"

    # 2. Incomplete CoT with finish_reason="length" is classified as length_truncated + reasoning_only
    #    under BOTH vLLM's "reasoning" field and legacy "reasoning_content" field.
    trunc_out = by_id["incomplete_cot_length_truncated"]["paired_no_tools"]
    assert trunc_out["content"] is None and trunc_out["reasoning"]
    for key in ("reasoning", "reasoning_content"):
        msg = {"content": trunc_out["content"], key: trunc_out["reasoning"]}
        with patch.object(egr, "_post_chat_completion") as mock_post:
            def _fake_trunc(*_args, _m=msg, **_kwargs):
                egr._LAST_CALL_META.http = {"finish_reason": "length", "served_model": "gpt-oss-20b"}
                return _m, None

            mock_post.side_effect = _fake_trunc
            text, err = egr._chat_completion_text(
                "http://127.0.0.1:8000/v1", "", "gpt-oss-20b", "derive", 0.0, 42, 6144, 30.0, None,
                allow_reasoning_fallback=False,
            )
            meta = egr._read_text_meta()
        assert text == ""
        assert err == "length_truncated"
        assert meta["content_source"] == "reasoning_only"
        assert egr._normalize_item_status(False, err, meta["finish_reason"]) == "truncated_length"

    # 3. Incomplete CoT with finish_reason="stop" (or plain answer lacking channel marker) is distinct
    #    from length truncation: empty_response + reasoning_only (not truncated_length).
    stop_out = by_id["plain_answer_without_channel_marker"]["paired_no_tools"]
    assert stop_out["content"] is None and stop_out["reasoning"] == "def add(a, b):\n    return a + b"
    with patch.object(egr, "_post_chat_completion") as mock_post:
        def _fake_stop(*_args, **_kwargs):
            egr._LAST_CALL_META.http = {"finish_reason": "stop", "served_model": "gpt-oss-20b"}
            return {"content": None, "reasoning": stop_out["reasoning"]}, None

        mock_post.side_effect = _fake_stop
        text, err = egr._chat_completion_text(
            "http://127.0.0.1:8000/v1", "", "gpt-oss-20b", "write add", 0.0, 42, 6144, 30.0, None,
            allow_reasoning_fallback=False,
        )
        meta = egr._read_text_meta()
    assert text == ""
    assert err == "empty_response"
    assert meta["content_source"] == "reasoning_only"
    assert egr._normalize_item_status(False, err, meta["finish_reason"]) == "empty_response"

    # 4. Paired tool call passes _eval_tool_use_row, and truncated tool call without args records length_truncated.
    cfg = argparse.Namespace(
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        model="gpt-oss-20b",
        temperature=0.0,
        seed=42,
        max_tokens=6144,
        request_timeout_s=30.0,
    )
    tool_row = {
        "id": "tool_1",
        "prompt": "Check NYC weather",
        "tools": parser_check.SAMPLE_TOOLS,
        "expected_tool": "get_weather",
        "expected_args": {"city": "NYC"},
    }
    glued_out = by_id["valid_tool_call_recipient_first_glued"]["paired_with_tools"]
    with patch.object(egr, "_post_chat_completion") as mock_post:
        def _fake_tool(*_args, **_kwargs):
            egr._LAST_CALL_META.http = {"finish_reason": glued_out["finish_reason"], "served_model": "gpt-oss-20b"}
            return {"content": glued_out["content"], "reasoning": glued_out["reasoning"], "tool_calls": glued_out["tool_calls"]}, None

        mock_post.side_effect = _fake_tool
        res = egr._eval_tool_use_row(tool_row, cfg, None)
    assert res["passed"] is True
    assert res["content_source"] == "tool_calls"

    with patch.object(egr, "_post_chat_completion") as mock_post:
        def _fake_tool_trunc(*_args, **_kwargs):
            egr._LAST_CALL_META.http = {"finish_reason": "length", "served_model": "gpt-oss-20b"}
            return {"content": None, "reasoning": "analysisStill choosing tool...", "tool_calls": []}, None

        mock_post.side_effect = _fake_tool_trunc
        res_trunc = egr._eval_tool_use_row(tool_row, cfg, None)
    assert res_trunc["passed"] is False
    assert res_trunc["error"] == "length_truncated"
    assert res_trunc["content_source"] == "reasoning_only"


def test_cli_writes_json_report(tmp_path: Path) -> None:
    out = tmp_path / "parser-check.json"
    rc = parser_check.main(["--output-json", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "piguard-gptoss-parser-check-v1"
    assert len(payload["fixtures"]) == 15
