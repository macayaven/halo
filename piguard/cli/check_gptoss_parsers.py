"""Pure-CPU deterministic known-final and tool-call fixture check for Halo's GPT-OSS vLLM parser plugins.

Executes the exact source files in ``docker/vllm/plugins/`` (``gpt_oss_reasoning_parser.py`` and
``gpt_oss_text_tool_parser.py``) without modifying them, using minimal typed stubs only for the
``vllm.*`` protocol classes imported at module load time. Evaluates every fixture across four
serving configurations so effects that survive with the *paired* plugins are separated from effects
that only appear when one plugin is missing:

  1. ``paired_no_tools``   -- ``openai_gptoss`` + ``gpt_oss_text``, no ``tools`` in request
                              (Controller V2, HumanEval, MBPP, GSM8K, MMLU, IFEval)
  2. ``paired_with_tools`` -- ``openai_gptoss`` + ``gpt_oss_text``, ``tools`` + ``tool_choice="auto"``
                              (Architect, ``tool_use_100``, matched-20B tool canaries)
  3. ``reasoning_only``    -- ``openai_gptoss`` without ``gpt_oss_text``
  4. ``tool_only``         -- ``gpt_oss_text`` without ``openai_gptoss``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import re as stdlib_re
import sys
import types
from typing import Any

SCHEMA = "piguard-gptoss-parser-check-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGINS_DIR = REPO_ROOT / "docker" / "vllm" / "plugins"
REASONING_PLUGIN_PATH = PLUGINS_DIR / "gpt_oss_reasoning_parser.py"
TOOL_PLUGIN_PATH = PLUGINS_DIR / "gpt_oss_text_tool_parser.py"

# Exact pinned o200k_harmony token IDs from docker/vllm/plugins/verify_gptoss_plugins.py.
HARMONY_IDS: dict[str, list[int]] = {
    "<|start|>assistant": [200006, 173781],
    "<|channel|>": [200005],
    "<|message|>": [200008],
    "<|end|>": [200007],
    "<|call|>": [200012],
    "<|return|>": [200002],
    "analysis<|message|>": [35644, 200008],
    "<|channel|>final": [200005, 17196],
    "<|channel|>analysis<|message|>": [200005, 35644, 200008],
    "<|channel|>final<|message|>": [200005, 17196, 200008],
    "<|channel|>commentary<|message|>": [200005, 12606, 815, 200008],
    "<|end|><|start|>assistant<|channel|>final<|message|>": [200007, 200006, 173781, 200005, 17196, 200008],
}

SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_sample_word",
            "description": "Read a sample word from an in-memory fixture.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "metric": {"type": "boolean"}},
                "required": ["city"],
            },
        },
    },
]


@dataclass
class _StubDeltaMessage:
    reasoning: str | None = None
    content: str | None = None


@dataclass
class _StubFunctionCall:
    name: str
    arguments: str


@dataclass
class _StubToolCall:
    id: str
    function: _StubFunctionCall
    type: str = "function"


@dataclass
class _StubExtractedToolCallInformation:
    tools_called: bool
    tool_calls: list[_StubToolCall]
    content: str | None


@dataclass
class _StubChatCompletionRequest:
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = None


class _StubReasoningParserManager:
    registry: dict[str, type] = {}

    @classmethod
    def register_module(cls, names: list[str], force: bool = False):
        def _decorator(target_cls: type) -> type:
            for name in names:
                cls.registry[name] = target_cls
            return target_cls

        return _decorator


class _StubToolParserManager:
    registry: dict[str, type] = {}

    @classmethod
    def register_module(cls, names: list[str], force: bool = False):
        def _decorator(target_cls: type) -> type:
            for name in names:
                cls.registry[name] = target_cls
            return target_cls

        return _decorator


class _StubGptOssReasoningParser:
    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        self.model_tokenizer = tokenizer


class _StubToolParser:
    def __init__(self, tokenizer: Any = None, *args: Any, **kwargs: Any) -> None:
        self.model_tokenizer = tokenizer


class _PinnedTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(HARMONY_IDS[text])


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_exact_plugins() -> tuple[type, type, dict[str, Any]]:
    """Load the exact repo vLLM parser plugins with minimal vllm.* protocol stubs."""
    if not REASONING_PLUGIN_PATH.is_file() or not TOOL_PLUGIN_PATH.is_file():
        raise FileNotFoundError(f"Expected GPT-OSS vLLM plugins under {PLUGINS_DIR}")

    saved_modules: dict[str, types.ModuleType | None] = {}
    injected: list[str] = []

    def _inject(name: str, mod: types.ModuleType) -> None:
        if name not in saved_modules:
            saved_modules[name] = sys.modules.get(name)
        sys.modules[name] = mod
        injected.append(name)

    try:
        try:
            import regex as real_regex

            regex_backend = f"regex=={getattr(real_regex, '__version__', 'installed')}"
        except ImportError:
            # Every pattern in both plugins uses standard Python re syntax; mark explicitly when shimmed.
            _inject("regex", stdlib_re)
            regex_backend = "stdlib_re_shim"

        # Minimal vllm.* package tree solely for the classes imported by the two plugins.
        for pkg_name in (
            "vllm",
            "vllm.entrypoints",
            "vllm.entrypoints.generate",
            "vllm.entrypoints.generate.base",
            "vllm.entrypoints.openai",
            "vllm.entrypoints.openai.chat_completion",
            "vllm.reasoning",
            "vllm.tool_parsers",
        ):
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            _inject(pkg_name, pkg)

        gen_proto = types.ModuleType("vllm.entrypoints.generate.base.protocol")
        gen_proto.DeltaMessage = _StubDeltaMessage  # type: ignore[attr-defined]
        gen_proto.ExtractedToolCallInformation = _StubExtractedToolCallInformation  # type: ignore[attr-defined]
        gen_proto.FunctionCall = _StubFunctionCall  # type: ignore[attr-defined]
        gen_proto.ToolCall = _StubToolCall  # type: ignore[attr-defined]
        _inject("vllm.entrypoints.generate.base.protocol", gen_proto)

        chat_proto = types.ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
        chat_proto.ChatCompletionRequest = _StubChatCompletionRequest  # type: ignore[attr-defined]
        _inject("vllm.entrypoints.openai.chat_completion.protocol", chat_proto)

        vllm_logger = types.ModuleType("vllm.logger")
        vllm_logger.init_logger = lambda name: logging.getLogger(name)  # type: ignore[attr-defined]
        _inject("vllm.logger", vllm_logger)

        reasoning_mod = sys.modules["vllm.reasoning"]
        reasoning_mod.ReasoningParserManager = _StubReasoningParserManager  # type: ignore[attr-defined]

        gptoss_base = types.ModuleType("vllm.reasoning.gptoss_reasoning_parser")
        gptoss_base.GptOssReasoningParser = _StubGptOssReasoningParser  # type: ignore[attr-defined]
        _inject("vllm.reasoning.gptoss_reasoning_parser", gptoss_base)

        abstract_tool = types.ModuleType("vllm.tool_parsers.abstract_tool_parser")
        abstract_tool.ToolParser = _StubToolParser  # type: ignore[attr-defined]
        abstract_tool.ToolParserManager = _StubToolParserManager  # type: ignore[attr-defined]
        _inject("vllm.tool_parsers.abstract_tool_parser", abstract_tool)

        _StubReasoningParserManager.registry.clear()
        _StubToolParserManager.registry.clear()

        r_spec = importlib.util.spec_from_file_location("_piguard_exact_reasoning_plugin", REASONING_PLUGIN_PATH)
        t_spec = importlib.util.spec_from_file_location("_piguard_exact_tool_plugin", TOOL_PLUGIN_PATH)
        assert r_spec is not None and r_spec.loader is not None
        assert t_spec is not None and t_spec.loader is not None

        r_mod = importlib.util.module_from_spec(r_spec)
        t_mod = importlib.util.module_from_spec(t_spec)
        r_spec.loader.exec_module(r_mod)
        t_spec.loader.exec_module(t_mod)

        reasoning_cls = _StubReasoningParserManager.registry["openai_gptoss"]
        tool_cls = _StubToolParserManager.registry["gpt_oss_text"]
        meta = {
            "reasoning_parser_name": "openai_gptoss",
            "reasoning_parser_class": reasoning_cls.__name__,
            "reasoning_plugin_path": str(REASONING_PLUGIN_PATH.relative_to(REPO_ROOT)),
            "reasoning_plugin_sha256": _sha256_file(REASONING_PLUGIN_PATH),
            "tool_parser_name": "gpt_oss_text",
            "tool_parser_class": tool_cls.__name__,
            "tool_plugin_path": str(TOOL_PLUGIN_PATH.relative_to(REPO_ROOT)),
            "tool_plugin_sha256": _sha256_file(TOOL_PLUGIN_PATH),
            "regex_backend": regex_backend,
        }
        return reasoning_cls, tool_cls, meta
    finally:
        for name in reversed(injected):
            prev = saved_modules.get(name)
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": getattr(tc, "type", "function"),
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        }
        for tc in tool_calls
    ]


def simulate_vllm_postprocess(
    raw_model_output: str,
    *,
    mode: str,
    finish_reason: str,
    reasoning_parser: Any,
    tool_parser: Any,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mirror vLLM's OpenAIServingChat non-streaming reasoning -> tool parser pipeline.

    Stage 1 (when reasoning parser is configured):
      ``reasoning, content = reasoning_parser.extract_reasoning(raw_model_output, request)``
    Stage 2 (when tool parser is configured AND request declares tools AND ``content`` is non-empty):
      ``info = tool_parser.extract_tool_calls(content, request)``
    """
    use_reasoning = mode in ("paired_no_tools", "paired_with_tools", "reasoning_only")
    use_tools_parser = mode in ("paired_with_tools", "tool_only")
    req_tools = tools if (mode in ("paired_with_tools", "tool_only", "reasoning_only") and tools) else None
    request = _StubChatCompletionRequest(tools=req_tools, tool_choice="auto" if req_tools else None)

    if use_reasoning:
        reasoning, content = reasoning_parser.extract_reasoning(raw_model_output, request)
    else:
        reasoning, content = None, raw_model_output

    tool_calls: list[dict[str, Any]] = []
    tools_called = False
    if use_tools_parser and req_tools and content:
        info = tool_parser.extract_tool_calls(content, request)
        tools_called = bool(info.tools_called)
        tool_calls = _serialize_tool_calls(info.tool_calls) if tools_called else []
        content = info.content

    # vLLM updates finish_reason to "tool_calls" when tools are extracted on a normal stop.
    effective_finish = "tool_calls" if (tools_called and finish_reason == "stop") else finish_reason
    return {
        "mode": mode,
        "finish_reason": effective_finish,
        "reasoning": reasoning,
        "content": content,
        "tools_called": tools_called,
        "tool_calls": tool_calls,
    }


@dataclass(frozen=True)
class ParserFixture:
    id: str
    category: str
    description: str
    raw_output: str
    raw_finish_reason: str
    tools: list[dict[str, Any]] = field(default_factory=lambda: SAMPLE_TOOLS)


FIXTURES: tuple[ParserFixture, ...] = (
    ParserFixture(
        id="valid_final_channel_fenced_code",
        category="valid_final",
        description="Standard Harmony-disabled analysis -> assistantfinal fenced Python code.",
        raw_output="analysisCheck bounds and write print(7).assistantfinal```python\nprint(7)\n```",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_final_channel_math_answer",
        category="valid_final",
        description="Standard analysis -> assistantfinal GSM8K-style answer.",
        raw_output="analysisCompute 6 * 7 = 42.assistantfinal#### 42",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_direct_to_final_no_analysis",
        category="valid_final",
        description="Turn going straight to <|channel|>final<|message|> (detokenizes as leading 'final').",
        raw_output="final```python\nprint(7)\n```",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_commentary_preamble_then_final",
        category="valid_final",
        description="Analysis followed by non-tool commentary channel then assistantfinal.",
        raw_output="analysisPlan carefully.assistantcommentaryFormatting code now.assistantfinal```python\nprint(7)\n```",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="incomplete_cot_length_truncated",
        category="incomplete_output",
        description="Model hits max_tokens inside analysis before opening final channel.",
        raw_output="analysisStill deriving the exact closed form for the final answer...",
        raw_finish_reason="length",
    ),
    ParserFixture(
        id="incomplete_cot_stopped_early",
        category="incomplete_output",
        description="Model emits <|return|> inside analysis without opening final channel.",
        raw_output="analysisThinking without opening the final channel.",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="plain_answer_without_channel_marker",
        category="edge_channel_omission",
        description="Plain Python answer emitted with neither analysis nor assistantfinal marker.",
        raw_output="def add(a, b):\n    return a + b",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_final_answer_starting_with_final_identifier",
        category="edge_boundary_word",
        description="Valid assistantfinal answer whose content starts with 'final_value = 7'.",
        raw_output="analysisCompute final value.assistantfinalfinal_value = 7\nprint(final_value)",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_final_answer_starting_with_finally_prose",
        category="edge_boundary_word",
        description="Valid assistantfinal prose answer starting with lowercase 'finally,'.",
        raw_output="analysisCheck instructions.assistantfinalfinally, the word is violet.",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="cot_mentions_to_functions_then_valid_final_with_braces",
        category="edge_cot_marker_leak",
        description="CoT mentions literal 'to=functions.read_sample_word', followed by clean assistantfinal code with braces.",
        raw_output=(
            "analysisDo not call to=functions.read_sample_word on this turn."
            'assistantfinal```python\ndata = {"ok": 1}\nprint(data)\n```'
        ),
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_tool_call_channel_first",
        category="valid_tool_call",
        description="Channel-first tool call: assistantcommentary to=functions.read_sample_word json{}.",
        raw_output="analysisNeed the sample word.assistantcommentary to=functions.read_sample_word json{}",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_tool_call_recipient_first_glued",
        category="valid_tool_call",
        description="Recipient-first tool call with glued channel suffix (to=functions.get_weathercommentary json{...}).",
        raw_output='analysisNeed weather.assistant to=functions.get_weathercommentary json{"city": "NYC"}',
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="valid_tool_call_python_literal_args",
        category="valid_tool_call",
        description="Tool call with Python-dict literal arguments coerced to JSON.",
        raw_output="analysisNeed metric weather.assistantcommentary to=functions.get_weather json{'city': 'NYC', 'metric': True}",
        raw_finish_reason="stop",
    ),
    ParserFixture(
        id="malformed_tool_call_unbalanced_json_truncated",
        category="malformed_tool_call",
        description="Tool call cut off before closing brace (length truncation).",
        raw_output='analysisCall tool.assistantcommentary to=functions.get_weather json{"city": "NYC"',
        raw_finish_reason="length",
    ),
    ParserFixture(
        id="hallucinated_tool_prefix_collision",
        category="edge_tool_name_resolution",
        description="Undeclared tool name sharing a declared tool prefix (read_sample_word_extra).",
        raw_output="analysisCall helper.assistantcommentary to=functions.read_sample_word_extra json{}",
        raw_finish_reason="stop",
    ),
)


def run_parser_check() -> dict[str, Any]:
    """Run all deterministic fixtures across all four plugin configurations and summarize findings."""
    reasoning_cls, tool_cls, meta = load_exact_plugins()
    reasoning_parser = reasoning_cls(_PinnedTokenizer())
    tool_parser = tool_cls(_PinnedTokenizer())

    modes = ("paired_no_tools", "paired_with_tools", "reasoning_only", "tool_only")
    fixture_results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, dict[str, Any]]] = {}

    for fx in FIXTURES:
        per_mode: dict[str, dict[str, Any]] = {}
        for mode in modes:
            per_mode[mode] = simulate_vllm_postprocess(
                fx.raw_output,
                mode=mode,
                finish_reason=fx.raw_finish_reason,
                reasoning_parser=reasoning_parser,
                tool_parser=tool_parser,
                tools=fx.tools,
            )
        by_id[fx.id] = per_mode
        fixture_results.append(
            {
                "id": fx.id,
                "category": fx.category,
                "description": fx.description,
                "raw_finish_reason": fx.raw_finish_reason,
                "modes": per_mode,
            }
        )

    # Check streaming parity on valid final channel and incomplete output.
    stream_valid = reasoning_parser.extract_reasoning_streaming(
        "analysisCheck bounds.",
        "analysisCheck bounds.assistantfinalprint(7)",
        "assistantfinalprint(7)",
        [],
        [],
        [],
    )
    stream_incomplete = reasoning_parser.extract_reasoning_streaming(
        "analysisStill",
        "analysisStill thinking",
        " thinking",
        [],
        [],
        [],
    )

    # Token-level checks using pinned Harmony token IDs.
    single_prompt = [200006, 1000, 200008, 1234, 200007] + HARMONY_IDS["<|start|>assistant"]
    final_turn = (
        single_prompt
        + HARMONY_IDS["<|channel|>analysis<|message|>"]
        + [1234, 1234]
        + HARMONY_IDS["<|end|>"]
        + HARMONY_IDS["<|start|>assistant"]
        + HARMONY_IDS["<|channel|>final<|message|>"]
        + [5678, 9012]
    )
    token_checks = {
        "prompt_leaves_reasoning_open": not reasoning_parser.is_reasoning_end(single_prompt),
        "final_opening_ends_reasoning": bool(reasoning_parser.is_reasoning_end(final_turn)),
        "extract_content_ids_after_final": reasoning_parser.extract_content_ids(final_turn) == [5678, 9012],
        "streaming_final_routes_content": stream_valid is not None and stream_valid.content == "print(7)",
        "streaming_incomplete_routes_reasoning_only": (
            stream_incomplete is not None
            and stream_incomplete.reasoning == " thinking"
            and stream_incomplete.content is None
        ),
    }

    # Explicit matrix separating effects that survive under PAIRED plugins vs single-plugin-missing only.
    findings = {
        "paired_plugins_baseline_pass": {
            "valid_final_fenced_code_ok": (
                by_id["valid_final_channel_fenced_code"]["paired_no_tools"]["content"] == "```python\nprint(7)\n```"
                and by_id["valid_final_channel_fenced_code"]["paired_with_tools"]["content"] == "```python\nprint(7)\n```"
            ),
            "valid_direct_to_final_ok": (
                by_id["valid_direct_to_final_no_analysis"]["paired_no_tools"]["content"] == "```python\nprint(7)\n```"
                and by_id["valid_direct_to_final_no_analysis"]["paired_with_tools"]["content"] == "```python\nprint(7)\n```"
            ),
            "incomplete_cot_gives_empty_content_and_populated_reasoning": (
                by_id["incomplete_cot_length_truncated"]["paired_no_tools"]["content"] is None
                and bool(by_id["incomplete_cot_length_truncated"]["paired_no_tools"]["reasoning"])
                and by_id["incomplete_cot_stopped_early"]["paired_no_tools"]["content"] is None
                and bool(by_id["incomplete_cot_stopped_early"]["paired_no_tools"]["reasoning"])
            ),
            "valid_tool_calls_channel_and_recipient_first_ok": (
                by_id["valid_tool_call_channel_first"]["paired_with_tools"]["tools_called"] is True
                and by_id["valid_tool_call_channel_first"]["paired_with_tools"]["tool_calls"][0]["function"]
                == {"name": "read_sample_word", "arguments": "{}"}
                and by_id["valid_tool_call_recipient_first_glued"]["paired_with_tools"]["tools_called"] is True
                and by_id["valid_tool_call_recipient_first_glued"]["paired_with_tools"]["tool_calls"][0]["function"]
                == {"name": "get_weather", "arguments": '{"city": "NYC"}'}
            ),
        },
        "survives_with_paired_plugins": {
            "plain_answer_without_channel_marker_dropped_to_reasoning_only": (
                by_id["plain_answer_without_channel_marker"]["paired_no_tools"]["content"] is None
                and by_id["plain_answer_without_channel_marker"]["paired_no_tools"]["reasoning"]
                == "def add(a, b):\n    return a + b"
                and by_id["plain_answer_without_channel_marker"]["paired_with_tools"]["content"] is None
            ),
            "leading_final_word_stripped_in_paired_with_tools_only": {
                "paired_no_tools_preserves_identifier": (
                    by_id["valid_final_answer_starting_with_final_identifier"]["paired_no_tools"]["content"]
                    == "final_value = 7\nprint(final_value)"
                ),
                "paired_with_tools_strips_final_prefix_from_identifier": (
                    by_id["valid_final_answer_starting_with_final_identifier"]["paired_with_tools"]["content"]
                    == "_value = 7\nprint(final_value)"
                ),
                "paired_with_tools_strips_final_prefix_from_finally_prose": (
                    by_id["valid_final_answer_starting_with_finally_prose"]["paired_with_tools"]["content"]
                    == "ly, the answer is violet."
                    or by_id["valid_final_answer_starting_with_finally_prose"]["paired_with_tools"]["content"]
                    == "ly, the word is violet."
                ),
            },
            "cot_mentioning_to_functions_corrupts_both_paired_modes": {
                "paired_no_tools_leaks_to_functions_into_content": (
                    "to=functions.read_sample_word"
                    in (by_id["cot_mentions_to_functions_then_valid_final_with_braces"]["paired_no_tools"]["content"] or "")
                ),
                "paired_with_tools_fabricates_tool_call_from_final_code_braces": (
                    by_id["cot_mentions_to_functions_then_valid_final_with_braces"]["paired_with_tools"]["tools_called"]
                    is True
                    and by_id["cot_mentions_to_functions_then_valid_final_with_braces"]["paired_with_tools"]["tool_calls"][0][
                        "function"
                    ]["name"]
                    == "read_sample_word"
                    and by_id["cot_mentions_to_functions_then_valid_final_with_braces"]["paired_with_tools"]["tool_calls"][0][
                        "function"
                    ]["arguments"]
                    == '{"ok": 1}'
                ),
            },
            "hallucinated_tool_name_prefix_rewritten_to_declared_tool": (
                by_id["hallucinated_tool_prefix_collision"]["paired_with_tools"]["tools_called"] is True
                and by_id["hallucinated_tool_prefix_collision"]["paired_with_tools"]["tool_calls"][0]["function"]["name"]
                == "read_sample_word"
            ),
        },
        "only_when_one_plugin_missing": {
            "tool_only_leaks_incomplete_cot_into_content": (
                by_id["incomplete_cot_length_truncated"]["tool_only"]["content"]
                == "analysisStill deriving the exact closed form for the final answer..."
                and by_id["incomplete_cot_length_truncated"]["paired_with_tools"]["content"] is None
            ),
            "tool_only_preserves_plain_answer_without_channel_marker": (
                by_id["plain_answer_without_channel_marker"]["tool_only"]["content"]
                == "def add(a, b):\n    return a + b"
                and by_id["plain_answer_without_channel_marker"]["paired_with_tools"]["content"] is None
            ),
            "reasoning_only_drops_tool_extraction_and_leaks_raw_call_in_content": (
                by_id["valid_tool_call_channel_first"]["reasoning_only"]["tools_called"] is False
                and "to=functions.read_sample_word"
                in (by_id["valid_tool_call_channel_first"]["reasoning_only"]["content"] or "")
                and by_id["valid_tool_call_channel_first"]["paired_with_tools"]["tools_called"] is True
            ),
        },
    }

    return {
        "schema": SCHEMA,
        "plugins": meta,
        "token_checks": token_checks,
        "findings": findings,
        "fixtures": fixture_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic pure-CPU GPT-OSS vLLM parser checks.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write full JSON report.")
    args = parser.parse_args(argv)

    report = run_parser_check()
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema": report["schema"],
        "plugins": report["plugins"],
        "token_checks": report["token_checks"],
        "findings": report["findings"],
        "fixture_count": len(report["fixtures"]),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
