"""Schema-preserving message sanitizer for Halo SFT on mixed tool-call and reasoning rows."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any


def strip_null_message_fields(messages: Any) -> Any:
    """Drop None-valued keys from message dicts so Jinja key-presence checks match JSONL."""
    if not isinstance(messages, list):
        return messages
    return [{k: v for k, v in m.items() if v is not None} if isinstance(m, dict) else m for m in messages]


def wrap_resolve_json_value(orig_fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Wrap ``resolve_json_value`` so list-of-message conversations shed Arrow-padded None keys."""
    if getattr(orig_fn, "_piguard_sft_sanitized", False):
        return orig_fn

    @functools.wraps(orig_fn)
    def wrapped(value: Any) -> Any:
        res = orig_fn(value)
        if isinstance(res, list) and res and isinstance(res[0], dict) and "role" in res[0]:
            return strip_null_message_fields(res)
        return res

    wrapped._piguard_sft_sanitized = True  # type: ignore[attr-defined]
    return wrapped


def install_sft_schema_fix() -> None:
    """Patch ``resolve_json_value`` in both conversation and text_rows modules idempotently."""
    import halo.data.conversation as conversation  # noqa: PLC0415
    import halo.data.pipeline.text_rows as text_rows  # noqa: PLC0415

    wrapped = wrap_resolve_json_value(conversation.resolve_json_value)
    conversation.resolve_json_value = wrapped
    text_rows.resolve_json_value = wrap_resolve_json_value(text_rows.resolve_json_value)
