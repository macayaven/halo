"""Schema-preserving projection wrapper for Halo Offline GRPO on mixed-key tool conversations."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any


def _strip_null_fields(messages: Any) -> Any:
    """Drop None-valued keys from message dicts so Jinja key-presence checks match JSONL."""
    if not isinstance(messages, list):
        return messages
    return [{k: v for k, v in m.items() if v is not None} if isinstance(m, dict) else m for m in messages]


def render_and_project_offline_grpo_row(row: dict[str, Any], *, base_fn: Any) -> dict[str, Any]:
    """Render one Offline GRPO row and project strictly to ``prompt``, ``completions``, and ``rewards``."""
    clean_row = dict(row)
    clean_row["prompt"] = _strip_null_fields(row.get("prompt"))
    clean_row["completions"] = [_strip_null_fields(c) for c in row.get("completions", [])]
    rendered = base_fn(clean_row)
    return {
        "prompt": rendered["prompt"],
        "completions": rendered["completions"],
        "rewards": rendered["rewards"],
    }


def wrap_coordinated_map_for_offline_grpo(orig_coordinated_map: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``coordinated_map`` so chat-template rendering updates Arrow features to strings."""
    if getattr(orig_coordinated_map, "_piguard_schema_wrapped", False):
        return orig_coordinated_map

    @functools.wraps(orig_coordinated_map)
    def wrapped(
        dataset: Any,
        map_fn: Callable[..., Any],
        desc: str | None = None,
        num_proc: int | None = None,
        cache_key_extras: dict[str, Any] | None = None,
        **map_kwargs: Any,
    ) -> Any:
        if desc != "Applying chat templates":
            kwargs: dict[str, Any] = dict(map_kwargs)
            if num_proc is not None:
                kwargs["num_proc"] = num_proc
            if cache_key_extras is not None:
                kwargs["cache_key_extras"] = cache_key_extras
            return orig_coordinated_map(dataset, map_fn, desc=desc, **kwargs)

        from datasets import DatasetDict, Features, List, Value  # noqa: PLC0415

        sample_split = next(iter(dataset.values())) if isinstance(dataset, DatasetDict) else dataset
        out_features = Features(
            {
                "prompt": Value("string"),
                "completions": List(Value("string")),
                "rewards": sample_split.features["rewards"],
            }
        )
        merged_extras = {**(cache_key_extras or {}), "output_schema": "rendered_str_v1"}
        kwargs = dict(map_kwargs)
        kwargs["remove_columns"] = list(sample_split.column_names)
        kwargs["features"] = out_features
        kwargs["cache_key_extras"] = merged_extras
        if num_proc is not None:
            kwargs["num_proc"] = num_proc
        return orig_coordinated_map(
            dataset,
            functools.partial(render_and_project_offline_grpo_row, base_fn=map_fn),
            desc=desc,
            **kwargs,
        )

    wrapped._piguard_schema_wrapped = True  # type: ignore[attr-defined]
    return wrapped


def install_offline_grpo_schema_fix() -> None:
    """Patch ``scripts.training.grpo.offline.coordinated_map`` idempotently."""
    import scripts.training.grpo.offline as offline_script  # noqa: PLC0415

    offline_script.coordinated_map = wrap_coordinated_map_for_offline_grpo(offline_script.coordinated_map)
