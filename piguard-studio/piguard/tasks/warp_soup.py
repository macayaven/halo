"""CPU-only WARP checkpoint weight averaging for safetensors releases."""

from __future__ import annotations

import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any

_EXCLUDED_FILENAMES = {
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
    "resume_adapter.json",
}
_EXCLUDED_PREFIXES = ("rng_state", "resume_adapter", "checkpoint-", "_")


def parse_soup_spec(subdirs_csv: str, weights_csv: str) -> list[tuple[str, float]]:
    """Parse comma-separated checkpoint subdirs and positive normalized soup weights."""
    subdirs = [item.strip() for item in subdirs_csv.split(",") if item.strip()]
    raw_weights = [item.strip() for item in weights_csv.split(",") if item.strip()]
    if not subdirs or len(subdirs) != len(raw_weights):
        raise ValueError(
            f"Soup subdirs ({len(subdirs)}) and weights ({len(raw_weights)}) must be non-empty and equal length."
        )
    weights: list[float] = []
    for raw in raw_weights:
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid soup weight {raw!r}.") from exc
        if val <= 0.0:
            raise ValueError(f"Soup weights must be strictly positive, got {val}.")
        weights.append(val)

    total = sum(weights)
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"Soup weights must sum to 1.0 (+/- 1e-5), got {total:.6f}.")
    return [(subdir, weight / total) for subdir, weight in zip(subdirs, weights, strict=True)]


def _is_excluded_metadata(path: Path) -> bool:
    name = path.name
    if not path.is_file() or name.endswith(".safetensors"):
        return True
    if name in _EXCLUDED_FILENAMES:
        return True
    return any(name.startswith(prefix) for prefix in _EXCLUDED_PREFIXES)


def _index_source_shards(source_dir: Path, safe_open_fn: Any) -> tuple[list[Path], dict[str, Path]]:
    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No .safetensors shards found in {source_dir}")
    key_to_shard: dict[str, Path] = {}
    for shard_path in shards:
        with safe_open_fn(str(shard_path), framework="pt", device="cpu") as fh:
            for key in fh.keys():  # noqa: SIM118
                if key in key_to_shard:
                    raise RuntimeError(f"Duplicate tensor key {key!r} across shards in {source_dir}")
                key_to_shard[key] = shard_path
    return shards, key_to_shard


def merge_safetensors_checkpoints(
    sources: list[tuple[Path, float]],
    output_dir: Path,
) -> dict[str, Any]:
    """Stream-average matching safetensors checkpoints on CPU with float32 accumulation."""
    if not sources:
        raise ValueError("At least one (source_dir, weight) pair is required.")
    weights = [float(w) for _, w in sources]
    if any(w <= 0.0 for w in weights):
        raise ValueError(f"All soup weights must be strictly positive, got {weights}.")
    total_w = sum(weights)
    if abs(total_w - 1.0) > 1e-5:
        raise ValueError(f"Soup weights must sum to 1.0 (+/- 1e-5), got {total_w:.6f}.")
    norm_sources = [(Path(src), float(w) / total_w) for src, w in sources]

    for src_dir, _ in norm_sources:
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing source checkpoint directory: {src_dir}")

    import torch  # noqa: PLC0415
    from safetensors.torch import safe_open, save_file  # noqa: PLC0415

    primary_dir, _ = norm_sources[0]
    primary_shards, primary_key_map = _index_source_shards(primary_dir, safe_open)
    primary_keys = set(primary_key_map.keys())

    source_maps: list[dict[str, Path]] = [primary_key_map]
    for src_dir, _ in norm_sources[1:]:
        _, key_map = _index_source_shards(src_dir, safe_open)
        src_keys = set(key_map.keys())
        if src_keys != primary_keys:
            missing = sorted(primary_keys - src_keys)[:5]
            extra = sorted(src_keys - primary_keys)[:5]
            raise ValueError(f"Tensor key mismatch in {src_dir} vs {primary_dir}: missing={missing}, extra={extra}")
        source_maps.append(key_map)

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in primary_dir.iterdir():
        if not _is_excluded_metadata(item):
            shutil.copy2(item, output_dir / item.name)

    tensors_merged = 0
    for primary_shard in primary_shards:
        with ExitStack() as stack:
            primary_handle = stack.enter_context(safe_open(str(primary_shard), framework="pt", device="cpu"))
            shard_keys = list(primary_handle.keys())
            shard_meta = dict(primary_handle.metadata() or {})
            if "format" not in shard_meta:
                shard_meta["format"] = "pt"

            open_handles: dict[tuple[int, Path], Any] = {(0, primary_shard): primary_handle}
            merged_shard: dict[str, torch.Tensor] = {}

            for key in shard_keys:
                t0 = primary_handle.get_tensor(key)
                target_dtype = t0.dtype
                target_shape = t0.shape
                acc = t0.to(torch.float32) * norm_sources[0][1]

                for src_idx in range(1, len(norm_sources)):
                    shard_path = source_maps[src_idx][key]
                    handle_key = (src_idx, shard_path)
                    handle = open_handles.get(handle_key)
                    if handle is None:
                        handle = stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
                        open_handles[handle_key] = handle
                    ti = handle.get_tensor(key)
                    if ti.shape != target_shape:
                        raise ValueError(
                            f"Shape mismatch for tensor {key!r} in {norm_sources[src_idx][0]}: "
                            f"expected {tuple(target_shape)}, got {tuple(ti.shape)}"
                        )
                    acc.add_(ti.to(torch.float32), alpha=norm_sources[src_idx][1])

                merged_shard[key] = acc.to(target_dtype)
                tensors_merged += 1

            save_file(merged_shard, str(output_dir / primary_shard.name), metadata=shard_meta)

    return {
        "sources": [str(src) for src, _ in norm_sources],
        "weights": [round(w, 6) for _, w in norm_sources],
        "output_dir": str(output_dir),
        "shards_written": len(primary_shards),
        "tensors_merged": tensors_merged,
    }
