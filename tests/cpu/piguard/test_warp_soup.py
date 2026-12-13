"""CPU unit tests for WARP safetensors checkpoint weight averaging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piguard.tasks.warp_soup import merge_safetensors_checkpoints, parse_soup_spec


def test_parse_soup_spec_validation_and_normalization() -> None:
    parsed = parse_soup_spec("ckpts/a, ckpts/b, ckpts/c", "0.20, 0.45, 0.35")
    assert len(parsed) == 3
    assert parsed[0][0] == "ckpts/a"
    assert abs(sum(w for _, w in parsed) - 1.0) < 1e-12

    with pytest.raises(ValueError, match="equal length"):
        parse_soup_spec("ckpts/a,ckpts/b", "1.0")
    with pytest.raises(ValueError, match="strictly positive"):
        parse_soup_spec("ckpts/a,ckpts/b", "1.0,0.0")
    with pytest.raises(ValueError, match="sum to 1.0"):
        parse_soup_spec("ckpts/a,ckpts/b", "0.4,0.4")
    with pytest.raises(ValueError, match="Invalid soup weight"):
        parse_soup_spec("ckpts/a,ckpts/b", "0.5,abc")


def test_merge_safetensors_checkpoints_cross_shard_and_metadata(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")

    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    out_dir = tmp_path / "out_soup"
    src_a.mkdir()
    src_b.mkdir()

    # Create different shard splits between src_a and src_b and mixed dtypes.
    a_w0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    a_w1 = torch.tensor([10.0, 20.0], dtype=torch.float32)
    a_w2 = torch.tensor([5.0, -5.0], dtype=torch.bfloat16)

    b_w0 = torch.tensor([[3.0, 6.0], [7.0, 8.0]], dtype=torch.bfloat16)
    b_w1 = torch.tensor([20.0, 40.0], dtype=torch.float32)
    b_w2 = torch.tensor([1.0, 3.0], dtype=torch.bfloat16)

    st.save_file({"layer.0.weight": a_w0, "layer.0.bias": a_w1}, str(src_a / "model-00001-of-00002.safetensors"))
    st.save_file({"layer.1.weight": a_w2}, str(src_a / "model-00002-of-00002.safetensors"))

    st.save_file({"layer.0.weight": b_w0}, str(src_b / "model-00001-of-00002.safetensors"))
    st.save_file({"layer.0.bias": b_w1, "layer.1.weight": b_w2}, str(src_b / "model-00002-of-00002.safetensors"))

    (src_a / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}), encoding="utf-8")
    (src_a / "optimizer.pt").write_text("stale_opt", encoding="utf-8")
    (src_a / "rng_state_0.pth").write_text("stale_rng", encoding="utf-8")
    (src_a / "resume_adapter").mkdir()
    (src_a / "resume_adapter" / "adapter.bin").write_text("stale_adapter", encoding="utf-8")

    summary = merge_safetensors_checkpoints([(src_a, 0.25), (src_b, 0.75)], out_dir)
    assert summary["shards_written"] == 2
    assert summary["tensors_merged"] == 3
    assert (out_dir / "config.json").is_file()
    assert not (out_dir / "optimizer.pt").exists()
    assert not (out_dir / "rng_state_0.pth").exists()
    assert not (out_dir / "resume_adapter").exists()

    out_s1 = st.load_file(str(out_dir / "model-00001-of-00002.safetensors"))
    out_s2 = st.load_file(str(out_dir / "model-00002-of-00002.safetensors"))
    assert out_s1["layer.0.weight"].dtype == torch.bfloat16
    assert out_s1["layer.0.bias"].dtype == torch.float32
    assert out_s2["layer.1.weight"].dtype == torch.bfloat16

    exp_w0 = (0.25 * a_w0.to(torch.float32) + 0.75 * b_w0.to(torch.float32)).to(torch.bfloat16)
    exp_w1 = 0.25 * a_w1 + 0.75 * b_w1
    exp_w2 = (0.25 * a_w2.to(torch.float32) + 0.75 * b_w2.to(torch.float32)).to(torch.bfloat16)
    assert torch.equal(out_s1["layer.0.weight"], exp_w0)
    assert torch.allclose(out_s1["layer.0.bias"], exp_w1)
    assert torch.equal(out_s2["layer.1.weight"], exp_w2)

    # Verify mismatch guards.
    src_bad_shape = tmp_path / "src_bad_shape"
    src_bad_shape.mkdir()
    st.save_file(
        {
            "layer.0.weight": torch.zeros((2, 3), dtype=torch.bfloat16),
            "layer.0.bias": a_w1,
            "layer.1.weight": a_w2,
        },
        str(src_bad_shape / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        merge_safetensors_checkpoints([(src_a, 0.5), (src_bad_shape, 0.5)], tmp_path / "out_bad_shape")

    src_bad_key = tmp_path / "src_bad_key"
    src_bad_key.mkdir()
    st.save_file({"layer.0.weight": a_w0}, str(src_bad_key / "model.safetensors"))
    with pytest.raises(ValueError, match="Tensor key mismatch"):
        merge_safetensors_checkpoints([(src_a, 0.5), (src_bad_key, 0.5)], tmp_path / "out_bad_key")
