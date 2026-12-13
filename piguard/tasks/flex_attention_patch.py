"""Runtime patch ensuring HuggingFace WrappedFlexAttention compiles with dynamic=True on variable-length sequences."""

from __future__ import annotations

_PATCHED = False


def install_dynamic_flex_attention(*, strict: bool = False) -> None:
    """Idempotently configure dynamic=True torch.compile and higher dynamo cache limits for FlexAttention."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import torch  # noqa: PLC0415
        import torch._dynamo  # noqa: PLC0415
        from transformers.integrations import flex_attention as hf_flex  # noqa: PLC0415
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Missing FlexAttention runtime dependency: {exc}") from exc
        return

    # Prevent dynamo recompilation exhaustion on variable prompt/completion lengths.
    for attr, val in (("recompile_limit", 128), ("cache_size_limit", 128), ("accumulated_cache_size_limit", 512)):
        if hasattr(torch._dynamo.config, attr):
            cur = getattr(torch._dynamo.config, attr)
            if isinstance(cur, int) and cur < val:
                setattr(torch._dynamo.config, attr, val)

    wrapped_cls = getattr(hf_flex, "WrappedFlexAttention", None)
    flex_fn = getattr(hf_flex, "flex_attention", None)
    if wrapped_cls is None or flex_fn is None:
        if strict:
            raise RuntimeError("transformers.integrations.flex_attention missing WrappedFlexAttention or flex_attention")
        _PATCHED = True
        return

    @torch.compiler.disable(recursive=False)
    def _dynamic_init(self, training):
        if not self._is_flex_compiled or training != self.training:
            self.training = training
            self._compiled_flex_attention = torch.compile(flex_fn, dynamic=True)
            self._is_flex_compiled = True

    wrapped_cls.__init__ = _dynamic_init
    wrapped_cls._is_flex_compiled = False
    wrapped_cls._compiled_flex_attention = None
    _PATCHED = True
