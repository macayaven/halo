"""Optional subprocess startup hook enabling dynamic FlexAttention compilation when requested."""

import os
import sys

if os.environ.get("PIGUARD_DYNAMIC_FLEX_ATTENTION") == "1":
    try:
        from piguard.tasks.flex_attention_patch import install_dynamic_flex_attention

        install_dynamic_flex_attention(strict=True)
    except Exception as exc:
        print(f"FATAL: failed to install dynamic FlexAttention runtime patch: {exc}", file=sys.stderr)
        raise SystemExit(1)
