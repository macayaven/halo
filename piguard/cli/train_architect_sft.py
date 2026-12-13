"""Wrapper launcher installing mixed-schema message sanitization and FlexAttention support before Halo SFT."""

from halo.entrypoints.script import with_distributed_teardown
from piguard.architect.sft_schema import install_sft_schema_fix
from piguard.tasks.flex_attention_patch import install_dynamic_flex_attention
from scripts.training.sft import main

install_sft_schema_fix()
install_dynamic_flex_attention()

if __name__ == "__main__":
    with_distributed_teardown(main)()
