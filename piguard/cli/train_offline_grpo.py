"""Wrapper launcher fixing mixed-schema chat-template projection before running Halo Offline GRPO."""

from halo.entrypoints.script import with_distributed_teardown
from piguard.tasks.flex_attention_patch import install_dynamic_flex_attention
from piguard.tasks.offline_grpo_schema import install_offline_grpo_schema_fix
from scripts.training.grpo.offline import main

install_offline_grpo_schema_fix()
install_dynamic_flex_attention()

if __name__ == "__main__":
    with_distributed_teardown(main)()
