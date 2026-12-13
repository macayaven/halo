"""Wrapper launcher registering PiGuardEnvironment before running Halo environmental GRPO."""

import piguard.environment.halo_env  # noqa: F401 - registers "piguard" in Halo environment registry
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
