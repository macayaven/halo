"""Wrapper launcher registering PiGuardEnvironment before running Halo eval_env.py."""

import piguard.environment.halo_env  # noqa: F401 - registers "piguard" in Halo environment registry
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
