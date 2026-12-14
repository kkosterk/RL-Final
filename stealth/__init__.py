"""Stealth game environments for curriculum-learning experiments.

    import gymnasium as gym, stealth
    env = gym.make("Stealth-L4-v0")          # levels L1 .. L6
    env = gym.make("Stealth-L6a-v0")         # test levels L6a, L6b, L6c

or directly: ``stealth.StealthEnv(level=4)``, ``stealth.StealthEnv(level="6a")``. ``Stealth-Random-v0`` (or
``level="random"``) plays a new generated map every episode.
"""
from gymnasium.envs.registration import register

from .entities import GuardSpec, patrol, stationary
from .env import DISCRETE_DIRECTIONS, DiscreteActions, RewardConfig, StealthEnv
from .generator import RandomLevelConfig, generate_level
from .levels import (LEVEL_NAMES, N_LEVELS, RANDOM, TEST_LEVEL_NAMES, TEST_LEVELS,
                     LevelSpec, get_level)

__all__ = [
    "StealthEnv", "RewardConfig", "DiscreteActions", "DISCRETE_DIRECTIONS",
    "RandomLevelConfig", "generate_level", "LevelSpec", "get_level",
    "GuardSpec", "patrol", "stationary", "LEVEL_NAMES", "N_LEVELS", "RANDOM",
    "TEST_LEVELS", "TEST_LEVEL_NAMES",
]

for _n in range(1, N_LEVELS + 1):
    register(id=f"Stealth-L{_n}-v0", entry_point="stealth.env:StealthEnv",
             kwargs={"level": _n})
for _key in TEST_LEVELS:
    register(id=f"Stealth-L{_key}-v0", entry_point="stealth.env:StealthEnv",
             kwargs={"level": _key})
register(id="Stealth-Random-v0", entry_point="stealth.env:StealthEnv",
         kwargs={"level": RANDOM})
