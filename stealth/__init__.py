"""Stealth game environments for curriculum-learning experiments.

    import gymnasium as gym, stealth
    env = gym.make("Stealth-L4-v0")          # levels L1 .. L6

or directly: ``stealth.StealthEnv(level=4)``.
"""
from gymnasium.envs.registration import register

from .entities import GuardSpec, patrol, stationary
from .env import DISCRETE_DIRECTIONS, DiscreteActions, RewardConfig, StealthEnv
from .generator import RandomLevelConfig, generate_level
from .levels import LEVEL_NAMES, N_LEVELS, LevelSpec, get_level

__all__ = [
    "StealthEnv", "RewardConfig", "DiscreteActions", "DISCRETE_DIRECTIONS",
    "RandomLevelConfig", "generate_level", "LevelSpec", "get_level",
    "GuardSpec", "patrol", "stationary", "LEVEL_NAMES", "N_LEVELS",
]

for _n in range(1, N_LEVELS + 1):
    register(id=f"Stealth-L{_n}-v0", entry_point="stealth.env:StealthEnv",
             kwargs={"level": _n})
