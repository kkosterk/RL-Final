"""Level-6-only training with one thing changed, to see what makes it get stuck.

    python runs/run8/whatif.py <variant> <total steps>

    no_guards          level 6's map with the guards removed
    no_catch_penalty   being caught still ends the episode but costs nothing
    progress_x5        progress reward 0.1 per tile instead of 0.02
"""
import sys

import ppo.envs
from ppo.train import TrainConfig, train
from stealth import RewardConfig, StealthEnv, get_level
from stealth.levels import LevelSpec

variant, steps = sys.argv[1], int(sys.argv[2])
base = get_level(6)
REWARDS = {"no_catch_penalty": RewardConfig(caught=0.0), "progress_x5": RewardConfig(progress=0.1)}
assert variant == "no_guards" or variant in REWARDS


def make_env(level=1, reward=None, random_config=None, **kwargs):
    if variant == "no_guards":
        level = LevelSpec(6, base.name, base.walls, base.start_tiles, base.goal_tiles, (),
                          base.max_steps, False)
    return StealthEnv(level=level, reward=REWARDS.get(variant, reward), **kwargs)


ppo.envs.StealthEnv = make_env          # training and evaluation both build their envs here
train(TrainConfig(mode="level6", total_steps=steps, out="runs/run8", run_name=variant,
                  eval_every=100_000))
