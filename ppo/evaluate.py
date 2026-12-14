"""Score a policy on one level over a fixed set of episodes.

    python -m ppo.evaluate runs/curriculum_seed0/checkpoints/level4.pt --level 4
    python -m ppo.evaluate runs/curriculum_seed0/checkpoints/final.pt --level 6a

``--level`` takes 1-6, or a test level 6a, 6b, 6c: the map of level 6 with
guards the agent was not trained on.

Evaluation episodes use their own seeds (``EVAL_SEED0`` upwards), so every
policy is scored on the same starts, goals and patrol phases, none of which
are the ones training was seeded with.
The agent takes its most likely action (greedy) unless told otherwise.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from stealth.levels import N_LEVELS, TEST_LEVELS

from .envs import StackedEnv
from .model import ActorCritic, load_checkpoint

EVAL_SEED0 = 1_000_000


def eval_seeds(n: int) -> range:
    return range(EVAL_SEED0, EVAL_SEED0 + n)


@torch.no_grad()
def evaluate(model: ActorCritic, level, episodes: int = 100, device="cpu",
             n_envs: int = 16, greedy: bool = True, reward=None,
             random_config=None) -> dict:
    """Play ``episodes`` episodes of ``level`` (1-6, a test level "6a"-"6c", or a
    ``LevelSpec``); returns success rate, reward, etc."""
    queue = iter(eval_seeds(episodes))
    envs = [StackedEnv(level, model.n_stack, reward, random_config)
            for _ in range(min(n_envs, episodes))]
    obs = np.stack([e.reset(next(queue)) for e in envs])
    active = np.ones(len(envs), dtype=bool)

    returns, steps, outcomes = [], [], []
    while active.any():
        idx = np.flatnonzero(active)
        actions, _, _ = model.act(torch.as_tensor(obs[idx], device=device), greedy=greedy)
        for i, action in zip(idx, actions.cpu().numpy()):
            o, _, terminated, truncated, info = envs[i].step(action)
            if terminated or truncated:
                returns.append(envs[i].env.episode_return)
                steps.append(info["steps"])
                outcomes.append(info["outcome"])
                seed = next(queue, None)
                if seed is None:
                    active[i] = False
                    continue
                o = envs[i].reset(seed)
            obs[i] = o

    n = len(outcomes)
    return {
        "level": _label(level),
        "episodes": n,
        "greedy": bool(greedy),
        "success_rate": outcomes.count("goal") / n,
        "caught_rate": outcomes.count("caught") / n,
        "timeout_rate": outcomes.count("timeout") / n,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_steps": float(np.mean(steps)),
    }


def _label(level):
    """6 for level 6, "6a" for a test level."""
    label = str(getattr(level, "label", level))
    return int(label) if label.isdigit() else label


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ppo.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--level", default=N_LEVELS,
                        choices=[*range(1, N_LEVELS + 1), *TEST_LEVELS],
                        type=lambda v: v if v in TEST_LEVELS else int(v))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--sample", action="store_true",
                        help="sample actions from the policy instead of taking the most likely")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model, _ = load_checkpoint(args.checkpoint, device)
    print(json.dumps(evaluate(model, args.level, args.episodes, device,
                              greedy=not args.sample), indent=2))


if __name__ == "__main__":
    main()
