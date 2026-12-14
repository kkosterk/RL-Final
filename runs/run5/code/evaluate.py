"""Score a policy on one level over a fixed set of episodes.

    python -m ppo.evaluate runs/curriculum_seed0/checkpoints/level4.pt --level 4

Evaluation episodes use their own seeds (``EVAL_SEED0`` upwards), so every
policy is scored on the same starts, goals, patrol phases and - on level 6 -
the same random maps, none of which are the ones training was seeded with.
The agent takes its most likely action (greedy) unless told otherwise.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from stealth.levels import N_LEVELS

from .envs import StackedEnv
from .model import ActorCritic, load_checkpoint

EVAL_SEED0 = 1_000_000


def eval_seeds(n: int) -> range:
    return range(EVAL_SEED0, EVAL_SEED0 + n)


@torch.no_grad()
def evaluate(model: ActorCritic, level, episodes: int = 100, device="cpu",
             n_envs: int = 16, greedy: bool = True, reward=None,
             random_config=None) -> dict:
    """Play ``episodes`` episodes of ``level`` (a number, or a ``LevelSpec`` for a
    fixed map); returns success rate, reward, etc."""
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
        "level": int(getattr(level, "number", level)),
        "episodes": n,
        "greedy": bool(greedy),
        "success_rate": outcomes.count("goal") / n,
        "caught_rate": outcomes.count("caught") / n,
        "timeout_rate": outcomes.count("timeout") / n,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_steps": float(np.mean(steps)),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ppo.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--level", type=int, default=N_LEVELS, choices=range(1, N_LEVELS + 1))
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
