"""Watch a trained policy in the stealth viewer.

    PPO_CHECKPOINT=runs/curriculum_seed0/checkpoints/level4.pt \\
        python -m stealth.viewer --level 4 --policy ppo.play:load

Set ``PPO_SAMPLE=1`` to sample actions instead of taking the most likely one.
"""
from __future__ import annotations

import os

import torch

from .envs import FrameStack
from .model import load_checkpoint


class PPOPolicy:
    """``policy(obs, info) -> action index``; keeps its own frame stack."""
    name = "ppo"

    def __init__(self, checkpoint, greedy: bool = True, device="cpu"):
        self.model, self.info = load_checkpoint(checkpoint, device)
        self.greedy = greedy
        self.device = device
        self._stack = None
        self._fresh = True

    def reset(self) -> None:
        self._fresh = True

    def __call__(self, obs, info) -> int:
        if self._stack is None:
            self._stack = FrameStack(self.model.n_stack, obs.shape)
        if self._fresh or info.get("steps", 1) == 0:      # first frame of an episode
            stacked = self._stack.reset(obs)
            self._fresh = False
        else:
            stacked = self._stack.push(obs)
        actions, _, _ = self.model.act(
            torch.as_tensor(stacked, device=self.device)[None], greedy=self.greedy)
        return int(actions[0])


def load(env) -> PPOPolicy:
    """Factory for ``--policy ppo.play:load``; the checkpoint comes from ``PPO_CHECKPOINT``."""
    path = os.environ.get("PPO_CHECKPOINT")
    if not path:
        raise SystemExit("set PPO_CHECKPOINT to a checkpoint file, e.g. "
                         "PPO_CHECKPOINT=runs/curriculum_seed0/checkpoints/final.pt")
    return PPOPolicy(path, greedy=os.environ.get("PPO_SAMPLE", "") in ("", "0"))
