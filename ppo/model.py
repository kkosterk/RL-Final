"""The CNN actor-critic.

Input: the last ``n_stack`` observations stacked on the channel axis,
``[n_stack * 5, 56, 80]``. A shared convolutional trunk turns it into 256
features; the actor head gives one score per discrete move and the critic head
gives the value of the state.

    conv 3x3 stride 1, 32   ->  32 x 56 x 80
    conv 3x3 stride 2, 64   ->  64 x 28 x 40
    conv 3x3 stride 2, 64   ->  64 x 14 x 20   (one cell per tile)
    conv 3x3 stride 2, 64   ->  64 x  7 x 10
    flatten, linear 256
    actor: linear 9         critic: linear 1
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Categorical

from stealth.env import DISCRETE_DIRECTIONS
from stealth.levels import GRID_H, GRID_W
from stealth.observation import N_CHANNELS, observation_shape

N_ACTIONS = len(DISCRETE_DIRECTIONS)


def _init(layer: nn.Module, gain: float) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, n_stack: int = 4, n_actions: int = N_ACTIONS, hidden: int = 256):
        super().__init__()
        self.n_stack = n_stack
        self.n_actions = n_actions
        self.hidden = hidden
        _, h, w = observation_shape(GRID_W, GRID_H)
        relu_gain = math.sqrt(2.0)
        self.trunk = nn.Sequential(
            _init(nn.Conv2d(n_stack * N_CHANNELS, 32, 3, stride=1, padding=1), relu_gain), nn.ReLU(),
            _init(nn.Conv2d(32, 64, 3, stride=2, padding=1), relu_gain), nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=2, padding=1), relu_gain), nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=2, padding=1), relu_gain), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.trunk(torch.zeros(1, n_stack * N_CHANNELS, h, w)).shape[1]
        self.fc = nn.Sequential(_init(nn.Linear(n_flat, hidden), relu_gain), nn.ReLU())
        # Small actor weights: the first policy is close to uniform.
        self.actor = _init(nn.Linear(hidden, n_actions), 0.01)
        self.critic = _init(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs ``[B, n_stack * 5, 56, 80]`` -> (action logits ``[B, 9]``, values ``[B]``)."""
        features = self.fc(self.trunk(obs))
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, greedy: bool = False):
        """Choose actions. Returns (actions, log-probabilities, values)."""
        logits, values = self(obs)
        dist = Categorical(logits=logits)
        actions = logits.argmax(dim=-1) if greedy else dist.sample()
        return actions, dist.log_prob(actions), values

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self(obs)[1]

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """For the PPO loss: (log-probabilities of ``actions``, entropy, values)."""
        logits, values = self(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values

    # ------------------------------------------------------------------
    def config(self) -> dict:
        return {"n_stack": self.n_stack, "n_actions": self.n_actions, "hidden": self.hidden}


def save_checkpoint(path, model: ActorCritic, **extra) -> None:
    """Write the policy and whatever describes it (level, steps, ...)."""
    torch.save({"model": model.state_dict(), "config": model.config(), **extra}, path)


def load_checkpoint(path, device="cpu") -> tuple[ActorCritic, dict]:
    """Returns (model in eval mode, the rest of the checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ActorCritic(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt.pop("model"))
    return model.eval(), ckpt
