"""PPO: collect a rollout, estimate advantages with GAE, take clipped updates."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .model import ActorCritic


@dataclass(frozen=True)
class PPOConfig:
    n_steps: int = 128            # steps per environment per rollout
    gamma: float = 0.99           # discount
    gae_lambda: float = 0.95
    clip: float = 0.2             # PPO clip range for the probability ratio
    epochs: int = 4               # passes over each rollout
    minibatches: int = 4
    lr: float = 2.5e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


class Rollout:
    """``n_steps`` x ``n_envs`` transitions, kept on the training device."""

    def __init__(self, n_steps: int, n_envs: int, obs_shape, device):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.obs = torch.zeros((n_steps, n_envs, *obs_shape), device=device)
        self.actions = torch.zeros((n_steps, n_envs), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((n_steps, n_envs), device=device)
        self.values = torch.zeros((n_steps, n_envs), device=device)
        self.rewards = torch.zeros((n_steps, n_envs), device=device)
        self.dones = torch.zeros((n_steps, n_envs), device=device)   # episode ended at this step
        self.advantages = torch.zeros((n_steps, n_envs), device=device)
        self.returns = torch.zeros((n_steps, n_envs), device=device)

    def add(self, t, obs, actions, log_probs, values, rewards, dones) -> None:
        self.obs[t] = obs
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones

    def compute_advantages(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """Generalised advantage estimation.

        ``last_values`` is V of the observation after the final step. A reward
        on a timed-out step must already include the discounted value of the
        state the episode was cut off in (see ``train.collect``).
        """
        advantage = torch.zeros(self.n_envs, device=self.rewards.device)
        next_values = last_values
        for t in reversed(range(self.n_steps)):
            alive = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * alive - self.values[t]
            advantage = delta + gamma * lam * alive * advantage
            self.advantages[t] = advantage
            next_values = self.values[t]
        self.returns = self.advantages + self.values


def ppo_update(model: ActorCritic, optimizer: torch.optim.Optimizer, rollout: Rollout,
               cfg: PPOConfig) -> dict:
    """Several epochs of minibatch updates on one rollout. Returns mean losses."""
    n = rollout.n_steps * rollout.n_envs
    obs = rollout.obs.flatten(0, 1)
    actions = rollout.actions.flatten()
    old_log_probs = rollout.log_probs.flatten()
    advantages = rollout.advantages.flatten()
    returns = rollout.returns.flatten()
    batch = max(1, n // cfg.minibatches)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0,
             "clip_fraction": 0.0}
    n_updates = 0
    for _ in range(cfg.epochs):
        order = torch.randperm(n, device=obs.device)
        for start in range(0, n - batch + 1, batch):
            idx = order[start:start + batch]
            log_probs, entropy, values = model.evaluate_actions(obs[idx], actions[idx])
            adv = advantages[idx]
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            log_ratio = log_probs - old_log_probs[idx]
            ratio = log_ratio.exp()
            # The clipped objective: no extra credit for moving the policy
            # further than `clip` away from the one that collected the data.
            policy_loss = -torch.min(
                ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv).mean()
            value_loss = 0.5 * (values - returns[idx]).pow(2).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy_mean.item()
                stats["approx_kl"] += ((ratio - 1.0) - log_ratio).mean().item()
                stats["clip_fraction"] += ((ratio - 1.0).abs() > cfg.clip).float().mean().item()
            n_updates += 1
    return {k: v / max(1, n_updates) for k, v in stats.items()}
