"""Train PPO on the stealth levels, with or without the curriculum.

    python -m ppo.train --mode curriculum     # levels 1 -> 6, moving on when each is learned
    python -m ppo.train --mode level6         # level 6 from the start (no curriculum)

Both modes get the same budget of environment steps (``--total-steps``) and are
scored on the same level-6 evaluation episodes at the same step counts, so the
two runs can be laid side by side.

The curriculum moves to the next level when the success rate over the last
``--advance-window`` training episodes reaches ``--advance-success``, or when
the level has used ``--level-step-cap`` steps (so a level it cannot learn does
not eat the whole budget). Level 6 then gets whatever budget is left.

Everything is written to ``runs/<run-name>/``:

    config.json     the settings of the run
    episodes.csv    every training episode: step, level, return, length, outcome
    evals.csv       every evaluation: periodic level-6 scores, and scores at the
                    end of each level
    summary.json    one record per level trained on - why it ended, episodes,
                    steps, training reward, evaluation scores, policy file -
                    and the final result
    checkpoints/    level<N>.pt: the policy as it was when level N ended
                    final.pt:    the policy at the end of the run
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from stealth.env import RewardConfig
from stealth.levels import LEVEL_NAMES, N_LEVELS, get_level

from .algo import PPOConfig, Rollout, ppo_update
from .envs import StealthVec
from .evaluate import evaluate
from .model import ActorCritic, save_checkpoint

MODES = ("curriculum", "level6")


@dataclass
class TrainConfig:
    mode: str = "curriculum"
    total_steps: int = 1_000_000      # environment steps, the same budget in both modes
    seed: int = 0
    out: str = "runs"
    run_name: str | None = None       # default: <mode>_seed<seed>
    overwrite: bool = False
    device: str = "auto"
    n_envs: int = 16
    n_stack: int = 4
    # Environment
    timeout_penalty: float = -1.0     # reward for running out of steps
    step_cost: float = 0.0            # reward for every step (negative = a cost)
    fixed_maps: bool = False          # levels 1-5 on their hand-made maps, not random ones
    last_level: int = N_LEVELS        # the curriculum stops at this level
    # Curriculum
    advance_success: float = 0.9      # success rate that counts as "learned"
    advance_window: int = 100         # ... over this many latest training episodes
    level_step_cap: int | None = None  # most steps on one of levels 1-5; default total / 8
    # Evaluation
    eval_every: int = 50_000          # steps between level-6 evaluations
    eval_episodes: int = 50           # episodes in those
    stage_eval_episodes: int = 100    # episodes when a level ends and at the end
    log_every: int = 10               # updates between progress lines
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def levels(self) -> list[int]:
        if self.mode == "curriculum":
            return list(range(1, self.last_level + 1))
        if self.mode == "level6":
            return [N_LEVELS]
        raise ValueError(f"mode must be one of {MODES}")

    def step_cap(self) -> int:
        return self.level_step_cap or max(1, self.total_steps // 8)

    def reward(self) -> RewardConfig:
        return RewardConfig(timeout=self.timeout_penalty, step=self.step_cost)

    def env_level(self, number: int):
        """What to hand the environment for level ``number``."""
        if self.fixed_maps and number < N_LEVELS:
            return get_level(number)
        return number


class Stage:
    """Running record of the training episodes on one level."""

    def __init__(self, level: int, start_step: int, start_episode: int, window: int):
        self.level = level
        self.start_step = start_step
        self.start_episode = start_episode
        self.start_time = time.time()
        self.episodes = 0
        self.return_sum = 0.0
        self.steps_sum = 0
        self.outcomes: Counter = Counter()
        self.window = window
        self.recent_returns: deque = deque(maxlen=window)
        self.recent_success: deque = deque(maxlen=window)

    def add(self, episode: dict) -> None:
        self.episodes += 1
        self.return_sum += episode["return"]
        self.steps_sum += episode["steps"]
        self.outcomes[episode["outcome"]] += 1
        self.recent_returns.append(episode["return"])
        self.recent_success.append(episode["outcome"] == "goal")

    def recent_success_rate(self) -> float | None:
        return float(np.mean(self.recent_success)) if self.recent_success else None

    def recent_mean_return(self) -> float | None:
        return float(np.mean(self.recent_returns)) if self.recent_returns else None

    def learned(self, threshold: float) -> bool:
        return (len(self.recent_success) == self.window
                and self.recent_success_rate() >= threshold)

    def training_record(self) -> dict:
        n = self.episodes
        return {
            "episodes": n,
            "mean_return": self.return_sum / n if n else None,
            "mean_steps": self.steps_sum / n if n else None,
            "success_rate": self.outcomes["goal"] / n if n else None,
            "outcomes": {k: self.outcomes[k] for k in ("goal", "caught", "timeout")},
            "last_window": {
                "episodes": len(self.recent_success),
                "mean_return": self.recent_mean_return(),
                "success_rate": self.recent_success_rate(),
            },
        }


class RunLog:
    """The files of one run."""

    EPISODE_FIELDS = ("episode", "global_step", "level", "return", "steps", "outcome", "success")
    EVAL_FIELDS = ("kind", "global_step", "train_episodes", "train_level", "level", "episodes",
                   "greedy", "success_rate", "caught_rate", "timeout_rate", "mean_return",
                   "std_return", "mean_steps")

    def __init__(self, cfg: TrainConfig):
        name = cfg.run_name or f"{cfg.mode}_seed{cfg.seed}"
        self.dir = Path(cfg.out) / name
        if self.dir.exists() and any(self.dir.iterdir()):
            if not cfg.overwrite:
                raise FileExistsError(
                    f"{self.dir} already holds a run; pass --overwrite or another --run-name")
            shutil.rmtree(self.dir)
        self.checkpoints = self.dir / "checkpoints"
        self.checkpoints.mkdir(parents=True)
        (self.dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self._episodes_file = open(self.dir / "episodes.csv", "w", newline="")
        self._episodes = csv.DictWriter(self._episodes_file, self.EPISODE_FIELDS)
        self._episodes.writeheader()
        self._evals_file = open(self.dir / "evals.csv", "w", newline="")
        self._evals = csv.DictWriter(self._evals_file, self.EVAL_FIELDS)
        self._evals.writeheader()

    def episode(self, number: int, global_step: int, ep: dict) -> None:
        self._episodes.writerow({
            "episode": number, "global_step": global_step, "level": ep["level"],
            "return": f"{ep['return']:.5f}", "steps": ep["steps"], "outcome": ep["outcome"],
            "success": int(ep["outcome"] == "goal")})

    def evaluation(self, kind: str, global_step: int, train_episodes: int, train_level: int,
                   result: dict) -> None:
        self._evals.writerow({"kind": kind, "global_step": global_step,
                              "train_episodes": train_episodes, "train_level": train_level,
                              **result})
        self._evals_file.flush()

    def summary(self, summary: dict) -> None:
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2))

    def flush(self) -> None:
        self._episodes_file.flush()

    def close(self) -> None:
        self._episodes_file.close()
        self._evals_file.close()


def collect(model: ActorCritic, vec: StealthVec, obs: np.ndarray, rollout: Rollout,
            device, bootstrap_gamma: float | None = None
            ) -> tuple[np.ndarray, list[tuple[int, dict]]]:
    """Fill ``rollout`` by running the policy. Returns the next observation and
    the episodes that finished, each with the rollout step it finished on.

    By default running out of steps is treated like the other two endings: the
    episode is over, with the environment's timeout penalty as its last
    reward, and nothing after it is counted.

    With ``bootstrap_gamma`` (the discount) a timeout is treated as a cut-off
    instead: the value of the state the agent was cut off in is added to that
    step's reward. That is the right reading when a timeout carries no penalty,
    but it makes standing still look almost free.
    """
    episodes = []
    for t in range(rollout.n_steps):
        obs_t = torch.as_tensor(obs, device=device)
        actions, log_probs, values = model.act(obs_t)
        obs, rewards, terminated, truncated, finished = vec.step(actions.cpu().numpy())
        rewards_t = torch.as_tensor(rewards, device=device).clone()
        timeouts = [f for f in finished if f["outcome"] == "timeout"]
        if bootstrap_gamma is not None and timeouts:
            final = torch.as_tensor(np.stack([f["final_obs"] for f in timeouts]), device=device)
            rewards_t[[f["env"] for f in timeouts]] += bootstrap_gamma * model.value(final)
        dones = torch.as_tensor(terminated | truncated, dtype=torch.float32, device=device)
        rollout.add(t, obs_t, actions, log_probs, values, rewards_t, dones)
        episodes.extend((t, f) for f in finished)
    return obs, episodes


def train(cfg: TrainConfig) -> dict:
    """Run one training run; returns the summary that is also written to disk."""
    levels = cfg.levels()
    if cfg.total_steps <= 0:
        raise ValueError("total_steps must be positive")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if cfg.device == "auto" else cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    log = RunLog(cfg)

    model = ActorCritic(n_stack=cfg.n_stack).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.lr, eps=1e-5)
    reward = cfg.reward()
    # A timeout with no penalty is a cut-off, not an ending (see ``collect``).
    bootstrap_gamma = cfg.ppo.gamma if reward.timeout == 0 else None
    vec = StealthVec(cfg.n_envs, cfg.env_level(levels[0]), cfg.n_stack, reward=reward)
    rollout = Rollout(cfg.ppo.n_steps, cfg.n_envs, vec.obs_shape, device)
    # Each environment is seeded once and then draws its episodes from its own RNG.
    obs = vec.reset(seeds=[cfg.seed * 1000 + i for i in range(cfg.n_envs)])

    started = time.time()
    global_step = 0
    total_episodes = 0
    updates = 0
    stage_index = 0
    stage = Stage(levels[0], 0, 0, cfg.advance_window)
    next_eval = cfg.eval_every
    summary = {
        "mode": cfg.mode, "seed": cfg.seed, "levels": levels, "finished": False,
        "total_steps": 0, "total_episodes": 0, "wall_seconds": 0.0,
        "stages": [], "final": None,
    }

    def run_eval(kind: str, level: int, episodes: int) -> dict:
        result = evaluate(model, cfg.env_level(level), episodes, device, n_envs=cfg.n_envs,
                          reward=reward)
        log.evaluation(kind, global_step, total_episodes, stage.level, result)
        return result

    def end_stage(reason: str) -> dict:
        """Score and save the policy as it is when a level ends."""
        own = run_eval("stage_end", stage.level, cfg.stage_eval_episodes)
        target = own if stage.level == N_LEVELS else run_eval(
            "stage_end", N_LEVELS, cfg.stage_eval_episodes)
        path = log.checkpoints / f"level{stage.level}.pt"
        save_checkpoint(path, model, mode=cfg.mode, seed=cfg.seed, level=stage.level,
                        global_step=global_step, episodes=total_episodes)
        record = {
            "level": stage.level,
            "name": LEVEL_NAMES[stage.level],
            "ended_because": reason,
            "start_step": stage.start_step,
            "end_step": global_step,
            "steps": global_step - stage.start_step,
            "episodes": stage.episodes,
            "episodes_before": stage.start_episode,
            "wall_seconds": time.time() - stage.start_time,
            "training": stage.training_record(),
            "eval": own,
            "eval_level6": target,
            "policy": str(path.relative_to(log.dir)),
        }
        summary["stages"].append(record)
        print(f"[level {stage.level} ended: {reason}] episodes {stage.episodes}  "
              f"steps {record['steps']}  eval success {own['success_rate']:.2f}  "
              f"eval return {own['mean_return']:+.3f}  "
              f"level-6 success {target['success_rate']:.2f}  -> {path}", flush=True)
        return record

    def write_summary() -> None:
        summary.update(total_steps=global_step, total_episodes=total_episodes,
                       wall_seconds=time.time() - started)
        log.summary(summary)

    print(f"mode {cfg.mode}  levels {levels}  total steps {cfg.total_steps}  device {device}  "
          f"-> {log.dir}", flush=True)
    try:
        while global_step < cfg.total_steps:
            step_before = global_step
            obs, episodes = collect(model, vec, obs, rollout, device, bootstrap_gamma)
            global_step += cfg.n_envs * cfg.ppo.n_steps
            for t, ep in episodes:
                total_episodes += 1
                stage.add(ep)
                log.episode(total_episodes, step_before + (t + 1) * cfg.n_envs, ep)
            log.flush()

            rollout.compute_advantages(model.value(torch.as_tensor(obs, device=device)),
                                       cfg.ppo.gamma, cfg.ppo.gae_lambda)
            losses = ppo_update(model, optimizer, rollout, cfg.ppo)
            updates += 1

            if updates % cfg.log_every == 0:
                rate = stage.recent_success_rate()
                ret = stage.recent_mean_return()
                print(f"step {global_step:>9}  level {stage.level}  episodes {total_episodes:>6}  "
                      f"success {'-' if rate is None else f'{rate:.2f}'}  "
                      f"return {'-' if ret is None else f'{ret:+.3f}'}  "
                      f"entropy {losses['entropy']:.3f}  kl {losses['approx_kl']:.4f}  "
                      f"{global_step / (time.time() - started):.0f} steps/s", flush=True)

            if global_step >= next_eval and global_step < cfg.total_steps:
                next_eval += cfg.eval_every
                run_eval("periodic", N_LEVELS, cfg.eval_episodes)
                save_checkpoint(log.checkpoints / "latest.pt", model, mode=cfg.mode,
                                seed=cfg.seed, level=stage.level, global_step=global_step,
                                episodes=total_episodes)

            # Is this level over?
            reason = None
            if global_step >= cfg.total_steps:
                reason = "total_steps"
            elif stage_index < len(levels) - 1:
                if stage.learned(cfg.advance_success):
                    reason = "success_threshold"
                elif global_step - stage.start_step >= cfg.step_cap():
                    reason = "step_cap"
            if reason is None:
                continue
            end_stage(reason)
            write_summary()
            if reason != "total_steps":
                # Next level: every environment starts a fresh episode on it.
                stage_index += 1
                stage = Stage(levels[stage_index], global_step, total_episodes,
                              cfg.advance_window)
                vec.set_level(cfg.env_level(stage.level))
                obs = vec.reset()

        final_path = log.checkpoints / "final.pt"
        save_checkpoint(final_path, model, mode=cfg.mode, seed=cfg.seed, level=stage.level,
                        global_step=global_step, episodes=total_episodes)
        last = summary["stages"][-1]
        summary["finished"] = True
        summary["final"] = {
            "level_reached": stage.level,
            "reached_level6": stage.level == N_LEVELS,
            "eval_level6": last["eval_level6"],
            "policy": str(final_path.relative_to(log.dir)),
        }
        write_summary()
    finally:
        log.close()

    final = summary["final"]["eval_level6"]
    print(f"done: {global_step} steps, {total_episodes} episodes, "
          f"level-6 success {final['success_rate']:.2f}, return {final['mean_return']:+.3f}  "
          f"-> {log.dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv=None) -> TrainConfig:
    d, p = TrainConfig(), PPOConfig()
    parser = argparse.ArgumentParser(prog="python -m ppo.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default=d.mode)
    parser.add_argument("--total-steps", type=int, default=d.total_steps)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--out", default=d.out, help="folder that holds the runs")
    parser.add_argument("--run-name", default=None, help="default: <mode>_seed<seed>")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing run of the same name")
    parser.add_argument("--device", default=d.device, help="auto, cpu or cuda")
    parser.add_argument("--n-envs", type=int, default=d.n_envs)
    parser.add_argument("--n-stack", type=int, default=d.n_stack)

    group = parser.add_argument_group("environment")
    group.add_argument("--timeout-penalty", type=float, default=d.timeout_penalty,
                       help="reward for running out of steps; with 0 a timeout is treated "
                            "as a cut-off and the value is bootstrapped")
    group.add_argument("--step-cost", type=float, default=d.step_cost,
                       help="reward for every step, e.g. -0.001")
    group.add_argument("--fixed-maps", action="store_true",
                       help="play levels 1-5 on their hand-made maps instead of random ones")
    group.add_argument("--last-level", type=int, default=d.last_level,
                       choices=range(1, N_LEVELS + 1),
                       help="stop the curriculum at this level")

    group = parser.add_argument_group("curriculum")
    group.add_argument("--advance-success", type=float, default=d.advance_success)
    group.add_argument("--advance-window", type=int, default=d.advance_window)
    group.add_argument("--level-step-cap", type=int, default=None,
                       help="most steps on one of levels 1-5 (default: total steps / 8)")

    group = parser.add_argument_group("evaluation")
    group.add_argument("--eval-every", type=int, default=d.eval_every)
    group.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    group.add_argument("--stage-eval-episodes", type=int, default=d.stage_eval_episodes)
    group.add_argument("--log-every", type=int, default=d.log_every)

    group = parser.add_argument_group("PPO")
    group.add_argument("--n-steps", type=int, default=p.n_steps)
    group.add_argument("--gamma", type=float, default=p.gamma)
    group.add_argument("--gae-lambda", type=float, default=p.gae_lambda)
    group.add_argument("--clip", type=float, default=p.clip)
    group.add_argument("--epochs", type=int, default=p.epochs)
    group.add_argument("--minibatches", type=int, default=p.minibatches)
    group.add_argument("--lr", type=float, default=p.lr)
    group.add_argument("--entropy-coef", type=float, default=p.entropy_coef)
    group.add_argument("--value-coef", type=float, default=p.value_coef)
    group.add_argument("--max-grad-norm", type=float, default=p.max_grad_norm)

    a = parser.parse_args(argv)
    ppo = PPOConfig(n_steps=a.n_steps, gamma=a.gamma, gae_lambda=a.gae_lambda, clip=a.clip,
                    epochs=a.epochs, minibatches=a.minibatches, lr=a.lr,
                    entropy_coef=a.entropy_coef, value_coef=a.value_coef,
                    max_grad_norm=a.max_grad_norm)
    return TrainConfig(
        mode=a.mode, total_steps=a.total_steps, seed=a.seed, out=a.out, run_name=a.run_name,
        overwrite=a.overwrite, device=a.device, n_envs=a.n_envs, n_stack=a.n_stack,
        timeout_penalty=a.timeout_penalty, step_cost=a.step_cost, fixed_maps=a.fixed_maps,
        last_level=a.last_level,
        advance_success=a.advance_success, advance_window=a.advance_window,
        level_step_cap=a.level_step_cap, eval_every=a.eval_every,
        eval_episodes=a.eval_episodes, stage_eval_episodes=a.stage_eval_episodes,
        log_every=a.log_every, ppo=ppo)


def main(argv=None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
