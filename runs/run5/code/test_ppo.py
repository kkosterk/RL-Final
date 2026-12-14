import csv
import functools
import json

import numpy as np
import pytest
import torch

import ppo.envs
from ppo.algo import PPOConfig, Rollout, ppo_update
from ppo.envs import FrameStack, StackedEnv, StealthVec
from ppo.evaluate import evaluate
from ppo.model import N_ACTIONS, ActorCritic, load_checkpoint, save_checkpoint
from ppo.play import PPOPolicy
from ppo.train import Stage, TrainConfig, collect, parse_args, train
from stealth import RewardConfig, StealthEnv, get_level

OBS_SHAPE = (20, 56, 80)


@pytest.fixture
def short_episodes(monkeypatch):
    """Every episode times out after 20 steps, so untrained agents finish quickly."""
    monkeypatch.setattr(ppo.envs, "StealthEnv", functools.partial(StealthEnv, max_steps=20))


# ---------------------------------------------------------------- model
def test_model_shapes_and_size():
    model = ActorCritic()
    logits, values = model(torch.zeros(3, *OBS_SHAPE))
    assert logits.shape == (3, N_ACTIONS) == (3, 9)
    assert values.shape == (3,)
    assert sum(p.numel() for p in model.parameters()) == 1_247_850


def test_first_policy_is_close_to_uniform():
    logits, _ = ActorCritic()(torch.rand(4, *OBS_SHAPE))
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs, torch.full_like(probs, 1 / 9), atol=0.02)


def test_act_greedy_takes_the_most_likely_action():
    model = ActorCritic()
    obs = torch.rand(5, *OBS_SHAPE)
    actions, log_probs, _ = model.act(obs, greedy=True)
    logits, _ = model(obs)
    assert torch.equal(actions, logits.argmax(dim=-1))
    assert torch.allclose(log_probs, torch.log_softmax(logits, -1).max(dim=-1).values)


def test_checkpoint_round_trip(tmp_path):
    model = ActorCritic(n_stack=2)
    save_checkpoint(tmp_path / "p.pt", model, level=3, global_step=10, episodes=4)
    loaded, extra = load_checkpoint(tmp_path / "p.pt")
    assert extra["level"] == 3 and extra["global_step"] == 10 and extra["episodes"] == 4
    obs = torch.rand(2, 10, 56, 80)
    assert torch.equal(model(obs)[0], loaded(obs)[0])


# ---------------------------------------------------------------- envs
def test_frame_stack_keeps_the_newest_frame_last():
    stack = FrameStack(3, (1, 1, 1))
    assert stack.reset(np.full((1, 1, 1), 5.0)).ravel().tolist() == [5, 5, 5]
    stack.push(np.full((1, 1, 1), 6.0))
    assert stack.push(np.full((1, 1, 1), 7.0)).ravel().tolist() == [5, 6, 7]
    assert stack.push(np.full((1, 1, 1), 8.0)).ravel().tolist() == [6, 7, 8]


def test_stacked_env_matches_the_plain_env():
    stacked, plain = StackedEnv(4, n_stack=4), StealthEnv(level=4)
    obs = stacked.reset(seed=3)
    frame, _ = plain.reset(seed=3)
    assert obs.shape == OBS_SHAPE and obs.dtype == np.float32
    assert all(np.array_equal(obs[i:i + 5], frame) for i in (0, 5, 10, 15))
    obs, reward, *_ = stacked.step(1)                       # action 1 = move right
    frame2, reward2, *_ = plain.step(np.array([1.0, 0.0], dtype=np.float32))
    assert reward == reward2
    assert np.array_equal(obs[15:], frame2) and np.array_equal(obs[10:15], frame)


def test_vec_resets_finished_episodes_and_reports_them(short_episodes):
    vec = StealthVec(3, level=1, n_stack=4)
    obs = vec.reset(seeds=[0, 1, 2])
    assert obs.shape == (3, *OBS_SHAPE)
    stay = np.zeros(3, dtype=int)
    for _ in range(19):
        obs, rewards, terminated, truncated, finished = vec.step(stay)
        assert not finished and not truncated.any()
    before = obs.copy()
    obs, rewards, terminated, truncated, finished = vec.step(stay)
    assert truncated.all() and not terminated.any()
    assert [f["env"] for f in finished] == [0, 1, 2]
    for f in finished:
        assert f["outcome"] == "timeout" and f["steps"] == 20 and f["level"] == 1
        assert f["return"] == pytest.approx(-1.0)           # the timeout penalty, nothing else
        assert f["final_obs"].shape == OBS_SHAPE
    # The observation handed back belongs to the new episode: all four frames equal.
    assert all(np.array_equal(obs[:, :5], obs[:, i:i + 5]) for i in (5, 10, 15))
    assert vec.envs[0].env.steps == 0
    assert not np.array_equal(obs, before)


def test_vec_set_level_applies_from_the_next_reset():
    vec = StealthVec(2, level=1)
    vec.reset(seeds=[0, 1])
    vec.set_level(3)
    assert [e.env.level.number for e in vec.envs] == [1, 1]
    vec.reset()
    assert [e.env.level.number for e in vec.envs] == [3, 3]


# ---------------------------------------------------------------- PPO
def test_gae_matches_a_hand_computed_example():
    rollout = Rollout(3, 1, (1,), "cpu")
    rollout.rewards[:, 0] = torch.tensor([1.0, 2.0, 3.0])
    rollout.values[:, 0] = torch.tensor([0.5, 1.0, 1.5])
    rollout.dones[:, 0] = torch.tensor([0.0, 1.0, 0.0])     # an episode ends at step 1
    gamma, lam = 0.9, 0.8
    rollout.compute_advantages(torch.tensor([2.0]), gamma, lam)
    d2 = 3.0 + gamma * 2.0 - 1.5
    d1 = 2.0 - 1.0                                          # no bootstrap past the end
    d0 = 1.0 + gamma * 1.0 - 0.5
    expected = [d0 + gamma * lam * d1, d1, d2]              # and no carry-over into step 1
    assert rollout.advantages[:, 0].tolist() == pytest.approx(expected)
    assert rollout.returns[:, 0].tolist() == pytest.approx(
        [e + v for e, v in zip(expected, [0.5, 1.0, 1.5])])


def test_ppo_update_makes_rewarded_actions_more_likely():
    torch.manual_seed(0)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rollout = Rollout(16, 2, OBS_SHAPE, "cpu")
    obs = torch.rand(16, 2, *OBS_SHAPE)
    actions = torch.randint(0, N_ACTIONS, (16, 2))
    with torch.no_grad():
        logits, values = model(obs.flatten(0, 1))
        log_probs = torch.log_softmax(logits, -1).gather(1, actions.flatten()[:, None])
    rollout.obs[:] = obs
    rollout.actions[:] = actions
    rollout.log_probs[:] = log_probs.view(16, 2)
    rollout.values[:] = values.view(16, 2)
    rollout.advantages[:] = torch.where(actions == 0, 1.0, -1.0)   # action 0 was good
    rollout.returns = rollout.advantages + rollout.values

    def p_action0():
        with torch.no_grad():
            return torch.softmax(model(obs.flatten(0, 1))[0], -1)[:, 0].mean().item()

    before = p_action0()
    stats = ppo_update(model, optimizer, rollout, PPOConfig(n_steps=16, epochs=4, minibatches=2))
    assert p_action0() > before
    assert all(np.isfinite(v) for v in stats.values())
    assert set(stats) == {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"}


def test_collect_ends_timeouts_with_the_penalty_and_reports_episodes(short_episodes):
    model = ActorCritic()
    with torch.no_grad():                      # a critic that says 5.0 everywhere
        model.critic.weight.zero_()
        model.critic.bias.fill_(5.0)
    vec = StealthVec(2, level=1)
    obs = vec.reset(seeds=[0, 1])
    rollout = Rollout(25, 2, vec.obs_shape, "cpu")
    obs, episodes = collect(model, vec, obs, rollout, device="cpu")

    assert [(t, ep["env"], ep["outcome"]) for t, ep in episodes] == [
        (19, 0, "timeout"), (19, 1, "timeout")]
    assert rollout.dones[19].tolist() == [1.0, 1.0] and rollout.dones.sum() == 2
    # The timeout step carries the -1 penalty (plus a little progress reward)
    # and none of the critic's 5.0: a timeout is an ending, not a pause.
    assert (rollout.rewards[19] < -0.9).all() and (rollout.rewards[19] > -1.1).all()
    others = torch.cat([rollout.rewards[:19], rollout.rewards[20:]])
    assert (others.abs() < 0.1).all()
    assert rollout.values.eq(5.0).all()
    assert obs.shape == (2, *OBS_SHAPE)

    # So the advantage on the timeout step is just reward minus value.
    rollout.compute_advantages(model.value(torch.as_tensor(obs)), 0.99, 0.95)
    assert torch.allclose(rollout.advantages[19], rollout.rewards[19] - 5.0)


# ---------------------------------------------------------------- evaluation
def test_evaluate_is_repeatable_and_counts_every_episode(short_episodes):
    torch.manual_seed(0)
    model = ActorCritic()
    a = evaluate(model, level=6, episodes=5, n_envs=2)
    b = evaluate(model, level=6, episodes=5, n_envs=4)      # batching must not matter
    assert a == b
    assert a["level"] == 6 and a["episodes"] == 5 and a["greedy"] is True
    assert a["success_rate"] + a["caught_rate"] + a["timeout_rate"] == pytest.approx(1.0)
    assert 0 < a["mean_steps"] <= 20


def test_ppo_policy_restarts_its_frame_stack_each_episode(tmp_path):
    save_checkpoint(tmp_path / "p.pt", ActorCritic())
    policy = PPOPolicy(tmp_path / "p.pt")
    env = StealthEnv(level=4)
    obs, info = env.reset(seed=0)
    policy.reset()
    action = policy(obs, info)
    assert isinstance(action, int) and 0 <= action < N_ACTIONS
    first = policy._stack.get()
    obs, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    policy(obs, info)
    obs, info = env.reset(seed=0)              # new episode, reset() not called
    policy(obs, info)
    assert np.array_equal(policy._stack.get(), first)


# ---------------------------------------------------------------- training runs
def test_stage_counts_episodes_and_knows_when_a_level_is_learned():
    stage = Stage(level=2, start_step=0, start_episode=0, window=4)
    for outcome, ret in [("caught", -1.0), ("goal", 1.0), ("goal", 1.2), ("goal", 1.1)]:
        stage.add({"return": ret, "steps": 10, "outcome": outcome})
    assert not stage.learned(0.9) and stage.learned(0.75)
    stage.add({"return": 1.3, "steps": 10, "outcome": "goal"})       # pushes the miss out
    assert stage.learned(0.9)
    record = stage.training_record()
    assert record["episodes"] == 5 and record["outcomes"] == {"goal": 4, "caught": 1, "timeout": 0}
    assert record["mean_return"] == pytest.approx(3.6 / 5)
    assert record["last_window"] == {"episodes": 4, "mean_return": pytest.approx(1.15),
                                     "success_rate": 1.0}
    assert not Stage(2, 0, 0, window=4).learned(0.0)                 # needs a full window


def _tiny(tmp_path, **kwargs) -> TrainConfig:
    # 2 envs x 32 steps = 64 steps per update: longer than a 20-step episode, so
    # every update finishes at least one episode per environment.
    defaults = dict(out=str(tmp_path), device="cpu", n_envs=2, eval_every=128, eval_episodes=2,
                    stage_eval_episodes=2, ppo=PPOConfig(n_steps=32, epochs=1, minibatches=2))
    return TrainConfig(**{**defaults, **kwargs})


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_curriculum_run_records_every_level(tmp_path, short_episodes):
    # A cap of 64 steps sends the agent up one level per update.
    summary = train(_tiny(tmp_path, mode="curriculum", total_steps=448, level_step_cap=64))
    run = tmp_path / "curriculum_seed0"

    assert summary == json.loads((run / "summary.json").read_text())
    assert summary["finished"] and summary["total_steps"] == 448
    stages = summary["stages"]
    assert [s["level"] for s in stages] == [1, 2, 3, 4, 5, 6]
    assert [s["ended_because"] for s in stages] == ["step_cap"] * 5 + ["total_steps"]
    assert [s["steps"] for s in stages] == [64] * 5 + [128]
    assert [s["end_step"] for s in stages] == [64, 128, 192, 256, 320, 448]
    assert sum(s["episodes"] for s in stages) == summary["total_episodes"]
    assert all(s["episodes"] >= 2 for s in stages)
    assert [s["episodes_before"] for s in stages] == [
        sum(x["episodes"] for x in stages[:i]) for i in range(6)]
    for s in stages:
        assert s["eval"]["level"] == s["level"] and s["eval"]["episodes"] == 2
        assert s["eval_level6"]["level"] == 6
        assert s["training"]["episodes"] == s["episodes"]
        model, extra = load_checkpoint(run / s["policy"])
        assert extra["level"] == s["level"] and extra["global_step"] == s["end_step"]
    assert summary["final"]["reached_level6"] and summary["final"]["policy"] == "checkpoints/final.pt"
    assert (run / "checkpoints" / "final.pt").exists()

    episodes = _rows(run / "episodes.csv")
    assert len(episodes) == summary["total_episodes"]
    assert [int(r["episode"]) for r in episodes] == list(range(1, len(episodes) + 1))
    for s in stages:      # every episode is filed under the level it was played on
        mine = [r for r in episodes if s["start_step"] < int(r["global_step"]) <= s["end_step"]]
        assert len(mine) == s["episodes"] and {int(r["level"]) for r in mine} <= {s["level"]}

    evals = _rows(run / "evals.csv")
    stage_end = [r for r in evals if r["kind"] == "stage_end"]
    assert len(stage_end) == 5 * 2 + 1                     # own level + level 6; level 6 once
    periodic = [r for r in evals if r["kind"] == "periodic"]
    assert [int(r["global_step"]) for r in periodic] == [128, 256, 384]
    assert {r["level"] for r in periodic} == {"6"}
    assert [r["train_level"] for r in periodic] == ["2", "4", "6"]


def test_curriculum_moves_on_when_the_success_rate_is_reached(tmp_path, short_episodes):
    # A threshold of 0 is met as soon as the window (one episode) is full.
    summary = train(_tiny(tmp_path, mode="curriculum", total_steps=192, level_step_cap=10_000,
                          advance_success=0.0, advance_window=1))
    assert [(s["level"], s["ended_because"]) for s in summary["stages"]] == [
        (1, "success_threshold"), (2, "success_threshold"), (3, "total_steps")]
    assert summary["final"]["level_reached"] == 3 and not summary["final"]["reached_level6"]
    assert summary["final"]["eval_level6"]["level"] == 6


def test_level6_run_records_one_stage(tmp_path, short_episodes):
    summary = train(_tiny(tmp_path, mode="level6", total_steps=128, seed=3))
    run = tmp_path / "level6_seed3"
    assert [s["level"] for s in summary["stages"]] == [6]
    stage = summary["stages"][0]
    assert stage["ended_because"] == "total_steps" and stage["steps"] == 128
    assert stage["episodes"] == summary["total_episodes"] == len(_rows(run / "episodes.csv"))
    assert stage["eval"] == stage["eval_level6"] == summary["final"]["eval_level6"]
    assert {r["level"] for r in _rows(run / "episodes.csv")} == {"6"}
    assert (run / "checkpoints" / "level6.pt").exists()
    assert (run / "checkpoints" / "final.pt").exists()
    assert json.loads((run / "config.json").read_text())["mode"] == "level6"


def test_an_existing_run_is_not_overwritten_by_accident(tmp_path, short_episodes):
    cfg = _tiny(tmp_path, mode="level6", total_steps=64)
    train(cfg)
    with pytest.raises(FileExistsError):
        train(cfg)
    train(_tiny(tmp_path, mode="level6", total_steps=64, overwrite=True))


def test_command_line_defaults_match_the_config():
    assert parse_args([]) == TrainConfig()
    cfg = parse_args(["--mode", "level6", "--total-steps", "1000", "--gamma", "0.995",
                      "--n-steps", "64", "--level-step-cap", "500"])
    assert cfg.mode == "level6" and cfg.total_steps == 1000 and cfg.step_cap() == 500
    assert cfg.ppo.gamma == 0.995 and cfg.ppo.n_steps == 64
    assert TrainConfig(total_steps=800).step_cap() == 100


def test_environment_options(tmp_path, short_episodes):
    cfg = parse_args(["--timeout-penalty", "0", "--step-cost", "-0.001", "--fixed-maps",
                      "--last-level", "2"])
    assert cfg.reward().timeout == 0 and cfg.reward().step == -0.001
    assert cfg.levels() == [1, 2] and cfg.env_level(2) is get_level(2) and cfg.env_level(6) == 6
    assert TrainConfig().env_level(2) == 2 and TrainConfig().reward() == RewardConfig()

    # Old reward on the fixed maps, stopping at level 2.
    summary = train(_tiny(tmp_path, mode="curriculum", total_steps=128, level_step_cap=64,
                          timeout_penalty=0.0, step_cost=-0.001, fixed_maps=True, last_level=2))
    assert [(s["level"], s["ended_because"]) for s in summary["stages"]] == [
        (1, "step_cap"), (2, "total_steps")]
    rows = _rows(tmp_path / "curriculum_seed0" / "episodes.csv")
    timeouts = [float(r["return"]) for r in rows if r["outcome"] == "timeout"]
    assert timeouts and all(-0.1 < r < 0.1 for r in timeouts)     # no -1 at the limit
    assert summary["stages"][0]["eval"]["level"] == 1


def test_collect_can_bootstrap_timeouts(short_episodes):
    model = ActorCritic()
    with torch.no_grad():
        model.critic.weight.zero_()
        model.critic.bias.fill_(5.0)
    vec = StealthVec(2, level=1, reward=RewardConfig(timeout=0.0))
    obs = vec.reset(seeds=[0, 1])
    rollout = Rollout(25, 2, vec.obs_shape, "cpu")
    collect(model, vec, obs, rollout, device="cpu", bootstrap_gamma=0.99)
    assert (rollout.rewards[19] > 4.5).all()                  # 0.99 * 5.0 added at the cut-off
    assert rollout.dones[19].tolist() == [1.0, 1.0]

