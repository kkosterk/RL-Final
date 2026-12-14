import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import stealth
from stealth import DiscreteActions, RewardConfig, StealthEnv, stationary
from stealth.levels import GRID_H, GRID_W, LevelSpec, parse_map
from stealth.policies import ScriptedPolicy

from conftest import run_episode

ZERO = np.zeros(2, dtype=np.float32)
RIGHT = np.array([1.0, 0.0], dtype=np.float32)
ROW = 7                      # the row the test corridor runs along
Y = ROW + 0.5
GOAL_X = GRID_W - 2.5


def _corridor(guards=(), max_steps=200) -> LevelSpec:
    """An open room with the start on the left and the goal on the right."""
    rows = (["#" * GRID_W] + ["#" + "." * (GRID_W - 2) + "#"] * (GRID_H - 2)
            + ["#" * GRID_W])
    rows[ROW] = "#.S" + "." * (GRID_W - 6) + "G.#"
    walls, starts, goals = parse_map(rows)
    return LevelSpec(0, "test", walls, starts, goals, tuple(guards), max_steps)


@pytest.mark.parametrize("level", range(1, 7))
def test_gymnasium_api(level):
    check_env(StealthEnv(level=level), skip_render_check=True)


def test_observation_is_identical_in_shape_on_every_level():
    for level in range(1, 7):
        env = StealthEnv(level=level)
        obs, info = env.reset(seed=0)
        assert obs.shape == (5, 56, 80) and obs.dtype == np.float32
        assert obs.min() >= 0.0 and obs.max() <= 1.0
        assert env.observation_space.contains(obs)
        assert info["level"] == level and info["outcome"] is None
        assert obs[1].max() > 0.9 and obs[2].max() == 1.0    # agent and goal visible
        assert (obs[4].max() > 0) == bool(env.level.guards)  # danger zone iff guards


@pytest.mark.parametrize("level", [2, 5, 6, "random"])
def test_same_seed_same_episode(level):
    def rollout(seed):
        env = StealthEnv(level=level)
        frames = [env.reset(seed=seed)[0]]
        rng = np.random.default_rng(123)
        for _ in range(60):
            obs, _, terminated, truncated, _ = env.step(rng.uniform(-1, 1, 2))
            frames.append(obs)
            if terminated or truncated:
                break
        return np.stack(frames)

    a, b = rollout(7), rollout(7)
    assert a.shape == b.shape and np.array_equal(a, b)
    other_walls = not np.array_equal(rollout(7)[0][0], rollout(8)[0][0])
    assert other_walls == (level == "random")      # only the random level changes its map


def test_caught_exactly_inside_detection_radius():
    guard = stationary(10.0, Y, radius=1.5)
    env = StealthEnv(level=_corridor([guard]), reward=RewardConfig(progress=0.0))
    env.reset(seed=0)
    env.agent_pos = (2.5, Y)
    while True:
        _, reward, terminated, truncated, info = env.step(RIGHT)
        gap = math.hypot(env.agent_pos[0] - 10.0, env.agent_pos[1] - Y)
        if terminated:
            break
        assert gap >= 1.5 and info["outcome"] is None
        assert reward == pytest.approx(-0.005)
        assert not truncated
    assert gap < 1.5 and gap > 1.5 - env.agent_speed - 1e-9   # the first step inside
    assert info["outcome"] == "caught" and not info["is_success"]
    assert reward == pytest.approx(-1.005)


def test_goal_reached():
    env = StealthEnv(level=_corridor(), reward=RewardConfig(progress=0.0))
    env.reset(seed=0)
    env.agent_pos = (2.5, Y)
    total = 0.0
    while True:
        _, reward, terminated, truncated, info = env.step(RIGHT)
        total += reward
        if terminated or truncated:
            break
    assert terminated and info["outcome"] == "goal" and info["is_success"]
    assert reward == pytest.approx(1.0 - 0.005)
    assert total == pytest.approx(env.episode_return)
    assert math.hypot(env.agent_pos[0] - GOAL_X, env.agent_pos[1] - Y) < env.goal_radius


def test_timeout_truncates():
    env = StealthEnv(level=_corridor(max_steps=25))
    env.reset(seed=0)
    for step in range(1, 26):
        _, _, terminated, truncated, info = env.step(ZERO)
        assert not terminated
        assert truncated == (step == 25)
    assert info["outcome"] == "timeout" and info["steps"] == 25
    env = StealthEnv(level=1, max_steps=7)       # constructor override
    env.reset(seed=0)
    assert env.max_steps == 7


def test_progress_shaping_rewards_getting_closer():
    env = StealthEnv(level=_corridor(), reward=RewardConfig(step=0.0, progress=0.02))
    env.reset(seed=0)
    env.agent_pos = (5.5, Y)
    env._goal_dist = env._distance_to_goal()
    _, toward, *_ = env.step(RIGHT)
    _, away, *_ = env.step(-RIGHT)
    assert toward == pytest.approx(0.02 * env.agent_speed, rel=1e-6)
    assert away == pytest.approx(-toward)


def test_agent_steps_one_tile_at_a_time():
    env = StealthEnv(level=1)                    # the open room
    env.reset(seed=0)
    assert env.agent_pos[0] % 1 == 0.5 and env.agent_pos[1] % 1 == 0.5   # starts on a tile centre
    env.agent_pos = (9.5, 6.5)
    env.step(ZERO)
    assert env.agent_pos == (9.5, 6.5)                                   # zero waits
    for a, (dc, dr) in zip(stealth.DISCRETE_DIRECTIONS[1:],
                           [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]):
        env.agent_pos = (9.5, 6.5)
        env.step(a)
        assert env.agent_pos == (9.5 + dc, 6.5 + dr)                     # exactly one tile
    env.agent_pos = (9.5, 6.5)
    env.step(np.array([0.4, -0.3], dtype=np.float32))                    # too weak to count
    assert env.agent_pos == (9.5, 6.5)
    env.step(np.array([1.0, 1.0], dtype=np.float32))                     # a diagonal, not two tiles
    assert env.agent_pos == (10.5, 7.5)


def test_walls_stop_a_step_and_corners_cannot_be_cut():
    rows = ["#" * GRID_W] + ["#" + "." * (GRID_W - 2) + "#"] * (GRID_H - 2) + ["#" * GRID_W]
    rows[5] = "#.S..#...........G.#"            # one wall tile at (5, 5)
    env = StealthEnv(level=LevelSpec(0, "test", *parse_map(rows), (), 50))
    env.reset(seed=0)
    env.agent_pos = (4.5, 5.5)
    env.step(RIGHT)                             # straight into the wall
    assert env.agent_pos == (4.5, 5.5)
    env.agent_pos = (4.5, 4.5)
    env.step(np.array([1.0, 1.0], dtype=np.float32))    # into the wall tile diagonally
    assert env.agent_pos == (4.5, 4.5)
    env.agent_pos = (4.5, 5.5)
    env.step(np.array([1.0, -1.0], dtype=np.float32))   # past the wall's corner
    assert env.agent_pos == (4.5, 5.5)
    env.step(np.array([0.0, -1.0], dtype=np.float32))   # round it instead: up, then right
    env.step(RIGHT)
    assert env.agent_pos == (5.5, 4.5)
    env.agent_pos = (1.5, 1.5)
    env.step(np.array([-1.0, -1.0], dtype=np.float32))  # the outer wall
    assert env.agent_pos == (1.5, 1.5)


def test_set_level_applies_on_next_reset():
    env = StealthEnv(level=1)
    env.reset(seed=0)
    env.set_level(4)
    assert env.level.number == 1
    _, info = env.reset()
    assert info["level"] == 4 and len(env.guards) == 1
    _, info = env.reset(options={"level": 2})
    assert info["level"] == 2 and not env.guards
    with pytest.raises(ValueError):
        env.set_level(9)


def test_discrete_wrapper():
    env = DiscreteActions(StealthEnv(level=1))
    assert env.action_space.n == 9
    env.reset(seed=0)
    start = env.unwrapped.agent_pos
    env.step(0)
    assert env.unwrapped.agent_pos == start
    env.step(1)
    assert env.unwrapped.agent_pos == (start[0] + 1.0, start[1])
    for a in range(9):
        assert np.linalg.norm(stealth.DISCRETE_DIRECTIONS[a]) <= 1.0 + 1e-6


def test_registered_ids_and_rgb_render():
    env = gym.make("Stealth-L3-v0", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    assert frame.std() > 0          # something was drawn
    env.close()


@pytest.mark.parametrize("key", stealth.TEST_LEVELS)
def test_test_levels_can_be_played_like_any_other(key):
    six = StealthEnv(level=6)
    six.reset(seed=4)
    for env in (StealthEnv(level=key), gym.make(f"Stealth-L{key}-v0").unwrapped):
        obs, info = env.reset(seed=4)
        assert info["level"] == 6 and info["level_label"] == key
        assert info["level_name"] == stealth.TEST_LEVEL_NAMES[key]
        # Same start, goal and walls as level 6 on the same seed; other guards.
        assert env.agent_pos == six.agent_pos and env.goal_pos == six.goal_pos
        assert np.array_equal(obs[:3], six.observation()[:3])
        assert not np.array_equal(obs[3], six.observation()[3])
        assert obs.shape == six.observation_space.shape
    env = StealthEnv(level=6)
    env.set_level(key)                       # also reachable by switching level
    env.reset(seed=0)
    assert env.level.label == key
    with pytest.raises(ValueError):
        StealthEnv(level="6d")


def test_viewer_loop_runs_headless():
    import pygame
    from stealth import viewer

    pygame.display.init()
    for key in (pygame.K_o, pygame.K_o, pygame.K_v, pygame.K_t, pygame.K_EQUALS,
                pygame.K_SPACE, pygame.K_PERIOD, pygame.K_SPACE, pygame.K_n,
                pygame.K_r, pygame.K_5):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    stats = viewer.run(level=3, policy="scripted", seed=0, fps=0, episodes=2)
    assert stats[5]["episodes"] == 2 and stats[5]["goal"] == 2   # switched to level 5

    stats = viewer.run(level=3, policy="beeline", seed=0, fps=0, episodes=1)
    assert stats[3]["caught"] == 1


def test_scripted_policy_reports_when_it_has_no_safe_plan():
    # A guard whose radius covers the whole corridor mouth: no way through.
    rows = ["#" * GRID_W] * GRID_H
    rows[ROW] = "#.S" + "." * (GRID_W - 6) + "G.#"
    walls, starts, goals = parse_map(rows)
    level = LevelSpec(0, "blocked", walls, starts, goals, (stationary(10.5, Y),), 200)
    env = StealthEnv(level=level)
    policy = ScriptedPolicy(env)
    info = run_episode(env, policy, seed=0)
    assert not policy.solved and info["outcome"] == "caught"
