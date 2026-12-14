"""Level 6: random, but every wall and guard has to matter."""
import numpy as np
import pytest

from stealth import RandomLevelConfig, StealthEnv, generate_level
from stealth.geometry import grid_bfs, tile_center
from stealth.levels import GRID_H, GRID_W
from stealth.policies import ScriptedPolicy

from conftest import run_episode

N_SEEDS = 200


@pytest.fixture(scope="module")
def levels():
    cfg = RandomLevelConfig()
    return [generate_level(np.random.default_rng(s), cfg) for s in range(N_SEEDS)]


def test_random_levels_are_valid(levels):
    cfg = RandomLevelConfig()
    for seed, level in enumerate(levels):
        walls = level.walls
        assert walls.shape == (GRID_H, GRID_W)
        assert walls[0].all() and walls[-1].all() and walls[:, 0].all() and walls[:, -1].all()
        (start,), (goal,) = level.start_tiles, level.goal_tiles
        assert abs(start[0] - goal[0]) >= GRID_W - 8      # opposite ends of the map

        steps, _ = grid_bfs(walls, start)
        assert ((steps >= 0) == ~walls).all(), f"seed {seed}: free space not connected"

        assert cfg.n_guards[0] <= len(level.guards) <= cfg.n_guards[1], f"seed {seed}"
        traj, radii = level.guard_trajectory(level.max_steps)
        # Guards never walk through walls...
        cols = np.floor(traj[:, :, 0]).astype(int)
        rows = np.floor(traj[:, :, 1]).astype(int)
        assert not walls[rows, cols].any(), f"seed {seed}: guard inside a wall"
        # ...and never come near the spawn.
        sx, sy = tile_center(start)
        gap = np.hypot(traj[:, :, 0] - sx, traj[:, :, 1] - sy)
        assert (gap >= radii[None, :] + 1.0).all(), f"seed {seed}: unsafe spawn"
        for g in level.guards:
            assert cfg.guard_radius[0] <= g.radius <= cfg.guard_radius[1]


def test_walls_force_a_detour(levels):
    """Each wall is only kept if it lengthens the route by at least two tiles."""
    cfg = RandomLevelConfig()
    extra = []
    for seed, level in enumerate(levels):
        (start,), (goal,) = level.start_tiles, level.goal_tiles
        steps, _ = grid_bfs(level.walls, start)
        straight = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
        extra.append(int(steps[goal[1], goal[0]]) - straight)
        assert extra[-1] >= 2 * cfg.n_walls[0], f"seed {seed}: walls do not get in the way"
    print(f"walls add {np.mean(extra):.1f} tiles to the route on average "
          f"(min {min(extra)}, max {max(extra)})")


def test_every_guard_covers_the_route(levels):
    """Each guard's detection disc sweeps over a shortest route to the goal."""
    for seed, level in enumerate(levels):
        (start,), (goal,) = level.start_tiles, level.goal_tiles
        blocked = level.walls.copy()
        ys, xs = np.mgrid[0:GRID_H, 0:GRID_W] + 0.5
        traj, radii = level.guard_trajectory(level.max_steps)
        for i, g in enumerate(level.guards):
            # Tiles on some shortest route, given the stationary guards before this one.
            from_start, _ = grid_bfs(blocked, start)
            from_goal, _ = grid_bfs(blocked, goal)
            on_route = (from_start >= 0) & (
                from_start + from_goal == from_start[goal[1], goal[0]])
            px, py = xs[on_route], ys[on_route]
            gap = np.hypot(traj[:, i, 0, None] - px[None], traj[:, i, 1, None] - py[None])
            assert gap.min() < g.radius, f"seed {seed}: guard {i} is off the route"
            if g.is_stationary:
                x, y = g.waypoints[0]
                blocked |= np.hypot(xs - x, ys - y) < g.radius + 0.3


def test_guards_stop_the_direct_walk():
    """Walking the shortest path and ignoring the guards gets the agent caught."""
    env = StealthEnv(level="random")
    beeline = ScriptedPolicy(env, ignore_guards=True)
    outcomes = [run_episode(env, beeline, seed)["outcome"] for seed in range(N_SEEDS)]
    caught = outcomes.count("caught")
    print(f"direct walk caught on {caught}/{N_SEEDS} random levels")
    assert caught == N_SEEDS


def test_every_random_level_can_be_beaten():
    env = StealthEnv(level="random")
    solver = ScriptedPolicy(env)
    outcomes = [run_episode(env, solver, seed)["outcome"] for seed in range(N_SEEDS)]
    wins = outcomes.count("goal")
    print(f"solver beat {wins}/{N_SEEDS} random levels")
    assert wins == N_SEEDS


def test_random_levels_vary(levels):
    assert len({lvl.walls.tobytes() for lvl in levels}) > 0.95 * N_SEEDS
    assert len({lvl.goal_tiles for lvl in levels}) > 30
    assert {len(lvl.guards) for lvl in levels} == {1, 2, 3}
    guards = [g for lvl in levels for g in lvl.guards]
    assert any(g.is_stationary for g in guards)                      # stands on the route
    assert any(not g.is_stationary and not g.loop for g in guards)   # back and forth
    assert any(g.loop for g in guards)                               # circles a wall
    starts_left = sum(lvl.start_tiles[0][0] < GRID_W // 2 for lvl in levels)
    assert 0.3 * N_SEEDS < starts_left < 0.7 * N_SEEDS               # both directions


def test_same_seed_same_level():
    cfg = RandomLevelConfig()
    a = generate_level(np.random.default_rng(42), cfg)
    b = generate_level(np.random.default_rng(42), cfg)
    assert np.array_equal(a.walls, b.walls)
    assert (a.start_tiles, a.goal_tiles, a.guards) == (b.start_tiles, b.goal_tiles, b.guards)


def test_config_controls_guards():
    none = RandomLevelConfig(n_guards=(0, 0))
    still = RandomLevelConfig(n_guards=(1, 1), stationary_prob=1.0)
    moving = RandomLevelConfig(n_guards=(2, 2), stationary_prob=0.0)
    for seed in range(10):
        assert not generate_level(np.random.default_rng(seed), none).guards
        guards = generate_level(np.random.default_rng(seed), still).guards
        assert len(guards) == 1 and guards[0].is_stationary
        guards = generate_level(np.random.default_rng(seed), moving).guards
        assert len(guards) == 2 and not any(g.is_stationary for g in guards)
