"""Checks that each hand-made level actually poses the problem it is meant to."""
import numpy as np
import pytest

from stealth import StealthEnv
from stealth.entities import patrol_period, simulate_guards
from stealth.geometry import grid_bfs, grid_path, tile_center, tile_of
from stealth.levels import GRID_H, GRID_W, TEST_LEVELS, LevelSpec, get_level
from stealth.policies import ScriptedPolicy

from conftest import run_episode

SEEDS = range(60)
BEELINE = {"ignore_guards": True}      # walk the shortest path, ignore the guards


def one_goal(level: LevelSpec, goal) -> LevelSpec:
    """The same level with a single goal, to test each goal spot on its own."""
    return LevelSpec(level.number, level.name, level.walls, level.start_tiles, (goal,),
                     level.guards, level.max_steps, level.random_phase)


def outcomes(level, policy_kwargs=None, seeds=SEEDS):
    env = StealthEnv(level=level)
    policy = ScriptedPolicy(env, **(policy_kwargs or {}))
    return [run_episode(env, policy, s)["outcome"] for s in seeds]


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
@pytest.mark.parametrize("number", range(1, 7))
def test_map_is_well_formed(number):
    level = get_level(number)
    walls = level.walls
    assert walls.shape == (GRID_H, GRID_W)
    assert walls[0].all() and walls[-1].all() and walls[:, 0].all() and walls[:, -1].all()
    for start in level.start_tiles:
        steps, _ = grid_bfs(walls, start)
        for goal in level.goal_tiles:
            assert steps[goal[1], goal[0]] > 0, f"goal {goal} unreachable from {start}"
    for guard in level.guards:
        for x, y in guard.waypoints:
            assert not walls[int(y), int(x)]


def test_guard_counts():
    assert [len(get_level(n).guards) for n in range(1, 7)] == [0, 0, 1, 1, 2, 3]
    assert get_level(3).guards[0].is_stationary
    assert not any(g.is_stationary for n in (4, 5, 6) for g in get_level(n).guards)
    a, b = get_level(5).guards
    assert a.waypoints != b.waypoints          # two different routes
    # Level 6 is level 5 with one more patrol.
    assert get_level(6).guards[:2] == (a, b) and get_level(6).guards[2].waypoints != a.waypoints
    assert np.array_equal(get_level(6).walls, get_level(5).walls)


@pytest.mark.parametrize("number", range(1, 7))
def test_goal_moves_between_set_positions(number):
    level = get_level(number)
    assert len(level.goal_tiles) >= 3
    env = StealthEnv(level=number)
    seen = set()
    for seed in SEEDS:
        env.reset(seed=seed)
        seen.add(tile_of(*env.goal_pos))
    assert seen == set(level.goal_tiles)       # every spot gets used, and no others


@pytest.mark.parametrize("number", (3, 4, 5, 6))
def test_spawn_and_goals_are_never_inside_a_detection_radius(number):
    level = get_level(number)
    traj, radii = level.guard_trajectory(level.max_steps)   # covers the whole route
    for start in level.start_tiles:
        x, y = tile_center(start)
        gap = np.hypot(traj[:, :, 0] - x, traj[:, :, 1] - y)
        assert (gap > radii[None, :] + 1.0).all()
    for goal in level.goal_tiles:
        x, y = tile_center(goal)
        gap = np.hypot(traj[:, :, 0] - x, traj[:, :, 1] - y)
        assert (gap > radii[None, :]).all(), f"goal {goal} can be covered by a guard"


def _count_separate_routes(level: LevelSpec, avoid_guards: bool) -> int:
    """How many routes exist that share no tile (away from the start and goal)."""
    start, goal = level.start_tiles[0], level.goal_tiles[0]
    blocked = level.walls.copy()
    if avoid_guards:
        ys, xs = np.mgrid[0:GRID_H, 0:GRID_W] + 0.5
        for g in level.guards:
            if g.is_stationary:
                x, y = g.waypoints[0]
                blocked |= np.hypot(xs - x, ys - y) < g.radius + 0.3
    routes = 0
    while True:
        path = grid_path(blocked, start, goal)
        if path is None:
            return routes
        routes += 1
        for col, row in path:
            near_end = min(abs(col - start[0]) + abs(row - start[1]),
                           abs(col - goal[0]) + abs(row - goal[1])) <= 2
            if not near_end:
                blocked[row, col] = True


@pytest.mark.parametrize("number", (3, 4, 5, 6))
def test_guarded_levels_are_open(number):
    """Several separate ways through to every goal, not one corridor."""
    level = get_level(number)
    counts = {goal: _count_separate_routes(one_goal(level, goal), avoid_guards=number == 3)
              for goal in level.goal_tiles}
    print(f"level {number}: separate routes per goal {counts}")
    assert min(counts.values()) >= 3


# --------------------------------------------------------------------------
# Behaviour
# --------------------------------------------------------------------------
@pytest.mark.parametrize("number", range(1, 7))
def test_solver_beats_every_hand_made_level(number):
    level = get_level(number)
    for goal in level.goal_tiles:
        env = StealthEnv(level=one_goal(level, goal))
        solver = ScriptedPolicy(env)
        for seed in range(20):
            info = run_episode(env, solver, seed)
            assert solver.solved and info["outcome"] == "goal", (number, goal, seed, info)


@pytest.mark.parametrize("number", (1, 2))
def test_unguarded_levels_need_no_timing(number):
    assert set(outcomes(number, BEELINE)) == {"goal"}


def test_level_3_guard_blocks_the_direct_route_to_every_goal():
    """The guard's disc covers every shortest route, whichever goal is picked."""
    level = get_level(3)
    guard = level.guards[0]
    (gx, gy), = guard.waypoints
    ys, xs = np.mgrid[0:GRID_H, 0:GRID_W] + 0.5
    guarded = level.walls | (np.hypot(xs - gx, ys - gy) < guard.radius)
    for goal in level.goal_tiles:
        for start in level.start_tiles:
            direct = len(grid_path(level.walls, start, goal))
            around = grid_path(guarded, start, goal)
            assert around is not None                  # there is a way round...
            assert len(around) >= direct + 2           # ...but it is always longer
        # so walking the shortest path is caught every time.
        assert set(outcomes(one_goal(level, goal), BEELINE, range(10))) == {"caught"}


def test_level_3_going_round_the_guard_costs_time():
    level = get_level(3)
    for goal in level.goal_tiles:
        env = StealthEnv(level=one_goal(level, goal))
        safe = run_episode(env, ScriptedPolicy(env), 0)["steps"]
        env.reset(seed=0)
        tiles = len(grid_path(level.walls, tile_of(*env.agent_pos), goal)) - 1
        assert safe >= (tiles + 2) / env.agent_speed - 5       # at least two tiles further


@pytest.mark.parametrize("number", (4, 5, 6))
def test_patrols_start_somewhere_different_every_episode(number):
    env = StealthEnv(level=number)
    base = get_level(number)
    starts = [set() for _ in base.guards]
    for seed in SEEDS:
        env.reset(seed=seed)
        for i, (guard, spec) in enumerate(zip(env.guards, base.guards)):
            assert guard.spec.waypoints == spec.waypoints      # same route
            assert 0 <= guard.spec.phase < patrol_period(spec)
            starts[i].add((round(guard.x, 2), round(guard.y, 2)))
    for spec, seen in zip(base.guards, starts):         # most of the spots on its route
        traj, _ = simulate_guards([spec], patrol_period(spec))
        spots = {(round(x, 2), round(y, 2)) for x, y in traj[:, 0]}
        assert seen <= spots and len(seen) > 0.6 * len(spots)

    env.reset(seed=3)
    first = [(g.x, g.y) for g in env.guards]
    env.reset(seed=3)
    assert first == [(g.x, g.y) for g in env.guards]           # still set by the seed


def test_stationary_guard_does_not_move_between_episodes():
    env = StealthEnv(level=3)
    spots = set()
    for seed in range(10):
        env.reset(seed=seed)
        spots.add((env.guards[0].x, env.guards[0].y))
    assert len(spots) == 1


def _free_passage_fraction(number: int) -> float:
    """Share of episodes in which the guards cost the solver no time at all."""
    env = StealthEnv(level=number)
    solver = ScriptedPolicy(env)
    free = 0
    for seed in SEEDS:
        env.reset(seed=seed)
        direct = len(grid_path(env.level.walls, tile_of(*env.agent_pos),
                               tile_of(*env.goal_pos))) - 1
        info = run_episode(env, solver, seed)
        assert info["outcome"] == "goal"
        free += info["steps"] <= direct / env.agent_speed
    return free / len(SEEDS)


def test_patrols_have_to_be_watched_and_each_level_is_tighter_than_the_last():
    seeds = range(150)
    walk4, walk5, walk6 = (outcomes(n, BEELINE, seeds).count("goal") / len(seeds)
                           for n in (4, 5, 6))
    free4, free5, free6 = (_free_passage_fraction(n) for n in (4, 5, 6))
    print(f"walking straight at the goal succeeds: level 4 {walk4:.0%}, level 5 {walk5:.0%}, "
          f"level 6 {walk6:.0%}")
    print(f"guards cost the solver nothing: level 4 {free4:.0%}, level 5 {free5:.0%}, "
          f"level 6 {free6:.0%}")
    # Ignoring the guards works on some episodes and fails on others, so the
    # agent cannot succeed reliably without looking at where the guards are.
    assert 0.0 < walk6 < walk5 < walk4 < 1.0
    assert 0.0 < free6 < free5 < free4 < 1.0   # each extra guard leaves fewer free moments


# --------------------------------------------------------------------------
# Test levels 6a-6c: level 6 with other guards
# --------------------------------------------------------------------------
@pytest.mark.parametrize("key", TEST_LEVELS)
def test_test_levels_change_only_the_guards(key):
    six, level = get_level(6), get_level(key)
    assert level.label == key and level.number == 6 and level.name != six.name
    assert np.array_equal(level.walls, six.walls)
    assert level.start_tiles == six.start_tiles and level.goal_tiles == six.goal_tiles
    assert level.max_steps == six.max_steps and level.random_phase
    assert len(level.guards) == len(six.guards) == 3
    assert not set(level.guards) & set(six.guards)          # not one guard is the same


def test_test_levels_differ_from_level_6_in_the_way_their_names_say():
    def routes(level):
        return [set(g.waypoints) for g in level.guards]

    six, a, b, c = (get_level(k) for k in (6, "6a", "6b", "6c"))
    # 6a: same routes walked the same way, other timing.
    assert [g.waypoints for g in a.guards] == [g.waypoints for g in six.guards]
    assert all(patrol_period(x) != patrol_period(y) for x, y in zip(a.guards, six.guards))
    # 6b: still two up-and-down patrols and one round the block, on other routes.
    assert [(len(g.waypoints), g.loop) for g in b.guards] == \
           [(len(g.waypoints), g.loop) for g in six.guards]
    assert all(x.waypoints != y.waypoints for x, y in zip(b.guards, six.guards))
    assert routes(b)[1] == routes(six)[1]                   # same block, other direction
    # 6c: a guard that stands still and two that walk left and right; level 6 has neither.
    assert [g.is_stationary for g in c.guards] == [True, False, False]
    for g in c.guards[1:]:
        (x0, y0), (x1, y1) = g.waypoints
        assert y0 == y1 and x0 != x1
    assert not any(g.is_stationary for g in six.guards)


@pytest.mark.parametrize("key", TEST_LEVELS)
def test_test_level_guards_keep_to_the_floor_and_away_from_starts_and_goals(key):
    level = get_level(key)
    traj, radii = level.guard_trajectory(level.max_steps)
    assert np.allclose(traj % 1.0, 0.5)                     # always on a tile centre
    assert not any(level.walls[int(y), int(x)] for x, y in traj.reshape(-1, 2))
    for start in level.start_tiles:
        x, y = tile_center(start)
        assert (np.hypot(traj[:, :, 0] - x, traj[:, :, 1] - y) > radii[None, :] + 1.0).all()
    for goal in level.goal_tiles:
        x, y = tile_center(goal)
        assert (np.hypot(traj[:, :, 0] - x, traj[:, :, 1] - y) > radii[None, :]).all()


@pytest.mark.parametrize("key", TEST_LEVELS)
def test_solver_beats_every_test_level(key):
    level = get_level(key)
    for goal in level.goal_tiles:
        env = StealthEnv(level=one_goal(level, goal))
        solver = ScriptedPolicy(env)
        for seed in range(20):
            info = run_episode(env, solver, seed)
            assert solver.solved and info["outcome"] == "goal", (key, goal, seed, info)


def test_test_levels_are_about_as_hard_as_level_6():
    """They test other guards, not a harder problem: the solver needs about as
    long as on level 6, and walking straight at the goal fails as often."""
    seeds = range(150)

    def solver_steps(level):
        env = StealthEnv(level=level)
        solver = ScriptedPolicy(env)
        return np.mean([run_episode(env, solver, s)["steps"] for s in seeds])

    base = solver_steps(6)
    for key in TEST_LEVELS:
        steps = solver_steps(key)
        walk = outcomes(key, BEELINE, seeds).count("goal") / len(seeds)
        print(f"level {key}: solver {steps:.1f} steps (level 6: {base:.1f}), "
              f"walking straight at the goal succeeds {walk:.0%}")
        assert abs(steps - base) < 2.0
        assert walk < 0.25
