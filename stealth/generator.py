"""Random levels (``StealthEnv(level="random")``), built around the route the
agent would take. Not part of the six-level curriculum.

Nothing is scattered blindly. Each piece is placed where it matters:

* Start and goal sit at opposite ends of the map.
* Every wall is dropped across the current shortest route and is only kept if
  it forces a real detour.
* Every guard is tied to the route: a stationary guard stands on it (and there
  is always another way round); a patrol crosses it, walks along a stretch of
  it, or circles a wall beside it.
* The finished level is only accepted if walking straight at the goal gets the
  agent caught and the solver can still find a safe way through.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .entities import GuardSpec, simulate_guards
from .geometry import Tile, grid_bfs, grid_path, tile_center
from .levels import AGENT_SPEED, GRID_H, GRID_W, LevelSpec
from .planner import plan_path, steps_per_tile


@dataclass(frozen=True)
class RandomLevelConfig:
    """Knobs for random levels. Ranges are inclusive (low, high)."""
    n_walls: tuple[int, int] = (3, 5)
    wall_length: tuple[int, int] = (3, 9)
    anchor_prob: float = 0.3              # chance a wall runs on to the map edge
    n_guards: tuple[int, int] = (1, 3)
    stationary_prob: float = 0.35         # chance a guard does not patrol
    guard_radius: tuple[float, float] = (1.2, 1.6)
    guard_speed: tuple[float, float] = (1.0, 1.0)   # one tile per step, like the agent
    patrol_pause: tuple[int, int] = (0, 3)    # steps paused at patrol ends
    max_steps: int = 120
    max_attempts: int = 100


def _randint(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    return int(rng.integers(bounds[0], bounds[1] + 1))


def generate_level(rng: np.random.Generator, cfg: RandomLevelConfig) -> LevelSpec:
    """A random level, fully determined by the state of ``rng``."""
    for _ in range(cfg.max_attempts):
        spec = _attempt(rng, cfg, _randint(rng, cfg.n_guards))
        if spec is not None:
            return spec
    # The requested mix would not fit: ease off one guard at a time.
    n_guards = cfg.n_guards[0]
    while True:
        for _ in range(25):
            spec = _attempt(rng, cfg, n_guards, strict_walls=n_guards > 0)
            if spec is not None:
                return spec
        n_guards = max(0, n_guards - 1)


def _attempt(rng, cfg: RandomLevelConfig, n_guards: int,
             strict_walls: bool = True) -> LevelSpec | None:
    near = (int(rng.integers(1, 4)), int(rng.integers(1, GRID_H - 1)))
    far = (int(rng.integers(GRID_W - 4, GRID_W - 1)), int(rng.integers(1, GRID_H - 1)))
    start, goal = (near, far) if rng.random() < 0.5 else (far, near)

    walls, rects = _obstructing_walls(rng, cfg, start, goal)
    if strict_walls and len(rects) < cfg.n_walls[0]:
        return None

    guards: tuple[GuardSpec, ...] = ()
    if n_guards:
        placed = _place_guards(rng, cfg, walls, rects, start, goal, n_guards)
        if placed is None:
            return None
        settled = _settle_timing(rng, cfg, walls, start, goal, placed)
        if settled is None:
            return None
        guards = settled

    return LevelSpec(0, "Random", walls, (start,), (goal,), guards, cfg.max_steps)


# --------------------------------------------------------------------------
# Walls
# --------------------------------------------------------------------------
def _obstructing_walls(rng, cfg: RandomLevelConfig, start: Tile, goal: Tile):
    """Walls laid across the shortest route, each one forcing a detour.

    Returns (walls, rects) where rects are the (col, row, w, h) pieces kept.
    """
    walls = np.zeros((GRID_H, GRID_W), dtype=bool)
    walls[0, :] = walls[-1, :] = True
    walls[:, 0] = walls[:, -1] = True
    rects: list[tuple[int, int, int, int]] = []
    target = _randint(rng, cfg.n_walls)

    min_len, max_len = cfg.wall_length
    path = on_shortest = None
    for _ in range(10 * max(target, 1)):
        if len(rects) >= target:
            break
        if path is None:        # walls changed: work out the shortest routes again
            from_start, _ = grid_bfs(walls, start)
            from_goal, _ = grid_bfs(walls, goal)
            path = grid_path(walls, start, goal)
            n = len(path)
            # every tile that lies on some shortest route
            on_shortest = (from_start >= 0) & (from_start + from_goal == n - 1)
        k = int(rng.integers(max(1, n // 5), max(2, n - n // 5)))
        k = min(max(k, 1), n - 2)
        col, row = path[k]
        dc = abs(path[k + 1][0] - path[k - 1][0])
        dr = abs(path[k + 1][1] - path[k - 1][1])
        vertical = dc > dr or (dc == dr and rng.random() < 0.5)  # wall across the route

        # The wall has to cover the whole band of shortest routes it cuts,
        # otherwise the agent just sidesteps it at no cost.
        line = on_shortest[:, col] if vertical else on_shortest[row, :]
        lo = hi = row if vertical else col
        while line[lo - 1]:
            lo -= 1
        while line[hi + 1]:
            hi += 1
        band = hi - lo + 1
        if band > max_len:
            continue
        need = max(min_len - band, 0)
        extra = int(rng.integers(need, max(need, min(max_len - band, 4)) + 1))
        before = int(rng.integers(0, extra + 1))
        lo, hi = lo - before, hi + (extra - before)
        limit = (GRID_H if vertical else GRID_W) - 2
        if rng.random() < cfg.anchor_prob:      # run it on to the nearer edge
            if (row if vertical else col) <= limit // 2:
                lo = 1
            else:
                hi = limit
        lo, hi = max(lo, 1), min(hi, limit)
        rect = (col, lo, 1, hi - lo + 1) if vertical else (lo, row, hi - lo + 1, 1)

        if _touches(rect, start) or _touches(rect, goal):
            continue
        new = walls.copy()
        new[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = True
        steps, _ = grid_bfs(new, start)
        if steps[goal[1], goal[0]] < (n - 1) + 2:     # unreachable, or no real detour
            continue
        if ((steps >= 0) != ~new).any():              # would seal off a pocket
            continue
        walls = new
        rects.append(rect)
        path = None
    return walls, rects


def _touches(rect, tile: Tile) -> bool:
    """True if ``tile`` is inside the rectangle or right next to it."""
    col, row, w, h = rect
    return col - 1 <= tile[0] <= col + w and row - 1 <= tile[1] <= row + h


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------
def _place_guards(rng, cfg, walls, rects, start: Tile, goal: Tile, n: int):
    blocked = walls.copy()              # walls plus ground stationary guards deny
    route = grid_path(blocked, start, goal)
    guards: list[GuardSpec] = []
    for _ in range(n):
        placed = None
        for _ in range(15):
            placed = _random_guard(rng, cfg, blocked, rects, route, start, goal, guards)
            if placed is not None:
                break
        if placed is None:
            return None
        guard, new_blocked = placed
        guards.append(guard)
        if new_blocked is not None:     # the sensible route now goes round this guard
            blocked = new_blocked
            route = grid_path(blocked, start, goal)
    return guards


def _random_guard(rng, cfg, blocked, rects, route, start: Tile, goal: Tile, guards):
    """One guard tied to ``route``. Returns (spec, new_blocked or None) or None."""
    radius = float(rng.uniform(*cfg.guard_radius))
    n = len(route)
    lo_i, hi_i = max(1, n // 4), n - 1 - n // 8     # the middle stretch of the route
    if hi_i - lo_i < 2:
        return None
    sx, sy = tile_center(start)
    gx, gy = tile_center(goal)

    def clear_of_start(points) -> bool:
        return all(math.hypot(x - sx, y - sy) >= radius + 2.5 for x, y in points)

    # --- stationary: stands on the route, and there is another way round ---
    if rng.random() < cfg.stationary_prob:
        x, y = tile_center(route[int(rng.integers(lo_i, hi_i))])
        if not clear_of_start([(x, y)]) or math.hypot(x - gx, y - gy) < radius + 1.5:
            return None
        if _crowded([(x, y)], guards):
            return None
        ys, xs = np.mgrid[0:GRID_H, 0:GRID_W] + 0.5
        new_blocked = blocked | (np.hypot(xs - x, ys - y) < radius + 0.3)
        if new_blocked[start[1], start[0]] or new_blocked[goal[1], goal[0]]:
            return None
        detour = grid_path(new_blocked, start, goal)
        if detour is None or len(detour) < n + 2:
            return None
        return GuardSpec(waypoints=((x, y),), radius=radius), new_blocked

    # --- patrols ---
    kind = int(rng.integers(3))
    loop = False
    if kind == 0:       # walks back and forth across the route
        k = int(rng.integers(lo_i, hi_i))
        dc = abs(route[k + 1][0] - route[k - 1][0])
        dr = abs(route[k + 1][1] - route[k - 1][1])
        if dc > dr or (dc == dr and rng.random() < 0.5):
            step = (0, 1)
        else:
            step = (1, 0)
        ahead = _run(blocked, route[k], step, int(rng.integers(2, 6)))
        behind = _run(blocked, route[k], (-step[0], -step[1]), int(rng.integers(2, 6)))
        tiles = behind[::-1] + [route[k]] + ahead
        if len(tiles) < 4:
            return None
        waypoints = [tile_center(tiles[0]), tile_center(tiles[-1])]
    elif kind == 1:     # walks up and down a stretch of the route itself
        length = min(int(rng.integers(5, 10)), hi_i - lo_i)
        if length < 4:
            return None
        i = int(rng.integers(lo_i, hi_i - length + 1))
        waypoints = _corners(route[i:i + length])
    else:               # circles a wall that sits beside the route
        rings = [r for r in map(_ring, rects) if r is not None
                 and not any(blocked[row, col] for col, row in _ring_tiles(r))]
        if not rings:
            return None
        c0, r0, c1, r1 = rings[int(rng.integers(len(rings)))]
        corners = [(c0, r0), (c1, r0), (c1, r1), (c0, r1)]
        if rng.random() < 0.5:
            corners.reverse()
        shift = int(rng.integers(4))
        waypoints = [tile_center(t) for t in corners[shift:] + corners[:shift]]
        loop = True

    if not clear_of_start(waypoints) or _crowded(waypoints, guards):
        return None
    pause = _randint(rng, cfg.patrol_pause)
    pauses = (pause,) + (0,) * (len(waypoints) - 1) if loop else \
        (pause,) + (0,) * (len(waypoints) - 2) + (pause,)
    spec = GuardSpec(waypoints=tuple(waypoints), loop=loop,
                     speed=float(rng.uniform(*cfg.guard_speed)), radius=radius,
                     pauses=pauses, phase=int(rng.integers(0, 200)))

    traj, _ = simulate_guards([spec], 400)
    swept = traj[:, 0, :]                                       # [T, 2]
    if np.hypot(swept[:, 0] - sx, swept[:, 1] - sy).min() < radius + 1.0:
        return None                                             # too near the spawn
    on_route = np.array([tile_center(t) for t in route[2:]])    # [N, 2]
    gap = np.hypot(swept[:, None, 0] - on_route[None, :, 0],
                   swept[:, None, 1] - on_route[None, :, 1]).min()
    if gap > radius - 0.2:
        return None                                             # never gets in the way
    return spec, None


def _run(blocked: np.ndarray, tile: Tile, step: Tile, max_len: int) -> list[Tile]:
    """Up to ``max_len`` free tiles in a straight line from ``tile`` (exclusive)."""
    out = []
    col, row = tile
    for _ in range(max_len):
        col, row = col + step[0], row + step[1]
        if blocked[row, col]:
            break
        out.append((col, row))
    return out


def _corners(tiles: list[Tile]) -> list[tuple[float, float]]:
    """Tile path -> waypoints: the two ends and every turn in between."""
    keep = [tiles[0]]
    for prev, cur, nxt in zip(tiles, tiles[1:], tiles[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            keep.append(cur)
    keep.append(tiles[-1])
    return [tile_center(t) for t in keep]


def _ring(rect):
    """Corners (c0, r0, c1, r1) of the one-tile ring round a wall, if it fits."""
    col, row, w, h = rect
    c0, r0, c1, r1 = col - 1, row - 1, col + w, row + h
    if c0 < 1 or r0 < 1 or c1 > GRID_W - 2 or r1 > GRID_H - 2:
        return None
    return c0, r0, c1, r1


def _ring_tiles(ring) -> list[Tile]:
    c0, r0, c1, r1 = ring
    return ([(c, r0) for c in range(c0, c1 + 1)] + [(c, r1) for c in range(c0, c1 + 1)]
            + [(c0, r) for r in range(r0 + 1, r1)] + [(c1, r) for r in range(r0 + 1, r1)])


def _crowded(points, guards) -> bool:
    """True if any point is within 2.5 tiles of another guard's waypoints."""
    return any(math.hypot(x - ox, y - oy) < 2.5
               for x, y in points for g in guards for ox, oy in g.waypoints)


# --------------------------------------------------------------------------
# Final checks
# --------------------------------------------------------------------------
def _settle_timing(rng, cfg, walls, start: Tile, goal: Tile, guards):
    """Accept the guards only if they make the level a real stealth problem.

    The straight walk to the goal must get caught, and a safe route must still
    exist. Patrol timing is reshuffled a few times to get there.
    """
    sx, sy = tile_center(start)
    for _ in range(8):
        traj, radii = simulate_guards(guards, cfg.max_steps)
        gap = np.hypot(traj[:, :, 0] - sx, traj[:, :, 1] - sy)
        if (gap < radii[None, :] + 1.0).any():
            return None                         # spawn is not safe
        if _beeline_caught(walls, start, goal, traj, radii) and plan_path(
                walls, start, goal, traj, radii, agent_speed=AGENT_SPEED) is not None:
            return tuple(guards)
        if all(g.is_stationary for g in guards):
            return None
        guards = [g if g.is_stationary else replace(g, phase=int(rng.integers(0, 200)))
                  for g in guards]
    return None


def _beeline_caught(walls, start: Tile, goal: Tile, traj, radii) -> bool:
    """Would walking the shortest path, ignoring the guards, get the agent caught?

    Checked for a few start times, because the agent spawns slightly off the
    tile centre and so sets off a step or two late.
    """
    path = plan_path(walls, start, goal, agent_speed=AGENT_SPEED)
    macro = steps_per_tile(AGENT_SPEED)
    frac = np.minimum(np.arange(1, macro + 1) * AGENT_SPEED, 1.0)
    a = np.array(path[:-1], dtype=np.float64) + 0.5
    b = np.array(path[1:], dtype=np.float64) + 0.5
    walk = (a[:, None, :] + (b - a)[:, None, :] * frac[None, :, None]).reshape(-1, 2)
    for t0 in (0, 2, 4):
        g = traj[t0 + 1:t0 + 1 + len(walk)]                     # [N, G, 2]
        w = walk[:len(g)]
        d = np.hypot(w[:, None, 0] - g[:, :, 0], w[:, None, 1] - g[:, :, 1])
        if not (d < radii[None, :]).any():
            return False
    return True
