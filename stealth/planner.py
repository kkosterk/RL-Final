"""Time-aware path search used to check levels and to drive the scripted policy.

Guards are deterministic and ignore the agent, so their whole trajectory is
known in advance. The search walks tile centre to tile centre (or waits),
one tile per ``macro`` environment steps, and only keeps moves during which
the agent stays outside every guard's detection radius.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Tile

# wait, then the four moves, as (dcol, drow)
_MOVES = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


def steps_per_tile(agent_speed: float) -> int:
    return int(math.ceil(1.0 / agent_speed - 1e-9))


def _shift(a: np.ndarray, dc: int, dr: int) -> np.ndarray:
    """out[row + dr, col + dc] = a[row, col]; cells shifted in are False."""
    out = np.zeros_like(a)
    h, w = a.shape
    src_r = slice(max(0, -dr), h - max(0, dr))
    dst_r = slice(max(0, dr), h - max(0, -dr))
    src_c = slice(max(0, -dc), w - max(0, dc))
    dst_c = slice(max(0, dc), w - max(0, -dc))
    out[dst_r, dst_c] = a[src_r, src_c]
    return out


def plan_path(walls: np.ndarray, start: Tile, goal: Tile,
              guard_traj: np.ndarray | None = None,
              radii: np.ndarray | None = None, *, t0: int = 0,
              agent_speed: float = 0.2, margin: float = 0.15,
              horizon: int | None = None) -> list[Tile] | None:
    """Fastest safe tile sequence from ``start`` to ``goal``.

    The agent is assumed to stand on the centre of ``start`` at step ``t0``.
    Entry ``i`` of the result is where it should be at step
    ``t0 + i * steps_per_tile``; repeated tiles mean "wait". Returns None when
    there is no safe route within the horizon.

    guard_traj: positions[T + 1, n_guards, 2] indexed by environment step.
    radii:      detection radius per guard; ``margin`` is added to each.
    """
    if start == goal:
        return [start]
    macro = steps_per_tile(agent_speed)
    frac = np.minimum(np.arange(1, macro + 1) * agent_speed, 1.0)
    free = ~walls
    h, w = walls.shape
    if not (free[start[1], start[0]] and free[goal[1], goal[0]]):
        return None

    n_guards = 0 if guard_traj is None else guard_traj.shape[1]
    if n_guards:
        last_step = guard_traj.shape[0] - 1
        limit2 = (np.asarray(radii, dtype=np.float64) + margin) ** 2
    else:
        last_step = horizon if horizon is not None else t0 + macro * 4 * h * w
    if horizon is not None:
        last_step = min(last_step, horizon)

    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    target_free = {m: _shift(free, -m[0], -m[1]) for m in _MOVES}

    reach = np.zeros((h, w), dtype=bool)
    reach[start[1], start[0]] = True
    history: list[dict] = []

    t = t0
    while t + macro <= last_step:
        moved = {}
        nxt = np.zeros_like(reach)
        guards = guard_traj[t + 1:t + macro + 1] if n_guards else None  # [macro, G, 2]
        for m in _MOVES:
            ok = reach & target_free[m]
            if n_guards and ok.any():
                px = xs[None] + m[0] * frac[:, None, None]          # [macro, H, W]
                py = ys[None] + m[1] * frac[:, None, None]
                d2 = ((px[:, None] - guards[:, :, 0, None, None]) ** 2
                      + (py[:, None] - guards[:, :, 1, None, None]) ** 2)
                ok &= (d2 > limit2[None, :, None, None]).all(axis=(0, 1))
            moved[m] = ok
            nxt |= _shift(ok, m[0], m[1])
        history.append(moved)
        reach = nxt
        t += macro
        if reach[goal[1], goal[0]]:
            return _backtrack(history, goal, w, h)
        if not reach.any():
            return None
    return None


def _backtrack(history, goal: Tile, w: int, h: int) -> list[Tile]:
    path = [goal]
    cur = goal
    for moved in reversed(history):
        for m in _MOVES[1:] + _MOVES[:1]:   # prefer moving; waits end up early
            src = (cur[0] - m[0], cur[1] - m[1])
            if 0 <= src[0] < w and 0 <= src[1] < h and moved[m][src[1], src[0]]:
                cur = src
                path.append(cur)
                break
        else:  # pragma: no cover - would mean the search itself is broken
            raise RuntimeError("planner backtrack failed")
    path.reverse()
    return path
