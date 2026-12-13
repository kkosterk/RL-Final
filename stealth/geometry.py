"""Geometry helpers for a continuous world laid over a tile-aligned wall grid.

World units are tiles: tile ``(col, row)`` covers ``x in [col, col+1)`` and
``y in [row, row+1)``. ``walls`` is a bool array indexed ``[row, col]``;
anything outside the array counts as wall.
"""
from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

Tile = tuple[int, int]  # (col, row)

SQRT2 = math.sqrt(2.0)


def tile_of(x: float, y: float) -> Tile:
    return int(math.floor(x)), int(math.floor(y))


def tile_center(tile: Tile) -> tuple[float, float]:
    return tile[0] + 0.5, tile[1] + 0.5


def is_wall(walls: np.ndarray, col: int, row: int) -> bool:
    h, w = walls.shape
    return row < 0 or col < 0 or row >= h or col >= w or bool(walls[row, col])


# --------------------------------------------------------------------------
# Collision
# --------------------------------------------------------------------------
def circle_hits_wall(walls: np.ndarray, x: float, y: float, r: float) -> bool:
    """True if a circle at (x, y) with radius r overlaps any wall tile."""
    r2 = r * r - 1e-12
    for row in range(math.floor(y - r), math.floor(y + r) + 1):
        for col in range(math.floor(x - r), math.floor(x + r) + 1):
            if is_wall(walls, col, row):
                nx = min(max(x, col), col + 1.0)
                ny = min(max(y, row), row + 1.0)
                if (x - nx) ** 2 + (y - ny) ** 2 < r2:
                    return True
    return False


def _advance(walls, x, y, dx, dy, r):
    if not circle_hits_wall(walls, x + dx, y + dy, r):
        return x + dx, y + dy
    # Blocked: get as close to the wall as a few bisection steps allow.
    lo, hi = 0.0, 1.0
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        if circle_hits_wall(walls, x + dx * mid, y + dy * mid, r):
            hi = mid
        else:
            lo = mid
    return x + dx * lo, y + dy * lo


def move_circle(walls: np.ndarray, x: float, y: float, dx: float, dy: float,
                r: float) -> tuple[float, float]:
    """Move a circle by (dx, dy), one axis at a time so it slides along walls."""
    if dx:
        x, y = _advance(walls, x, y, dx, 0.0, r)
    if dy:
        x, y = _advance(walls, x, y, 0.0, dy, r)
    return x, y


# --------------------------------------------------------------------------
# Paths on the tile grid
# --------------------------------------------------------------------------
_NEIGHBOURS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def grid_bfs(walls: np.ndarray, start: Tile) -> tuple[np.ndarray, dict[Tile, Tile]]:
    """4-connected BFS. Returns (steps, parents); steps is -1 where unreachable."""
    h, w = walls.shape
    parents: dict[Tile, Tile] = {}
    if is_wall(walls, *start):
        return np.full((h, w), -1, dtype=np.int32), parents
    free = (~walls).tolist()            # plain lists: much faster than numpy here
    steps = [[-1] * w for _ in range(h)]
    steps[start[1]][start[0]] = 0
    queue = deque([start])
    while queue:
        col, row = queue.popleft()
        d = steps[row][col] + 1
        for dc, dr in _NEIGHBOURS4:
            c, r = col + dc, row + dr
            if 0 <= c < w and 0 <= r < h and free[r][c] and steps[r][c] < 0:
                steps[r][c] = d
                parents[(c, r)] = (col, row)
                queue.append((c, r))
    return np.array(steps, dtype=np.int32), parents


def grid_path(walls: np.ndarray, start: Tile, goal: Tile) -> list[Tile] | None:
    """Shortest 4-connected tile path from start to goal (inclusive), or None."""
    steps, parents = grid_bfs(walls, start)
    if is_wall(walls, *goal) or steps[goal[1], goal[0]] < 0:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    path.reverse()
    return path


def distance_field(walls: np.ndarray, goal: Tile) -> np.ndarray:
    """Shortest-path distance in tiles from every free tile centre to ``goal``.

    8-connected; a diagonal step is only allowed when both tiles it squeezes
    between are free. Unreachable tiles and walls are ``inf``.
    """
    dist = np.full(walls.shape, np.inf, dtype=np.float64)
    if is_wall(walls, *goal):
        return dist
    dist[goal[1], goal[0]] = 0.0
    heap = [(0.0, goal[0], goal[1])]
    while heap:
        d, col, row = heapq.heappop(heap)
        if d > dist[row, col]:
            continue
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if not dc and not dr:
                    continue
                c, r = col + dc, row + dr
                if is_wall(walls, c, r):
                    continue
                if dc and dr and (is_wall(walls, c, row) or is_wall(walls, col, r)):
                    continue
                nd = d + (SQRT2 if dc and dr else 1.0)
                if nd < dist[r, c]:
                    dist[r, c] = nd
                    heapq.heappush(heap, (nd, c, r))
    return dist


def geodesic_distance(dist: np.ndarray, walls: np.ndarray, x: float, y: float) -> float:
    """Shortest-path distance from a continuous point, varying smoothly with it.

    Takes the best of "walk straight to a neighbouring tile centre, then follow
    the distance field", which is continuous as the point crosses tile borders.
    """
    col, row = tile_of(x, y)
    best = math.inf
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            c, r = col + dc, row + dr
            if is_wall(walls, c, r):
                continue
            if dc and dr and (is_wall(walls, c, row) or is_wall(walls, col, r)):
                continue
            d = dist[r, c]
            if d == math.inf:
                continue
            cand = d + math.hypot(x - (c + 0.5), y - (r + 0.5))
            if cand < best:
                best = cand
    return best
