import math

import numpy as np

from stealth.entities import Guard, patrol, simulate_guards, stationary
from stealth.geometry import (circle_hits_wall, distance_field,
                              geodesic_distance, grid_path, move_circle)
from stealth.levels import AGENT_RADIUS, get_level


def _box(w=6, h=5):
    walls = np.zeros((h, w), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    return walls


def test_circle_hits_wall():
    walls = _box()
    assert not circle_hits_wall(walls, 2.5, 2.5, 0.3)
    assert circle_hits_wall(walls, 1.2, 2.5, 0.3)        # pokes into the left wall
    assert not circle_hits_wall(walls, 1.31, 2.5, 0.3)   # just clear of it
    assert circle_hits_wall(walls, -3.0, 2.5, 0.3)       # outside the map


def test_move_stops_at_wall_and_slides():
    walls = _box()
    x, y = move_circle(walls, 1.4, 2.5, -0.5, 0.0, 0.3)
    assert 1.3 <= x < 1.4 and y == 2.5
    # Pushing diagonally into the wall still moves along it.
    x2, y2 = move_circle(walls, x, y, -0.2, 0.2, 0.3)
    assert x2 >= 1.3 - 1e-9 and math.isclose(y2, 2.7)


def test_random_walk_never_enters_walls():
    walls = get_level(2).walls
    rng = np.random.default_rng(0)
    x, y = 2.5, 7.5
    for _ in range(5000):
        dx, dy = rng.uniform(-0.2, 0.2, size=2)
        x, y = move_circle(walls, x, y, float(dx), float(dy), AGENT_RADIUS)
        assert not circle_hits_wall(walls, x, y, AGENT_RADIUS)


def test_distance_field_and_geodesic():
    walls = _box(7, 5)
    walls[1:3, 3] = True                       # a wall to go around
    dist = distance_field(walls, (5, 1))
    assert dist[1, 5] == 0
    assert math.isinf(dist[0, 0]) and math.isinf(dist[1, 3])
    assert dist[1, 1] > 4                      # longer than the straight line
    path = grid_path(walls, (1, 1), (5, 1))
    assert path[0] == (1, 1) and path[-1] == (5, 1)
    assert all(not walls[r, c] for c, r in path)
    # Walking the path, the smooth distance only ever goes down.
    d = [geodesic_distance(dist, walls, c + 0.5, r + 0.5) for c, r in path]
    assert all(a > b for a, b in zip(d, d[1:]))
    # ...and it changes gradually across a tile border.
    a = geodesic_distance(dist, walls, 4.99, 1.5)
    b = geodesic_distance(dist, walls, 5.01, 1.5)
    assert abs(a - b) < 0.05


def test_stationary_guard_stays_put():
    g = Guard(stationary(3.0, 4.0))
    for _ in range(50):
        g.step()
    assert (g.x, g.y) == (3.0, 4.0)


def test_back_and_forth_patrol():
    spec = patrol([(1.0, 1.0), (3.0, 1.0)], speed=0.1, pause=5)
    traj, radii = simulate_guards([spec], 100)
    xs = traj[:, 0, 0]
    assert radii[0] == spec.radius
    assert np.allclose(traj[:, 0, 1], 1.0)
    assert xs.min() >= 1.0 - 1e-9 and xs.max() <= 3.0 + 1e-9
    assert math.isclose(xs[20], 3.0, abs_tol=1e-6)     # 2 tiles at 0.1 per step
    assert math.isclose(xs[25], 3.0, abs_tol=1e-6)     # still pausing
    assert xs[30] < 3.0                                # heading back
    period = 2 * (20 + 5)
    assert np.allclose(traj[:50], traj[period:period + 50])


def test_loop_patrol_and_phase():
    pts = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
    traj, _ = simulate_guards([patrol(pts, loop=True)], 200)
    assert np.allclose(traj[80, 0], (1.0, 1.0), atol=1e-6)   # 8 tiles round
    shifted, _ = simulate_guards([patrol(pts, loop=True, phase=30)], 100)
    assert np.allclose(shifted[:100, 0], traj[30:130, 0])
