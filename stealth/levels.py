"""Level definitions: world constants, hand-made levels 1-5, and the dispatcher.

Maps are ASCII, 20 x 14 tiles:
    #  wall        .  floor
    S  possible start tile (one is picked per episode)
    G  possible goal tile  (one is picked per episode)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .entities import GuardSpec, patrol, simulate_guards, stationary
from .geometry import Tile, distance_field

GRID_W, GRID_H = 20, 14

AGENT_RADIUS = 0.3
AGENT_SPEED = 0.2   # tiles per step at full throttle
GOAL_RADIUS = 0.5

N_LEVELS = 6
LEVEL_NAMES = {
    1: "Open room",
    2: "Obstacles",
    3: "Stationary guard",
    4: "One patrol",
    5: "Two patrols",
    6: "Random",
}


@dataclass(eq=False)
class LevelSpec:
    number: int
    name: str
    walls: np.ndarray                 # bool [GRID_H, GRID_W], True = wall
    start_tiles: tuple[Tile, ...]
    goal_tiles: tuple[Tile, ...]
    guards: tuple[GuardSpec, ...] = ()
    max_steps: int = 500
    # True: every episode each patrol starts at a random point of its route, so
    # the agent has to watch the guards rather than learn when to run.
    random_phase: bool = False
    _dist_cache: dict = field(default_factory=dict, repr=False)
    _traj_cache: dict = field(default_factory=dict, repr=False)

    def with_guards(self, guards) -> "LevelSpec":
        """The same level with other guards (e.g. patrols at different phases)."""
        return LevelSpec(self.number, self.name, self.walls, self.start_tiles,
                         self.goal_tiles, tuple(guards), self.max_steps,
                         self.random_phase, _dist_cache=self._dist_cache)

    def distance_field(self, goal: Tile) -> np.ndarray:
        if goal not in self._dist_cache:
            self._dist_cache[goal] = distance_field(self.walls, goal)
        return self._dist_cache[goal]

    def guard_trajectory(self, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """(positions[n_steps + 1, n_guards, 2], radii) for the whole episode."""
        if n_steps not in self._traj_cache:
            self._traj_cache[n_steps] = simulate_guards(self.guards, n_steps)
        return self._traj_cache[n_steps]


def parse_map(rows) -> tuple[np.ndarray, tuple[Tile, ...], tuple[Tile, ...]]:
    if len(rows) != GRID_H or any(len(r) != GRID_W for r in rows):
        raise ValueError(f"map must be {GRID_W} x {GRID_H} characters")
    walls = np.zeros((GRID_H, GRID_W), dtype=bool)
    starts, goals = [], []
    for row, line in enumerate(rows):
        for col, ch in enumerate(line):
            if ch == "#":
                walls[row, col] = True
            elif ch == "S":
                starts.append((col, row))
            elif ch == "G":
                goals.append((col, row))
            elif ch != ".":
                raise ValueError(f"unknown map character {ch!r}")
    if not starts or not goals:
        raise ValueError("map needs at least one S and one G")
    return walls, tuple(starts), tuple(goals)


# --------------------------------------------------------------------------
# Level 1: nothing but a goal. Several goal spots so the agent learns to go
# to the goal rather than to "the right-hand side".
# --------------------------------------------------------------------------
_MAP_1 = (
    "####################",
    "#..................#",
    "#........G......G..#",
    "#..................#",
    "#..................#",
    "#.SS...............#",
    "#.SS............G..#",
    "#.SS...............#",
    "#.SS...............#",
    "#..................#",
    "#..................#",
    "#........G......G..#",
    "#..................#",
    "####################",
)

# --------------------------------------------------------------------------
# Level 2: walls to steer around.
# --------------------------------------------------------------------------
_MAP_2 = (
    "####################",
    "#......#...........#",
    "#......#.....#...G.#",
    "#......#.....#.....#",
    "#............#.....#",
    "#.S......#####.....#",
    "#.S...###..........#",
    "#.S.....#....###.G.#",
    "#.S.....#......#...#",
    "#....#.........#...#",
    "#....#....#....#...#",
    "#....#....#......G.#",
    "#.........#........#",
    "####################",
)

# --------------------------------------------------------------------------
# Level 3: an open hall of pillars. The guard stands in the gap that every
# direct route to any of the three goal spots runs through, and covers all of
# it; every other way round is free.
# --------------------------------------------------------------------------
_MAP_3 = (
    "####################",
    "#..................#",
    "#....##......##....#",
    "#....##......##....#",
    "#.........##.......#",
    "#.........##.....G.#",
    "#.S................#",
    "#.S..............G.#",
    "#.........##.......#",
    "#.........##.....G.#",
    "#....##......##....#",
    "#....##......##....#",
    "#..................#",
    "####################",
)
_GUARDS_3 = (stationary(11.0, 7.0),)

# --------------------------------------------------------------------------
# Level 4: a broken wall with three gaps, and one guard walking up and down
# behind it past all of them. The guard starts somewhere different on its
# route every episode, so the agent has to see where it is and either wait for
# it to pass or use a gap it is not near.
# --------------------------------------------------------------------------
_MAP_4 = (
    "####################",
    "#........#.........#",
    "#................G.#",
    "#..................#",
    "#...##...#....##...#",
    "#........#....##...#",
    "#.S................#",
    "#.S..............G.#",
    "#........#....##...#",
    "#...##...#....##...#",
    "#..................#",
    "#................G.#",
    "#........#.........#",
    "####################",
)
_GUARDS_4 = (
    patrol([(10.5, 2.0), (10.5, 12.0)], pause=10),
)

# --------------------------------------------------------------------------
# Level 5: one guard walks up and down behind a broken wall (three gaps); a
# second circles the block in front of the goals, sweeping the passage above
# it and the one below. Both start at a random point of their route. Several
# ways through, but fewer safe moments than level 4.
# --------------------------------------------------------------------------
_MAP_5 = (
    "####################",
    "#.....#......#.....#",
    "#............#.....#",
    "#................G.#",
    "#.....#............#",
    "#.....#......##....#",
    "#.S..........##....#",
    "#.S..........##..G.#",
    "#.....#......##....#",
    "#.....#............#",
    "#................G.#",
    "#............#.....#",
    "#.....#......#.....#",
    "####################",
)
_GUARDS_5 = (
    patrol([(7.5, 2.0), (7.5, 12.0)], pause=10),
    patrol([(12.5, 4.5), (15.5, 4.5), (15.5, 9.5), (12.5, 9.5)], loop=True),
)

_HAND_MADE = {
    # map, guards, max steps, random patrol start
    1: (_MAP_1, (), 400, False),
    2: (_MAP_2, (), 400, False),
    3: (_MAP_3, _GUARDS_3, 400, False),
    4: (_MAP_4, _GUARDS_4, 600, True),
    5: (_MAP_5, _GUARDS_5, 800, True),
}
_cache: dict[int, LevelSpec] = {}


def get_level(number: int) -> LevelSpec:
    """One of the fixed levels 1-5."""
    if number not in _HAND_MADE:
        raise ValueError(f"no hand-made level {number}")
    if number not in _cache:
        rows, guards, max_steps, random_phase = _HAND_MADE[number]
        walls, starts, goals = parse_map(rows)
        _cache[number] = LevelSpec(number, LEVEL_NAMES[number], walls, starts,
                                   goals, tuple(guards), max_steps, random_phase)
    return _cache[number]


def build_level(level, rng: np.random.Generator, random_config=None) -> LevelSpec:
    """Resolve a level number (1-6) or a ready LevelSpec into a LevelSpec."""
    if isinstance(level, LevelSpec):
        return level
    if level == N_LEVELS:
        from .generator import RandomLevelConfig, generate_level
        return generate_level(rng, random_config or RandomLevelConfig())
    return get_level(int(level))
