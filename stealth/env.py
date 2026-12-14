"""The stealth environment (Gymnasium API)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .entities import Guard, patrol_period
from .generator import RandomLevelConfig
from .geometry import geodesic_distance, is_wall, tile_of
from .levels import (AGENT_RADIUS, AGENT_SPEED, GOAL_RADIUS, GRID_H, GRID_W,
                     N_LEVELS, RANDOM, TEST_LEVELS, LevelSpec, build_level)
from .observation import ObservationBuilder, observation_shape


@dataclass(frozen=True)
class RewardConfig:
    goal: float = 1.0        # reaching the goal
    caught: float = -1.0     # entering a guard's detection radius
    step: float = -0.005     # every step (one step = one tile of movement)
    progress: float = 0.02   # per tile of shortest-path distance gained; 0 = sparse


_D = 1.0 / math.sqrt(2.0)
#: Action table for :class:`DiscreteActions`: stay, then 8 compass directions.
DISCRETE_DIRECTIONS = np.array(
    [[0, 0], [1, 0], [_D, _D], [0, 1], [-_D, _D],
     [-1, 0], [-_D, -_D], [0, -1], [_D, -_D]], dtype=np.float32)


class StealthEnv(gym.Env):
    """Reach the goal without coming within any guard's detection radius.

    level: 1-6 (see ``stealth.levels.LEVEL_NAMES``), a test level ``"6a"``,
        ``"6b"`` or ``"6c"`` (level 6 with other guards), a ``LevelSpec``, or
        ``"random"`` for a new generated map every episode (shaped by
        ``random_config``). Change it between episodes with :meth:`set_level`
        or ``reset(options={"level": n})``.

    Action: ``Box(-1, 1, (2,))`` - a direction (x right, y down). The agent
        steps one whole tile that way: each component above 0.5 (or below
        -0.5) moves it one tile along that axis, so there are eight moves and
        "wait". A move into a wall, or diagonally past a wall's corner, does
        nothing. Wrap with :class:`DiscreteActions` for the nine choices.
    Observation: ``Box(0, 1, (5, 56, 80))`` - walls, agent, goal, guards,
        danger zone. Same shape on every level.
    Episode ends: goal reached (terminated), caught (terminated), or
        ``max_steps`` elapsed (truncated). ``info["outcome"]`` says which.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 6}

    def __init__(self, level=1, render_mode: str | None = None,
                 reward: RewardConfig | None = None,
                 random_config: RandomLevelConfig | None = None,
                 max_steps: int | None = None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.reward_config = reward or RewardConfig()
        self.random_config = random_config or RandomLevelConfig()
        self._max_steps_override = max_steps

        self.agent_speed = AGENT_SPEED
        self.agent_radius = AGENT_RADIUS
        self.goal_radius = GOAL_RADIUS

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=observation_shape(GRID_W, GRID_H), dtype=np.float32)

        self._next_level = None
        self.set_level(level)

        self.level: LevelSpec | None = None
        self.guards: list[Guard] = []
        self.agent_pos = (0.0, 0.0)
        self.goal_pos = (0.0, 0.0)
        self.steps = 0
        self.max_steps = 0
        self.outcome: str | None = None
        self.episode_return = 0.0
        self._goal_tile = (0, 0)
        self._goal_dist = 0.0
        self._obs_builder = ObservationBuilder(GRID_W, GRID_H)
        self._renderer = None

    # ------------------------------------------------------------------
    def set_level(self, level) -> None:
        """Choose the level used from the next ``reset()`` onwards."""
        if not isinstance(level, LevelSpec) and level != RANDOM and level not in TEST_LEVELS:
            level = int(level)
            if not 1 <= level <= N_LEVELS:
                raise ValueError(f"level must be 1-{N_LEVELS}, one of {TEST_LEVELS}, "
                                 f"{RANDOM!r} or a LevelSpec")
        self._next_level = level

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "level" in options:
            self.set_level(options["level"])
        rng = self.np_random

        spec = build_level(self._next_level, rng, self.random_config)
        col, row = spec.start_tiles[int(rng.integers(len(spec.start_tiles)))]
        self.agent_pos = (col + 0.5, row + 0.5)    # always on the centre of a tile

        self._goal_tile = spec.goal_tiles[int(rng.integers(len(spec.goal_tiles)))]
        self.goal_pos = (self._goal_tile[0] + 0.5, self._goal_tile[1] + 0.5)
        if spec.random_phase:       # each patrol starts somewhere along its route
            spec = spec.with_guards(
                g if g.is_stationary else
                replace(g, phase=int(rng.integers(patrol_period(g)))) for g in spec.guards)
        self.level = spec
        self.max_steps = self._max_steps_override or spec.max_steps

        self.guards = [Guard(g) for g in spec.guards]
        self.steps = 0
        self.outcome = None
        self.episode_return = 0.0
        self._goal_dist = self._distance_to_goal()
        self._obs_builder.set_level(spec.walls, self.goal_pos, self.goal_radius)

        if self.render_mode == "human":
            self.render()
        return self.observation(), self._info()

    def step(self, action):
        if self.level is None:
            raise RuntimeError("call reset() before step()")
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 2:
            raise ValueError("action must have two components (vx, vy)")
        ax, ay = float(a[0]), float(a[1])
        if not (math.isfinite(ax) and math.isfinite(ay)):
            ax = ay = 0.0

        self._move_agent((ax > 0.5) - (ax < -0.5), (ay > 0.5) - (ay < -0.5))
        for g in self.guards:
            g.step()
        self.steps += 1

        rc = self.reward_config
        reward = rc.step
        new_dist = self._distance_to_goal()
        if math.isfinite(new_dist) and math.isfinite(self._goal_dist):
            reward += rc.progress * (self._goal_dist - new_dist)
        self._goal_dist = new_dist

        terminated = truncated = False
        if self.is_detected():
            reward += rc.caught
            terminated = True
            self.outcome = "caught"
        elif math.hypot(self.agent_pos[0] - self.goal_pos[0],
                        self.agent_pos[1] - self.goal_pos[1]) < self.goal_radius:
            reward += rc.goal
            terminated = True
            self.outcome = "goal"
        elif self.steps >= self.max_steps:
            truncated = True
            self.outcome = "timeout"

        self.episode_return += reward
        if self.render_mode == "human":
            self.render()
        return self.observation(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------
    def _move_agent(self, dc: int, dr: int) -> None:
        """Step one tile by (dc, dr), unless a wall is in the way."""
        if not (dc or dr):
            return
        walls = self.level.walls
        col, row = tile_of(*self.agent_pos)
        if is_wall(walls, col + dc, row + dr):
            return
        # A diagonal step may not cut the corner of a wall.
        if dc and dr and (is_wall(walls, col + dc, row) or is_wall(walls, col, row + dr)):
            return
        self.agent_pos = (col + dc + 0.5, row + dr + 0.5)

    def is_detected(self) -> bool:
        """True if the agent is inside any guard's detection radius."""
        x, y = self.agent_pos
        return any(math.hypot(x - g.x, y - g.y) < g.spec.radius for g in self.guards)

    def observation(self) -> np.ndarray:
        return self._obs_builder.build(self.agent_pos, self.agent_radius, self.guards)

    def _distance_to_goal(self) -> float:
        return geodesic_distance(self.level.distance_field(self._goal_tile),
                                 self.level.walls, *self.agent_pos)

    def _info(self) -> dict:
        return {
            "level": self.level.number,
            "level_label": self.level.label,
            "level_name": self.level.name,
            "steps": self.steps,
            "outcome": self.outcome,
            "is_success": self.outcome == "goal",
            "agent_pos": np.array(self.agent_pos, dtype=np.float32),
            "goal_pos": np.array(self.goal_pos, dtype=np.float32),
            "distance_to_goal": float(self._goal_dist),
        }

    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() called without a render_mode; "
                            "create the env with render_mode='human' or 'rgb_array'.")
            return None
        if self.level is None:
            return None
        if self._renderer is None:
            from .renderer import Renderer
            self._renderer = Renderer(window=self.render_mode == "human")
        self._renderer.draw(self)
        if self.render_mode == "human":
            self._renderer.present(self.metadata["render_fps"], pump=True)
            return None
        return self._renderer.rgb_array()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class DiscreteActions(gym.ActionWrapper):
    """Nine discrete actions: 0 = stay, 1-8 = the compass directions."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Discrete(len(DISCRETE_DIRECTIONS))

    def action(self, action):
        return DISCRETE_DIRECTIONS[int(action)]
