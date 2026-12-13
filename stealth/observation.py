"""Rasterises the world into the fixed-size tensor the agent observes."""
from __future__ import annotations

import numpy as np

from .entities import GUARD_BODY_RADIUS

CELLS_PER_TILE = 4

CH_WALLS, CH_AGENT, CH_GOAL, CH_GUARDS, CH_DANGER = range(5)
CHANNEL_NAMES = ("walls", "agent", "goal", "guards", "danger zone")
N_CHANNELS = len(CHANNEL_NAMES)


def observation_shape(grid_w: int, grid_h: int) -> tuple[int, int, int]:
    return N_CHANNELS, grid_h * CELLS_PER_TILE, grid_w * CELLS_PER_TILE


class ObservationBuilder:
    """Builds ``float32 [5, H, W]`` observations with values in [0, 1].

    Channels: walls, agent, goal, guards, danger zone (each guard's detection
    disc). Discs have a one-cell soft edge so positions between cell centres
    are still visible in the tensor.
    """

    def __init__(self, grid_w: int, grid_h: int):
        self.shape = observation_shape(grid_w, grid_h)
        _, self.h, self.w = self.shape
        self.cell = 1.0 / CELLS_PER_TILE
        self._xs = (np.arange(self.w) + 0.5) * self.cell
        self._ys = (np.arange(self.h) + 0.5) * self.cell
        self._static = np.zeros(self.shape, dtype=np.float32)

    def set_level(self, walls: np.ndarray, goal_pos, goal_radius: float) -> None:
        """Cache the channels that do not change during an episode."""
        self._static[:] = 0.0
        c = CELLS_PER_TILE
        self._static[CH_WALLS] = np.repeat(np.repeat(walls, c, axis=0), c, axis=1)
        self._splat(self._static[CH_GOAL], goal_pos[0], goal_pos[1], goal_radius)

    def build(self, agent_pos, agent_radius: float, guards) -> np.ndarray:
        obs = self._static.copy()
        self._splat(obs[CH_AGENT], agent_pos[0], agent_pos[1], agent_radius)
        for g in guards:
            self._splat(obs[CH_GUARDS], g.x, g.y, GUARD_BODY_RADIUS)
            self._splat(obs[CH_DANGER], g.x, g.y, g.spec.radius)
        return obs

    def _splat(self, channel: np.ndarray, x: float, y: float, r: float) -> None:
        soft = self.cell
        reach = r + soft
        c0 = max(0, int((x - reach) / self.cell))
        c1 = min(self.w, int((x + reach) / self.cell) + 1)
        r0 = max(0, int((y - reach) / self.cell))
        r1 = min(self.h, int((y + reach) / self.cell) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        dx = self._xs[c0:c1] - x
        dy = self._ys[r0:r1] - y
        d = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
        v = np.clip((r - d) / soft + 0.5, 0.0, 1.0).astype(np.float32)
        view = channel[r0:r1, c0:c1]
        np.maximum(view, v, out=view)
