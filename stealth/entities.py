"""Guards: a position, a detection radius, and an optional patrol route."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

GUARD_BODY_RADIUS = 0.3  # drawn size only; detection uses GuardSpec.radius


@dataclass(frozen=True)
class GuardSpec:
    """Static description of a guard.

    waypoints: world coordinates. One point = stationary guard. The guard
        starts on the first point and walks to each in turn.
    loop:      True  -> after the last waypoint walk straight to the first.
               False -> walk the route back and forth.
    speed:     tiles per step.
    radius:    detection radius in tiles; the agent is caught inside it.
    pauses:    steps to stand still on arriving at each waypoint (missing = 0).
    phase:     steps simulated before the episode starts, to shift timing.
    """
    waypoints: tuple[tuple[float, float], ...]
    loop: bool = False
    speed: float = 1.0        # one tile per step, the same as the agent
    radius: float = 1.5
    pauses: tuple[int, ...] = ()
    phase: int = 0

    @property
    def is_stationary(self) -> bool:
        return len(self.waypoints) < 2


def stationary(x: float, y: float, radius: float = 1.5) -> GuardSpec:
    return GuardSpec(waypoints=((float(x), float(y)),), radius=radius)


def patrol(points: Sequence[tuple[float, float]], *, loop: bool = False,
           speed: float = 1.0, radius: float = 1.5, pause: int = 0,
           phase: int = 0) -> GuardSpec:
    """Patrol through ``points``, pausing ``pause`` steps at each of them."""
    pts = tuple((float(x), float(y)) for x, y in points)
    return GuardSpec(waypoints=pts, loop=loop, speed=speed, radius=radius,
                     pauses=(int(pause),) * len(pts), phase=phase)


class Guard:
    """Live guard state. Deterministic; never reacts to the agent."""

    __slots__ = ("spec", "x", "y", "heading", "_target", "_dir", "_wait")

    def __init__(self, spec: GuardSpec):
        self.spec = spec
        self.x, self.y = spec.waypoints[0]
        self.heading = 0.0  # radians, direction of travel (for drawing only)
        self._target = 1 if len(spec.waypoints) > 1 else 0
        self._dir = 1
        self._wait = 0
        if not spec.is_stationary:
            tx, ty = spec.waypoints[1]
            self.heading = math.atan2(ty - self.y, tx - self.x)
        for _ in range(spec.phase):
            self.step()

    def step(self) -> None:
        spec = self.spec
        wps = spec.waypoints
        if len(wps) < 2:
            return
        if self._wait > 0:
            self._wait -= 1
            return
        tx, ty = wps[self._target]
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy)
        if d > 1e-9:
            self.heading = math.atan2(dy, dx)
        if d <= spec.speed + 1e-9:
            self.x, self.y = tx, ty
            if self._target < len(spec.pauses):
                self._wait = spec.pauses[self._target]
            self._next_target()
        else:
            self.x += dx / d * spec.speed
            self.y += dy / d * spec.speed

    def _next_target(self) -> None:
        n = len(self.spec.waypoints)
        if self.spec.loop:
            self._target = (self._target + 1) % n
            return
        nxt = self._target + self._dir
        if nxt < 0 or nxt >= n:
            self._dir = -self._dir
            nxt = self._target + self._dir
        self._target = nxt


_periods: dict[GuardSpec, int] = {}


def patrol_period(spec: GuardSpec) -> int:
    """Steps for a patrol to come back to where it started, heading the same way."""
    if spec.is_stationary:
        return 1
    key = replace(spec, phase=0)
    if key not in _periods:
        guard = Guard(key)
        start = (guard.x, guard.y, guard._target, guard._dir, guard._wait)
        steps = 0
        while True:
            guard.step()
            steps += 1
            if (guard.x, guard.y, guard._target, guard._dir, guard._wait) == start:
                break
            if steps >= 100_000:   # route never closes exactly; any long window will do
                break
        _periods[key] = steps
    return _periods[key]


def simulate_guards(specs: Sequence[GuardSpec], n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Guard positions for steps 0..n_steps.

    Returns (positions[n_steps + 1, n_guards, 2], radii[n_guards]). Row ``t``
    is where the guards are after ``t`` environment steps.
    """
    guards = [Guard(s) for s in specs]
    traj = np.zeros((n_steps + 1, len(guards), 2), dtype=np.float64)
    for t in range(n_steps + 1):
        for i, g in enumerate(guards):
            traj[t, i, 0] = g.x
            traj[t, i, 1] = g.y
            g.step()
    radii = np.array([s.radius for s in specs], dtype=np.float64)
    return traj, radii
