"""Policies the viewer can run.

A policy is any callable ``policy(obs, info) -> action``. The action is either
a 2-vector (the env's native action) or an int index into
``DISCRETE_DIRECTIONS``. An optional ``reset()`` method is called at the start
of every episode.
"""
from __future__ import annotations

import importlib
import math

import numpy as np

from .geometry import tile_center, tile_of
from .planner import plan_path, steps_per_tile


class RandomPolicy:
    name = "random"

    def __init__(self, env):
        self.space = env.action_space

    def __call__(self, obs, info):
        return self.space.sample()


class HumanPolicy:
    """WASD / arrow keys. Needs the pygame window to have focus."""
    name = "human"

    def __init__(self, env):
        pass

    def __call__(self, obs, info):
        import pygame
        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_RIGHT] or keys[pygame.K_d]) - (keys[pygame.K_LEFT] or keys[pygame.K_a])
        dy = (keys[pygame.K_DOWN] or keys[pygame.K_s]) - (keys[pygame.K_UP] or keys[pygame.K_w])
        n = math.hypot(dx, dy)
        if n == 0:
            return np.zeros(2, dtype=np.float32)
        return np.array([dx / n, dy / n], dtype=np.float32)


class ScriptedPolicy:
    """Follows the solver's plan. Not learned: it reads the env's state directly.

    With ``ignore_guards=True`` it walks the shortest path and pays no
    attention to guards ("beeline"), which is a handy baseline that should
    fail on the guarded levels.
    """

    def __init__(self, env, ignore_guards: bool = False):
        self.env = env.unwrapped
        self.ignore_guards = ignore_guards
        self.name = "beeline" if ignore_guards else "scripted"
        self._plan = None
        self._t0 = 0
        self.solved = True   # False if no safe plan existed this episode

    def reset(self):
        self._plan = None
        self.solved = True

    def _make_plan(self):
        env = self.env
        level = env.level
        x, y = env.agent_pos
        start = tile_of(x, y)
        goal = tile_of(*env.goal_pos)
        cx, cy = tile_center(start)
        # First walk to the centre of the current tile; the plan starts there.
        self._t0 = env.steps + int(math.ceil(math.hypot(cx - x, cy - y) / env.agent_speed - 1e-9))
        plan = None
        if not self.ignore_guards and level.guards:
            traj, radii = level.guard_trajectory(env.max_steps)
            plan = plan_path(level.walls, start, goal, traj, radii, t0=self._t0,
                             agent_speed=env.agent_speed)
            self.solved = plan is not None
        if plan is None:
            plan = plan_path(level.walls, start, goal, agent_speed=env.agent_speed)
        self._plan = plan or [start]

    def __call__(self, obs, info):
        env = self.env
        if self._plan is None:
            self._make_plan()
        if env.steps < self._t0:
            target = self._plan[0]
        else:
            i = (env.steps - self._t0) // steps_per_tile(env.agent_speed)
            target = self._plan[min(i + 1, len(self._plan) - 1)]
        tx, ty = tile_center(target)
        dx, dy = tx - env.agent_pos[0], ty - env.agent_pos[1]
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return np.zeros(2, dtype=np.float32)
        scale = min(1.0, d / env.agent_speed) / d
        return np.array([dx * scale, dy * scale], dtype=np.float32)


def load_policy(spec: str, env):
    """``human``, ``random``, ``scripted``, ``beeline`` or ``module:factory``.

    For ``module:factory`` the module is imported and ``factory(env)`` must
    return a policy callable - this is the hook for trained agents.
    """
    if spec == "human":
        return HumanPolicy(env)
    if spec == "random":
        return RandomPolicy(env)
    if spec == "scripted":
        return ScriptedPolicy(env)
    if spec == "beeline":
        return ScriptedPolicy(env, ignore_guards=True)
    if ":" in spec:
        module_name, attr = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), attr)
        return factory(env)
    raise ValueError(f"unknown policy {spec!r}; use human, random, scripted, "
                     "beeline or module:factory")
