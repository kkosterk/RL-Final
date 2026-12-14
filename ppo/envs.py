"""What sits between the stealth env and the agent: discrete actions, frame
stacking, and a simple in-process batch of environments."""
from __future__ import annotations

import numpy as np

from stealth.env import DISCRETE_DIRECTIONS, RewardConfig, StealthEnv
from stealth.generator import RandomLevelConfig


class FrameStack:
    """The last ``n_stack`` observations, oldest first, on the channel axis.

    One frame does not show which way a guard is moving; a few in a row do.
    After a reset every slot holds the first frame.
    """

    def __init__(self, n_stack: int, frame_shape: tuple[int, int, int]):
        self.n_stack = n_stack
        c, h, w = frame_shape
        self._frames = np.zeros((n_stack, c, h, w), dtype=np.float32)
        self._shape = (n_stack * c, h, w)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        self._frames[:] = frame
        return self.get()

    def push(self, frame: np.ndarray) -> np.ndarray:
        self._frames[:-1] = self._frames[1:]
        self._frames[-1] = frame
        return self.get()

    def get(self) -> np.ndarray:
        return self._frames.reshape(self._shape).copy()


class StackedEnv:
    """One stealth env taking a discrete action index and returning stacked frames."""

    def __init__(self, level, n_stack: int = 4, reward: RewardConfig | None = None,
                 random_config: RandomLevelConfig | None = None):
        self.env = StealthEnv(level=level, reward=reward, random_config=random_config)
        self.stack = FrameStack(n_stack, self.env.observation_space.shape)
        self.obs_shape = self.stack._shape

    def set_level(self, level) -> None:
        self.env.set_level(level)

    def reset(self, seed: int | None = None) -> np.ndarray:
        frame, _ = self.env.reset(seed=seed)
        return self.stack.reset(frame)

    def step(self, action: int):
        frame, reward, terminated, truncated, info = self.env.step(
            DISCRETE_DIRECTIONS[int(action)])
        return self.stack.push(frame), reward, terminated, truncated, info


class StealthVec:
    """``n_envs`` environments stepped one after another in this process.

    When an episode ends its environment is reset straight away, so ``step``
    always returns the observation to act on next. What ended is reported in
    ``finished``: one dict per finished episode with ``env``, ``level``,
    ``return``, ``steps``, ``outcome`` and ``final_obs`` (the last observation
    of that episode, needed to bootstrap the value when it timed out).
    """

    def __init__(self, n_envs: int, level, n_stack: int = 4,
                 reward: RewardConfig | None = None,
                 random_config: RandomLevelConfig | None = None):
        self.envs = [StackedEnv(level, n_stack, reward, random_config) for _ in range(n_envs)]
        self.n_envs = n_envs
        self.obs_shape = self.envs[0].obs_shape
        self._obs = np.zeros((n_envs, *self.obs_shape), dtype=np.float32)

    def set_level(self, level) -> None:
        """Takes effect at each environment's next reset."""
        for e in self.envs:
            e.set_level(level)

    def reset(self, seeds=None) -> np.ndarray:
        """Start a new episode everywhere. Without seeds each env carries on its own RNG."""
        for i, e in enumerate(self.envs):
            self._obs[i] = e.reset(None if seeds is None else int(seeds[i]))
        return self._obs.copy()

    def step(self, actions):
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        terminated = np.zeros(self.n_envs, dtype=bool)
        truncated = np.zeros(self.n_envs, dtype=bool)
        finished = []
        for i, e in enumerate(self.envs):
            obs, rewards[i], terminated[i], truncated[i], info = e.step(actions[i])
            if terminated[i] or truncated[i]:
                finished.append({
                    "env": i, "level": info["level"], "return": e.env.episode_return,
                    "steps": info["steps"], "outcome": info["outcome"], "final_obs": obs})
                obs = e.reset()
            self._obs[i] = obs
        return self._obs.copy(), rewards, terminated, truncated, finished
