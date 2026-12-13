# Stealth curriculum environments

A small continuous 2D stealth game (20 x 14 tiles) for studying how curriculum learning affects
a reinforcement-learning agent. This repository currently contains the
environment and a pygame viewer; no agents or training code yet.

The agent (blue) must reach the goal (green) without coming within a guard's
detection radius (red disc). Being detected ends the episode.

On levels 1-5 the goal is placed on one of a few set spots at the start of each
episode (and the start varies by a tile or two). On levels 4 and 5 each patrol
also starts at a random point of its route, so the agent has to react to where
the guards are rather than memorise when to move. All of it is set by the seed.

| Level | Name | What it asks of the agent |
|---|---|---|
| 1 | Open room | Reach a goal; nothing in the way |
| 2 | Obstacles | Navigate around walls |
| 3 | Stationary guard | Open hall of pillars; a guard blocks the shortest route to the goal, any way round is free |
| 4 | One patrol | A guard walks past three gaps in a wall, starting somewhere different each episode; wait for it to pass or use a gap it is not near |
| 5 | Two patrols | One guard walks past three gaps, another circles the block in front of the goal, both starting at random points; fewer safe moments |
| 6 | Random | Seeded random walls, guards, patrols, start and goal, all placed on the agent's route |

## Watch or play

```
python -m stealth.viewer --level 4 --policy scripted
python -m stealth.viewer --level 6 --policy human --seed 3
```

Policies: `human` (WASD / arrows), `random`, `scripted` (a solver that reads the
env state - a reference, not a learned agent), `beeline` (shortest path, ignores
guards), or `module:factory` for your own.

Keys: `1`-`6` level, `R` replay episode, `N` next episode, `Space` pause,
`.` single step, `+`/`-` speed, `V` detection zones, `T` trail,
`O` the observation tensor the agent receives, `Esc` quit.

Add `--episodes 50 --fps 0` to run a batch quickly and print success rates.

### Showing a trained agent

Write a factory that takes the env and returns `policy(obs, info) -> action`:

```python
# my_agent.py
import torch

def load(env):
    net = torch.load("checkpoint.pt", weights_only=False).eval()
    def policy(obs, info):
        with torch.no_grad():
            return net(torch.as_tensor(obs)[None])[0].numpy()
    return policy
```

```
python -m stealth.viewer --level 5 --policy my_agent:load
```

The action may be a 2-vector or an int (an index into `stealth.DISCRETE_DIRECTIONS`).

## Use in code

```python
import gymnasium as gym
import stealth

env = gym.make("Stealth-L4-v0")            # L1 .. L6
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

env.unwrapped.set_level(5)                 # takes effect at the next reset()
```

- **Observation** `float32 [5, 56, 80]` in `[0, 1]`: walls, agent, goal, guards,
  danger zone. Identical shape on every level. One frame does not show which
  way a guard is moving - stack frames (`gymnasium.wrappers.FrameStackObservation`)
  if the agent needs that.
- **Action** `Box(-1, 1, (2,))`: desired velocity (x right, y down); zero waits.
  Wrap with `stealth.DiscreteActions` for 9 discrete moves.
- **Reward** (`stealth.RewardConfig`): `+1` goal, `-1` caught, `-0.001` per step,
  plus `0.02` per tile of progress along the shortest path. Pass
  `reward=RewardConfig(progress=0)` for sparse reward.
- **`info`**: `outcome` (`goal` / `caught` / `timeout`), `is_success`, `level`,
  `steps`, `agent_pos`, `goal_pos`, `distance_to_goal`.
- **Random levels**: `StealthEnv(level=6, random_config=RandomLevelConfig(n_guards=(2, 3)))`.
  Walls are laid across the shortest route and kept only if they force a detour;
  guards stand on the route, patrol across or along it, or circle a wall beside it.
  A level is only used if walking straight at the goal gets caught and the solver
  can still find a safe way through.

## Tests

```
python -m pytest
```
