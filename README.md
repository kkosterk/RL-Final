# Stealth curriculum environments

A small 2D stealth game on a 20 x 14 grid of tiles for studying how curriculum learning affects
a reinforcement-learning agent. This repository contains the environment, a
pygame viewer, and a PPO agent that can be trained with the curriculum or on
the final level alone (see [Train PPO](#train-ppo)).

The agent (blue) must reach the goal (green) without coming within a guard's
detection radius (red disc). Being detected ends the episode.

Every level is a fixed hand-made map. The goal is placed on one of a few set
spots at the start of each episode (and the start varies by a tile or two). On
levels 4-6 each patrol
also starts at a random point of its route, so the agent has to react to where
the guards are rather than memorise when to move. All of it is set by the seed.

| Level | Name | What it asks of the agent |
|---|---|---|
| 1 | Open room | Reach a goal; nothing in the way |
| 2 | Obstacles | Navigate around walls |
| 3 | Stationary guard | Open hall of pillars; a guard blocks the shortest route to the goal, any way round is free |
| 4 | One patrol | A guard walks past three gaps in a wall, starting somewhere different each episode; wait for it to pass or use a gap it is not near |
| 5 | Two patrols | One guard walks past three gaps, another circles the block in front of the goal, both starting at random points; fewer safe moments |
| 6 | Three patrols | The map of level 5 with a third guard walking up and down the middle of the room; past the first wall no stretch is unwatched for long |

### Test levels: level 6 with other guards

Three more levels are never trained on. Each is level 6 - the same walls,
starts, goals and step limit - with different guards, to test whether an agent
that solves level 6 has learned to watch guards or only the three it trained
against. They are about as hard as level 6 for the solver.

| Level | Name | What is different from level 6 |
|---|---|---|
| 6a | New timing | The same three routes: the first patrol no longer pauses at its ends, the middle one pauses 5 steps instead of 2, and the one circling the block stops for a step at each corner |
| 6b | New routes | The same kinds of guard: both up-and-down patrols are one column further right and walk further, and the block is circled the other way round |
| 6c | New guards | Kinds of guard level 6 does not have: one standing still in the middle of the room, and two walking left and right along the passages above and below the block |

![Level 6 and its three test levels](docs/maps/level6_test_levels.png)

## Watch or play

```
python -m stealth.viewer --level 4 --policy scripted
python -m stealth.viewer --level 6 --policy human --seed 3
python -m stealth.viewer --level 6b --policy scripted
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

env = gym.make("Stealth-L4-v0")            # L1 .. L6; test levels L6a, L6b, L6c
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

env.unwrapped.set_level(5)                 # takes effect at the next reset()
env.unwrapped.set_level("6a")              # a test level
```

- **Observation** `float32 [5, 56, 80]` in `[0, 1]`: walls, agent, goal, guards,
  danger zone. Identical shape on every level. One frame does not show which
  way a guard is moving - stack frames (`gymnasium.wrappers.FrameStackObservation`)
  if the agent needs that.
- **Action** `Box(-1, 1, (2,))`: a direction (x right, y down). The agent steps
  one whole tile that way (8 directions) or waits; a step into a wall or past a
  wall's corner does nothing. Wrap with `stealth.DiscreteActions` for the 9
  discrete moves. Guards also move one tile per step, so the agent cannot
  outrun one; a patrolling guard catches it on the guard's own tile or any of
  the eight around it.
- **Reward** (`stealth.RewardConfig`): `+1` goal, `-1` caught, `-0.005` per step,
  plus `0.02` per tile of progress along the shortest path. Pass
  `reward=RewardConfig(progress=0)` for sparse reward.
- **`info`**: `outcome` (`goal` / `caught` / `timeout`), `is_success`, `level`,
  `level_label` (`"6a"` on a test level), `steps`, `agent_pos`, `goal_pos`, `distance_to_goal`.
- **Random levels** (not part of the curriculum): `StealthEnv(level="random")`
  or `gym.make("Stealth-Random-v0")` builds a new map every episode; shape it
  with `random_config=RandomLevelConfig(n_guards=(2, 3))`.
  Walls are laid across the shortest route and kept only if they force a detour;
  guards stand on the route, patrol across or along it, or circle a wall beside it.
  A level is only used if walking straight at the goal gets caught and the solver
  can still find a safe way through.

## Train PPO

Two runs to compare, each with the same budget of environment steps:

```
python -m ppo.train --mode curriculum     # levels 1 -> 6
python -m ppo.train --mode level6         # level 6 from the start
```

On the cluster: `sbatch train_ppo.sbatch curriculum` and `sbatch train_ppo.sbatch level6`
(arguments after the mode are passed on, e.g. `--seed 1 --total-steps 3000000`).

- **Agent** (`ppo/model.py`): the last 4 observations stacked (`[20, 56, 80]`)
  go through four 3x3 convolutions and a 256-unit layer; an actor head scores
  the 9 discrete moves and a critic head estimates the value. 1.25M parameters.
- **Curriculum**: the budget is split evenly, so each of the six levels gets a
  sixth of the steps and the agent moves on when its share is used up, however
  well it is doing. `--last-level N` ends the curriculum at level N and splits
  the budget over levels 1 to N.
- **Evaluation**: greedy (most likely action) on fixed seeds that training
  never uses, so both runs are scored on the same level-6 episodes (the same
  starts, goals and patrol positions). Level 6 is
  scored every `--eval-every` steps in both modes; when a level ends the agent
  is scored on that level and on level 6. At the end of the run it is also
  scored on the test levels 6a, 6b and 6c.
- **Reward**: `--progress-reward` sets the reward per tile of progress
  (default `0.02`, the environment's own).

Each run writes to `runs/<mode>_seed<seed>/`:

| File | What it holds |
|---|---|
| `summary.json` | One record per level trained on: why it ended, episodes, steps, training reward and success, evaluation on that level and on level 6, and the policy file. Plus the final result, with the scores on the test levels. |
| `episodes.csv` | Every training episode: step, level, return, length, outcome. |
| `evals.csv` | Every evaluation (`periodic` level-6 scores, `stage_end` scores, and the final `test` scores on levels 6a-6c). |
| `checkpoints/level<N>.pt` | The policy as it was when level N ended. |
| `checkpoints/final.pt` | The policy at the end of the run. |
| `config.json` | The settings of the run. |

Score or watch a saved policy:

```
python -m ppo.evaluate runs/curriculum_seed0/checkpoints/level4.pt --level 4
python -m ppo.evaluate runs/curriculum_seed0/checkpoints/final.pt --level 6a     # a test level
PPO_CHECKPOINT=runs/curriculum_seed0/checkpoints/final.pt python -m stealth.viewer --level 6 --policy ppo.play:load
```

### Replays of the trained agents

The repository holds the result tables of every run in `runs/` and the final
policy of runs 7-10, so the agents can be watched without training:

```
PPO_CHECKPOINT=runs/run7/level6/checkpoints/final.pt     python -m stealth.viewer --level 6 --policy ppo.play:load   # baseline: waits, never reaches the goal
PPO_CHECKPOINT=runs/run7/curriculum/checkpoints/final.pt python -m stealth.viewer --level 6 --policy ppo.play:load   # curriculum: solves level 6
PPO_CHECKPOINT=runs/run9/level6/checkpoints/final.pt     python -m stealth.viewer --level 6 --policy ppo.play:load   # level 6 only, progress reward 0.1
PPO_CHECKPOINT=runs/run9/curriculum/checkpoints/final.pt python -m stealth.viewer --level 6c --policy ppo.play:load  # a test level it fails
```

| Run | Policies (`runs/<run>/<name>/checkpoints/final.pt`) |
|---|---|
| `run7` | `level6` (the baseline), `curriculum` - default reward, 1M steps |
| `run8` | `no_guards`, `no_catch_penalty`, `progress_x5` - level 6 only, one change each |
| `run9` | `level6`, `curriculum` - progress reward 0.1, 1M steps |
| `run10` | `level6`, `curriculum` - progress reward 0.1, 500k steps |

In the viewer, `1`-`6` switch level, `R` replays the episode, `N` starts the next one.

## Tests

```
python -m pytest
```
