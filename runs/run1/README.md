# Run 1: PPO with and without the curriculum, 1M steps each

Trained 2026-12-13 on one T4 GPU each, seed 0. Code: branch `stealth-env` at
`d324650` plus the `ppo/` package (uncommitted at the time of the run).

| Folder | What was trained | Wall time |
|---|---|---|
| `curriculum/` | Levels 1 -> 6 in order (`python -m ppo.train --mode curriculum`) | 29.8 min |
| `level6/` | Level 6 from the start (`python -m ppo.train --mode level6`) | 27.9 min |

Both runs used the same agent, reward, hyperparameters and step budget, and
were scored on the same level-6 evaluation maps.

**Result: neither run learned level 6.** Both scored 0% success on the 100
level-6 evaluation maps. Details under [Results](#results).

## The task

A 20 x 14-tile map. The agent must reach the goal without entering any guard's
detection radius.

| Level | Name | Step limit |
|---|---|---|
| 1 | Open room (no walls, no guards) | 400 |
| 2 | Obstacles (walls, no guards) | 400 |
| 3 | Stationary guard | 400 |
| 4 | One patrol | 600 |
| 5 | Two patrols | 800 |
| 6 | Random map: 3-5 walls, 1-3 guards, new every episode | 600 |

Guards are scripted and never react to the agent. A guard either stands still
or walks a fixed route at constant speed (0.1 tiles/step on levels 4-5,
0.08-0.12 on level 6), pausing at route ends (10 steps on levels 4-5, 0-15 on
level 6). On levels 4-6 each patrol starts at a random point of its route.
Detection is a full circle (radius 1.5 tiles on levels 3-5, 1.2-1.6 on level 6)
and is not blocked by walls.

## State (what the agent sees)

The last 4 observations stacked: a `[20, 56, 80]` float tensor in `[0, 1]`.
Each observation is 5 top-down images of the whole map at 4 cells per tile:

| Channel | Shows |
|---|---|
| 0 | walls |
| 1 | the agent (disc, radius 0.3 tiles) |
| 2 | the goal (disc, radius 0.5 tiles) |
| 3 | guard bodies |
| 4 | danger zone: every guard's detection disc |

This is the agent's only input. It gets no coordinates, level number, step
counter, reward or previous action. Guard direction can only be inferred from
how the discs move across the 4 frames.

## Actions

9 discrete moves: stay, or move in one of 8 compass directions at 0.2 tiles per
step.

## Reward

The environment's default `RewardConfig`, unchanged:

| Event | Reward |
|---|---|
| Every step | -0.001 |
| Progress | +0.02 per tile of shortest-path distance to the goal gained (negative when moving away) |
| Reaching the goal | +1, episode ends |
| Entering a detection radius | -1, episode ends |
| Step limit reached | nothing extra; the episode is cut off |

For scale: the scripted solver scores about +1.2 to +1.3 per episode; standing
still until the level-6 limit gives -0.6; being caught gives about -1.

Order within a step: the agent moves, the guards move, then detection is
checked before the goal (reaching the goal inside a radius counts as caught).

During training only, a timed-out step also receives `gamma * V(final state)`,
so a timeout is not learned as a dead end. All returns recorded in these files
are the plain environment reward.

## Agent

CNN actor-critic, 1,247,850 parameters (`ppo/model.py`):

```
input                      20 x 56 x 80
conv 3x3 stride 1, 32  ->  32 x 56 x 80
conv 3x3 stride 2, 64  ->  64 x 28 x 40
conv 3x3 stride 2, 64  ->  64 x 14 x 20
conv 3x3 stride 2, 64  ->  64 x  7 x 10
flatten, linear 256
actor: linear 9 (move scores)      critic: linear 1 (state value)
```

## Training (PPO)

| Setting | Value |
|---|---|
| Budget | 1,000,000 environment steps (1,001,472 after rounding to whole updates) |
| Parallel environments | 16 |
| Steps per environment per update | 128 (2,048 steps per update, 489 updates) |
| Epochs x minibatches per update | 4 x 4 |
| Learning rate | 2.5e-4, Adam, constant |
| Discount gamma / GAE lambda | 0.99 / 0.95 |
| Clip range | 0.2 |
| Entropy / value coefficients | 0.01 / 0.5 |
| Gradient clipping | 0.5 |
| Frames stacked | 4 |
| Seed | 0 |

The exact settings are in each folder's `config.json`.

## Curriculum rule

The agent moves to the next level when either is true, checked after every
update:

1. it reached the goal in at least 90% of its last 100 training episodes on the
   level, or
2. it has spent an eighth of the budget on the level (125,000 steps; 126,976 in
   practice because updates are 2,048 steps).

Level 6 gets the rest of the budget. Network weights and optimizer state carry
over; every environment starts a fresh episode on the new level.

## Evaluation

- Greedy: the agent takes its most likely action.
- Fixed seeds from 1,000,000 upward, never used in training, so both runs are
  scored on the same maps. The 100 level-6 maps are all different (33 with one
  guard, 38 with two, 29 with three).
- Every 50,000 steps: 50 level-6 episodes (`periodic` rows in `evals.csv`).
- When a level ends and at the end of the run: 100 episodes on that level and
  100 on level 6 (`stage_end` rows, and `summary.json`).
- Evaluation steps do not count against the training budget.

## Results

### Curriculum

Every level ended by the step cap; none reached 90%.

| Level | Training episodes | Training success, last 100 | Training return, last 100 | Eval success on the level | Eval return on the level | Level-6 eval success at that point |
|---|---|---|---|---|---|---|
| 1 | 389 | 48% | +0.38 | 49% | +0.41 | 0% |
| 2 | 336 | 55% | +0.55 | 31% | +0.22 | 0% |
| 3 | 373 | 82% | +0.89 | 67% | +0.68 | 1% |
| 4 | 403 | 62% | +0.46 | 18% | -0.26 | 1% |
| 5 | 165 | 0% | -0.80 | 0% | -0.76 | 1% |
| 6 | 666 | 0% | -0.64 | 0% | -0.63 | 0% |

Total: 2,332 training episodes. Level 6 had 366,592 steps.

### Level 6 only

| Training episodes | Training success, last 100 | Training return, last 100 | Eval success | Eval return |
|---|---|---|---|---|
| 1,989 | 0% | -0.82 | 0% | -0.71 |

No training episode reached the goal.

### Final policies on the 100 level-6 evaluation maps

| Run | Success | Caught | Timed out | Mean return |
|---|---|---|---|---|
| Curriculum | 0% | 13% | 87% | -0.63 |
| Level 6 only | 0% | 31% | 69% | -0.71 |

### Reading these numbers

- One seed per run, so small differences are not evidence either way.
- Level 1 was still improving when the cap moved the agent on, so later levels
  started from a half-learned policy.
- Greedy evaluation can score well below the sampled training policy (level 4:
  18% against 62%), because the greedy agent often stalls until the step limit.
- With 100 episodes a success rate is accurate to roughly +/-10 points.

## Files in each folder

| File | What it holds |
|---|---|
| `summary.json` | One record per level trained on (why it ended, episodes, steps, training reward and success, evaluation on that level and on level 6, policy file) and the final result |
| `episodes.csv` | Every training episode: step, level, return, length, outcome |
| `evals.csv` | Every evaluation |
| `checkpoints/level<N>.pt` | The policy as it was when level N ended |
| `checkpoints/final.pt` | The policy at the end of the run |
| `checkpoints/latest.pt` | The policy at the last periodic evaluation (950,272 steps) |
| `config.json` | Settings of the run (`out` and `run_name` show where it was first written) |
| `train.log` | The job's console output |

Score or watch a saved policy, from the repository folder:

```
python -m ppo.evaluate runs/run1/curriculum/checkpoints/level3.pt --level 3
PPO_CHECKPOINT=runs/run1/curriculum/checkpoints/level3.pt python -m stealth.viewer --level 3 --policy ppo.play:load
```
