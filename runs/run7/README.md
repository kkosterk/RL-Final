# Run 7: PPO with and without the curriculum, 1M steps each (grid movement)

Trained 2026-12-13 on one T4 GPU each, seed 0. First full run on the
simplified environment; not comparable with runs 1-3.

| Folder | What was trained | Wall time |
|---|---|---|
| `curriculum/` | `python -m ppo.train --mode curriculum --total-steps 1000000` | 23.0 min |
| `level6/` | `python -m ppo.train --mode level6 --total-steps 1000000` | 25.4 min |

**Result: the curriculum solves level 6 (100%); training on level 6 alone
learns nothing (0%).** One seed each.

## Setup

- **Levels**: six fixed hand-made maps. Level 6 ("Three patrols") is the map of
  level 5 with a third guard. The goal is one of a few set spots each episode;
  patrols on levels 4-6 start at a random point of their route.
- **Movement**: the agent steps one whole tile per step (8 directions or wait);
  a step into a wall does nothing. Guards also move one tile per step and catch
  the agent on their own tile or any of the eight around it.
- **Step limits**: 80 (levels 1-3), 120 (level 4), 160 (levels 5-6).
- **Reward**: goal +1, caught -1, -0.005 per step, +0.02 per tile of progress
  along the shortest path, nothing extra at a timeout (the value is
  bootstrapped there).
- **State**: `[5, 56, 80]` picture (walls, agent, goal, guards, danger zone),
  last 4 stacked. **Actions**: 9 discrete moves. **Network**: 4 conv layers +
  256 units, actor and critic heads, 1.25M parameters.
- **PPO**: 16 environments x 128 steps, 4 epochs x 4 minibatches, lr 2.5e-4,
  gamma 0.99, GAE lambda 0.95, clip 0.2, entropy 0.01.
- **Curriculum rule**: an even split, a sixth of the budget on each level
  (about 166,700 steps), moving on when the share is used up.
- **Evaluation**: greedy, on seeds training never uses; 100 episodes when a
  level ends, 50 level-6 episodes every 50,000 steps in both runs.

## Results

### Curriculum (44,857 training episodes)

| Level | Steps | Training episodes | Training success, all | Training success, last 100 | Training return, last 100 | Eval success on the level | Eval return | Eval steps to goal | Level-6 eval success at that point |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 167,936 | 9,530 | 94% | 100% | +1.19 | 100% | +1.19 | 11 | 0% |
| 2 | 165,888 | 6,834 | 91% | 100% | +1.26 | 100% | +1.27 | 16 | 0% |
| 3 | 167,936 | 7,294 | 95% | 100% | +1.23 | 100% | +1.23 | 16 | 0% |
| 4 | 165,888 | 7,494 | 95% | 100% | +1.23 | 100% | +1.23 | 19 | 4% |
| 5 | 165,888 | 6,906 | 80% | 100% | +1.23 | 95% | +1.12 | 20 | 28% |
| 6 | 167,936 | 6,799 | 86% | 97% | +1.15 | 100% | +1.22 | 23 | 100% |

Training outcomes per level (goal / caught / timeout): L1 8,974 / 0 / 556;
L2 6,187 / 0 / 647; L3 6,894 / 5 / 395; L4 7,091 / 311 / 92;
L5 5,546 / 1,266 / 94; L6 5,868 / 863 / 68.

Policies: `curriculum/checkpoints/level1.pt` ... `level6.pt` (as each level
ended) and `final.pt`.

### Level 6 only (6,502 training episodes)

| Steps | Training episodes | Goal / caught / timeout | Training return, last 100 | Eval success | Eval return |
|---|---|---|---|---|---|
| 1,001,472 | 6,502 | 0 / 499 / 6,003 | -0.77 | 0% | -0.76 |

No training episode reached the goal. In the final evaluation 99% of episodes
ran out of steps and 1% were caught. Policy: `level6/checkpoints/final.pt`.

### Level-6 evaluation over training (50 episodes each)

| Steps | Curriculum (level it was on) | Level 6 only |
|---|---|---|
| 50k - 650k | 0% (levels 1-4) | 0% |
| 700k | 22% (level 5) | 0% |
| 750k | 36% (level 5) | 0% |
| 800k | 36% (level 5) | 0% |
| 850k | 54% (level 6) | 0% |
| 900k | 100% (level 6) | 0% |
| 950k | 100% (level 6) | 0% |
| end (100 episodes) | 100% | 0% |

## Reading

- The curriculum agent reaches level 6 with everything it needs: it scores 28%
  there before training on it (level 5 shares its map) and 100% after about
  50,000 steps on it.
- The level-6-only agent never finds the goal once. Moving toward it mostly
  ends in being caught (-1), so it settles on waiting out the clock (about
  -0.8), which is the better of the two outcomes it has seen.
- Each new level starts badly and recovers: on first meeting level 5 the agent
  was caught in 86% of episodes, and was at 94% success within 100,000 steps.

## Files

Each folder holds `config.json`, `summary.json`, `episodes.csv`, `evals.csv`,
`train.log` and `checkpoints/`.
