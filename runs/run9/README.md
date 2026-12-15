# Run 9: curriculum vs level 6 only with a stronger progress reward (1M steps each)

Trained 2026-12-14 on one T4 GPU each, seed 0. Identical to
[run 7](../run7/README.md) except for one setting: the progress reward is 0.1
per tile instead of 0.02 (`--progress-reward 0.1`), the change that
run 8 (in the git history, at commit `0701e45`) found gets the level-6-only agent unstuck.

| Folder | What was trained | Wall time |
|---|---|---|
| `curriculum/` | `python -m ppo.train --mode curriculum --total-steps 1000000 --progress-reward 0.1` | 23.4 min |
| `level6/` | `python -m ppo.train --mode level6 --total-steps 1000000 --progress-reward 0.1` | 24.6 min |

**Result: both solve level 6 (curriculum 99%, level 6 only 100%), and training
on level 6 alone gets there sooner.** One seed each.

Returns are on a different scale from run 7: a success is worth about +2.5
here (about +1.2 there), because progress pays five times as much.

## Results

### Curriculum (42,332 training episodes)

| Level | Steps | Training episodes | Goal / caught / timeout | Training success, last 100 | Steps on the level until 90% | Eval success on the level | Eval return | Level-6 eval success at that point |
|---|---|---|---|---|---|---|---|---|
| 1 | 167,936 | 10,180 | 9,684 / 0 / 496 | 100% | 54,896 | 100% | +2.15 | 0% |
| 2 | 165,888 | 7,402 | 7,142 / 0 / 260 | 100% | 27,232 | 100% | +2.64 | 0% |
| 3 | 167,936 | 7,106 | 6,641 / 1 / 464 | 100% | 47,648 | 100% | +2.47 | 0% |
| 4 | 165,888 | 7,480 | 6,893 / 468 / 119 | 99% | 33,504 | 100% | +2.53 | 0% |
| 5 | 165,888 | 3,757 | 3,093 / 375 / 289 | 96% | 70,336 | 98% | +2.47 | 51% |
| 6 | 167,936 | 6,407 | 5,965 / 439 / 3 | 99% | 18,912 | 99% | +2.52 | 99% |

"Steps on the level until 90%" is when the last 100 training episodes first
reached 90% success. Added over the six levels it is 252,528 steps.

### Level 6 only (41,881 training episodes)

| Steps | Training episodes | Goal / caught / timeout | Training success, last 100 | Steps until 90% | Eval success | Eval return |
|---|---|---|---|---|---|---|
| 1,001,472 | 41,881 | 38,658 / 3,077 / 146 | 98% | 143,440 | 100% | +2.55 |

### Level-6 evaluation over training (50 episodes each)

| Steps | Curriculum (level it was on) | Level 6 only |
|---|---|---|
| 50k | 0% (level 1) | 0% |
| 100k | 0% (level 1) | 40% |
| 150k | 0% (level 1) | 92% |
| 200k - 700k | 0% (levels 2-5) | 100% |
| 750k | 58% (level 5) | 100% |
| 800k | 60% (level 5) | 100% |
| 850k | 86% (level 6) | 98% |
| 900k | 100% (level 6) | 100% |
| 950k | 98% (level 6) | 100% |
| end (100 episodes) | 99% | 100% |

## Reading

- With this reward the curriculum is not needed to solve level 6, and it is not
  faster. Level 6 alone reached 90% in 143,440 steps. The curriculum's levels
  needed 252,528 steps between them to reach 90% each, so even a schedule that
  moved on the moment a level was learned would take longer; the even split
  used here does not reach level 6 until step 833,000.
- The curriculum still helps on the last step: its agent needed 18,912 steps
  on level 6 to reach 90%, against 143,440 from scratch, and scored 51% there
  before training on it.
- Compare with run 7 (progress 0.02): there the curriculum reached 100% and
  level 6 alone 0%. The curriculum's advantage in this project is robustness
  to a weak reward, not speed.

## Files

Each folder holds `config.json`, `summary.json`, `episodes.csv`, `evals.csv`,
`train.log` and `checkpoints/`.
