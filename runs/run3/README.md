# Run 3: PPO with and without the curriculum, 5M steps each

Trained 2026-12-13 on one T4 GPU each, seed 0. Identical to
[run 1](../run1/README.md) and [run 2](../run2/README.md) (same state, actions,
reward, network, PPO settings, curriculum rule and evaluation maps) except for
the budget:

| Setting | Run 2 | Run 3 |
|---|---|---|
| Environment steps per run | 3,000,000 | 5,000,000 (5,001,216 after rounding) |
| Most steps on one of levels 1-5 | 375,000 | 625,000 (626,688 in practice) |
| Periodic level-6 evaluations | 59 | 99 |

This run used the environment as it was for runs 1 and 2: levels 1-5 on their
fixed hand-made maps, step cost -0.001, no timeout penalty. It started before
levels 1-5 were made random, so it is not comparable with later runs.

| Folder | What was trained | Wall time |
|---|---|---|
| `curriculum/` | `python -m ppo.train --mode curriculum --total-steps 5000000` | 145.5 min |
| `level6/` | `python -m ppo.train --mode level6 --total-steps 5000000` | 134.3 min |

**Result: levels 1-4 all reached 90%, levels 5 and 6 did not move.** Both runs
still scored 0% success on the 100 level-6 evaluation maps.

## Results

### Curriculum

| Level | Why it ended | Steps | Training episodes | Training success, last 100 | Training return, last 100 | Eval success on the level | Eval return on the level | Level-6 eval success at that point |
|---|---|---|---|---|---|---|---|---|
| 1 | reached 90% | 235,520 | 946 | 90% | +0.99 | 79% | +0.86 | 0% |
| 2 | reached 90% | 215,040 | 678 | 93% | +1.11 | 69% | +0.78 | 0% |
| 3 | reached 90% | 86,016 | 273 | 90% | +0.96 | 33% | +0.18 | 0% |
| 4 | reached 90% | 92,160 | 370 | 90% | +0.89 | 87% | +0.88 | 0% |
| 5 | step cap | 626,688 | 819 | 0% | -0.82 | 0% | -0.86 | 0% |
| 6 | budget used up | 3,745,792 | 6,810 | 0% | -0.64 | 0% | -0.67 | 0% |

Total: 9,896 training episodes. No training episode reached the goal on level
5 (819 episodes) or level 6 (6,810 episodes).

### Level 6 only

| Training episodes | Training success, last 100 | Training return, last 100 | Eval success | Eval return |
|---|---|---|---|---|
| 9,332 | 0% | -0.61 | 0% | -0.66 |

No training episode reached the goal.

### Final policies on the 100 level-6 evaluation maps

| Run | Success | Caught | Timed out | Mean return |
|---|---|---|---|---|
| Curriculum | 0% | 22% | 78% | -0.67 |
| Level 6 only | 0% | 18% | 82% | -0.66 |

The best periodic level-6 score in either run was 2% (1 of 50 episodes).

## Reading

More steps did not help: the pattern is the same as in run 2. The fixed
levels 1-4 are learned as memorised routes, which does not carry over to
level 5 or to the random maps of level 6 (see "How the policies fail" in the
[run 2 notes](../run2/README.md)).

## Files

Each folder holds `config.json`, `summary.json`, `episodes.csv`, `evals.csv`,
`train.log` and `checkpoints/` (`level<N>.pt` when a level ended, `final.pt`).
