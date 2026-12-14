# Run 5: why level 1 stopped being learned (2 x 400k steps)

Run 4 changed two things on level 1 at once and learned nothing. These two
level-1-only runs (seed 0, 401,408 steps, about 10 minutes each) change one
thing each. "Old reward" is step -0.001 and no timeout penalty, with the value
bootstrapped at a timeout; "new reward" is timeout -1 and no step cost.

| Run | Start and goal | Reward | Training success, last 100 | Evaluation success |
|---|---|---|---|---|
| run 2, level 1 stage (268k steps) | fixed | old | 90% | 81% |
| `random_start_old_reward` | random | old | 13% (about 20% from 50k to 350k) | 10% |
| `fixed_start_new_reward` | fixed | new | 0% | 0% |
| run 4, level 1 stage (450k steps) | random | new | 2% | 0% |

Commands:

    python -m ppo.train --mode curriculum --last-level 1 --total-steps 400000 \
        --timeout-penalty 0 --step-cost -0.001 --run-name random_start_old_reward
    python -m ppo.train --mode curriculum --last-level 1 --total-steps 400000 \
        --fixed-maps --run-name fixed_start_new_reward

## What the policies do (60 episodes each, sampled actions)

| Policy | Played on | Success | Share of the way covered | Ends this far from its start | Entropy |
|---|---|---|---|---|---|
| run 2 level 1 (fixed, old) | fixed level 1 | 98% | 100% | 10.6 tiles | 1.06 |
| run 2 level 1 (fixed, old) | random level 1 | 10% | -10% | 8.6 tiles | 1.71 |
| random, old reward | random level 1 | 18% | 46% | 11.0 tiles | 1.93 |
| fixed, new reward | fixed level 1 | 0% | 3% | 1.5 tiles | 1.81 |
| random, new reward (run 4) | random level 1 | 5% | 13% | 4.9 tiles | 1.99 |

(A uniform choice among the 9 moves has entropy 2.20.)

- The new reward stops learning even on the fixed level 1 that the old reward
  learned to 90%: the agent stays within about 1.5 tiles of where it starts
  and picks "stay" 30% of the time.
- The random start and goal is a harder task by itself: with the old reward
  the agent drifts toward the goal (46% of the way) but its policy is still
  close to random after 400k steps.
- The run-2 level-1 policy had only learned to head right: it scores 98% on
  the fixed room and 10% when the goal can be anywhere.

## Afterwards

The random levels and the timeout reward were dropped after these tests: the
environment is back to fixed maps for levels 1-5, a random level 6, a step
cost of -0.001 and no timeout penalty, as in runs 1-3. The trainer options
used above (`--timeout-penalty`, `--step-cost`, `--fixed-maps`) no longer
exist. `code/` holds the code these runs and run 4 used: a patch against the
committed environment and tests, and the trainer files as they were.
