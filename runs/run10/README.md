# Run 10: 500k steps each, scored on level 6 and on three test levels

Same setup as run 9 (progress reward 0.1 per tile, even-split curriculum, seed 0)
with half the budget: 500,000 steps per run, so the curriculum gets about 84,000
steps per level.

New in this run: at the end of training each agent is scored on the test
levels 6a, 6b and 6c - the map of level 6 with other guards (see the main
README and `docs/maps/level6_test_levels.png`). They are never trained on.

    sbatch train_ppo.sbatch curriculum --total-steps 500000 --progress-reward 0.1 --out runs/run10 --run-name curriculum
    sbatch train_ppo.sbatch level6     --total-steps 500000 --progress-reward 0.1 --out runs/run10 --run-name level6

## Level 6 (trained on)

| Run | Episodes | Evaluation success | Wall time |
|---|---|---|---|
| Curriculum | 13,256 | 100% | 12.1 min |
| Level 6 only | 17,637 | 100% | 11.4 min |

Level-6 evaluation over training (50 episodes each):

| Steps | 100k | 150k | 200k | 350k | 400k | 450k |
|---|---|---|---|---|---|---|
| Curriculum | 0% | 0% | 0% | 0% | 16% | 100% |
| Level 6 only | 76% | 98% | 100% | 100% | 100% | 100% |

The curriculum starts level 6 at about 418,000 steps.

Curriculum, level by level (100 evaluation episodes at the end of each level):

| Level | Steps | Episodes | Evaluation success | Level-6 success at that point |
|---|---|---|---|---|
| 1 | 83,968 | 2,815 | 100% | 0% |
| 2 | 83,968 | 3,755 | 100% | 0% |
| 3 | 83,968 | 1,300 | 33% | 0% |
| 4 | 81,920 | 2,728 | 97% | 0% |
| 5 | 83,968 | 878 | 99% | 60% |
| 6 | 83,968 | 1,780 | 100% | 100% |

Level 3 was not learned in its share of the steps this time (33%); the agent
still went on to learn levels 4 to 6.

## Test levels (never trained on), 100 episodes each, greedy

| Level | What differs from level 6 | Curriculum | Level 6 only |
|---|---|---|---|
| 6 | (trained on) | 100% | 100% |
| 6a New timing | same routes, other pauses | 37% (63% caught) | 42% (58% caught) |
| 6b New routes | same kinds of guard, shifted routes | 69% (31% caught) | 33% (67% caught) |
| 6c New guards | a standing guard and two left-right patrols | 0% (100% timeout) | 23% (77% caught) |

For comparison, the 1M-step agents of runs 7 and 9, 200 episodes each:

| Level | Run 9 curriculum | Run 9 level 6 only | Run 7 curriculum (progress 0.02) |
|---|---|---|---|
| 6 | 100% | 100% | 100% |
| 6a | 57% | 50% | 43% |
| 6b | 45% | 23% | 16% |
| 6c | 2% (98% caught) | 25% | 0% (70% timeout) |

## Reading

- Both agents solve level 6 with half the budget.
- Neither generalises to other guards. A perfect score on level 6 drops to
  between 0% and 69% as soon as the guards change, even when only their pauses
  change (6a). The agents have learned the three guards of level 6, not how to
  watch guards in general.
- The further the guards are from the ones trained on, the worse it gets for
  the curriculum agent (6c: 0%). On 6c it is never caught but never arrives
  either - it waits out all 160 steps. The level-6-only agent walks in and is
  caught instead.
- No clear winner between the two arms: the curriculum is ahead on 6b in both
  run 9 and run 10, level-6-only is ahead on 6c in both, and 6a is a tie.
- One seed per run and 100 episodes per score (about +-10 points), so the
  differences between the two arms on a single test level are not established.
  The drop from level 6 to the test levels is far larger than that and shows in
  every agent.
