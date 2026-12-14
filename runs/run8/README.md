# Run 8: why the level-6-only agent gets stuck

The level-6-only agent of [run 7](../run7/README.md) never reached the goal in
6,502 training episodes. This folder holds the evidence for why, and three
short level-6-only trainings with one thing changed each (`whatif.py`, seed 0,
same network and PPO settings as run 7).

## What the stuck agent does

- **It learns to stay away within 30,000 steps.** In its first 10,000 steps it
  was caught in 55% of episodes; from 30,000 steps on, in under 10%.
- **Being caught is the worst thing it ever sees.** Caught episodes returned
  -1.29 on average, timed-out ones -0.80. It never saw the +1.
- **It never leaves the left-hand room.** Over 300 episodes of the final
  policy: 100% reach column 5, 8% step onto column 6 (the first wall's gaps),
  0% get past column 7. 99% run out of steps.
- **Its critic values every tile at about -0.45**, close to -0.5, the cost of
  paying the step cost forever (-0.005 / (1 - 0.99)). It expects nothing else.

## What makes level 6 hard to explore

- From the first wall to the goals there is no tile that is never watched: the
  shortest route has 13-14 watched tiles in a row (level 5: 8-9; level 4: 3).
- Random moves reached the goal in 0 of 20,000 episodes (level 1: 5.9%;
  level 4: 0.26%) and survived to column 12 in 1%.

## What-if trainings

| Run | Change | Steps | First goal | 90% in training | Final eval success |
|---|---|---|---|---|---|
| run 7 `level6` | none | 1,001,472 | never | never | 0% |
| `no_guards` | level 6's map, guards removed | 301,056 | step 4,880 | 62,976 | 100% |
| `no_catch_penalty` | caught ends the episode but costs 0 | 501,760 | step 6,784 | 212,992 | 98% |
| `progress_x5` | progress reward 0.1 per tile (was 0.02) | 501,760 | step 21,888 | 157,568 | 96% |

- The map alone is easy, so the guards are what stop it.
- With the same guards, taking away the -1 (or making progress worth five
  times more) is enough: the agent keeps walking into the guarded stretch, is
  caught in over 90% of its first 2,000 episodes, and works out the timing
  from there.
- So the agent is not stuck because level 6 cannot be learned from scratch. It
  is stuck because, with the default reward, trying looks worse than waiting.

In the default run a whole route is worth about +0.3 in progress and a catch
costs -1, against about -0.8 for waiting out the clock. The curriculum avoids
the trap because its agent already walks to the goal when it first meets a
guard, so it sees the +1 straight away.
