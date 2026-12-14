# Run 2: PPO with and without the curriculum, 3M steps each

Trained 2026-12-13 on one T4 GPU each, seed 0. Identical to
[run 1](../run1/README.md) (same state, actions, reward, network, PPO settings,
curriculum rule and evaluation maps) except for the budget:

| Setting | Run 1 | Run 2 |
|---|---|---|
| Environment steps per run | 1,000,000 | 3,000,000 (3,000,320 after rounding) |
| Most steps on one of levels 1-5 | 125,000 | 375,000 (376,832 in practice) |
| Periodic level-6 evaluations | 19 | 59 |

| Folder | What was trained | Wall time |
|---|---|---|
| `curriculum/` | `python -m ppo.train --mode curriculum --total-steps 3000000` | 80.5 min |
| `level6/` | `python -m ppo.train --mode level6 --total-steps 3000000` | 77.9 min |

**Result: the early levels improved, level 6 did not.** Both runs still scored
0% success on the 100 level-6 evaluation maps.

## Results

### Curriculum

| Level | Why it ended | Steps | Training episodes | Training success, last 100 | Training return, last 100 | Eval success on the level | Eval return on the level | Level-6 eval success at that point |
|---|---|---|---|---|---|---|---|---|
| 1 | reached 90% | 268,288 | 1,299 | 91% | +1.01 | 81% | +0.87 | 1% |
| 2 | step cap | 376,832 | 1,721 | 66% | +0.78 | 69% | +0.79 | 0% |
| 3 | reached 90% | 53,248 | 179 | 93% | +1.03 | 40% | +0.31 | 0% |
| 4 | reached 90% | 102,400 | 463 | 91% | +0.99 | 81% | +0.88 | 0% |
| 5 | step cap | 376,832 | 483 | 0% | -0.77 | 0% | -0.78 | 0% |
| 6 | budget used up | 1,822,720 | 3,389 | 0% | -0.58 | 0% | -0.64 | 0% |

Total: 7,534 training episodes. On level 5 the agent reached the goal once in
483 training episodes; on level 6, never in 3,389.

### Level 6 only

| Training episodes | Training success, last 100 | Training return, last 100 | Eval success | Eval return |
|---|---|---|---|---|
| 6,054 | 0% | -0.69 | 0% | -0.70 |

No training episode reached the goal.

### Final policies on the 100 level-6 evaluation maps

| Run | Success | Caught | Timed out | Mean return |
|---|---|---|---|---|
| Curriculum | 0% | 15% | 85% | -0.64 |
| Level 6 only | 0% | 25% | 75% | -0.70 |

## How the policies fail

Probes of the saved policies (32 episodes each, sampled actions, the first 32
evaluation seeds). "Progress" is the share of the starting shortest-path
distance the agent covered at its closest approach to the goal.

### The guards are not what stops them

| Policy | Played on | Goal | Caught | Timed out | Progress |
|---|---|---|---|---|---|
| `curriculum/level4.pt` | level 4 | 97% | 0% | 3% | 97% |
| `curriculum/level4.pt` | level 5 | 3% | 12% | 84% | 23% |
| `curriculum/level4.pt` | level 5 with the guards removed | 0% | 0% | 100% | 19% |
| `curriculum/level5.pt` | level 5 | 0% | 6% | 94% | 25% |
| `curriculum/level5.pt` | level 5 with the guards removed | 0% | 0% | 100% | 19% |
| `curriculum/final.pt` | level 6 | 0% | 12% | 88% | 21% |
| `curriculum/final.pt` | level 6 with the guards removed | 0% | 0% | 100% | 12% |
| `level6/final.pt` | level 6 | 0% | 16% | 84% | 21% |
| `level6/final.pt` | level 6 with the guards removed | 0% | 0% | 100% | 13% |

With no guards on the map at all, every policy still fails to reach the goal.

For comparison, a scripted walker that follows the shortest path and ignores
the guards completely (starting after a random wait of 0-119 steps) reaches
the goal this often:

| Level | Shortest-path walker, guards ignored |
|---|---|
| 4 | 75% |
| 5 | 45% |
| 6 | 22% |
| 6 with the guards removed | 100% |

So an agent that could merely find its way would already score 45% on level 5
and 22% on level 6. The trained agents score 0% because they cannot find
their way on these maps.

### What each level teaches is a route for that one map

The level-4 policy, put on the level-5 map with no guards, walks the first part
of its level-4 route, runs into a wall that level 4 does not have (column 6,
rows 8-9) and pushes against it until the step limit: 80% of all its time is
spent on that one tile, and its action entropy is 0.2 (near certain). On level
4 itself the same policy takes that route to a waiting spot behind the wall and
on through the lower gap.

The policy is choosing moves from where it is on a map it has memorised, not
from the walls it sees. Nothing learned on levels 1-5 can therefore carry over
to level 6, where the map is different every episode.

### On a new map, the reward favours not trying

After 376,832 more steps on level 5, `level5.pt` still spends most of its time
within two tiles of that same wall, and it has not learned to use the open gap
straight ahead (rows 6-7), which guard 1's detection disc sweeps across.

The critic's value on levels 5 and 6 averages about -0.10. That is the
value of doing nothing for ever: -0.001 per step at a discount of 0.99. The
agent has seen only two outcomes there, timing out (cheap) and being caught
(-1); it reached the goal once in 483 training episodes on level 5 and never
on level 6. With nothing drawing it forward and a penalty for most attempts,
staying put is the best policy it can see.

## Reading these numbers

- One seed per run.
- Three times the budget fixed the early levels (level 1 and 4 at 81%, against
  49% and 18% in run 1) but made no difference on levels 5 and 6.
- These probes diagnose the failure; no fix has been tested.
- Level 2 plateaued at about 66% for its last 300,000 steps, so it was not
  simply short of time.
- Level 3 passed the 90% rule on sampled training episodes but scored 40% with
  greedy evaluation; the greedy policy often stalls until the step limit.

The files in each folder are as described in the run 1 README.
