# Does a curriculum help a PPO agent learn a stealth game?

Final project write-up, organised by the grading rubric. Every number comes
from a training run (one seed per run unless stated). The two main runs, 7 and
9, are in `runs/`; the folders of the other runs named below are in the git
history, at commit `0701e45`. Figures are redrawn by
`python docs/figures/make_figures.py`.

**In one paragraph.** A PPO agent has to cross a room to a goal without coming
near any of three patrolling guards. Trained on that level alone with the
default reward (the baseline), it never reaches the goal once in 6,502
episodes. Trained through a six-level curriculum with the same reward and step
budget, it reaches 100%. The baseline fails because being caught costs more
than waiting, so it learns to wait; making progress worth five times more
fixes the baseline without any curriculum. Neither agent generalises: on the
same map with different guards, success falls from 100% to between 0% and 69%.

---

## 1. Motivation (5 pts)

- **The question.** Curriculum learning - teaching easy tasks before hard ones -
  is a common answer to tasks an agent cannot learn directly. This project
  measures, on one task, whether it is needed, whether it is faster, and what
  it actually changes.
- **Why a stealth game.** It has the two properties that make reinforcement
  learning hard in practice:
  - *Exploring is punished.* The reward (+1) is only at the far side of the
    guards, and every failed attempt on the way costs -1. An agent that
    explores honestly is taught to stop exploring.
  - *The right action depends on timing.* The same move is safe on one step
    and fatal a few steps later, so the agent has to read where the guards are
    and which way they are heading.
- **Why it matters beyond the game.** Moving through a space shared with things
  that must be avoided and that move on their own schedule is the core of
  problems such as a robot crossing a corridor with people in it. Those
  problems share the same trap: the safest policy is to do nothing.
- **What makes the comparison fair.** Both agents use the same network, the
  same PPO settings, the same reward, the same number of environment steps and
  the same evaluation episodes. Only the order of the training levels differs.

---

## 2. Environment, state and actions (5 pts)

### The environment

A 20 x 14 grid of tiles (`stealth/`, Gymnasium API). The agent (blue) must
reach the goal (green) without coming within a guard's detection radius (red).

![The six levels](maps/all_levels.png)

| Level | Name | Guards | Step limit | What it asks |
|---|---|---|---|---|
| 1 | Open room | 0 | 80 | Reach a goal |
| 2 | Obstacles | 0 | 80 | Navigate around walls |
| 3 | Stationary guard | 1 | 80 | Go round a guard that blocks the direct route |
| 4 | One patrol | 1 | 120 | Time a crossing past a patrol |
| 5 | Two patrols | 2 | 160 | Two crossings, fewer safe moments |
| 6 | Three patrols | 3 | 160 | Level 5's map plus a third patrol; past the first wall no tile is unwatched for long |

### Raw state (before any engineering)

What the simulator holds each step:

- the wall grid (20 x 14 booleans), fixed per level;
- the agent's position (always the centre of a tile);
- the goal position: one of 3-5 set spots, picked at random each episode;
- each guard's position, route (waypoints), pause timer and direction;
- the step counter.

### Raw actions

`Box(-1, 1, (2,))`: a direction (x right, y down). Each component above 0.5 or
below -0.5 moves the agent one whole tile along that axis, so the raw action
reduces to eight moves plus "wait".

### How the environment evolves

Each step, in this order:

1. The agent moves one tile in the chosen direction. A move into a wall, or
   diagonally past a wall's corner, does nothing.
2. Every guard moves one tile along its route (the same speed as the agent, so
   it cannot be outrun) or counts down a 2-step pause at a route end. Guards
   are scripted and never react to the agent.
3. If the agent is within 1.5 tiles of a guard - the guard's own tile or any of
   the eight around it - it is **caught** and the episode ends.
4. Otherwise, if the agent is on the goal, the episode ends in **success**.
5. Otherwise, if the step limit is reached, the episode is cut off (**timeout**).

What is random: the start tile (one of a few), the goal spot, and on levels
4-6 the point of its route each patrol starts from. Nothing else; the
transitions themselves are deterministic.

### State engineering: what goes into the policy and value networks

PPO learns a policy pi(a | s) and a state value V(s); there is no Q(s, a).
Both read the same input:

- **One observation** is five top-down images of the whole map at 4 cells per
  tile, `float32 [5, 56, 80]` in [0, 1]:

  | Channel | Shows |
  |---|---|
  | 0 | walls |
  | 1 | the agent |
  | 2 | the goal |
  | 3 | the guards' bodies |
  | 4 | the danger zone (every cell inside a detection radius) |

- **Frame stacking.** One image does not show which way a guard is walking, so
  the last 4 observations are stacked: the network input is `[20, 56, 80]`.
- **Not in the state:** the step counter, the guards' routes and their pause
  timers. The agent has to infer motion from the stacked frames.

### Action alignment

The policy outputs a categorical distribution over **9 discrete actions**:
stay, and the eight compass directions. `stealth.DISCRETE_DIRECTIONS` maps each
index to a unit vector, which the environment thresholds into a one-tile step.
So every policy output is exactly one legal move; there are no wasted or
overlapping actions.

### The network (`ppo/model.py`)

Four 3x3 convolutions (32, 64, 64, 64 channels; the last three stride 2), a
256-unit layer, then an actor head (9 logits) and a critic head (1 value).
1,247,850 parameters.

---

## 3. Metric (5 pts)

### Primary: success rate on level 6

**The share of evaluation episodes on level 6 in which the agent reaches the
goal.** Measured with the greedy policy (most likely action) on a fixed set of
episodes whose seeds (1,000,000 upward) training never uses: 50 episodes every
50,000 training steps and 100 at the end of a run.

Why this metric:

- **It is the task.** An episode ends one of three ways - goal, caught,
  timeout - and only the first is what the agent is for. Success rate counts
  it directly.
- **Return would mislead here.** The baseline's return *improves* during
  training (from about -1.0 to -0.8) while its success stays at 0%, because it
  learns to avoid being caught by not trying. Return also changes scale
  whenever the reward is changed, so it cannot compare approach 3 with the
  baseline; success rate can.
- **Fixed held-out episodes make runs comparable.** Both agents are scored on
  the same starts, goals and patrol positions, so a difference is a difference
  between agents and not between draws.
- **Greedy** removes the luck of action sampling from the score.

### Supporting metrics

| Metric | Why it is reported |
|---|---|
| Caught / timeout split of the failures | Says *how* an agent fails: walking into guards or refusing to move |
| Training steps until 90% of the last 100 training episodes succeed | Sample efficiency: how fast, not just whether |
| Success on test levels 6a-6c (same map, other guards, never trained on) | Generalisation: has it learned to watch guards, or these three guards? |

---

## 4. Baseline model and how it was trained (5 pts)

**The baseline is PPO trained on level 6 from the first step, with no
curriculum** (`python -m ppo.train --mode level6`, results in `runs/run7/level6`).

### Reward function (`stealth.RewardConfig` defaults)

| Event | Reward |
|---|---|
| Reaching the goal | +1 |
| Being caught | -1 |
| Every step | -0.005 |
| Progress | +0.02 per tile closer to the goal along the shortest path (negative when moving away) |
| Timeout | no extra reward; treated as a cut-off, so the value of the last state is bootstrapped |

A successful level-6 episode returns about +1.2; waiting out all 160 steps
returns -0.80.

### Hyperparameters

| Setting | Value |
|---|---|
| Algorithm | PPO, clipped objective, shared actor-critic CNN |
| Parallel environments | 16 |
| Steps per environment per update | 128 (2,048 steps per update) |
| Epochs per update / minibatches | 4 / 4 |
| Learning rate | 2.5e-4 (Adam, eps 1e-5) |
| Discount gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Value coefficient | 0.5 |
| Gradient clipping | 0.5 |
| Frame stack | 4 |
| Seed | 0 |

### Budget

| | |
|---|---|
| Environment steps | 1,001,472 (1M rounded up to whole updates) |
| Training episodes | 6,502 |
| Wall time | 25.4 minutes on one T4 GPU |
| Evaluation | 50 greedy level-6 episodes every 50,000 steps; 100 at the end |

---

## 5. Baseline results (10 pts)

**The baseline never reaches the goal: 0 successes in 6,502 training episodes
and 0% at all 20 evaluations.**

![Baseline: how episodes ended, and the training return](figures/fig1_baseline.png)

| | Value |
|---|---|
| Training episodes | 6,502 |
| ... reached the goal | 0 |
| ... caught | 499 (7.7%) |
| ... ran out of steps | 6,003 (92.3%) |
| Final evaluation success (100 episodes) | 0% |
| Final evaluation: caught / timeout | 1% / 99% |
| Final evaluation return | -0.76 |

- **It learns to stay away, fast.** In its first 10,000 steps it is caught in
  55% of episodes; after 30,000 steps, in under 10%.
- **Its return gets better while its success stays at zero** (right-hand
  panel). The curve settles on -0.80, exactly what waiting out the clock pays.
- **It never leaves the left-hand room.** Over 300 episodes of the final
  policy, 100% reach column 5, 8% step onto column 6 (the gaps in the first
  wall) and none gets past column 7.

---

## 6. Approaches tried to get the best performance (5 pts)

All use the same network, PPO hyperparameters and seed as the baseline unless
a row says otherwise.

| # | Approach | What changed | Reward | Steps | Episodes | Run |
|---|---|---|---|---|---|---|
| 0 | Environment redesign | Agent and guards move one tile per step instead of small continuous steps; six fixed maps | default (step cost rescaled from -0.001 to -0.005) | 401,408 (levels 1-4 check) | 13,613 | `run6` |
| 1 | **Curriculum** | Levels 1 -> 6 in order, a sixth of the steps on each | default | 1,001,472 | 44,857 | `run7/curriculum` |
| 2 | Diagnosing the baseline | Level 6 only, one change each: guards removed / catch costs 0 / progress x5 | as stated | 301,056 / 501,760 / 501,760 | 15,362 / 25,830 / 17,979 | `run8` |
| 3 | **Stronger progress reward** | Progress +0.1 per tile instead of +0.02, for both the baseline and the curriculum | goal +1, caught -1, step -0.005, progress +0.1 | 1,001,472 each | 41,881 (level 6 only), 42,332 (curriculum) | `run9` |
| 4 | Half the budget, plus a generalisation test | Approach 3 at 500k steps; final agents also scored on 6a-6c | as approach 3 | 501,760 each | 17,637 (level 6 only), 13,256 (curriculum) | `run10` |

Details of each:

- **0. Environment redesign.** The first version moved the agent 0.2 tiles per
  step with guards at 0.1, and level 6 was a random map. Runs of 1M, 3M and 5M
  steps (`run1`-`run3`) all scored 0% on level 6 with or without the
  curriculum. Moving one tile per step shortens episodes about fivefold and
  removes the fine positioning the agent had to learn before anything else.
- **1. Curriculum.** The budget is split evenly, so each level gets about
  167,000 steps and the agent moves on when its share is used up, however well
  it is doing. The network and optimiser carry over between levels; every
  environment restarts on the new level.
- **2. Diagnosis.** Three short level-6-only trainings to find out *why* the
  baseline is stuck (`runs/run8/whatif.py`).
- **3. Stronger progress reward.** Chosen from the diagnosis: a full route is
  now worth about +1.5 in progress instead of +0.3, so approaching the guards
  pays more than waiting even when it sometimes ends in -1.
  `python -m ppo.train --mode <curriculum|level6> --progress-reward 0.1`.
- **4. Test levels.** Three levels that are never trained on: level 6's walls,
  starts, goals and step limit with other guards.

  ![Level 6 and its three test levels](maps/level6_test_levels.png)

Two things that were tried and dropped (`run4`, `run5`):

| Tried | Result |
|---|---|
| Timeout penalty of -1 with no per-step cost | 0% even on level 1. The agent cannot see the clock, so the penalty is noise to it; it stayed within 1.5 tiles of its start |
| Random start and goal on level 1, random walls on levels 2-6 | 0% on levels 1-3 at 1M steps; level 1 alone reached only 10-20% after 400k steps. Too slow for the time available |

---

## 7. Results for the additional approaches (5 pts)

### 0. Environment redesign - worked

![Steps to learn levels 1-4, before and after](figures/fig6_grid_movement.png)

Every level is learned in a quarter to a half of the steps (level 1: 235,520
-> 68,000). The two versions also differ in guard speed and step limits, so
this is a comparison of environments, not of step size alone.

### 1. Curriculum - worked

![Curriculum against the baseline, default reward](figures/fig2_curriculum.png)

| | Baseline (level 6 only) | Curriculum |
|---|---|---|
| Level-6 evaluation success | 0% | **100%** |
| Training episodes | 6,502 | 44,857 |
| Wall time | 25.4 min | 23.0 min |

| Level | Steps | Episodes | Evaluation success on the level | Level-6 success at that point |
|---|---|---|---|---|
| 1 | 167,936 | 9,530 | 100% | 0% |
| 2 | 165,888 | 6,834 | 100% | 0% |
| 3 | 167,936 | 7,294 | 100% | 0% |
| 4 | 165,888 | 7,494 | 100% | 4% |
| 5 | 165,888 | 6,906 | 95% | 28% |
| 6 | 167,936 | 6,799 | 100% | 100% |

- Every level is learned inside its share of the steps.
- Level 6 is at 28% *before the agent has trained on it*, and reaches 100%
  about 70,000 steps after it starts.

### 2. Diagnosing the baseline - explained the failure

![Level-6-only training with one change each](figures/fig3_whatif.png)

| Change (level 6 only) | First goal | 90% training success at | Final evaluation |
|---|---|---|---|
| None (baseline) | never | never | 0% |
| Guards removed | step 4,880 | 62,976 steps | 100% |
| Being caught costs 0 | step 6,784 | 212,992 steps | 98% |
| Progress reward x5 | step 21,888 | 157,568 steps | 96% |

- The map alone is easy, so the guards are what stops the baseline.
- With the guards in place, either removing the -1 or paying more for progress
  is enough. Level 6 *can* be learned from scratch.

### 3. Stronger progress reward - worked, and removed the need for the curriculum

![Both agents with progress reward 0.1](figures/fig4_progress_reward.png)

| | Level 6 only | Curriculum |
|---|---|---|
| Final level-6 evaluation success | **100%** | 99% |
| First 100% evaluation on level 6 | 200,000 steps | 900,000 steps |
| Training steps to 90% training success | 143,440 | 252,528 (summed over the six levels) |
| Steps on level 6 itself to reach 90% | 143,440 | 18,912 |

- With this reward the level-6-only agent is the faster one. Even a curriculum
  that moved on the moment each level was learned would need about 253,000
  steps against 143,000.
- The curriculum still pays on the last step: its agent needs 19,000 steps on
  level 6 instead of 143,000.

### 4. Half the budget and the test levels - level 6 worked, generalisation did not

![Success on level 6 and on the test levels](figures/fig5_test_levels.png)

| Level | What differs from level 6 | Level 6 only | Curriculum |
|---|---|---|---|
| 6 (trained on) | - | 100% | 100% |
| 6a New timing | same routes, other pauses | 42% | 37% |
| 6b New routes | same kinds of guard, shifted routes | 33% | 69% |
| 6c New guards | one standing guard, two left-right patrols | 23% | 0% |

- 500,000 steps are enough for both agents to solve level 6.
- Changing only how long the guards pause (6a) costs more than half the success.
- The two agents fail differently on 6c: the curriculum agent is never caught
  but waits out all 160 steps; the level-6-only agent walks in and is caught
  77% of the time.
- Neither is the better generaliser. Each bar is 100 episodes of one seed
  (about +-10 points); the 1M-step agents of approach 3 show the same pattern.

### What worked and what did not

| Worked | Did not work |
|---|---|
| One-tile steps for agent and guards | Small continuous steps (0% on level 6 up to 5M steps) |
| The curriculum, with the default reward | Level 6 alone, with the default reward |
| Progress reward x5, with or without the curriculum | Timeout penalty with no step cost |
| Halving the budget to 500k steps | Random maps on every level (too slow) |
| | Generalising to guards not trained on (0-69%) |

---

## 8. Discussion (5 pts)

### What the results mean

| Progress reward | Level 6 only | Curriculum |
|---|---|---|
| 0.02 (default) | 0% | 100% |
| 0.1 | 100% | 99% |

**The curriculum's benefit here is robustness to a weak reward, not speed.** It
solves level 6 under either reward. Training on level 6 alone works only when
the reward makes approaching the guards worth the risk - and when it does, it
is the faster of the two.

### Why the agents make the decisions they do

- **The baseline waits because, from what it has seen, waiting is the best
  option.** Its caught episodes returned -1.29 on average and its timed-out
  ones -0.80, and it never once saw the +1. A whole route is worth only about
  +0.3 in progress. Its critic values every tile at about -0.45, close to
  -0.5 = -0.005 / (1 - 0.99), the value of paying the step cost forever. It is
  not confused; it is correctly optimising the only outcomes it has
  experienced.
- **Level 6 gives exploration nothing to find.** From the first wall to the
  goals there are 13-14 watched tiles in a row (level 4 has 3). A random policy
  reached the goal in 0 of 20,000 episodes (level 1: 5.9%).
- **The curriculum agent never falls into that trap** because it arrives at
  its first guard (level 3) already knowing that walking to the goal pays +1.
  A catch is then a detour on a route worth taking, not proof that moving is a
  mistake. By level 6 it only has to adjust its timing, which is why it needs
  19,000 steps there.
- **Paying more for progress does the same job from the other side:** the
  level-6-only agent keeps walking into the guarded stretch, is caught in over
  90% of its first 2,000 episodes, and works the timing out from those
  failures.
- **Both agents learned the three guards of level 6, not guards in general.**
  With one fixed set of routes and periods, memorising "when it is safe to
  cross here" scores 100%, and nothing in training rewards anything more
  general. That is why a change of pauses alone breaks them. The curriculum
  agent's habit of waiting when unsure (it times out on 6c) and the
  level-6-only agent's habit of pushing forward (it is caught on 6c) are the
  two training histories showing through.

### Limitations

- One seed per run; the two-by-two table above needs repeating before the
  cells can be called reliable.
- The even split is a blunt curriculum. It holds the agent on levels it has
  already learned, which is most of why the curriculum looks slow in approach 3.
- Evaluation is greedy; a policy that succeeds when sampling can score lower
  when forced to take its single most likely action.

### Future work

1. **Train against varied guards.** Randomise each patrol's route, pause and
   direction every episode (or train on random maps, which the environment
   already generates with `level="random"`), then re-score on 6a-6c. This is
   the direct test of whether the generalisation gap is a property of PPO here
   or only of training on one fixed guard set.
2. **An adaptive curriculum** that moves on when the last 100 episodes reach
   90% success, to see how much of the curriculum's cost is the even split.
3. **More seeds** (3-5 per cell) with confidence intervals on every score.
4. **Harder perception:** guards with a vision cone blocked by walls instead of
   a full circle, so the agent can use cover.

---

## 9. Checklist for the remaining rubric lines

| Rubric line | Points | Status |
|---|---|---|
| Participation - ask at least one question | 10 | To do on the day |
| Attendance at the final presentations | 30 | To do on the day |
| Presentation and source code submitted | 10 | Source is in this repository (`stealth/`, `ppo/`, `tests/`, 109 tests passing); the changes since the first commit are not committed yet. This write-up is the content for the slides |
| Length | 5 | The rubric's longer description was not available when this was written; check the limit against the final slide count |

## Reproducing

```
python -m ppo.train --mode level6                                  # baseline
python -m ppo.train --mode curriculum                              # approach 1
python -m ppo.train --mode level6 --progress-reward 0.1            # approach 3
python -m ppo.train --mode curriculum --progress-reward 0.1
python -m ppo.evaluate runs/<run>/checkpoints/final.pt --level 6a  # test levels
python docs/figures/make_figures.py                                # the figures
```
