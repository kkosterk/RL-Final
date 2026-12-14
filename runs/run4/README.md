# Run 4: first test of the random levels and the new reward (1M steps)

Curriculum, seed 0, 1,001,472 steps, 31 minutes on one T4. Levels 1 and 2 were
each allowed up to 450,000 steps (`--level-step-cap 450000`).

- Levels: level 1 with a random start and goal; levels 2-6 with random walls.
- Reward: goal +1, caught -1, timeout -1, no step cost, progress +0.02 per tile.
  A timeout was treated as an ending (no value bootstrapped).

| Level | Ended by | Steps | Episodes | Training success (last 100) | Evaluation success (100 episodes) |
|---|---|---|---|---|---|
| 1 Open room | step cap | 450,560 | 1,128 | 2% | 0% |
| 2 Obstacles | step cap | 450,560 | 736 | 0% | 0% |
| 3 Stationary guard | out of steps | 100,352 | 162 | 0% | 0% |

Nothing was learned. Run 5 separates the two changes that were made at once.
