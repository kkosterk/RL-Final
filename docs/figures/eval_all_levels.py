"""Score the run 7 and run 9 agents on every level, for the two summary graphs.

    python docs/figures/eval_all_levels.py       # reads runs/, writes docs/figures/all_levels.json

100 greedy episodes per level on the fixed evaluation seeds, with the reward the
run was trained on (progress 0.02 per tile in run 7, 0.1 in run 9).

    baseline, curriculum        the final policy of each arm, on levels 1-6
    curriculum_before_level6    the curriculum policy as level 5 ended, on level 6
    untrained                   the network every run starts from (seed 0), on level 6
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ppo.evaluate import evaluate            # noqa: E402
from ppo.model import ActorCritic, load_checkpoint   # noqa: E402
from stealth.env import RewardConfig         # noqa: E402

KEEP = ("success_rate", "caught_rate", "timeout_rate", "mean_return", "mean_steps")
ARMS = (("baseline", "level6"), ("curriculum", "curriculum"))


def score(model, level, reward) -> dict:
    result = evaluate(model, level, 100, reward=reward)
    return {key: result[key] for key in KEEP}


def score_run(run: str) -> dict:
    folder = ROOT / "runs" / run
    config = json.loads((folder / "level6" / "config.json").read_text())
    progress = config.get("progress_reward", RewardConfig().progress)   # run 7 predates the option
    reward = RewardConfig(progress=progress)
    out = {"progress_reward": progress}
    for name, arm in ARMS:
        model, _ = load_checkpoint(folder / arm / "checkpoints" / "final.pt")
        out[name] = {str(level): score(model, level, reward) for level in range(1, 7)}
        print(run, name, {lv: round(r["mean_return"], 2) for lv, r in out[name].items()})

    before, _ = load_checkpoint(folder / "curriculum" / "checkpoints" / "level5.pt")
    out["curriculum_before_level6"] = score(before, 6, reward)

    torch.manual_seed(0)                     # as ppo.train does before building the network
    np.random.seed(0)
    out["untrained"] = score(ActorCritic(n_stack=4), 6, reward)
    print(run, {key: round(out[key]["mean_return"], 2)
                for key in ("curriculum_before_level6", "untrained")})
    return out


def main() -> None:
    out = {run: score_run(run) for run in ("run7", "run9")}
    path = Path(__file__).resolve().parent / "all_levels.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
