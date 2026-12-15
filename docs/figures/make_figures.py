"""Draw the report figures from the run folders.

    python docs/figures/make_figures.py          # reads runs/, writes docs/figures/*.png

Figures 3, 5 and 6 need runs 3, 6, 8 and 10, which are only in the git history
(commit 0701e45). Without those folders they are skipped and the saved PNGs stay.

Colour follows the thing plotted, the same in every figure:
blue = trained on level 6 only (the baseline), orange = trained with the curriculum.
"""
from __future__ import annotations

import csv
import json
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = Path(__file__).resolve().parent

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE, CURRICULUM = "#257de0", "#f47230"
CAUGHT, TIMEOUT, GOAL = "#ec4647", "#6a4ce2", "#008a17"
AQUA, YELLOW, MAGENTA, VIOLET = "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})


# ------------------------------------------------------------------ data
def have(*runs: str) -> bool:
    """Whether these run folders are present; says so when a figure is skipped."""
    missing = [run for run in runs if not (RUNS / run).is_dir()]
    if missing:
        print(f"figure skipped, not in runs/: {', '.join(missing)}")
    return not missing


def episodes(run: str) -> list[dict]:
    with open(RUNS / run / "episodes.csv") as f:
        return [{"step": int(r["global_step"]), "level": int(r["level"]),
                 "return": float(r["return"]), "outcome": r["outcome"]}
                for r in csv.DictReader(f)]


def summary(run: str) -> dict:
    return json.loads((RUNS / run / "summary.json").read_text())


def level6_curve(run: str) -> tuple[np.ndarray, np.ndarray]:
    """Level-6 evaluation success (%) over training: start, every periodic score, the end."""
    with open(RUNS / run / "evals.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "periodic"]
    s = summary(run)
    steps = [0] + [int(r["global_step"]) for r in rows] + [s["total_steps"]]
    rate = [0.0] + [float(r["success_rate"]) for r in rows] + [s["final"]["eval_level6"]["success_rate"]]
    return np.array(steps), 100 * np.array(rate)


def binned(eps: list[dict], width: int, value, until: int | None = None):
    """Mean of value(episode) over episodes that ended in each ``width``-step bin."""
    last = until or max(e["step"] for e in eps)
    edges = np.arange(0, last + width, width)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        vals = [value(e) for e in eps if lo < e["step"] <= hi]
        if vals:
            xs.append((lo + hi) / 2)
            ys.append(float(np.mean(vals)))
    return np.array(xs), np.array(ys)


def steps_to_90(eps: list[dict], level: int, window: int = 100) -> int | None:
    """Steps spent on ``level`` until 90% of the last ``window`` episodes reached the goal."""
    on_level = [e for e in eps if e["level"] == level]
    start = max((e["step"] for e in eps if e["level"] < level), default=0)
    recent: deque = deque(maxlen=window)
    for e in on_level:
        recent.append(e["outcome"] == "goal")
        if len(recent) == window and sum(recent) >= 0.9 * window:
            return e["step"] - start
    return None


# ------------------------------------------------------------------ drawing
def k(x, _=None) -> str:
    return "0" if x == 0 else (f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}K")


def percent_axis(ax, label="Success (%)"):
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(label)


def steps_axis(ax, last, every):
    ax.set_xlim(0, last)
    ax.set_xticks(np.arange(0, last + 1, every))
    ax.xaxis.set_major_formatter(k)
    ax.set_xlabel("Training steps")


def line(ax, x, y, color, label=None, dy=0.0, end_label=True, ha="left"):
    ax.plot(x, y, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round",
            label=label, zorder=3)
    ax.plot([x[-1]], [y[-1]], "o", ms=8, color=color, mec="white", mew=2, zorder=4, clip_on=False)
    if label and end_label:
        offset = (8, dy) if ha == "left" else (-8, dy)
        if abs(dy) >= 9:        # label moved off its end point: give it its own colour key
            ax.annotate("\u25cf", (x[-1], y[-1]), xytext=(9, dy), textcoords="offset points",
                        va="center", ha="left", color=color, fontsize=9, annotation_clip=False)
            offset = (21, dy)
        ax.annotate(label, (x[-1], y[-1]), xytext=offset, textcoords="offset points",
                    va="center", ha=ha, color=TEXT, fontsize=10, annotation_clip=False)


def level_bands(ax, stages, y=109):
    """Mark which level the curriculum was training on."""
    for i, st in enumerate(stages):
        if i:
            ax.axvline(st["start_step"], color=GRID, lw=1, zorder=1)
        ax.text((st["start_step"] + st["end_step"]) / 2, y, f"Level {st['level']}",
                ha="center", va="bottom", fontsize=9, color=MUTED, clip_on=False)


def save(fig, name):
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ figures
def fig_baseline():
    """Baseline (level 6 only, default reward): what its 6,502 training episodes looked like."""
    eps = episodes("run7/level6")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.subplots_adjust(left=0.06, right=0.80, top=0.80, bottom=0.14, wspace=0.50)

    for outcome, color, name, dy in (("timeout", TIMEOUT, "Ran out of steps", 0),
                                     ("caught", CAUGHT, "Caught", 6),
                                     ("goal", GOAL, "Reached goal", -6)):
        x, y = binned(eps, 25_000, lambda e, o=outcome: 100.0 * (e["outcome"] == o))
        line(a, x, y, color, name, dy)
    percent_axis(a, "Share of training episodes (%)")
    steps_axis(a, 1_000_000, 250_000)
    a.set_title("How the baseline's training episodes ended")

    x, y = binned(eps, 25_000, lambda e: e["return"])
    line(b, x, y, BASELINE)
    b.axhline(-0.80, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2)
    b.text(1_000_000, -0.80, "   waiting out all 160\n   steps: -0.80", va="center", ha="left",
           fontsize=9.5, color=MUTED, clip_on=False)
    b.set_ylim(-1.5, 1.5)
    b.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    b.axhline(1.2, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2)
    b.text(1_000_000, 1.2, "   reaching the goal:\n   about +1.2", va="center", ha="left",
           fontsize=9.5, color=MUTED, clip_on=False)
    b.set_ylabel("Mean episode return")
    steps_axis(b, 1_000_000, 250_000)
    b.set_title("Baseline training return")
    fig.suptitle("Baseline: PPO on level 6 only, default reward, 1M steps, 6,502 episodes - "
                 "0% level-6 evaluation success at every check",
                 x=0.06, y=0.965, ha="left", fontsize=11, color=MUTED)
    save(fig, "fig1_baseline.png")


def fig_two_arms(run: str, name: str, title: str, subtitle: str):
    """Level-6 evaluation success over training, curriculum against the baseline."""
    stages = summary(f"{run}/curriculum")["stages"]
    last = stages[-1]["end_step"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.80, bottom=0.075, hspace=0.45)

    xb, yb = level6_curve(f"{run}/level6")
    xc, yc = level6_curve(f"{run}/curriculum")
    apart = 11 if abs(yb[-1] - yc[-1]) < 8 else 0
    line(a, xb, yb, BASELINE, "Level 6 only", dy=apart if yb[-1] >= yc[-1] else -apart)
    line(a, xc, yc, CURRICULUM, "Curriculum", dy=-apart if yb[-1] >= yc[-1] else apart)
    percent_axis(a, "Level-6 evaluation success (%)")
    level_bands(a, stages)
    a.set_title("Success on level 6 (greedy, 50 fixed episodes per check)", pad=26)
    a.tick_params(labelbottom=True)
    a.xaxis.set_major_formatter(k)

    eps = episodes(f"{run}/curriculum")
    for st in stages:
        on = [e for e in eps if e["level"] == st["level"]]
        x, y = binned([e for e in on], 16_384, lambda e: 100.0 * (e["outcome"] == "goal"))
        b.plot(x, y, color=CURRICULUM, lw=2, solid_capstyle="round", zorder=3)
    percent_axis(b, "Training success (%)")
    level_bands(b, stages)
    steps_axis(b, last, 250_000 if last > 600_000 else 100_000)
    b.set_title("Curriculum: success on the level being trained (per 16K steps)", pad=26)
    fig.suptitle(title, x=0.08, y=0.975, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.08, 0.925, subtitle, ha="left", fontsize=10.5, color=MUTED)
    fig.add_artist(plt.Line2D([0.08, 0.86], [0.905, 0.905], color=GRID, lw=1))
    save(fig, name)


def fig_whatif():
    """Level 6 only with one thing changed each: which change frees the stuck agent?"""
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    fig.subplots_adjust(left=0.08, right=0.78, top=0.80, bottom=0.13)
    series = (
        ("run8/no_guards", AQUA, "Guards removed", None),
        ("run8/progress_x5", MAGENTA, "Progress reward x5\n(0.1 per tile)", (92_000, 22, "right")),
        ("run8/no_catch_penalty", YELLOW, "No penalty for\nbeing caught", (205_000, 52, "left")),
        ("run7/level6", BASELINE, "Baseline\n(nothing changed)", None),
    )
    for run, color, label, at in series:
        eps = [e for e in episodes(run) if e["step"] <= 500_000]
        x, y = binned(eps, 12_500, lambda e: 100.0 * (e["outcome"] == "goal"))
        line(ax, x, y, color, label, end_label=at is None, dy=10 if run.endswith("no_guards") else 0)
        if at:
            ax.text(at[0], at[1], label, ha=at[2], va="center", fontsize=10, color=TEXT)
            ax.plot([at[0] + (6_000 if at[2] == "right" else -6_000)], [at[1]], "o", ms=7,
                    color=color, mec="white", mew=1.5, zorder=5)
    percent_axis(ax, "Training success (%)")
    steps_axis(ax, 500_000, 100_000)
    ax.set_title("Why the baseline is stuck: level-6-only training with one change each", pad=34)
    fig.text(0.08, 0.845, "Share of training episodes that reached the goal, per 12.5K steps. "
             "Same network, PPO settings and seed.", fontsize=10, color=MUTED)
    save(fig, "fig3_whatif.png")


def bars(ax, groups, series, values, width=0.2):
    """Grouped columns with the value on each cap."""
    x = np.arange(len(groups))
    n = len(series)
    for i, (name, color) in enumerate(series):
        offs = (i - (n - 1) / 2) * (width + 0.04)
        ax.bar(x + offs, values[i], width, color=color, label=name, zorder=3)
        for xi, v in zip(x + offs, values[i]):
            ax.text(xi, v, f"{v:,.0f}" if max(map(max, values)) > 100 else f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=9.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=TEXT, fontsize=10)
    ax.legend(loc="upper right", ncol=n, bbox_to_anchor=(1.0, 1.13), handlelength=1.0,
              handleheight=1.0, columnspacing=1.6)


def fig_generalization():
    """500k-step agents on level 6 and on the same map with other guards."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.14)
    keys = ("6a", "6b", "6c")
    values = []
    for run in ("run10/level6", "run10/curriculum"):
        final = summary(run)["final"]
        values.append([100 * final["eval_level6"]["success_rate"]]
                      + [100 * final["eval_test_levels"][key]["success_rate"] for key in keys])
    bars(ax, ["Level 6\n(trained on)", "6a\nnew timing", "6b\nnew routes", "6c\nnew kinds of guard"],
         [("Level 6 only", BASELINE), ("Curriculum", CURRICULUM)], values)
    percent_axis(ax, "Evaluation success (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Neither agent generalises to guards it was not trained on", pad=40)
    fig.text(0.08, 0.86, "500K training steps each, progress reward 0.1. Greedy policy, "
             "100 episodes per bar; the map is the same in all four.", fontsize=10, color=MUTED)
    save(fig, "fig5_test_levels.png")


def fig_grid_movement():
    """Steps needed per level before and after the move to one-tile steps."""
    old = {st["level"]: st["steps"] for st in summary("run3/curriculum")["stages"]}
    eps = episodes("run6/levels1to4_check")
    new = {lvl: steps_to_90(eps, lvl) for lvl in (1, 2, 3, 4)}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.78, bottom=0.12)
    bars(ax, [f"Level {n}" for n in (1, 2, 3, 4)],
         [("First version: small continuous steps", AQUA), ("Final version: one tile per step", VIOLET)],
         [[old[n] for n in (1, 2, 3, 4)], [new[n] for n in (1, 2, 3, 4)]])
    ax.set_ylim(0, 270_000)
    ax.yaxis.set_major_formatter(k)
    ax.set_ylabel("Training steps on the level")
    ax.set_title("The one-tile-per-step environment is faster to learn on every level", pad=40)
    fig.text(0.10, 0.86, "Steps on each level until 90% of the last 100 training episodes "
             "reached the goal (curriculum, seed 0).", fontsize=10, color=MUTED)
    save(fig, "fig6_grid_movement.png")
    return old, new


# ------------------------------------------------------------------ summary graphs (runs 7 and 9)
PANELS = (("run7", "Run 7 \u00b7 progress reward 0.02"), ("run9", "Run 9 \u00b7 progress reward 0.1"))
ARMS = (("baseline", "Level 6 only", BASELINE), ("curriculum", "Curriculum", CURRICULUM))


def all_levels() -> dict:
    """Scores written by eval_all_levels.py."""
    return json.loads((OUT / "all_levels.json").read_text())


def arm_legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in ARMS]
    fig.legend(handles, [name for _, name, _ in ARMS], loc="upper center", ncol=2,
               handlelength=1.0, handleheight=1.0, columnspacing=2.0, fontsize=10.5)


def fig_all_levels():
    """Reward of each final policy on every level."""
    data = all_levels()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.13, wspace=0.06)
    x, width = np.arange(1, 7), 0.36
    for ax, (run, title) in zip(axes, PANELS):
        for i, (arm, _, color) in enumerate(ARMS):
            values = [data[run][arm][str(n)]["mean_return"] for n in x]
            xs = x + (i - 0.5) * (width + 0.04)
            ax.bar(xs, values, width, color=color, zorder=3)
            for xi, v in zip(xs, values):
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 3 if v >= 0 else -3),
                            textcoords="offset points", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=8.5, color=TEXT)
        ax.axhline(0, color=MUTED, lw=1, zorder=4)
        ax.set_xticks(x)
        ax.set_xlabel("Level")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(-1.3, 3.1)
    axes[0].set_ylabel("Reward")
    arm_legend(fig)
    save(fig, "fig7_all_levels.png")


def fig_level6_start_end():
    """Level-6 reward when each agent starts training on level 6, and when it ends."""
    data = all_levels()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.13, wspace=0.06)
    for ax, (run, title) in zip(axes, PANELS):
        d = data[run]
        pairs = {"baseline": (d["untrained"], d["baseline"]["6"]),
                 "curriculum": (d["curriculum_before_level6"], d["curriculum"]["6"])}
        values = {arm: [r["mean_return"] for r in pair] for arm, pair in pairs.items()}
        for arm, _, color in ARMS:
            other = values["curriculum" if arm == "baseline" else "baseline"]
            ax.plot([0, 1], values[arm], color=color, lw=2, solid_capstyle="round", zorder=3)
            for xi, v, o in zip((0, 1), values[arm], other):
                close, above = abs(v - o) < 0.25, v > o
                # two ends on the same spot: the first drawn gets a larger dot, so both show
                size = 14 if close and arm == "baseline" else 9
                ax.plot([xi], [v], "o", ms=size, color=color, mec="white", mew=2, zorder=4)
                side = -1 if xi == 0 else 1
                dy = (8 if above else -8) if close else 0
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(side * 13, dy), textcoords="offset points",
                            ha="right" if side < 0 else "left", va="center",
                            fontsize=10, color=TEXT)
        ax.axhline(0, color=MUTED, lw=1, zorder=2)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Start", "End"], color=TEXT, fontsize=10.5)
        ax.set_xlabel("Training on level 6")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(-1.3, 3.1)
    axes[0].set_ylabel("Level 6 reward")
    arm_legend(fig)
    save(fig, "fig8_level6_start_end.png")


if __name__ == "__main__":
    fig_baseline()
    fig_two_arms("run7", "fig2_curriculum.png",
                 "Approach 1: the six-level curriculum (default reward)",
                 "1M steps each, seed 0. The curriculum spends a sixth of the steps on each level.")
    if have("run8"):
        fig_whatif()
    fig_two_arms("run9", "fig4_progress_reward.png",
                 "Approach 3: stronger progress reward (0.1 per tile instead of 0.02)",
                 "1M steps each, seed 0. Everything else as in approach 1.")
    if have("run10"):
        fig_generalization()
    if have("run3", "run6"):
        print(fig_grid_movement())
    fig_all_levels()
    fig_level6_start_end()
