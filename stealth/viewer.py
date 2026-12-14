"""Interactive viewer: watch a policy (or play yourself) on any level.

    python -m stealth.viewer --level 4 --policy scripted

Keys
    1-6      switch level            R   replay this episode (same seed)
    N        next episode            Space  pause / resume
    .        single step (paused)    + / -  speed
    V        detection zones/routes  T   agent trail
    O        agent's view (the observation tensor)
    WASD / arrows  move (human policy)      Esc  quit
"""
from __future__ import annotations

import argparse
import random

import numpy as np

from .env import DISCRETE_DIRECTIONS, StealthEnv
from .levels import N_LEVELS, RANDOM, TEST_LEVELS
from .policies import load_policy
from .renderer import Renderer, ViewOptions

SPEEDS = (0.25, 0.5, 1, 2, 4, 8)


def _blank_stats() -> dict:
    return {"episodes": 0, "goal": 0, "caught": 0, "timeout": 0,
            "return": 0.0, "steps": 0}


def _stats_key(level):
    """The level's number, or "6a" etc. for a test level."""
    return level.label if level.variant else level.number


def run(level=1, policy: str = "human", seed: int | None = None,
        fps: int = 6, tile_px: int = 40, episodes: int | None = None,
        max_frames: int | None = None) -> dict:
    """Open the viewer. Returns per-level statistics when it closes.

    seed:     seed of the first episode; each following episode uses seed + 1.
    fps:      frames per second at 1x speed; 0 = as fast as possible.
    episodes: stop after this many finished episodes (default: run until closed).
    """
    import pygame

    env = StealthEnv(level=level)
    renderer = Renderer(tile_px=tile_px, window=True, caption="Stealth viewer")
    pol = load_policy(policy, env)
    policy_name = getattr(pol, "name", policy)
    options = ViewOptions()
    stats: dict = {}

    ep_seed = random.randrange(1_000_000) if seed is None else int(seed)
    speed_i = SPEEDS.index(1)
    paused = False
    finished = 0
    frames = 0
    hold = 0                     # frames left showing the outcome banner
    obs = info = None
    trail: list = []

    def start_episode():
        nonlocal obs, info, trail, hold
        obs, info = env.reset(seed=ep_seed)
        if hasattr(pol, "reset"):
            pol.reset()
        trail = [env.agent_pos]
        hold = 0

    def advance():
        """One environment step, or count down the banner after an episode."""
        nonlocal obs, info, hold, ep_seed, finished
        if env.outcome is not None:
            hold -= 1
            if hold <= 0:
                ep_seed += 1
                start_episode()
            return
        action = pol(obs, info)
        if np.ndim(action) == 0:
            action = DISCRETE_DIRECTIONS[int(action)]
        obs, _, terminated, truncated, info = env.step(action)
        trail.append(env.agent_pos)
        if terminated or truncated:
            s = stats.setdefault(_stats_key(env.level), _blank_stats())
            s["episodes"] += 1
            s[env.outcome] += 1
            s["return"] += env.episode_return
            s["steps"] += env.steps
            finished += 1
            hold = int(0.8 * fps) if fps else 0

    start_episode()
    running = True
    while running:
        step_once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pygame.K_ESCAPE:
                    running = False
                elif pygame.K_1 <= key < pygame.K_1 + N_LEVELS:
                    env.set_level(key - pygame.K_1 + 1)
                    start_episode()
                elif key == pygame.K_r:
                    start_episode()
                elif key == pygame.K_n:
                    ep_seed += 1
                    start_episode()
                elif key == pygame.K_SPACE:
                    paused = not paused
                elif key == pygame.K_PERIOD:
                    step_once = True
                elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    speed_i = min(speed_i + 1, len(SPEEDS) - 1)
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_i = max(speed_i - 1, 0)
                elif key == pygame.K_v:
                    options.show_zones = not options.show_zones
                elif key == pygame.K_t:
                    options.show_trail = not options.show_trail
                elif key == pygame.K_o:
                    options.show_obs = not options.show_obs

        speed = SPEEDS[speed_i]
        if not paused:
            for _ in range(max(1, int(speed))):
                advance()
        elif step_once:
            advance()
        if episodes is not None and finished >= episodes and hold <= 0:
            running = False

        s = stats.get(_stats_key(env.level), _blank_stats())
        rate = f"{100 * s['goal'] / s['episodes']:.0f}%" if s["episodes"] else "-"
        hud = {
            "left": f"policy {policy_name}   seed {ep_seed}   speed {speed:g}x"
                    + ("   PAUSED" if paused else ""),
            "right": f"episodes {s['episodes']}   success {rate}   "
                     f"caught {s['caught']}   timeout {s['timeout']}",
        }
        renderer.draw(env, options, trail, hud, banner=env.outcome)
        renderer.present(fps * min(speed, 1.0))

        frames += 1
        if max_frames is not None and frames >= max_frames:
            running = False

    renderer.close()
    env.close()
    for number in sorted(stats):
        s = stats[number]
        n = s["episodes"]
        print(f"level {number}: {n} episodes, success {100 * s['goal'] / n:.0f}%, "
              f"caught {s['caught']}, timeout {s['timeout']}, "
              f"mean return {s['return'] / n:+.3f}, mean steps {s['steps'] / n:.0f}")
    return stats


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m stealth.viewer", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", default=1,
                        choices=[*range(1, N_LEVELS + 1), *TEST_LEVELS, RANDOM],
                        type=lambda v: v if v in (*TEST_LEVELS, RANDOM) else int(v),
                        help=f"1-{N_LEVELS}, a test level ({', '.join(TEST_LEVELS)}: level 6 "
                             f"with other guards), or {RANDOM!r} for a new generated map "
                             f"each episode")
    parser.add_argument("--policy", default="human",
                        help="human, random, scripted, beeline, or module:factory "
                             "where factory(env) returns policy(obs, info) -> action")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed of the first episode (default: random)")
    parser.add_argument("--fps", type=int, default=6,
                        help="frames per second at 1x speed; 0 = uncapped")
    parser.add_argument("--tile", type=int, default=40, help="pixels per tile")
    parser.add_argument("--episodes", type=int, default=None,
                        help="quit after this many episodes and print a summary")
    args = parser.parse_args(argv)
    run(level=args.level, policy=args.policy, seed=args.seed, fps=args.fps,
        tile_px=args.tile, episodes=args.episodes)


if __name__ == "__main__":
    main()
