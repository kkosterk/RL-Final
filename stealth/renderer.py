"""Pygame drawing for the stealth environment (window or off-screen)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from .entities import GUARD_BODY_RADIUS
from .levels import GRID_H, GRID_W
from .observation import (CH_AGENT, CH_DANGER, CH_GOAL, CH_GUARDS, CH_WALLS,
                          CHANNEL_NAMES)

BG = (18, 20, 26)
FLOOR = (30, 33, 42)
GRID_LINE = (36, 40, 50)
WALL = (78, 86, 104)
WALL_EDGE = (104, 114, 136)
START = (52, 60, 82)
GOAL = (80, 220, 120)
AGENT = (90, 180, 255)
GUARD = (235, 80, 80)
ROUTE = (150, 84, 84)
TEXT = (222, 226, 235)
MUTED = (138, 146, 162)
OUTCOME = {
    "goal": ("GOAL REACHED", GOAL),
    "caught": ("CAUGHT", GUARD),
    "timeout": ("TIME OUT", (235, 185, 80)),
}
KEY_HINTS = ("1-6 level   R replay   N next   Space pause   . step   +/- speed   "
             "V zones   T trail   O agent view   Esc quit")


@dataclass
class ViewOptions:
    show_zones: bool = True    # detection circles and patrol routes
    show_trail: bool = True    # where the agent has been this episode
    show_obs: bool = False     # show the observation tensor instead of the map


class Renderer:
    HUD_H = 52
    FOOTER_H = 24

    def __init__(self, tile_px: int = 40, window: bool = True,
                 caption: str = "Stealth"):
        pygame.display.init()
        pygame.font.init()
        self.tile = int(tile_px)
        self.map_w = GRID_W * self.tile
        self.map_h = GRID_H * self.tile
        self.size = (self.map_w, self.HUD_H + self.map_h + self.FOOTER_H)
        self.window = window
        if window:
            self.screen = pygame.display.set_mode(self.size)
            pygame.display.set_caption(caption)
        else:
            self.screen = pygame.Surface(self.size)
        self._map_rect = pygame.Rect(0, self.HUD_H, self.map_w, self.map_h)
        self._overlay = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        self.font = pygame.font.SysFont("consolas", 16)
        self.small = pygame.font.SysFont("consolas", 13)
        self.big = pygame.font.SysFont("consolas", 44, bold=True)
        self.clock = pygame.time.Clock()

    # ------------------------------------------------------------------
    def draw(self, env, options: ViewOptions | None = None, trail=None,
             hud: dict | None = None, banner: str | None = None) -> None:
        """Draw one frame.

        hud: optional extra text, keys ``left`` and ``right`` (second HUD line).
        banner: an outcome name ("goal", "caught", "timeout") to show big.
        """
        options = options or ViewOptions()
        self.screen.fill(BG)
        self._draw_hud(env, hud or {})
        area = self.screen.subsurface(self._map_rect)
        if options.show_obs:
            self._draw_obs(area, env)
        else:
            self._draw_world(area, env, options, trail)
        if banner in OUTCOME:
            self._draw_banner(area, *OUTCOME[banner])
        hint = self.small.render(KEY_HINTS, True, MUTED)
        self.screen.blit(hint, (10, self.HUD_H + self.map_h + 5))

    def present(self, fps: float = 0, pump: bool = False) -> None:
        if self.window:
            if pump:
                pygame.event.pump()
            pygame.display.flip()
        if fps:
            self.clock.tick(fps)

    def rgb_array(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2)).copy()

    def close(self) -> None:
        pygame.display.quit()
        pygame.font.quit()

    # ------------------------------------------------------------------
    def _px(self, x: float, y: float) -> tuple[int, int]:
        return int(round(x * self.tile)), int(round(y * self.tile))

    def _draw_hud(self, env, hud: dict) -> None:
        level = env.level
        left = f"Level {level.number}: {level.name}"
        right = f"step {env.steps}/{env.max_steps}   return {env.episode_return:+.2f}"
        self.screen.blit(self.font.render(left, True, TEXT), (10, 7))
        surf = self.font.render(right, True, TEXT)
        self.screen.blit(surf, (self.map_w - surf.get_width() - 10, 7))
        if hud.get("left"):
            self.screen.blit(self.small.render(hud["left"], True, MUTED), (10, 30))
        if hud.get("right"):
            surf = self.small.render(hud["right"], True, MUTED)
            self.screen.blit(surf, (self.map_w - surf.get_width() - 10, 30))

    def _draw_world(self, area, env, options: ViewOptions, trail) -> None:
        t = self.tile
        level = env.level
        area.fill(FLOOR)
        for col in range(1, GRID_W):
            pygame.draw.line(area, GRID_LINE, (col * t, 0), (col * t, self.map_h))
        for row in range(1, GRID_H):
            pygame.draw.line(area, GRID_LINE, (0, row * t), (self.map_w, row * t))
        for col, row in level.start_tiles:
            pygame.draw.rect(area, START, (col * t + 1, row * t + 1, t - 1, t - 1))
        for row, col in np.argwhere(level.walls):
            rect = pygame.Rect(int(col) * t, int(row) * t, t, t)
            pygame.draw.rect(area, WALL, rect)
            pygame.draw.rect(area, WALL_EDGE, rect, 1)

        ov = self._overlay
        ov.fill((0, 0, 0, 0))
        gx, gy = self._px(*env.goal_pos)
        pygame.draw.circle(ov, (*GOAL, 70), (gx, gy), int(env.goal_radius * t))
        if options.show_zones:
            for g in env.guards:
                pygame.draw.circle(ov, (*GUARD, 46), self._px(g.x, g.y),
                                   int(g.spec.radius * t))
            # Routes go on after the discs: drawing on the overlay replaces
            # pixels, so a disc drawn later would wipe the dots under it.
            for g in env.guards:
                if not g.spec.is_stationary:
                    self._dotted(ov, g.spec.waypoints, (*ROUTE, 220), g.spec.loop)
            for g in env.guards:
                pygame.draw.circle(ov, (*GUARD, 170), self._px(g.x, g.y),
                                   int(g.spec.radius * t), 2)
        if options.show_trail and trail and len(trail) > 1:
            pygame.draw.lines(ov, (*AGENT, 110), False,
                              [self._px(x, y) for x, y in trail], 2)
        area.blit(ov, (0, 0))

        pygame.draw.circle(area, GOAL, (gx, gy), int(env.goal_radius * t), 2)
        pygame.draw.circle(area, GOAL, (gx, gy), max(3, t // 7))
        for g in env.guards:
            centre = self._px(g.x, g.y)
            body = int(GUARD_BODY_RADIUS * t)
            pygame.draw.circle(area, GUARD, centre, body)
            pygame.draw.circle(area, (60, 16, 16), centre, body, 2)
            if not g.spec.is_stationary:
                tip = (centre[0] + int(math.cos(g.heading) * body * 1.7),
                       centre[1] + int(math.sin(g.heading) * body * 1.7))
                pygame.draw.line(area, GUARD, centre, tip, 3)
        centre = self._px(*env.agent_pos)
        body = int(env.agent_radius * t)
        pygame.draw.circle(area, AGENT, centre, body)
        pygame.draw.circle(area, (236, 244, 255), centre, body, 2)

    def _dotted(self, surf, points, colour, closed: bool) -> None:
        pts = list(points) + ([points[0]] if closed else [])
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / 0.4))
            for i in range(n + 1):
                f = i / n
                pygame.draw.circle(surf, colour, self._px(ax + (bx - ax) * f,
                                                          ay + (by - ay) * f), 2)

    def _draw_banner(self, area, text: str, colour) -> None:
        surf = self.big.render(text, True, colour)
        box = surf.get_rect(center=(self.map_w // 2, self.map_h // 2)).inflate(48, 28)
        shade = pygame.Surface(box.size, pygame.SRCALPHA)
        shade.fill((10, 12, 16, 215))
        area.blit(shade, box.topleft)
        pygame.draw.rect(area, colour, box, 2)
        area.blit(surf, surf.get_rect(center=box.center))

    # ------------------------------------------------------------------
    def _draw_obs(self, area, env) -> None:
        """The observation tensor: one panel per channel plus a colour mix."""
        obs = env.observation()
        area.fill(BG)
        tints = {CH_WALLS: (170, 180, 200), CH_AGENT: AGENT, CH_GOAL: GOAL,
                 CH_GUARDS: GUARD, CH_DANGER: (235, 120, 80)}
        panels = [(f"channel {i}: {CHANNEL_NAMES[i]}",
                   obs[i][..., None] * np.array(tints[i], dtype=np.float32))
                  for i in range(obs.shape[0])]
        mix = (obs[CH_WALLS][..., None] * np.array(WALL, dtype=np.float32)
               + obs[CH_DANGER][..., None] * np.array((110, 28, 28), dtype=np.float32)
               + obs[CH_GUARDS][..., None] * np.array(GUARD, dtype=np.float32)
               + obs[CH_GOAL][..., None] * np.array(GOAL, dtype=np.float32)
               + obs[CH_AGENT][..., None] * np.array(AGENT, dtype=np.float32))
        panels.append(("all channels", mix))

        cell_w, cell_h = self.map_w // 3, self.map_h // 2
        img_w = cell_w - 24
        img_h = int(img_w * obs.shape[1] / obs.shape[2])
        for i, (label, rgb) in enumerate(panels):
            x = (i % 3) * cell_w + 12
            y = (i // 3) * cell_h + (cell_h - img_h - 22) // 2
            area.blit(self.small.render(label, True, TEXT), (x, y))
            pixels = np.clip(rgb, 0, 255).astype(np.uint8)
            surf = pygame.surfarray.make_surface(np.transpose(pixels, (1, 0, 2)))
            surf = pygame.transform.scale(surf, (img_w, img_h))
            area.blit(surf, (x, y + 22))
            pygame.draw.rect(area, GRID_LINE, (x, y + 22, img_w, img_h), 1)
