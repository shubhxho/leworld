"""
Renderer: draws world state, decoded frame, and the world model's inner life.

Layout:
  ┌────────────────────────┬──────────────────────┐
  │  640×480 main frame    │  sidebar: HUD        │
  │  + object overlays     │  + branch previews   │
  │  + uncertainty border  │  + confidence bars   │
  └────────────────────────┴──────────────────────┘

Branch preview panel (Tab to show/hide):
  Shows decoded futures for move_left / grab / cut / drop
  as 120×90 thumbnails in the sidebar.
"""
from __future__ import annotations
import pygame
import numpy as np
from PIL import Image
from world import WorldState

FRAME_W, FRAME_H = 640, 480
SIDEBAR_W        = 260
WINDOW_W         = FRAME_W + SIDEBAR_W
WINDOW_H         = FRAME_H

BG          = (246, 245, 242)
SURFACE     = (255, 255, 255)
SIDEBAR_BG  = (250, 249, 246)
TEXT        = (18, 18, 18)
DIM         = (111, 107, 101)
FAINT       = (226, 223, 218)
ACCENT      = (219, 81, 235)
AGENT_COL   = (20, 20, 20)
EVENT_COL   = (157, 88, 21)
NEURAL_COL  = (28, 136, 86)
SMOOTH_COL  = (92, 84, 152)
WARN_COL    = (196, 127, 26)
BAD_COL     = (190, 54, 54)

OBJECT_COLORS: dict[str, tuple[int, int, int]] = {
    "apple":         (203, 54,  54),
    "knife":         (96, 96, 112),
    "cutting_board": (164, 125, 75),
}

PREVIEW_W, PREVIEW_H = 96, 58     # branch thumbnail size


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("LeWorldModel - Interactive Demo")
        self.font_sm = pygame.font.SysFont("arial", 12)
        self.font_md = pygame.font.SysFont("arial", 14)
        self.font_bold = pygame.font.SysFont("arial", 14, bold=True)
        self.font_lg = pygame.font.SysFont("arial", 17, bold=True)
        self.show_branches = False    # toggled by Tab key
        self._agent_trail: list[tuple[int, int]] = []

    # ------------------------------------------------------------------
    # Main draw call
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: Image.Image,
        world: WorldState,
        uncertainty: float = 0.0,
        fps: float = 0.0,
        decoder_mode: str = "smooth",        # "neural" | "smooth"
        branch_frames: dict | None = None,   # {action: PIL} from branch preview
        action_uncertainties: dict | None = None,  # {action: float}
    ) -> None:
        self.screen.fill(BG)

        # Main frame
        pygame.draw.rect(self.screen, SURFACE, (8, 8, FRAME_W - 16, FRAME_H - 16), border_radius=8)
        surf = _pil_to_surf(frame, (FRAME_W, FRAME_H))
        self.screen.blit(surf, (0, 0))
        self._draw_frame_chrome(world, uncertainty, decoder_mode)

        # ── Uncertainty border ─────────────────────────────────────────
        u = min(1.0, max(0.0, uncertainty * 8))
        bcolor = _lerp3((46, 160, 100), WARN_COL, BAD_COL, u)
        bw = 2 + int(u * 4)
        pygame.draw.rect(self.screen, bcolor, (0, 0, FRAME_W, FRAME_H), bw)

        # ── Objects ───────────────────────────────────────────────────
        for name, obj in world.objects.items():
            ox = int(obj.pos[0] * FRAME_W)
            oy = int(obj.pos[1] * FRAME_H)
            col = OBJECT_COLORS.get(name, (200, 200, 200))
            if obj.held:
                col = tuple(min(255, c + 70) for c in col)

            r = 10
            pygame.draw.circle(self.screen, (255, 255, 255), (ox, oy), r + 2)
            pygame.draw.circle(self.screen, col, (ox, oy), r)
            pygame.draw.circle(self.screen, TEXT, (ox, oy), r, 1)
            if obj.cut:
                pygame.draw.line(self.screen, BAD_COL,
                                 (ox - r, oy), (ox + r, oy), 2)

            tag = f"{name}{' cut' if obj.cut else ''}"
            lbl = self.font_sm.render(tag, True, col)
            bg = pygame.Rect(ox + r + 5, oy - 10, lbl.get_width() + 8, lbl.get_height() + 4)
            pygame.draw.rect(self.screen, (255, 255, 255), bg, border_radius=4)
            self.screen.blit(lbl, (bg.x + 4, bg.y + 2))

        # ── Agent cursor ──────────────────────────────────────────────
        ax = int(world.agent_pos[0] * FRAME_W)
        ay = int(world.agent_pos[1] * FRAME_H)
        self._agent_trail.append((ax, ay))
        self._agent_trail = self._agent_trail[-14:]
        for i, (tx, ty) in enumerate(self._agent_trail[:-1]):
            alpha = (i + 1) / max(1, len(self._agent_trail))
            rr = max(2, int(7 * alpha))
            col = _mix(AGENT_COL, (255, 255, 255), 0.72 - alpha * 0.3)
            pygame.draw.circle(self.screen, col, (tx, ty), rr)
        pygame.draw.circle(self.screen, (255, 255, 255), (ax, ay), 11)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 7, 2)
        for ddx, ddy in [(-14, 0), (14, 0), (0, -14), (0, 14)]:
            pygame.draw.line(self.screen, AGENT_COL,
                             (ax + ddx // 2, ay + ddy // 2),
                             (ax + ddx, ay + ddy), 1)

        # Decoder mode badge
        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        self._pill(10, 10, f"{decoder_mode} decoder", mode_col)

        # ── Sidebar ───────────────────────────────────────────────────
        self._draw_sidebar(world, uncertainty, fps, decoder_mode,
                           branch_frames, action_uncertainties)

        pygame.display.flip()

    def _draw_frame_chrome(self, world: WorldState, uncertainty: float, decoder_mode: str) -> None:
        pygame.draw.rect(self.screen, (255, 255, 255), (12, 438, FRAME_W - 24, 30), border_radius=7)
        pygame.draw.rect(self.screen, FAINT, (12, 438, FRAME_W - 24, 30), 1, border_radius=7)
        action = world.last_action.replace("_", " ")
        event = world.last_event or world.scene_description()
        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        left = self.font_bold.render(action, True, TEXT)
        mid = self.font_sm.render(event[:72], True, DIM)
        right = self.font_sm.render(f"u={uncertainty:.3f}", True, mode_col)
        self.screen.blit(left, (24, 446))
        self.screen.blit(mid, (104, 447))
        self.screen.blit(right, (FRAME_W - 24 - right.get_width(), 447))

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------

    def _draw_sidebar(
        self,
        world: WorldState,
        uncertainty: float,
        fps: float,
        decoder_mode: str,
        branch_frames: dict | None,
        action_uncertainties: dict | None,
    ) -> None:
        sx = FRAME_W
        pygame.draw.rect(self.screen, SIDEBAR_BG, (sx, 0, SIDEBAR_W, WINDOW_H))
        pygame.draw.line(self.screen, FAINT, (sx, 0), (sx, WINDOW_H), 1)

        y = 14
        W2 = SIDEBAR_W - 28

        def row(txt: str, col=TEXT, font=None, gap: int = 4) -> None:
            nonlocal y
            f = font or self.font_sm
            s = f.render(txt, True, col)
            self.screen.blit(s, (sx + 14, y))
            y += s.get_height() + gap

        def sep(gap: int = 8) -> None:
            nonlocal y
            y += gap
            pygame.draw.line(self.screen, FAINT,
                             (sx + 14, y), (sx + 14 + W2, y), 1)
            y += gap

        def bar(label: str, val: float, col=(90, 195, 255)) -> None:
            nonlocal y
            lbl = self.font_sm.render(label, True, DIM)
            self.screen.blit(lbl, (sx + 14, y))
            bx = sx + 102
            by = y + 4
            bw = W2 - 88
            bh = 5
            pygame.draw.rect(self.screen, (232, 229, 224), (bx, by, bw, bh), border_radius=3)
            fill = max(1, int(bw * min(1.0, max(0.0, val))))
            pygame.draw.rect(self.screen, col, (bx, by, fill, bh), border_radius=3)
            y += lbl.get_height() + 5

        def kv(label: str, value: str, col=TEXT) -> None:
            nonlocal y
            l = self.font_sm.render(label, True, DIM)
            v = self.font_bold.render(value, True, col)
            self.screen.blit(l, (sx + 14, y))
            self.screen.blit(v, (sx + 14 + W2 - v.get_width(), y))
            y += max(l.get_height(), v.get_height()) + 5

        # Header
        row("LeWorldModel", TEXT, self.font_lg, gap=2)
        row("Run, inspect, forecast.", DIM)
        y += 4
        self._pill(sx + 14, y, f"Phase 3  /  {fps:.0f} fps", ACCENT)
        y += 26
        sep()

        # Status
        kv("Step", str(world.step))
        kv("Action", world.last_action.replace("_", " "), ACCENT)

        # Uncertainty
        u_col = _lerp3_col(NEURAL_COL, WARN_COL, BAD_COL, min(1.0, uncertainty * 8))
        bar("Uncertainty", uncertainty, u_col)

        # Decoder mode
        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        kv("Decoder", decoder_mode, mode_col)

        sep()

        if not self.show_branches:
            # Hold + event
            row("Reproduce", TEXT, self.font_bold)
            kv("Holding", world.held_object or "nothing",
               ACCENT if world.held_object else DIM)

            if world.last_event:
                ok = world.last_action_succeeded
                row(world.last_event, NEURAL_COL if ok else BAD_COL)

            sep()

            # Objects
            row("Diagnose", TEXT, self.font_bold)
            for name, obj in world.objects.items():
                tags = []
                if obj.held: tags.append("held")
                if obj.cut:  tags.append("CUT")
                kv(name.replace("_", " "), ", ".join(tags) or "free",
                   ACCENT if (obj.held or obj.cut) else DIM)

            sep()

        # Branch preview thumbnails
        if self.show_branches and branch_frames:
            row("Fix preview", TEXT, self.font_bold)
            y += 3
            col_n = 2
            item_w = (W2 + 8) // col_n
            col_i = 0
            row_start_y = y
            for aname, pil_frame in branch_frames.items():
                # Position
                px = sx + 14 + col_i * item_w
                py = row_start_y
                # Thumbnail
                thumb = pil_frame.resize((PREVIEW_W, PREVIEW_H), Image.NEAREST)
                surf  = _pil_to_surf(thumb, (PREVIEW_W, PREVIEW_H))
                pygame.draw.rect(self.screen, SURFACE, (px - 4, py - 4, PREVIEW_W + 8, PREVIEW_H + 24), border_radius=7)
                self.screen.blit(surf, (px, py))
                pygame.draw.rect(self.screen, FAINT, (px, py, PREVIEW_W, PREVIEW_H), 1, border_radius=4)
                # Label below
                lbl = self.font_sm.render(aname.replace("_", " "), True, DIM)
                self.screen.blit(lbl, (px, py + PREVIEW_H + 4))
                col_i += 1
                if col_i >= col_n:
                    col_i = 0
                    row_start_y = py + PREVIEW_H + 28
            y = row_start_y + PREVIEW_H + 28
            sep()
        elif not self.show_branches:
            row("Tab shows decoded futures", DIM)
            sep()

        # Per-action uncertainty bars
        if action_uncertainties and not self.show_branches:
            row("Forecast", TEXT, self.font_bold)
            for aname, aunc in sorted(action_uncertainties.items()):
                bar(aname.replace("_", " ")[:18], aunc,
                    _lerp3_col(NEURAL_COL, WARN_COL, BAD_COL,
                               min(1.0, aunc * 8)))
            sep()

        # Controls
        if self.show_branches:
            row("Tab returns to controls", DIM)
        else:
            row("Controls", TEXT, self.font_bold)
            row("WASD/arrows move   G grab", DIM, gap=3)
            row("F drop   C cut   Z undo", DIM, gap=3)
            row("Tab futures   Q/Esc quit", DIM, gap=3)

    def _pill(self, x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
        label = self.font_sm.render(text, True, color)
        rect = pygame.Rect(x, y, label.get_width() + 14, label.get_height() + 8)
        fill = _mix(color, (255, 255, 255), 0.88)
        pygame.draw.rect(self.screen, fill, rect, border_radius=5)
        pygame.draw.rect(self.screen, _mix(color, (255, 255, 255), 0.45), rect, 1, border_radius=5)
        self.screen.blit(label, (x + 7, y + 4))


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _pil_to_surf(img: Image.Image, size: tuple[int, int]) -> pygame.Surface:
    img = img.resize(size, Image.BILINEAR)
    return pygame.image.fromstring(img.tobytes(), img.size, "RGB")


def _lerp_color(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _mix(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


def _lerp3(a: tuple, b: tuple, c: tuple, t: float) -> tuple:
    if t <= 0.5:
        return _lerp_color(a, b, t * 2)
    return _lerp_color(b, c, (t - 0.5) * 2)


def _lerp3_col(a, b, c, t):
    return _lerp3(a, b, c, t)
