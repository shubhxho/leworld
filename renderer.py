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
SIDEBAR_W        = 280
WINDOW_W         = FRAME_W + SIDEBAR_W
WINDOW_H         = FRAME_H

BG          = (11, 13, 20)
SURFACE     = (17, 19, 28)
SIDEBAR_BG  = (16, 19, 31)
PANEL       = (24, 29, 45)
PANEL_2     = (30, 36, 55)
TEXT        = (232, 237, 255)
DIM         = (132, 145, 184)
MUTED       = (69, 78, 112)
FAINT       = (40, 49, 78)
INK         = (7, 8, 14)
ACCENT      = (99, 209, 255)
AGENT_COL   = (255, 235, 92)
EVENT_COL   = (255, 174, 72)
NEURAL_COL  = (84, 225, 142)
SMOOTH_COL  = (181, 142, 255)
WARN_COL    = (255, 202, 72)
BAD_COL     = (235, 72, 84)

OBJECT_COLORS: dict[str, tuple[int, int, int]] = {
    "apple":         (220, 64, 64),
    "knife":         (190, 196, 220),
    "cutting_board": (176, 136, 74),
}

PREVIEW_W, PREVIEW_H = 112, 68     # branch thumbnail size


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("LeWorldModel — Interactive Demo")
        self.font_sm = pygame.font.SysFont("monospace", 12)
        self.font_md = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_bold = self.font_md
        self.font_lg = pygame.font.SysFont("monospace", 18, bold=True)
        self.show_branches = False    # toggled by Tab key
        self._text_cache: dict[tuple[str, tuple[int, int, int], int], pygame.Surface] = {}
        self._thumb_cache: dict[tuple[int, int, int], pygame.Surface] = {}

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
        pygame.draw.rect(self.screen, SURFACE, (0, 0, FRAME_W, FRAME_H))
        surf = _pil_to_surf(frame, (FRAME_W, FRAME_H))
        self.screen.blit(surf, (0, 0))
        self._draw_stage_overlay(world, uncertainty, decoder_mode)

        # ── Uncertainty rail ───────────────────────────────────────────
        u = min(1.0, max(0.0, uncertainty * 8))
        bcolor = _lerp3((50, 190, 70), WARN_COL, BAD_COL, u)
        rail = 3 + int(u * 4)
        pygame.draw.rect(self.screen, bcolor, (0, 0, FRAME_W, rail))
        pygame.draw.rect(self.screen, bcolor, (0, 0, rail, FRAME_H))

        ax = int(world.agent_pos[0] * FRAME_W)
        ay = int(world.agent_pos[1] * FRAME_H)

        # ── Objects ───────────────────────────────────────────────────
        for name, obj in world.objects.items():
            ox = int(obj.pos[0] * FRAME_W)
            oy = int(obj.pos[1] * FRAME_H)
            col = OBJECT_COLORS.get(name, (200, 200, 200))
            if obj.held:
                col = tuple(min(255, c + 48) for c in col)

            r = 9
            dx = world.agent_pos[0] - obj.pos[0]
            dy = world.agent_pos[1] - obj.pos[1]
            near = not obj.held and (dx * dx + dy * dy) ** 0.5 < world.GRAB_RADIUS
            if near:
                pygame.draw.circle(self.screen, _mix(ACCENT, col, 0.28), (ox, oy), 16, 1)
            self._draw_object_marker(name, ox, oy, col, held=obj.held, cut=obj.cut)
            if obj.cut:
                pygame.draw.line(self.screen, BAD_COL,
                                 (ox - r, oy), (ox + r, oy), 2)

            if obj.held or obj.cut:
                tag = "cut" if obj.cut else "held"
                lbl = self._text(tag, TEXT, self.font_sm)
                rect = pygame.Rect(ox + r + 4, oy - 10, lbl.get_width() + 10, 18)
                pygame.draw.rect(self.screen, (8, 10, 16), rect, border_radius=4)
                pygame.draw.rect(self.screen, FAINT, rect, 1, border_radius=4)
                self.screen.blit(lbl, (rect.x + 5, rect.y + 4))

        # ── Agent cursor ──────────────────────────────────────────────
        pygame.draw.circle(self.screen, (18, 20, 30), (ax, ay), 7)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 5, 1)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 1)

        # ── Sidebar ───────────────────────────────────────────────────
        self._draw_sidebar(world, uncertainty, fps, decoder_mode,
                           branch_frames, action_uncertainties)

        pygame.display.flip()

    def _draw_stage_overlay(self, world: WorldState, uncertainty: float, decoder_mode: str) -> None:
        grid_col = (30, 36, 54)
        for x in range(80, FRAME_W, 80):
            pygame.draw.line(self.screen, grid_col, (x, 0), (x, FRAME_H), 1)
        for y in range(80, FRAME_H, 80):
            pygame.draw.line(self.screen, grid_col, (0, y), (FRAME_W, y), 1)

        panel = pygame.Rect(16, 16, 258, 56)
        pygame.draw.rect(self.screen, (8, 10, 16), panel, border_radius=6)
        pygame.draw.rect(self.screen, (52, 64, 96), panel, 1, border_radius=6)
        self.screen.blit(self._text("LIVE WORLD MODEL", ACCENT, self.font_sm), (30, 25))
        title = self._text(world.last_action.replace("_", " ").upper(), TEXT, self.font_lg)
        self.screen.blit(title, (30, 41))

        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        self._pill(186, 31, decoder_mode.upper(), mode_col, filled=False)

        score = max(0, min(100, int((1.0 - min(1.0, uncertainty * 8)) * 100)))
        badge = self._text(f"{score:02d}% confidence", TEXT, self.font_sm)
        rect = pygame.Rect(FRAME_W - badge.get_width() - 30, FRAME_H - 34,
                           badge.get_width() + 18, 22)
        pygame.draw.rect(self.screen, (8, 10, 16), rect, border_radius=5)
        pygame.draw.rect(self.screen, (61, 73, 107), rect, 1, border_radius=5)
        self.screen.blit(badge, (rect.x + 9, rect.y + 5))

    def _draw_object_marker(
        self,
        name: str,
        x: int,
        y: int,
        col: tuple[int, int, int],
        held: bool = False,
        cut: bool = False,
    ) -> None:
        outline = (245, 248, 255) if held else (210, 218, 246)
        shadow = (7, 8, 14)
        if name == "knife":
            points = [(x, y - 11), (x + 11, y), (x, y + 11), (x - 11, y)]
            pygame.draw.polygon(self.screen, shadow, [(px + 1, py + 1) for px, py in points])
            pygame.draw.polygon(self.screen, col, points)
            pygame.draw.polygon(self.screen, outline, points, 1)
            pygame.draw.line(self.screen, outline, (x - 5, y + 5), (x + 5, y - 5), 1)
        elif name == "cutting_board":
            rect = pygame.Rect(x - 11, y - 8, 22, 16)
            pygame.draw.rect(self.screen, shadow, rect.move(1, 1), border_radius=3)
            pygame.draw.rect(self.screen, col, rect, border_radius=3)
            pygame.draw.rect(self.screen, outline, rect, 1, border_radius=3)
            pygame.draw.line(self.screen, _mix(col, outline, 0.45), (x - 7, y), (x + 7, y), 1)
        else:
            pygame.draw.circle(self.screen, shadow, (x + 1, y + 1), 11)
            pygame.draw.circle(self.screen, col, (x, y), 10)
            pygame.draw.circle(self.screen, outline, (x, y), 10, 1)
            pygame.draw.circle(self.screen, _mix(col, outline, 0.55), (x - 3, y - 3), 2)
        if cut:
            pygame.draw.line(self.screen, BAD_COL, (x - 11, y), (x + 11, y), 2)

    def _draw_object_mini_list(self, x: int, y: int, world: WorldState) -> None:
        labels = {
            "apple": "apple",
            "knife": "knife",
            "cutting_board": "board",
        }
        for i, name in enumerate(WorldState.OBJ_NAMES):
            obj = world.objects.get(name)
            if obj is None:
                continue
            yy = y + i * 15
            base = OBJECT_COLORS.get(name, DIM)
            col = tuple(min(255, c + 42) for c in base) if (obj.held or obj.cut) else base
            self._draw_mini_marker(name, x + 5, yy + 6, col)
            status = "held" if obj.held else "cut" if obj.cut else "free"
            text = f"{labels.get(name, name)} / {status}"
            self.screen.blit(self._text(text, TEXT if (obj.held or obj.cut) else DIM, self.font_sm), (x + 18, yy))

    def _draw_mini_marker(self, name: str, x: int, y: int, col: tuple[int, int, int]) -> None:
        if name == "knife":
            points = [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)]
            pygame.draw.polygon(self.screen, col, points)
        elif name == "cutting_board":
            pygame.draw.rect(self.screen, col, (x - 5, y - 3, 10, 6), border_radius=2)
        else:
            pygame.draw.circle(self.screen, col, (x, y), 5)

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
        pygame.draw.line(self.screen, (57, 69, 104), (sx, 0), (sx, WINDOW_H), 1)

        y = 14
        pad = 14
        W2 = SIDEBAR_W - pad * 2

        def row(txt: str, col=TEXT, font=None, gap: int = 4) -> None:
            nonlocal y
            f = font or self.font_sm
            s = self._text(txt, col, f)
            self.screen.blit(s, (sx + pad, y))
            y += s.get_height() + gap

        def sep(gap: int = 5) -> None:
            nonlocal y
            y += gap
            pygame.draw.line(self.screen, FAINT,
                             (sx + pad, y), (sx + pad + W2, y), 1)
            y += gap

        def bar(label: str, val: float, col=(90, 195, 255)) -> None:
            nonlocal y
            val = min(1.0, max(0.0, val))
            lbl = self._text(label, DIM, self.font_sm)
            pct = self._text(f"{int(val * 100):02d}", col, self.font_sm)
            self.screen.blit(lbl, (sx + pad, y))
            self.screen.blit(pct, (sx + pad + W2 - pct.get_width(), y))
            by = y + 16
            bh = 8
            pygame.draw.rect(self.screen, (35, 41, 62), (sx + pad, by, W2, bh), border_radius=4)
            fill = max(1, int(W2 * val))
            pygame.draw.rect(self.screen, col, (sx + pad, by, fill, bh), border_radius=4)
            y += 30

        def forecast_bar(label: str, val: float, col=(90, 195, 255)) -> None:
            nonlocal y
            val = min(1.0, max(0.0, val))
            lbl = self._text(label, DIM, self.font_sm)
            self.screen.blit(lbl, (sx + pad, y))
            bx = sx + pad + 92
            bw = W2 - 92
            by = y + 4
            pygame.draw.rect(self.screen, (35, 41, 62), (bx, by, bw, 6), border_radius=3)
            pygame.draw.rect(self.screen, col, (bx, by, max(1, int(bw * val)), 6), border_radius=3)
            y += 18

        def kv(label: str, value: str, col=TEXT) -> None:
            nonlocal y
            l = self._text(label, DIM, self.font_sm)
            v = self._text(value, col, self.font_bold)
            self.screen.blit(l, (sx + pad, y))
            self.screen.blit(v, (sx + pad + W2 - v.get_width(), y))
            y += max(l.get_height(), v.get_height()) + 5

        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL

        row("LeWorldModel", TEXT, self.font_lg, gap=0)
        row("interactive rollout", DIM, self.font_sm, gap=10)

        stat_y = y
        self._metric_card(sx + pad, stat_y, 76, "FPS", f"{fps:.0f}", NEURAL_COL)
        self._metric_card(sx + pad + 86, stat_y, 76, "STEP", str(world.step), ACCENT)
        self._metric_card(sx + pad + 172, stat_y, 76, "MODE", decoder_mode[:6], mode_col)
        y += 58

        sep(8)

        if not self.show_branches:
            row("current state", ACCENT, self.font_md, gap=8)
            kv("action", world.last_action.replace("_", " "), ACCENT)
            kv("holding", world.held_object or "none", TEXT if world.held_object else DIM)
            u_col = _lerp3_col((60, 200, 80), WARN_COL, BAD_COL, min(1.0, uncertainty * 8))
            bar("model uncertainty", min(1.0, uncertainty * 8), u_col)
            sep()

        if not self.show_branches:
            if world.last_event:
                ok = world.last_action_succeeded
                self._event_card(sx + pad, y, W2, world.last_event, ok)
                y += 38

            row("scene objects", ACCENT, self.font_md, gap=6)
            self._draw_object_mini_list(sx + pad, y, world)
            y += 48
            sep()

        # Branch preview thumbnails
        if self.show_branches and branch_frames:
            row("candidate futures", ACCENT, self.font_md)
            y += 3
            col_n = 2
            item_w = W2 // col_n
            col_i = 0
            row_start_y = y
            for aname, pil_frame in branch_frames.items():
                # Position
                px = sx + pad + col_i * item_w
                py = row_start_y
                # Thumbnail
                surf = self._thumb(pil_frame, (PREVIEW_W, PREVIEW_H))
                pygame.draw.rect(self.screen, PANEL, (px - 4, py - 4, PREVIEW_W + 8, PREVIEW_H + 26), border_radius=6)
                self.screen.blit(surf, (px, py))
                pygame.draw.rect(self.screen, MUTED, (px, py, PREVIEW_W, PREVIEW_H), 1)
                # Label below
                lbl = self._text(aname.replace("_", " "), ACCENT, self.font_sm)
                self.screen.blit(lbl, (px, py + PREVIEW_H + 4))
                col_i += 1
                if col_i >= col_n:
                    col_i = 0
                    row_start_y = py + PREVIEW_H + 28
            y = row_start_y + PREVIEW_H + 28
            sep()
        elif not self.show_branches:
            row("Tab opens future previews", DIM)
            sep()

        # Per-action uncertainty bars
        if action_uncertainties and not self.show_branches:
            row("action forecast", ACCENT, self.font_md, gap=8)
            for aname, aunc in sorted(action_uncertainties.items()):
                forecast_bar(
                    aname.replace("_", " "),
                    min(1.0, aunc * 8),
                    _lerp3_col((60, 200, 80), WARN_COL, BAD_COL,
                               min(1.0, aunc * 8)),
                )
            sep()

        # Controls
        if self.show_branches:
            row("Tab returns to dashboard", DIM)
        else:
            row("WASD / arrows move", DIM, gap=2)
            row("G grab  F drop  C cut", DIM, gap=2)
            row("Z undo  Tab futures", DIM, gap=2)

    def _metric_card(self, x: int, y: int, w: int, label: str, value: str, col: tuple[int, int, int]) -> None:
        rect = pygame.Rect(x, y, w, 44)
        pygame.draw.rect(self.screen, PANEL, rect, border_radius=6)
        pygame.draw.rect(self.screen, FAINT, rect, 1, border_radius=6)
        lbl = self._text(label, DIM, self.font_sm)
        val = self._text(value, col, self.font_md)
        self.screen.blit(lbl, (x + 8, y + 7))
        self.screen.blit(val, (x + 8, y + 22))

    def _event_card(self, x: int, y: int, w: int, event: str, ok: bool) -> None:
        col = NEURAL_COL if ok else BAD_COL
        rect = pygame.Rect(x, y, w, 28)
        pygame.draw.rect(self.screen, PANEL_2, rect, border_radius=6)
        pygame.draw.rect(self.screen, _mix(col, FAINT, 0.45), rect, 1, border_radius=6)
        pygame.draw.circle(self.screen, col, (x + 12, y + 14), 4)
        self.screen.blit(self._text(event, TEXT, self.font_sm), (x + 24, y + 8))

    def _pill(self, x: int, y: int, text: str, color: tuple[int, int, int], filled: bool = False) -> None:
        label_col = (255, 255, 255) if filled else color
        label = self._text(text, label_col, self.font_sm)
        rect = pygame.Rect(x, y, label.get_width() + 14, label.get_height() + 8)
        fill = color if filled else (15, 18, 28)
        pygame.draw.rect(self.screen, fill, rect, border_radius=5)
        pygame.draw.rect(self.screen, color if filled else FAINT, rect, 1, border_radius=5)
        self.screen.blit(label, (x + 7, y + 4))

    def _text(self, text: str, color: tuple[int, int, int], font: pygame.font.Font) -> pygame.Surface:
        key = (text, color, id(font))
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 512:
                self._text_cache.clear()
            surf = font.render(text, True, color)
            self._text_cache[key] = surf
        return surf

    def _thumb(self, img: Image.Image, size: tuple[int, int]) -> pygame.Surface:
        key = (id(img), size[0], size[1])
        surf = self._thumb_cache.get(key)
        if surf is None:
            if len(self._thumb_cache) > 64:
                self._thumb_cache.clear()
            surf = _pil_to_surf(img, size, resample=Image.NEAREST)
            self._thumb_cache[key] = surf
        return surf


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _pil_to_surf(
    img: Image.Image,
    size: tuple[int, int],
    resample: int = Image.BILINEAR,
) -> pygame.Surface:
    if img.size != size:
        img = img.resize(size, resample)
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
