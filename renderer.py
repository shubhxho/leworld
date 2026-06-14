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
SIDEBAR_W        = 220
WINDOW_W         = FRAME_W + SIDEBAR_W
WINDOW_H         = FRAME_H

BG          = (15, 15, 25)
SURFACE     = (18, 19, 29)
SIDEBAR_BG  = (20, 22, 38)
TEXT        = (218, 226, 255)
DIM         = (104, 114, 150)
MUTED       = (54, 61, 88)
FAINT       = (34, 42, 68)
INK         = (8, 9, 15)
ACCENT      = (92, 198, 255)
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

PREVIEW_W, PREVIEW_H = 96, 58     # branch thumbnail size


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("LeWorldModel — Interactive Demo")
        self.font_sm = pygame.font.SysFont("monospace", 12)
        self.font_md = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_bold = self.font_md
        self.font_lg = pygame.font.SysFont("monospace", 16, bold=True)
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

        # ── Uncertainty rail ───────────────────────────────────────────
        u = min(1.0, max(0.0, uncertainty * 8))
        bcolor = _lerp3((50, 190, 70), WARN_COL, BAD_COL, u)
        rail = 2 + int(u * 3)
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
                tag = "*" if obj.cut else name[:1]
                lbl = self._text(tag, TEXT, self.font_sm)
                self.screen.blit(lbl, (ox + r + 4, oy - 8))

        # ── Agent cursor ──────────────────────────────────────────────
        pygame.draw.circle(self.screen, (18, 20, 30), (ax, ay), 7)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 5, 1)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 1)

        # ── Sidebar ───────────────────────────────────────────────────
        self._draw_sidebar(world, uncertainty, fps, decoder_mode,
                           branch_frames, action_uncertainties)

        pygame.display.flip()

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
        pygame.draw.line(self.screen, (40, 50, 80), (sx, 0), (sx, WINDOW_H), 1)

        y = 8
        W2 = SIDEBAR_W - 12

        def row(txt: str, col=TEXT, font=None, gap: int = 4) -> None:
            nonlocal y
            f = font or self.font_sm
            s = self._text(txt, col, f)
            self.screen.blit(s, (sx + 6, y))
            y += s.get_height() + gap

        def sep(gap: int = 5) -> None:
            nonlocal y
            y += gap
            pygame.draw.line(self.screen, FAINT,
                             (sx + 4, y), (sx + W2, y), 1)
            y += gap

        def bar(label: str, val: float, col=(90, 195, 255)) -> None:
            nonlocal y
            lbl = self._text(label, DIM, self.font_sm)
            self.screen.blit(lbl, (sx + 6, y))
            bx = sx + 6 + lbl.get_width() + 4
            by = y + 1
            bw = W2 - lbl.get_width() - 10
            bh = 7
            pygame.draw.rect(self.screen, (35, 40, 60), (bx, by, bw, bh))
            fill = max(1, int(bw * min(1.0, max(0.0, val))))
            pygame.draw.rect(self.screen, col, (bx, by, fill, bh))
            y += 12

        def kv(label: str, value: str, col=TEXT) -> None:
            nonlocal y
            l = self._text(label, DIM, self.font_sm)
            v = self._text(value, col, self.font_bold)
            self.screen.blit(l, (sx + 6, y))
            self.screen.blit(v, (sx + 6 + W2 - v.get_width(), y))
            y += max(l.get_height(), v.get_height()) + 5

        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL

        row("LeWorldModel", ACCENT, self.font_md, gap=1)
        row(f"{decoder_mode}  {fps:.0f} fps  step {world.step}", mode_col, gap=7)

        kv("action", world.last_action.replace("_", " "), ACCENT)
        kv("holding", world.held_object or "-", TEXT if world.held_object else DIM)
        u_col = _lerp3_col((60, 200, 80), WARN_COL, BAD_COL, min(1.0, uncertainty * 8))
        bar("u", uncertainty, u_col)

        sep()

        if not self.show_branches:
            if world.last_event:
                ok = world.last_action_succeeded
                row(world.last_event, NEURAL_COL if ok else BAD_COL, gap=8)

            self._draw_object_mini_list(sx + 6, y, world)
            y += 48
            sep()

        # Branch preview thumbnails
        if self.show_branches and branch_frames:
            row("futures", ACCENT, self.font_md)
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
                surf = self._thumb(pil_frame, (PREVIEW_W, PREVIEW_H))
                pygame.draw.rect(self.screen, (18, 19, 32), (px - 3, py - 3, PREVIEW_W + 6, PREVIEW_H + 21))
                self.screen.blit(surf, (px, py))
                pygame.draw.rect(self.screen, DIM, (px, py, PREVIEW_W, PREVIEW_H), 1)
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
            row("Tab: futures", DIM)
            sep()

        # Per-action uncertainty bars
        if action_uncertainties and not self.show_branches:
            row("Action forecast:", DIM)
            for aname, aunc in sorted(action_uncertainties.items()):
                bar(f"  {aname[:8]:<8}", aunc,
                    _lerp3_col((60, 200, 80), WARN_COL, BAD_COL,
                               min(1.0, aunc * 8)))
            sep()

        # Controls
        if self.show_branches:
            row("Tab: back", DIM)
        else:
            row("WASD move", DIM, gap=2)
            row("G grab  F drop  C cut", DIM, gap=2)
            row("Z undo  Tab futures", DIM, gap=2)

    def _pill(self, x: int, y: int, text: str, color: tuple[int, int, int], filled: bool = False) -> None:
        label_col = (255, 255, 255) if filled else color
        label = self._text(text, label_col, self.font_sm)
        rect = pygame.Rect(x, y, label.get_width() + 14, label.get_height() + 8)
        fill = color if filled else (255, 255, 255)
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
