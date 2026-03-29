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
SIDEBAR_BG  = (20, 22, 38)
TEXT        = (200, 215, 255)
DIM         = (100, 110, 150)
ACCENT      = (90, 195, 255)
AGENT_COL   = (255, 235, 80)
EVENT_COL   = (255, 170, 50)
NEURAL_COL  = (80, 220, 130)
SMOOTH_COL  = (180, 140, 255)

OBJECT_COLORS: dict[str, tuple[int, int, int]] = {
    "apple":         (220, 60,  60),
    "knife":         (190, 190, 230),
    "cutting_board": (175, 135, 65),
}

PREVIEW_W, PREVIEW_H = 100, 75    # branch thumbnail size


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("LeWorldModel — Interactive Demo")
        self.font_sm = pygame.font.SysFont("monospace", 12)
        self.font_md = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_lg = pygame.font.SysFont("monospace", 16, bold=True)
        self.show_branches = False    # toggled by Tab key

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

        # ── Main frame ────────────────────────────────────────────────
        surf = _pil_to_surf(frame, (FRAME_W, FRAME_H))
        self.screen.blit(surf, (0, 0))

        # ── Uncertainty border ─────────────────────────────────────────
        u = min(1.0, max(0.0, uncertainty * 8))
        bcolor = _lerp3((50, 190, 70), (255, 200, 0), (220, 45, 45), u)
        bw = 2 + int(u * 5)
        pygame.draw.rect(self.screen, bcolor, (0, 0, FRAME_W, FRAME_H), bw)

        # ── Objects ───────────────────────────────────────────────────
        for name, obj in world.objects.items():
            ox = int(obj.pos[0] * FRAME_W)
            oy = int(obj.pos[1] * FRAME_H)
            col = OBJECT_COLORS.get(name, (200, 200, 200))
            if obj.held:
                col = tuple(min(255, c + 70) for c in col)

            r = 10
            pygame.draw.circle(self.screen, col, (ox, oy), r)
            pygame.draw.circle(self.screen, (255, 255, 255), (ox, oy), r, 1)
            if obj.cut:
                pygame.draw.line(self.screen, (255, 80, 80),
                                 (ox - r, oy), (ox + r, oy), 2)

            tag = f"[{name}{'✓' if obj.cut else ''}]"
            lbl = self.font_sm.render(tag, True, col)
            self.screen.blit(lbl, (ox + r + 3, oy - 7))

        # ── Agent cursor ──────────────────────────────────────────────
        ax = int(world.agent_pos[0] * FRAME_W)
        ay = int(world.agent_pos[1] * FRAME_H)
        pygame.draw.circle(self.screen, AGENT_COL, (ax, ay), 7, 2)
        for ddx, ddy in [(-14, 0), (14, 0), (0, -14), (0, 14)]:
            pygame.draw.line(self.screen, AGENT_COL,
                             (ax + ddx // 2, ay + ddy // 2),
                             (ax + ddx, ay + ddy), 1)

        # ── Decoder mode badge (top-left) ─────────────────────────────
        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        badge = self.font_sm.render(f"[{decoder_mode}]", True, mode_col)
        self.screen.blit(badge, (6, 6))

        # ── Sidebar ───────────────────────────────────────────────────
        self._draw_sidebar(world, uncertainty, fps, decoder_mode,
                           branch_frames, action_uncertainties)

        pygame.display.flip()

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

        def row(txt: str, col=TEXT, font=None) -> None:
            nonlocal y
            f = font or self.font_sm
            s = f.render(txt, True, col)
            self.screen.blit(s, (sx + 6, y))
            y += s.get_height() + 2

        def sep(gap: int = 5) -> None:
            nonlocal y
            y += gap
            pygame.draw.line(self.screen, (40, 50, 80),
                             (sx + 4, y), (sx + W2, y), 1)
            y += gap

        def bar(label: str, val: float, col=(90, 195, 255)) -> None:
            nonlocal y
            lbl = self.font_sm.render(label, True, DIM)
            self.screen.blit(lbl, (sx + 6, y))
            bx = sx + 6 + lbl.get_width() + 4
            bw = W2 - lbl.get_width() - 10
            bh = 7
            pygame.draw.rect(self.screen, (35, 40, 60), (bx, y + 1, bw, bh))
            fill = max(1, int(bw * min(1.0, max(0.0, val))))
            pygame.draw.rect(self.screen, col, (bx, y + 1, fill, bh))
            y += 12

        # Header
        row("LeWorldModel", ACCENT, self.font_md)
        row(f"Phase 3 | {fps:.0f} fps", DIM)
        sep()

        # Status
        row(f"Step:   {world.step}")
        row(f"Action: {world.last_action}", ACCENT)

        # Uncertainty
        u_col = _lerp3_col((60, 200, 80), (255, 200, 0), (220, 50, 50), min(1.0, uncertainty * 8))
        bar("Uncert:", uncertainty, u_col)

        # Decoder mode
        mode_col = NEURAL_COL if decoder_mode == "neural" else SMOOTH_COL
        row(f"Decoder: {decoder_mode}", mode_col)

        sep()

        # Hold + event
        row("Holding:", DIM)
        row(f"  {world.held_object or 'nothing'}",
            ACCENT if world.held_object else DIM)

        if world.last_event:
            ok = world.last_action_succeeded
            row(f"  ! {world.last_event}", NEURAL_COL if ok else (220, 80, 80))

        sep()

        # Objects
        row("Objects:", DIM)
        for name, obj in world.objects.items():
            tags = []
            if obj.held: tags.append("held")
            if obj.cut:  tags.append("CUT")
            row(f"  {name}:", TEXT)
            row(f"    {', '.join(tags) or 'free'}",
                ACCENT if (obj.held or obj.cut) else DIM)

        sep()

        # Per-action uncertainty bars
        if action_uncertainties:
            row("Action forecast:", DIM)
            for aname, aunc in sorted(action_uncertainties.items()):
                bar(f"  {aname[:8]:<8}", aunc,
                    _lerp3_col((60, 200, 80), (255, 200, 0), (220, 50, 50),
                               min(1.0, aunc * 8)))
            sep()

        # Branch preview thumbnails
        if self.show_branches and branch_frames:
            row("Future preview (Tab):", ACCENT, self.font_md)
            y += 3
            col_n = 2
            item_w = (W2) // col_n
            col_i = 0
            row_start_y = y
            for aname, pil_frame in branch_frames.items():
                # Position
                px = sx + 6 + col_i * item_w
                py = row_start_y
                # Thumbnail
                thumb = pil_frame.resize((PREVIEW_W, PREVIEW_H), Image.NEAREST)
                surf  = _pil_to_surf(thumb, (PREVIEW_W, PREVIEW_H))
                self.screen.blit(surf, (px, py))
                pygame.draw.rect(self.screen, DIM, (px, py, PREVIEW_W, PREVIEW_H), 1)
                # Label below
                lbl = self.font_sm.render(aname, True, ACCENT)
                self.screen.blit(lbl, (px, py + PREVIEW_H + 1))
                col_i += 1
                if col_i >= col_n:
                    col_i = 0
                    row_start_y = py + PREVIEW_H + 14
            y = row_start_y + PREVIEW_H + 14
            sep()
        elif not self.show_branches:
            row("[Tab] show futures", DIM)
            sep()

        # Controls
        row("Controls:", DIM)
        for k, v in [
            ("WASD/arrows", "move"),
            ("G", "grab"),
            ("F", "drop"),
            ("C", "cut"),
            ("Z", "undo"),
            ("Tab", "futures"),
            ("Q/Esc", "quit"),
        ]:
            row(f"  {k:<12} {v}", DIM)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _pil_to_surf(img: Image.Image, size: tuple[int, int]) -> pygame.Surface:
    img = img.resize(size, Image.BILINEAR)
    return pygame.image.fromstring(img.tobytes(), img.size, "RGB")


def _lerp_color(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _lerp3(a: tuple, b: tuple, c: tuple, t: float) -> tuple:
    if t <= 0.5:
        return _lerp_color(a, b, t * 2)
    return _lerp_color(b, c, (t - 0.5) * 2)


def _lerp3_col(a, b, c, t):
    return _lerp3(a, b, c, t)
