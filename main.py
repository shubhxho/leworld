"""
LeWorldModel Interactive Demo — Phase 3: true action-conditioned world model.

What's new vs Phase 2:
  - Predictor is state-conditioned: (z_history, world_state, action) → z_next
  - Multi-step rollout loss + contrastive loss during training
  - Branch preview: Tab shows decoded futures for candidate actions
  - Per-action uncertainty bars in sidebar
  - AdaptiveDecoder: switches neural ↔ smooth-NN based on confidence
  - Uncertainty properly reflects model's actual log_sigma

Run:
    python main.py --phase 3                  # full world model
    python main.py --phase 2                  # Phase 2 (smooth-NN)
    python main.py --phase 1                  # Phase 1 (Brownian)

Controls:
    WASD / arrows  move       G  grab        F  drop
    C              cut        Z  undo        Tab  toggle future preview
    Q / Esc        quit
"""
from __future__ import annotations

import os; os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import pygame
import torch

from actions import KEYBOARD_MAP, poll_keyboard
from frame_index import FrameIndex
from renderer import Renderer
from world import WorldState

TARGET_FPS  = 30
INDEX_PATH  = Path("data/index")
FRAMES_DIR  = Path("data/frames")
LEWM_CKPT   = Path("data/lewm.pt")
TRAJ_DIR    = Path("data/trajs")

# Actions shown in branch preview panel
BRANCH_ACTIONS = ["move_left", "move_right", "grab", "cut", "drop"]
# Actions shown in per-action uncertainty bars
FORECAST_ACTIONS = BRANCH_ACTIONS
BRANCH_INTERVAL_SECONDS = 0.20
RENDER_EMA = 0.18


# ──────────────────────────────────────────────
# Phase 1
# ──────────────────────────────────────────────

def setup_phase1(frames_dir: Path, index_path: Path):
    from encoder import Encoder, Z_DIM
    from predictor import BrownianPredictor

    print("Phase 1: ResNet18 encoder + Brownian predictor")
    encoder = Encoder(z_dim=Z_DIM)
    index = FrameIndex(z_dim=Z_DIM)
    if Path(str(index_path) + ".faiss").exists():
        index.load(str(index_path))
    else:
        if not frames_dir.exists() or not any(frames_dir.glob("*.png")):
            from pipeline.generate_synthetic import main as gen; gen()
        index.build_from_dir(frames_dir, encoder)
        index_path.parent.mkdir(exist_ok=True)
        index.save(str(index_path))

    predictor = BrownianPredictor(z_dim=Z_DIM)
    from PIL import Image
    z0 = encoder.encode(Image.open(index.frame_paths[0]).convert("RGB"))

    def step_fn(z, action, world=None):
        z_next = predictor.predict(z, action)
        return z_next, predictor.uncertainty(z, action)

    def render_fn(z):
        return index.query(z)

    return z0, step_fn, render_fn, None, None


# ──────────────────────────────────────────────
# Phase 2
# ──────────────────────────────────────────────

def setup_phase2(frames_dir: Path, smooth_nn: bool = False):
    from lewm_model import LeWM, Z_DIM
    from decoder import SmoothNNDecoder, NeuralDecoder

    print("Phase 2: ViT-Tiny + CausalPredictor (no state conditioning)")
    model = LeWM(freeze_encoder=True)
    if LEWM_CKPT.exists():
        try: model.load(str(LEWM_CKPT))
        except: print("  checkpoint mismatch, using random weights")
    model.eval(); model.reset_history()

    index = _build_lewm_index(model, frames_dir)
    dec   = SmoothNNDecoder(index) if smooth_nn else NeuralDecoder(index)

    from PIL import Image
    z0 = model.encode(Image.open(index.frame_paths[0]).convert("RGB"))

    def step_fn(z, action, world=None):
        z_next = model.step(z, action)         # no state conditioning
        sim    = index.similarity(z_next)
        return z_next, max(0.0, 1.0 - sim)

    def render_fn(z):
        return dec.decode(z)
    render_fn.decoder = dec  # type: ignore[attr-defined]

    return z0, step_fn, render_fn, model, index


# ──────────────────────────────────────────────
# Phase 3  ← the real world model
# ──────────────────────────────────────────────

def setup_phase3(frames_dir: Path, temperature: float = 1.0):
    from lewm_model import LeWM, Z_DIM
    from decoder import AdaptiveDecoder

    print("Phase 3: ViT-Tiny + state-conditioned CausalPredictor + AdaptiveDecoder")
    model = LeWM(freeze_encoder=True)
    if LEWM_CKPT.exists():
        try:
            model.load(str(LEWM_CKPT))
        except Exception as e:
            print(f"  checkpoint load failed ({e}), using random weights")
            print("  → run: python pipeline/train_phase2.py")
    model.eval(); model.reset_history()

    index = _build_lewm_index(model, frames_dir)
    dec   = AdaptiveDecoder(index)

    from PIL import Image
    z0 = model.encode(Image.open(index.frame_paths[0]).convert("RGB"))

    def step_fn(z, action, world=None):
        z_next = model.step(
            z,
            action,
            world_state=world,
            deterministic=False,
            temperature=temperature,
        )
        unc    = model.uncertainty(z, action, world_state=world)
        return z_next, unc

    def render_fn(z):
        return dec.decode(z)
    render_fn.decoder = dec  # type: ignore[attr-defined]

    return z0, step_fn, render_fn, model, index


# ──────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────

def _build_lewm_index(model, frames_dir: Path) -> FrameIndex:
    from lewm_model import Z_DIM
    from torchvision import transforms
    from PIL import Image as PILImage

    faiss_path = "data/index_lewm"
    index = FrameIndex(z_dim=Z_DIM)
    if Path(faiss_path + ".faiss").exists():
        index.load(faiss_path)
        return index

    print("Building LeWM FAISS index...")
    src = TRAJ_DIR / "frames" if (TRAJ_DIR / "frames").exists() else frames_dir
    if not src.exists() or not any(src.glob("*.png")):
        from pipeline.generate_synthetic import main as gen; gen()
        src = frames_dir

    _t = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    paths = sorted(src.glob("*.png"))
    for i in range(0, len(paths), 32):
        batch = paths[i:i+32]
        imgs  = [PILImage.open(p).convert("RGB") for p in batch]
        t     = torch.stack([_t(im) for im in imgs])
        with torch.no_grad():
            z = model.encoder(t)
        index.add_batch(z.cpu(), [str(p) for p in batch])
        print(f"\r  {min(i+32, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    index.save(faiss_path)
    return index


def _compute_branches(model, z, world, decoder):
    """Run branch() and decode each future z → PIL thumbnail."""
    if model is None:
        return None
    branches = model.branch(z, BRANCH_ACTIONS, n_steps=2, world_state=world)
    previews = {}
    for action, z_seq in branches.items():
        z_fut = z_seq[0]
        try:
            previews[action] = decoder(z_fut)
        except Exception:
            from PIL import Image
            previews[action] = Image.new("RGB", (100, 75), (30, 30, 40))
    return previews


def _compute_action_uncertainties(model, z, world) -> dict[str, float]:
    """Return uncertainty estimate for each candidate action."""
    if model is None:
        return {}
    result = {}
    for a in FORECAST_ACTIONS:
        try:
            result[a] = model.uncertainty(z, a, world_state=world)
        except Exception:
            result[a] = 0.0
    return result


def _world_fingerprint(world: WorldState) -> tuple:
    objects = tuple(
        (
            name,
            round(obj.pos[0], 3),
            round(obj.pos[1], 3),
            obj.held,
            obj.cut,
            obj.on_surface,
        )
        for name, obj in sorted(world.objects.items())
    )
    return (
        world.step,
        world.last_action,
        round(world.agent_pos[0], 3),
        round(world.agent_pos[1], 3),
        world.held_object,
        objects,
    )


def _latent_fingerprint(z: torch.Tensor) -> tuple[float, ...]:
    z_cpu = z.detach().float().cpu()
    if z_cpu.numel() > 16:
        z_cpu = z_cpu[:: max(1, z_cpu.numel() // 16)][:16]
    return tuple(round(float(v), 3) for v in z_cpu)


def _calibrate_uncertainty(
    base_uncertainty: float,
    decoder,
    z: torch.Tensor,
    action_uncertainties: dict[str, float],
) -> float:
    sim_unc = 0.0
    if decoder is not None and hasattr(decoder, "similarity"):
        try:
            sim_unc = max(0.0, 1.0 - float(decoder.similarity(z)))
        except Exception:
            sim_unc = 0.0
    branch_unc = 0.0
    if action_uncertainties:
        vals = torch.tensor(list(action_uncertainties.values()), dtype=torch.float32)
        branch_unc = float(vals.std(unbiased=False))
    return max(0.0, min(1.0, 0.45 * base_uncertainty + 0.35 * sim_unc + 0.20 * branch_unc))


@dataclass
class DemoRuntime:
    render_z: torch.Tensor | None = None
    branch_key: tuple | None = None
    branch_at: float = 0.0
    forecast_key: tuple | None = None
    forecast_at: float = 0.0
    branch_frames: dict | None = None
    action_uncertainties: dict[str, float] = field(default_factory=dict)

    def smooth_render_z(self, z: torch.Tensor) -> torch.Tensor:
        if self.render_z is None or self.render_z.shape != z.shape:
            self.render_z = z.detach().clone()
        else:
            self.render_z = torch.nn.functional.normalize(
                (1.0 - RENDER_EMA) * self.render_z + RENDER_EMA * z.detach(),
                dim=0,
            )
        return self.render_z

    def maybe_update_branches(self, model, z, world, render_fn, now: float, phase: int) -> None:
        if model is None:
            return
        key = (_world_fingerprint(world), _latent_fingerprint(z))
        if key == self.branch_key and now - self.branch_at < BRANCH_INTERVAL_SECONDS:
            return
        if now - self.branch_at < BRANCH_INTERVAL_SECONDS:
            return
        self.branch_key = key
        self.branch_at = now
        self.branch_frames = _compute_branches(model, z, world, render_fn)
        if phase == 3:
            self.action_uncertainties = _compute_action_uncertainties(model, z, world)

    def maybe_update_forecasts(self, model, z, world, now: float, phase: int) -> None:
        if model is None or phase != 3:
            return
        key = (_world_fingerprint(world), _latent_fingerprint(z))
        if key == self.forecast_key and now - self.forecast_at < BRANCH_INTERVAL_SECONDS:
            return
        if now - self.forecast_at < BRANCH_INTERVAL_SECONDS:
            return
        self.forecast_key = key
        self.forecast_at = now
        self.action_uncertainties = _compute_action_uncertainties(model, z, world)


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="LeWorldModel Demo")
    parser.add_argument("--phase",     type=int,  default=3, choices=[1, 2, 3])
    parser.add_argument("--frames",    type=Path, default=FRAMES_DIR)
    parser.add_argument("--smooth-nn", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    if args.phase == 1:
        z0, step_fn, render_fn, model, index = setup_phase1(args.frames, INDEX_PATH)
    elif args.phase == 2:
        z0, step_fn, render_fn, model, index = setup_phase2(args.frames, args.smooth_nn)
    else:
        z0, step_fn, render_fn, model, index = setup_phase3(args.frames, args.temperature)

    world = WorldState(z_dim=z0.shape[0])
    world.z = z0

    renderer     = Renderer()
    clock        = pygame.time.Clock()
    running      = True
    current_action = "wait"
    uncertainty  = 0.0
    frame_times: list[float] = []
    decoder_mode                = "smooth"
    runtime = DemoRuntime()

    pygame.display.set_caption(
        f"LeWorldModel — Phase {args.phase}"
        + (" [smooth-NN]" if args.smooth_nn else "")
    )
    print(f"\nDemo running (Phase {args.phase}). Q/Esc to quit. Tab to toggle futures.")

    while running:
        t0 = time.perf_counter()

        # ── Events ────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_z:
                    world.undo()
                    if model:
                        model.reset_history()
                    current_action = "undo"
                elif event.key == pygame.K_TAB:
                    renderer.show_branches = not renderer.show_branches

        # ── Action ────────────────────────────────────────────────────
        polled = poll_keyboard()
        if polled:
            current_action = polled
        elif current_action not in ("undo",):
            current_action = "wait"

        if current_action != "undo":
            world.apply_action(current_action)

        # ── Latent step ───────────────────────────────────────────────
        pred_action = current_action if current_action != "undo" else "wait"
        world.z, uncertainty = step_fn(world.z, pred_action, world)

        # Stability guard
        norm = world.z.norm().item()
        if abs(norm - 1.0) > 0.15:
            world.z = torch.nn.functional.normalize(world.z, dim=0)

        # Decoder mode (from AdaptiveDecoder or always "smooth")
        decoder = getattr(render_fn, "decoder", None)
        runtime.maybe_update_forecasts(model, world.z, world, t0, args.phase)
        uncertainty = _calibrate_uncertainty(
            uncertainty,
            decoder,
            world.z,
            runtime.action_uncertainties,
        )

        # ── Render ────────────────────────────────────────────────────
        render_z = runtime.smooth_render_z(world.z)
        frame = render_fn(render_z)

        if decoder is not None and hasattr(decoder, "last_mode"):
            decoder_mode = decoder.last_mode
        elif decoder is not None and hasattr(decoder, "is_neural"):
            decoder_mode = "neural" if decoder.is_neural else "smooth"

        if renderer.show_branches:
            runtime.maybe_update_branches(model, world.z, world, render_fn, t0, args.phase)

        dt = time.perf_counter() - t0
        frame_times.append(dt)
        recent = frame_times[-30:]
        fps = len(recent) / sum(recent) if sum(recent) > 0 else 0

        renderer.draw(
            frame, world,
            uncertainty=uncertainty,
            fps=fps,
            decoder_mode=decoder_mode,
            branch_frames=runtime.branch_frames if renderer.show_branches else None,
            action_uncertainties=runtime.action_uncertainties,
        )
        clock.tick(TARGET_FPS)

    pygame.quit()
    print(f"Done. {world.step} steps simulated.")


if __name__ == "__main__":
    main()
