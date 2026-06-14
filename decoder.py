"""
Decoder strategies: latent z → visual frame.

Three modes:
  SmoothNNDecoder   — top-k weighted blend, no training needed
  NeuralDecoder     — CNN z→pixels, needs train_phase2.py
  AdaptiveDecoder   — switches between Neural and SmoothNN based on confidence
                      (high confidence → neural, novel state → retrieval)
"""
from __future__ import annotations
import os
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from frame_index import FrameIndex
from lewm_model import Z_DIM

CONFIDENCE_THRESHOLD = 0.66   # similarity above this -> use neural decoder


# ──────────────────────────────────────────────
# SmoothNNDecoder
# ──────────────────────────────────────────────

class SmoothNNDecoder:
    """
    Blends top-k nearest frames weighted by softmax(similarity / temperature).
    Temporal momentum reduces flicker between frames.
    """

    def __init__(
        self,
        frame_index: FrameIndex,
        k: int = 7,
        temperature: float = 0.06,
        output_size: tuple[int, int] = (640, 480),
        momentum: float = 0.18,
    ):
        self.index = frame_index
        self.k = k
        self.temperature = temperature
        self.output_size = output_size
        self.momentum = momentum
        self._prev: np.ndarray | None = None

    def decode(self, z: torch.Tensor) -> Image.Image:
        frames_scores = self.index.query_top_k(z, k=self.k)
        if not frames_scores:
            return Image.new("RGB", self.output_size, (30, 30, 40))

        scores  = np.array([s for _, s in frames_scores], dtype=np.float32)
        weights = _softmax(scores / self.temperature)

        W, H = self.output_size
        blended = np.zeros((H, W, 3), dtype=np.float32)
        for (frame, _), w in zip(frames_scores, weights):
            arr = np.array(frame.resize((W, H), Image.BILINEAR), dtype=np.float32)
            blended += arr * w

        blended = np.clip(blended, 0, 255).astype(np.uint8)
        if self._prev is not None:
            blended = (blended * (1 - self.momentum) +
                       self._prev * self.momentum).astype(np.uint8)
        self._prev = blended
        return _polish_frame(Image.fromarray(blended))

    def similarity(self, z: torch.Tensor) -> float:
        return self.index.similarity(z)

    def reset(self) -> None:
        self._prev = None


# ──────────────────────────────────────────────
# NeuralDecoder
# ──────────────────────────────────────────────

class NeuralDecoder:
    """Residual neural VideoDecoder with SmoothNN fallback."""

    CKPT = "data/decoder.pt"

    def __init__(
        self,
        frame_index: FrameIndex,
        output_size: tuple[int, int] = (640, 480),
    ):
        from lewm_model import VideoDecoder
        self.vdec = VideoDecoder(z_dim=Z_DIM)
        self.output_size = output_size
        self._trained = False
        self._fallback = SmoothNNDecoder(frame_index, output_size=output_size)
        self.device = _select_torch_device()

        if os.path.exists(self.CKPT):
            ckpt = torch.load(self.CKPT, map_location="cpu", weights_only=True)
            self._trained = self._load_checkpoint(ckpt)
            if self._trained:
                self.vdec.to(self.device).eval()
                print(f"NeuralDecoder: loaded {self.CKPT}")
                print(f"NeuralDecoder: inference device {self.device}")
            else:
                print("NeuralDecoder: checkpoint architecture mismatch, using SmoothNN fallback")
        else:
            print("NeuralDecoder: no checkpoint, using SmoothNN fallback")

    def decode(self, z: torch.Tensor) -> Image.Image:
        if not self._trained:
            return self._fallback.decode(z)
        return self.decode_raw(z)

    def decode_raw(self, z: torch.Tensor) -> Image.Image:
        frame = self.vdec.decode_to_pil(z.to(self.device))
        return _polish_frame(frame.resize(self.output_size, Image.BICUBIC))

    def similarity(self, z: torch.Tensor) -> float:
        return self._fallback.similarity(z)

    @property
    def is_neural(self) -> bool:
        return self._trained

    def _load_checkpoint(self, ckpt: dict[str, torch.Tensor]) -> bool:
        try:
            self.vdec.load_state_dict(ckpt)
            return True
        except RuntimeError:
            legacy = LegacyVideoDecoder(z_dim=Z_DIM)
            try:
                legacy.load_state_dict(ckpt)
                self.vdec = legacy
                print("NeuralDecoder: loaded legacy transposed-conv checkpoint")
                return True
            except RuntimeError:
                pass
            compatible = {
                k: v
                for k, v in ckpt.items()
                if k in self.vdec.state_dict() and self.vdec.state_dict()[k].shape == v.shape
            }
            if not compatible:
                return False
            missing, unexpected = self.vdec.load_state_dict(compatible, strict=False)
            loaded = len(compatible)
            total = len(self.vdec.state_dict())
            print(
                "NeuralDecoder: partially loaded "
                f"{loaded}/{total} tensors; retrain for best quality "
                f"({len(missing)} missing, {len(unexpected)} unexpected)"
            )
            return loaded >= max(4, total // 3)


class LegacyVideoDecoder(torch.nn.Module):
    """Previous decoder architecture, kept so old decoder.pt files still run."""

    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(z_dim, 512), torch.nn.SiLU(),
            torch.nn.Linear(512, 256 * 4 * 4), torch.nn.SiLU(),
        )
        self.up = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(256, 128, 4, 2, 1), torch.nn.BatchNorm2d(128), torch.nn.SiLU(),
            torch.nn.ConvTranspose2d(128, 64, 4, 2, 1), torch.nn.BatchNorm2d(64), torch.nn.SiLU(),
            torch.nn.ConvTranspose2d(64, 32, 4, 2, 1), torch.nn.BatchNorm2d(32), torch.nn.SiLU(),
            torch.nn.ConvTranspose2d(32, 16, 4, 2, 1), torch.nn.BatchNorm2d(16), torch.nn.SiLU(),
            torch.nn.Conv2d(16, 3, 3, 1, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 256, 4, 4)
        return self.up(x)

    @torch.no_grad()
    def decode_to_pil(self, z: torch.Tensor):
        self.eval()
        if z.dim() == 1:
            z = z.unsqueeze(0)
        frame = self(z)[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((frame * 255).astype("uint8")).resize((640, 480), Image.BILINEAR)


# ──────────────────────────────────────────────
# AdaptiveDecoder  ← KEY Phase 3 addition
# ──────────────────────────────────────────────

class AdaptiveDecoder:
    """
    Blends NeuralDecoder and SmoothNNDecoder per-frame based on confidence
    (cosine similarity of z to nearest stored frame).

    High confidence (familiar state):  neural decoder (fast, generative)
    Low confidence (novel/OOD state):  smooth-NN (safe retrieval)

    This makes uncertainty *visible*: when you do something weird,
    the rendering switches modes and the border turns red.
    """

    def __init__(
        self,
        frame_index: FrameIndex,
        threshold: float = CONFIDENCE_THRESHOLD,
        output_size: tuple[int, int] = (640, 480),
    ):
        self.smooth  = SmoothNNDecoder(frame_index, k=7, output_size=output_size)
        self.neural  = NeuralDecoder(frame_index, output_size=output_size)
        self.threshold = threshold
        self._last_mode: str = "smooth"   # "neural" or "smooth"
        self._mode_counts: dict[str, int] = {"neural": 0, "smooth": 0}
        self._last_alpha: float = 0.0

    def decode(self, z: torch.Tensor) -> Image.Image:
        sim = self.smooth.similarity(z)
        smooth_img = self.smooth.decode(z)
        if not self.neural.is_neural:
            self._last_mode = "smooth"
            self._mode_counts["smooth"] += 1
            self._last_alpha = 0.0
            return smooth_img

        alpha = _smoothstep((sim - (self.threshold - 0.18)) / 0.28)
        self._last_alpha = alpha
        if alpha <= 0.02:
            self._last_mode = "smooth"
            self._mode_counts["smooth"] += 1
            return smooth_img
        neural_img = self.neural.decode_raw(z)
        if alpha >= 0.98:
            self._last_mode = "neural"
            self._mode_counts["neural"] += 1
            return neural_img

        self._last_mode = "hybrid"
        self._mode_counts["neural"] += 1
        return Image.blend(smooth_img, neural_img, alpha)

    def similarity(self, z: torch.Tensor) -> float:
        return self.smooth.similarity(z)

    @property
    def last_mode(self) -> str:
        return self._last_mode

    @property
    def last_alpha(self) -> float:
        return self._last_alpha

    @property
    def neural_fraction(self) -> float:
        total = sum(self._mode_counts.values())
        return self._mode_counts["neural"] / total if total else 0.0


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _polish_frame(frame: Image.Image) -> Image.Image:
    """Small display-only pass for a less muddy demo image."""
    frame = frame.convert("RGB")
    frame = frame.filter(ImageFilter.UnsharpMask(radius=1.1, percent=80, threshold=3))
    frame = ImageEnhance.Contrast(frame).enhance(1.04)
    return ImageEnhance.Color(frame).enhance(1.03)


def _select_torch_device() -> torch.device:
    requested = os.environ.get("LEWORLD_TORCH_DEVICE") or os.environ.get("LEWORLD_ACCELERATOR")
    candidates = [requested] if requested else ["cuda", "mps", "vulkan", "cpu"]
    for name in candidates:
        if not name:
            continue
        try:
            if name == "cuda" and not torch.cuda.is_available():
                continue
            if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                continue
            if name == "vulkan":
                backend = getattr(torch.backends, "vulkan", None)
                if backend is None or not backend.is_available():
                    continue
            device = torch.device(name)
            torch.empty(1, device=device)
            return device
        except Exception:
            continue
    return torch.device("cpu")
