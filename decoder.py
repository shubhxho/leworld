"""
Decoder strategies: latent z → visual frame.

Three modes:
  SmoothNNDecoder   — top-k weighted blend, no training needed
  NeuralDecoder     — CNN z→pixels, needs train_phase2.py
  AdaptiveDecoder   — switches between Neural and SmoothNN based on confidence
                      (high confidence → neural, novel state → retrieval)
"""
from __future__ import annotations
import numpy as np
import torch
from PIL import Image

from frame_index import FrameIndex
from lewm_model import Z_DIM

CONFIDENCE_THRESHOLD = 0.70   # similarity above this → use neural decoder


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
        k: int = 5,
        temperature: float = 0.08,
        output_size: tuple[int, int] = (640, 480),
        momentum: float = 0.25,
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
        return Image.fromarray(blended)

    def similarity(self, z: torch.Tensor) -> float:
        return self.index.similarity(z)

    def reset(self) -> None:
        self._prev = None


# ──────────────────────────────────────────────
# NeuralDecoder
# ──────────────────────────────────────────────

class NeuralDecoder:
    """CNN VideoDecoder with SmoothNN fallback."""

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
        self._fallback = SmoothNNDecoder(frame_index)

        import os
        if os.path.exists(self.CKPT):
            ckpt = torch.load(self.CKPT, map_location="cpu", weights_only=True)
            self.vdec.load_state_dict(ckpt)
            self.vdec.eval()
            self._trained = True
            print(f"NeuralDecoder: loaded {self.CKPT}")
        else:
            print("NeuralDecoder: no checkpoint, using SmoothNN fallback")

    def decode(self, z: torch.Tensor) -> Image.Image:
        if not self._trained:
            return self._fallback.decode(z)
        frame = self.vdec.decode_to_pil(z)
        return frame.resize(self.output_size, Image.BILINEAR)

    def similarity(self, z: torch.Tensor) -> float:
        return self._fallback.similarity(z)

    @property
    def is_neural(self) -> bool:
        return self._trained


# ──────────────────────────────────────────────
# AdaptiveDecoder  ← KEY Phase 3 addition
# ──────────────────────────────────────────────

class AdaptiveDecoder:
    """
    Switches between NeuralDecoder and SmoothNNDecoder per-frame based on
    confidence (cosine similarity of z to nearest stored frame).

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
        self.smooth  = SmoothNNDecoder(frame_index, k=5, output_size=output_size)
        self.neural  = NeuralDecoder(frame_index, output_size=output_size)
        self.threshold = threshold
        self._last_mode: str = "smooth"   # "neural" or "smooth"
        self._mode_counts: dict[str, int] = {"neural": 0, "smooth": 0}

    def decode(self, z: torch.Tensor) -> Image.Image:
        sim = self.smooth.similarity(z)
        if self.neural.is_neural and sim >= self.threshold:
            self._last_mode = "neural"
            self._mode_counts["neural"] += 1
            return self.neural.decode(z)
        else:
            self._last_mode = "smooth"
            self._mode_counts["smooth"] += 1
            return self.smooth.decode(z)

    def similarity(self, z: torch.Tensor) -> float:
        return self.smooth.similarity(z)

    @property
    def last_mode(self) -> str:
        return self._last_mode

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
