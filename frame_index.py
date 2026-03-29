"""
FrameIndex: fast nearest-neighbor lookup of latent vectors → frames.

Backed by FAISS IndexFlatIP (inner product on L2-normalized vectors = cosine sim).
Frames are loaded lazily and LRU-cached in memory.

Usage:
    index = FrameIndex(z_dim=256)
    index.build_from_dir("data/frames", encoder)   # one-time build
    index.save("data/index")                        # persist to disk

    # At runtime:
    frame = index.query(z_t)    # returns PIL Image
"""
from __future__ import annotations
import pickle
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
import faiss
from PIL import Image


class FrameIndex:
    def __init__(self, z_dim: int = 256):
        self.z_dim = z_dim
        self.index = faiss.IndexFlatIP(z_dim)   # cosine sim on normalized vecs
        self.frame_paths: list[str] = []
        self._cache: dict[str, Image.Image] = {}

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add(self, z: torch.Tensor, frame_path: str) -> None:
        v = _to_np(z)
        self.index.add(v)
        self.frame_paths.append(str(frame_path))

    def add_batch(self, zs: torch.Tensor, paths: list[str]) -> None:
        v = zs.numpy().astype(np.float32)
        faiss.normalize_L2(v)
        self.index.add(v)
        self.frame_paths.extend([str(p) for p in paths])

    def build_from_dir(self, frames_dir: str | Path, encoder, exts=(".jpg", ".jpeg", ".png")) -> None:
        """
        Encode all images in frames_dir and add to the index.
        `encoder` must have an encode_batch(images) → Tensor[N, D] method.
        """
        from PIL import Image as PILImage
        frames_dir = Path(frames_dir)
        paths = sorted(p for ext in exts for p in frames_dir.rglob(f"*{ext}"))
        if not paths:
            raise FileNotFoundError(f"No images found in {frames_dir}")

        print(f"Building index from {len(paths)} frames...")
        CHUNK = 64
        for i in range(0, len(paths), CHUNK):
            chunk_paths = paths[i : i + CHUNK]
            images = [PILImage.open(p).convert("RGB") for p in chunk_paths]
            zs = encoder.encode_batch(images)
            self.add_batch(zs, chunk_paths)
            print(f"  indexed {min(i + CHUNK, len(paths))} / {len(paths)}", end="\r")
        print(f"\nIndex built: {len(self)} vectors")

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, z: torch.Tensor) -> Image.Image:
        """Return the nearest stored frame as a PIL Image."""
        v = _to_np(z)
        _, idx = self.index.search(v, 1)
        return self._load(self.frame_paths[idx[0][0]])

    def query_top_k(self, z: torch.Tensor, k: int = 3) -> list[tuple[Image.Image, float]]:
        """Return top-k frames with their similarity scores."""
        v = _to_np(z)
        scores, idxs = self.index.search(v, k)
        return [
            (self._load(self.frame_paths[i]), float(s))
            for i, s in zip(idxs[0], scores[0])
        ]

    def similarity(self, z: torch.Tensor) -> float:
        """Cosine similarity between z and its nearest neighbor (0–1)."""
        v = _to_np(z)
        scores, _ = self.index.search(v, 1)
        return float(scores[0][0])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = str(path)
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".meta", "wb") as f:
            pickle.dump(self.frame_paths, f)
        print(f"Index saved to {path}.faiss / {path}.meta")

    def load(self, path: str | Path) -> None:
        path = str(path)
        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".meta", "rb") as f:
            self.frame_paths = pickle.load(f)
        print(f"Index loaded: {len(self)} vectors from {path}")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load(self, path: str) -> Image.Image:
        if path not in self._cache:
            if len(self._cache) > 200:          # simple LRU cap
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = Image.open(path).convert("RGB")
        return self._cache[path]

    def __len__(self) -> int:
        return self.index.ntotal


def _to_np(z: torch.Tensor) -> np.ndarray:
    v = z.detach().float().numpy().reshape(1, -1).copy()
    faiss.normalize_L2(v)
    return v
