"""
Build (or rebuild) the FAISS frame index from a directory of images.

Usage:
    # Use synthetic frames (auto-generates them if missing):
    python pipeline/build_index.py

    # Use your real dataset frames:
    python pipeline/build_index.py --frames /path/to/your/frames --index data/index

Output:
    data/index.faiss
    data/index.meta
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from encoder import Encoder, Z_DIM
from frame_index import FrameIndex


DEFAULT_FRAMES = Path(__file__).parent.parent / "data" / "frames"
DEFAULT_INDEX  = Path(__file__).parent.parent / "data" / "index"


def main(frames_dir: Path, index_path: Path) -> None:
    # Auto-generate synthetic frames if the directory is empty / missing
    if not frames_dir.exists() or not any(frames_dir.iterdir()):
        print(f"No frames found in {frames_dir} — generating synthetic frames first...")
        from pipeline.generate_synthetic import main as gen_main
        gen_main()

    print("Loading encoder (ResNet18 pretrained)...")
    encoder = Encoder(z_dim=Z_DIM)

    print("Building FAISS index...")
    index = FrameIndex(z_dim=Z_DIM)
    index.build_from_dir(frames_dir, encoder)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(index_path))
    print(f"Index ready at {index_path}.faiss / .meta")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--index",  type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    main(args.frames, args.index)
