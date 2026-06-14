# LeWorldModel Interactive Demo

A real-time, keyboard-controlled world model demo. Phase 1 uses a frozen ResNet18
encoder + Brownian predictor + FAISS nearest-neighbor retrieval. Phase 2 plugs in
the LeWorldModel predictor.

## Quick start

```bash
uv venv && source .venv/bin/activate
uv pip install pygame torch torchvision faiss-cpu numpy Pillow
python main.py          # auto-generates synthetic frames + builds index on first run
```

Useful runtime knobs:

```bash
python main.py --phase 3 --temperature 0.8
LEWORLD_TORCH_DEVICE=cuda python main.py
LEWORLD_TORCH_DEVICE=mps python main.py
LEWORLD_TORCH_DEVICE=vulkan python main.py  # only if your PyTorch build exposes Vulkan
```

## Controls

| Key | Action |
|-----|--------|
| WASD / arrows | Move agent |
| G | Grab nearest object |
| F | Drop held object |
| C | Cut (must hold knife) |
| Z | Undo last step |
| Q / Esc | Quit |

## Using your real dataset

```bash
python main.py --frames /path/to/your/frames
# or pre-build the index separately:
python pipeline/build_index.py --frames /path/to/your/frames --index data/index
python main.py --no-build
```

## Architecture

```
Phase 1 (now):
  keyboard → WorldState.apply_action()
          → BrownianPredictor.predict(z, action)
          → FrameIndex.query(z)  ← FAISS cosine NN
          → pygame render

Phase 2 (after training):
  BrownianPredictor  →  ActionConditionedPredictor(lewm.predictor)
  ResNet18 encoder   →  LeWM encoder
```
