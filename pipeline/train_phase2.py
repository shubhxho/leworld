"""
Phase 3 training: action-conditioned, state-aware, multi-step world model.

New losses vs Phase 2:
  1. Prediction loss    MSE(z_pred_1, z_target_1)                       1-step
  2. Rollout loss       sum_{k=1}^{3} 0.7^k * MSE(z_pred_k, z_k)       multi-step consistency
  3. Contrastive loss   push apart z_next from different actions         causal separation
  4. SIGReg             anti-collapse variance penalty
  5. Decoder loss       MSE + L1 + edge consistency                     post-hoc visualization

Run:
    python pipeline/generate_trajectories.py
    python pipeline/train_phase2.py
    python pipeline/train_phase2.py --epochs 80 --rollout-steps 3
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from lewm_model import LeWM, Z_DIM, HISTORY, STATE_DIM
from actions import ACTIONS, action_to_vector

TRAJ_DIR     = Path("data/trajs")
FRAMES_DIR   = Path("data/frames")
LEWM_CKPT    = Path("data/lewm.pt")
DECODER_CKPT = Path("data/decoder.pt")

BATCH_SIZE      = 16
LR_PREDICTOR    = 2e-4
LR_DECODER      = 1e-3
ROLLOUT_STEPS   = 3       # multi-step rollout length
CONTRAST_WEIGHT = 0.1     # action-contrastive loss weight
ROLLOUT_WEIGHT  = 0.3     # rollout loss weight
SIGREG_WEIGHT   = 0.05    # anti-collapse weight

_ENC_TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
_DEC_TF = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])


# ──────────────────────────────────────────────
# Trajectory dataset
# ──────────────────────────────────────────────

class Triplet:
    """One training example: z_history + action + state → z_next chain."""
    __slots__ = ("z_hist", "action", "state_vec", "z_next_seq")

    def __init__(
        self,
        z_hist: torch.Tensor,       # [HISTORY, 192]
        action: str,
        state_vec: torch.Tensor,    # [17]
        z_next_seq: list[torch.Tensor],  # [z_{t+1}, z_{t+2}, z_{t+3}]
    ):
        self.z_hist     = z_hist
        self.action     = action
        self.state_vec  = state_vec
        self.z_next_seq = z_next_seq


def load_manifest(traj_dir: Path) -> list[dict]:
    p = traj_dir / "manifest.json"
    if not p.exists():
        return []
    with open(p) as f:
        return json.load(f)


def _encode_frame(model: LeWM, path: str, cache: dict) -> torch.Tensor:
    if path in cache:
        return cache[path]
    img = Image.open(path).convert("RGB")
    t = _ENC_TF(img).unsqueeze(0)
    with torch.no_grad():
        z = model.encoder(t).squeeze(0)
    cache[path] = z
    return z


def build_triplets(model: LeWM, manifest: list[dict]) -> list[Triplet]:
    """
    Build training triplets with multi-step rollout targets.
    Each triplet carries z_{t+1}, z_{t+2}, z_{t+3} for rollout loss.
    """
    model.encoder.eval()
    print(f"Encoding {len(manifest)} items from manifest...")

    # Group by trajectory
    trajs: dict[int, list[dict]] = {}
    for item in manifest:
        trajs.setdefault(item["traj_id"], []).append(item)
    for tid in trajs:
        trajs[tid].sort(key=lambda x: x["step"])

    cache: dict[str, torch.Tensor] = {}
    triplets: list[Triplet] = []

    for tid, steps in trajs.items():
        # Build z sequence for trajectory
        z_seq: list[torch.Tensor] = []
        for item in steps:
            z_seq.append(_encode_frame(model, item["frame"], cache))
        # Append last next_frame
        if steps:
            z_seq.append(_encode_frame(model, steps[-1]["next_frame"], cache))

        for i, item in enumerate(steps):
            # History: last HISTORY frames (padded at start)
            hist_start = max(0, i - HISTORY + 1)
            hist = z_seq[hist_start : i + 1]
            while len(hist) < HISTORY:
                hist = [hist[0]] + hist
            z_hist = torch.stack(hist[-HISTORY:])    # [HISTORY, 192]

            # Multi-step targets: z_{i+1}, z_{i+2}, z_{i+3}
            z_next_seq = []
            for k in range(1, ROLLOUT_STEPS + 1):
                idx = min(i + k, len(z_seq) - 1)
                z_next_seq.append(z_seq[idx])

            # State vector
            state_raw = item.get("state", [0.0] * STATE_DIM)
            state_vec = torch.tensor(state_raw, dtype=torch.float32)

            triplets.append(Triplet(
                z_hist=z_hist,
                action=item["action"],
                state_vec=state_vec,
                z_next_seq=z_next_seq,
            ))

        print(f"\r  {tid+1}/{len(trajs)}", end="", flush=True)

    print(f"\n{len(triplets)} triplets ready.")
    return triplets


def build_decoder_pairs(model: LeWM, frame_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    paths = sorted(frame_dir.glob("*.png")) + sorted(frame_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No frames in {frame_dir}")
    all_z, all_f = [], []
    CHUNK = 32
    print(f"Encoding {len(paths)} frames for decoder...")
    for i in range(0, len(paths), CHUNK):
        chunk = paths[i:i+CHUNK]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        t = torch.stack([_ENC_TF(im) for im in imgs])
        with torch.no_grad():
            z = model.encoder(t)
        all_z.append(z.cpu())
        all_f.append(torch.stack([_DEC_TF(im) for im in imgs]))
        print(f"\r  {min(i+CHUNK,len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return torch.cat(all_z), torch.cat(all_f)


# ──────────────────────────────────────────────
# Losses
# ──────────────────────────────────────────────

def sigreg(z: torch.Tensor) -> torch.Tensor:
    """Anti-collapse: penalize dimensions with std < 1."""
    return F.relu(1.0 - z.std(dim=0) + 1e-4).mean()


def contrastive_loss(
    model: LeWM,
    z_hist_b: torch.Tensor,      # [B, T, 192]
    s_emb_b: torch.Tensor,       # [B, 16]
    device: str,
) -> torch.Tensor:
    """
    Push apart z_next predictions for different actions applied to the same state.
    Samples two distinct random actions per batch element, penalizes high cosine sim.
    """
    B = z_hist_b.shape[0]
    action_names = list(ACTIONS.keys())

    # Two different random actions per sample
    a1_names = [random.choice(action_names) for _ in range(B)]
    a2_names = [random.choice([a for a in action_names if a != a1]) for a1 in a1_names]

    a1_vecs = torch.tensor([action_to_vector(a) for a in a1_names], dtype=torch.float32).to(device)
    a2_vecs = torch.tensor([action_to_vector(a) for a in a2_names], dtype=torch.float32).to(device)

    a1_emb = model.action_enc(a1_vecs)
    a2_emb = model.action_enc(a2_vecs)

    mu1, _ = model.predictor(z_hist_b, a1_emb, s_emb_b)
    mu2, _ = model.predictor(z_hist_b, a2_emb, s_emb_b)

    # Cosine similarity — we want this to be LOW (actions should diverge)
    sim = F.cosine_similarity(mu1, mu2, dim=-1)    # [B]
    # Hinge: penalize similarity > 0.5
    return F.relu(sim - 0.5).mean()


# ──────────────────────────────────────────────
# Training loops
# ──────────────────────────────────────────────

def train_predictor(
    model: LeWM,
    triplets: list[Triplet],
    epochs: int,
    device: str,
    rollout_steps: int = ROLLOUT_STEPS,
) -> None:
    print(f"\n=== Training predictor ({epochs} epochs, {len(triplets)} triplets) ===")

    params = (
        list(model.state_enc.parameters()) +
        list(model.action_enc.parameters()) +
        list(model.predictor.parameters())
    )
    opt   = AdamW(params, lr=LR_PREDICTOR, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    model.state_enc.train().to(device)
    model.action_enc.train().to(device)
    model.predictor.train().to(device)
    model.encoder.eval()

    for epoch in range(1, epochs + 1):
        random.shuffle(triplets)
        total_loss = total_pred = total_roll = total_cont = 0.0
        n = 0

        for i in range(0, len(triplets), BATCH_SIZE):
            batch = triplets[i : i + BATCH_SIZE]
            if len(batch) < 2:
                continue

            z_hist_b  = torch.stack([t.z_hist    for t in batch]).to(device)  # [B, T, 192]
            s_vecs_b  = torch.stack([t.state_vec for t in batch]).to(device)  # [B, 17]
            a_vecs_b  = torch.tensor(
                [action_to_vector(t.action) for t in batch], dtype=torch.float32
            ).to(device)                                                        # [B, 8]
            z_t1_b    = torch.stack([t.z_next_seq[0] for t in batch]).to(device)  # [B, 192]

            # Encode state + action
            s_emb  = model.state_enc(s_vecs_b)   # [B, 16]
            a_emb  = model.action_enc(a_vecs_b)  # [B, 32]

            # ── 1-step prediction loss ────────────────────────────────
            mu, log_sigma = model.predictor(z_hist_b, a_emb, s_emb)
            pred_loss = F.mse_loss(mu, z_t1_b)

            # ── Multi-step rollout loss ───────────────────────────────
            rollout_loss = torch.tensor(0.0, device=device)
            if rollout_steps > 1:
                z_pred = mu.detach()
                for k in range(1, rollout_steps):
                    if k >= len(batch[0].z_next_seq):
                        break
                    z_tgt_k = torch.stack([t.z_next_seq[k] for t in batch]).to(device)
                    # Slide history window forward with predicted z
                    z_hist_rolled = torch.cat([
                        z_hist_b[:, 1:],
                        z_pred.unsqueeze(1),
                    ], dim=1)
                    mu_k, _ = model.predictor(z_hist_rolled, a_emb, s_emb)
                    rollout_loss = rollout_loss + (0.7 ** k) * F.mse_loss(mu_k, z_tgt_k)
                    z_pred = mu_k.detach()

            # ── Action-contrastive loss ───────────────────────────────
            cont_loss = contrastive_loss(model, z_hist_b, s_emb, device)

            # ── Anti-collapse ─────────────────────────────────────────
            reg = sigreg(mu)

            loss = (
                pred_loss
                + ROLLOUT_WEIGHT  * rollout_loss
                + CONTRAST_WEIGHT * cont_loss
                + SIGREG_WEIGHT   * reg
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            total_loss += loss.item()
            total_pred += pred_loss.item()
            total_roll += rollout_loss.item() if torch.is_tensor(rollout_loss) else rollout_loss
            total_cont += cont_loss.item()
            n += 1

        sched.step()
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs}"
                f"  total={total_loss/max(n,1):.5f}"
                f"  pred={total_pred/max(n,1):.5f}"
                f"  roll={total_roll/max(n,1):.5f}"
                f"  cont={total_cont/max(n,1):.5f}"
                f"  lr={sched.get_last_lr()[0]:.2e}"
            )

    print("Predictor done.")


def train_decoder(
    model: LeWM,
    z_all: torch.Tensor,
    frames_64: torch.Tensor,
    epochs: int,
    device: str,
) -> None:
    print(f"\n=== Training decoder ({epochs} epochs, {len(z_all)} samples) ===")
    model.decoder.train().to(device)
    opt   = AdamW(model.decoder.parameters(), lr=LR_DECODER, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    N = len(z_all)

    for epoch in range(1, epochs + 1):
        idx = torch.randperm(N)
        total = 0.0; nb = 0
        for i in range(0, N, BATCH_SIZE):
            b = idx[i:i+BATCH_SIZE]
            if len(b) < 2: continue
            pred = model.decoder(z_all[b].to(device), return_pyramid=True)
            target = frames_64[b].to(device)
            loss = decoder_reconstruction_loss(pred, target)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
            opt.step()
            total += loss.item(); nb += 1
        sched.step()
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  loss={total/max(nb,1):.5f}")

    print("Decoder done.")


def decoder_reconstruction_loss(pred, target: torch.Tensor) -> torch.Tensor:
    pred_64 = pred["64"] if isinstance(pred, dict) else pred
    mse = F.mse_loss(pred_64, target)
    l1 = F.l1_loss(pred_64, target)
    edge = F.l1_loss(_image_edges(pred_64), _image_edges(target))
    scale_loss = target.new_tensor(0.0)
    if isinstance(pred, dict):
        for key, weight in (("16", 0.08), ("32", 0.12)):
            if key in pred:
                small_target = F.interpolate(
                    target,
                    size=pred[key].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                scale_loss = scale_loss + weight * F.l1_loss(pred[key], small_target)
    return mse + 0.25 * l1 + 0.12 * edge + scale_loss


def _image_edges(x: torch.Tensor) -> torch.Tensor:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return torch.cat([dx, dy], dim=1)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",         type=int, default=80)
    parser.add_argument("--decoder-epochs", type=int, default=40)
    parser.add_argument("--rollout-steps",  type=int, default=ROLLOUT_STEPS)
    parser.add_argument("--decoder-only",   action="store_true")
    parser.add_argument("--device",         type=str, default="cpu")
    args = parser.parse_args()

    # Generate trajectories with state vectors if missing
    if not (TRAJ_DIR / "manifest.json").exists():
        print("Generating labeled trajectories with state vectors...")
        from pipeline.generate_trajectories import main as gen
        gen()
    else:
        # Check if manifest has state vectors; if not, regenerate
        manifest = load_manifest(TRAJ_DIR)
        if manifest and "state" not in manifest[0]:
            print("Manifest missing state vectors — regenerating...")
            from pipeline.generate_trajectories import main as gen
            gen()

    model = LeWM(freeze_encoder=True)
    if LEWM_CKPT.exists():
        print(f"Loading {LEWM_CKPT}...")
        try:
            model.load(str(LEWM_CKPT))
        except Exception as e:
            print(f"  Could not load (architecture changed): {e}")
            print("  Starting fresh.")
    else:
        print("Starting from pretrained ViT-Tiny encoder.")

    params = model.n_trainable_params()
    print("Trainable:", {k: f"{v/1e3:.1f}K" for k, v in params.items()})

    if not args.decoder_only:
        manifest = load_manifest(TRAJ_DIR)
        triplets  = build_triplets(model, manifest)
        train_predictor(model, triplets, args.epochs, args.device, args.rollout_steps)

    dec_dir = TRAJ_DIR / "frames" if (TRAJ_DIR / "frames").exists() else FRAMES_DIR
    z_all, frames_64 = build_decoder_pairs(model, dec_dir)
    train_decoder(model, z_all, frames_64, args.decoder_epochs, args.device)

    Path("data").mkdir(exist_ok=True)
    model.save(str(LEWM_CKPT))
    torch.save(model.decoder.state_dict(), str(DECODER_CKPT))
    print(f"Decoder → {DECODER_CKPT}")

    img = model.decode(z_all[0])
    img.save("data/decode_test.png")
    print("Sanity decode → data/decode_test.png")


if __name__ == "__main__":
    main()
