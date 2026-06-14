"""
LeWorldModel — action-conditioned, state-aware, stochastic world model.

Architecture:
  Encoder:   ViT-Tiny (pretrained, z_dim=192)
  StateEnc:  MLP(world_state → 16)   ← NEW: causal state conditioning
  ActionEnc: MLP(one_hot → 32)
  Predictor: CausalPredictor transformer  (z_history + state + action → z_next)
  Decoder:   CNN upsampler (192 → 3×64×64)

Training objectives:
  1. Prediction loss  MSE(z_pred, z_target)          — 1-step
  2. Rollout loss     weighted sum over 3-step chains — multi-step consistency
  3. Contrastive loss different actions → different z_next  — causal separation
  4. SIGReg           anti-collapse variance penalty

Stochasticity:
  Predictor outputs (mu, log_sigma).
  At train time:  z_next = mu + eps * exp(log_sigma)
  At eval time:   z_next = mu + noise_scale * randn  (controllable)
"""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange

from stable_worldmodel.wm.prejepa import CausalPredictor
from actions import ACTION_DIM, ACTIONS, action_to_vector

# ── Canonical dimensions ──────────────────────────────────────────────
Z_DIM       = 192     # ViT-Tiny output dim
ACTION_EMB  = 32      # learned action embedding
STATE_EMB   = 16      # encoded world-state embedding
PRED_DIM    = Z_DIM + ACTION_EMB + STATE_EMB   # predictor token dim = 240
HISTORY     = 3       # past frames fed to predictor
STATE_DIM   = 17      # raw world-state vector (from WorldState.to_tensor)


# ──────────────────────────────────────────────
# Encoder: ViT-Tiny → z ∈ ℝ^192
# ──────────────────────────────────────────────

class ViTEncoder(nn.Module):
    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        self.vit = timm.create_model(
            "vit_tiny_patch16_224", pretrained=True, num_classes=0
        )
        if freeze_backbone:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        self.norm = nn.LayerNorm(Z_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 3, 224, 224] → [B, 192] L2-normalized."""
        z = self.vit(x)
        z = self.norm(z)
        return F.normalize(z, dim=-1)


# ──────────────────────────────────────────────
# State encoder: world_state → embedding ∈ ℝ^16
# ──────────────────────────────────────────────

class StateEncoder(nn.Module):
    """
    Maps the structured world state (agent pos + object states) to a
    dense embedding. This is the key causal link: the predictor knows
    what's held, what's cut, and where everything is.

    Input: [B, STATE_DIM=17]  (from WorldState.to_tensor())
    Output: [B, STATE_EMB=16]
    """
    def __init__(self, state_dim: int = STATE_DIM, emb_dim: int = STATE_EMB):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, emb_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """[B, 17] → [B, 16]"""
        return self.net(s)


# ──────────────────────────────────────────────
# Action encoder: one-hot → embedding ∈ ℝ^32
# ──────────────────────────────────────────────

class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int = ACTION_DIM, emb_dim: int = ACTION_EMB):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, emb_dim),
        )

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        """[B, ACTION_DIM] → [B, ACTION_EMB]"""
        return self.net(a)


# ──────────────────────────────────────────────
# Predictor: (z_history, state, action) → (mu, log_sigma)
# ──────────────────────────────────────────────

class LeWMPredictor(nn.Module):
    """
    Causal transformer predictor.

    Input per token:  [z (192) | state (16) | action (32)] = 240-dim
    - state and action only injected at the LAST (current) token
    - past tokens see [z | zeros | zeros]

    Output: mu [B, 192] + log_sigma [B, 192]
    z_next sampled from a calibrated diagonal Gaussian around mu.
    """

    def __init__(
        self,
        history: int = HISTORY,
        z_dim: int = Z_DIM,
        action_emb: int = ACTION_EMB,
        state_emb: int = STATE_EMB,
        depth: int = 4,
        heads: int = 6,
        noise_scale: float = 0.02,
    ):
        super().__init__()
        self.history = history
        self.z_dim = z_dim
        self.noise_scale = noise_scale
        pred_dim = z_dim + action_emb + state_emb  # 240

        # Project raw z into token space (pads action/state dims with zeros)
        self.z_proj = nn.Linear(z_dim, pred_dim)

        self.transformer = CausalPredictor(
            num_patches=1,
            num_frames=history,
            dim=pred_dim,
            depth=depth,
            heads=heads,
            mlp_dim=pred_dim * 2,
            dim_head=pred_dim // heads,
            dropout=0.1,
        )

        # Output heads: mu and log_sigma
        self.mu_head      = nn.Sequential(nn.Linear(pred_dim, z_dim), nn.LayerNorm(z_dim))
        self.sigma_head   = nn.Linear(pred_dim, z_dim)  # log_sigma

    def forward(
        self,
        z_history: torch.Tensor,     # [B, T, z_dim]
        action_emb: torch.Tensor,    # [B, action_emb]
        state_emb: torch.Tensor,     # [B, state_emb]
        sample: bool = False,        # True during training
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mu:        [B, z_dim]  L2-normalized
            log_sigma: [B, z_dim]  (clamped to [-4, 1])
        """
        B, T, _ = z_history.shape

        # Project all history tokens to pred_dim
        h = self.z_proj(z_history)   # [B, T, pred_dim]

        # Inject state + action into the last (current) token
        # Pad to match pred_dim layout: [z_dim | state_emb | action_emb]
        conditioning = torch.cat([
            torch.zeros(B, self.z_dim, device=action_emb.device),
            state_emb,
            action_emb,
        ], dim=-1)                   # [B, pred_dim]
        h[:, -1] = h[:, -1] + conditioning

        preds = self.transformer(h)  # [B, T, pred_dim]
        out   = preds[:, -1]         # [B, pred_dim]  last timestep

        mu        = F.normalize(self.mu_head(out), dim=-1)
        log_sigma = self.sigma_head(out).clamp(-5.0, 0.5)

        return mu, log_sigma

    def sample(
        self,
        z_history: torch.Tensor,
        action_emb: torch.Tensor,
        state_emb: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Sample z_next from the predicted distribution.
        deterministic=True -> return mu only (for eval/planning).
        """
        mu, log_sigma = self.forward(z_history, action_emb, state_emb)
        if deterministic:
            return mu
        sigma = log_sigma.exp().clamp(0.01, 0.35)
        noise = torch.randn_like(mu) * sigma * self.noise_scale * temperature
        z_next = mu + noise
        return F.normalize(z_next, dim=-1)


# ──────────────────────────────────────────────
# Decoder: z → pixels
# ──────────────────────────────────────────────

class FiLMResidualUpsampleBlock(nn.Module):
    """Upsample + residual conv block with latent FiLM modulation."""

    def __init__(self, in_ch: int, out_ch: int, z_dim: int):
        super().__init__()
        groups = min(8, out_ch)
        self.proj = nn.Conv2d(in_ch, out_ch, 1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.film = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, out_ch * 2),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(8, out_ch // 8), 1),
            nn.SiLU(),
            nn.Conv2d(max(8, out_ch // 8), out_ch, 1),
            nn.Sigmoid(),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        skip = self.proj(x_up)
        h = self.act(self.norm1(self.conv1(x_up)))
        h = self.norm2(self.conv2(h))
        gamma, beta = self.film(z).chunk(2, dim=-1)
        h = h * (1 + gamma[:, :, None, None] * 0.1) + beta[:, :, None, None] * 0.1
        h = h * (0.8 + 0.4 * self.gate(h))
        return self.act(h + skip)


class VideoDecoder(nn.Module):
    """Residual CNN: z (192) -> frame (3, 64, 64). Post-hoc visualization."""

    def __init__(self, z_dim: int = Z_DIM, out_h: int = 64, out_w: int = 64):
        super().__init__()
        self.out_h = out_h
        self.out_w = out_w
        self.fc = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, 768),
            nn.SiLU(),
            nn.Linear(768, 256 * 4 * 4),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            FiLMResidualUpsampleBlock(256, 192, z_dim),
            FiLMResidualUpsampleBlock(192, 128, z_dim),
            FiLMResidualUpsampleBlock(128, 64, z_dim),
            FiLMResidualUpsampleBlock(64, 32, z_dim),
        ])
        self.to_rgb = nn.Sequential(
            nn.Conv2d(32, 24, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(24, 3, 3, 1, 1),
            nn.Sigmoid(),
        )
        self.aux_16 = nn.Sequential(nn.Conv2d(128, 3, 1), nn.Sigmoid())
        self.aux_32 = nn.Sequential(nn.Conv2d(64, 3, 1), nn.Sigmoid())

    def forward(self, z: torch.Tensor, return_pyramid: bool = False):
        """[B, z_dim] -> [B, 3, 64, 64]"""
        x = self.fc(z).view(-1, 256, 4, 4)
        pyramid = {}
        for block in self.blocks:
            x = block(x, z)
            if return_pyramid and x.shape[-1] == 16:
                pyramid["16"] = self.aux_16(x)
            elif return_pyramid and x.shape[-1] == 32:
                pyramid["32"] = self.aux_32(x)
        frame = self.to_rgb(x)
        if frame.shape[-2:] != (self.out_h, self.out_w):
            frame = F.interpolate(frame, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False)
        if return_pyramid:
            pyramid["64"] = frame
            return pyramid
        return frame

    @torch.no_grad()
    def decode_to_pil(self, z: torch.Tensor):
        from PIL import Image
        import numpy as np
        self.eval()
        if z.dim() == 1:
            z = z.unsqueeze(0)
        frame = self(z)[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((frame * 255).astype("uint8")).resize((640, 480), Image.BILINEAR)


# ──────────────────────────────────────────────
# Full LeWM bundle
# ──────────────────────────────────────────────

class LeWM(nn.Module):
    """
    Full LeWorldModel: encoder + state_enc + action_enc + predictor + decoder.

    The key upgrade over Phase 2:
      step() now takes the WorldState and encodes it → state embedding →
      predictor sees (z_history, current_state, action) → z_next is causal.
    """

    def __init__(self, freeze_encoder: bool = True):
        super().__init__()
        self.encoder    = ViTEncoder(freeze_backbone=freeze_encoder)
        self.state_enc  = StateEncoder()
        self.action_enc = ActionEncoder()
        self.predictor  = LeWMPredictor()
        self.decoder    = VideoDecoder()

        self._z_history: list[torch.Tensor] = []
        self._s_history: list[torch.Tensor] = []  # state history (for undo)

    # ── Encoding ──────────────────────────────

    @torch.no_grad()
    def encode(self, image) -> torch.Tensor:
        """PIL Image or tensor → [192] z."""
        from torchvision import transforms
        if not torch.is_tensor(image):
            _t = transforms.Compose([
                transforms.Resize((224, 224)), transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            image = _t(image.convert("RGB")).unsqueeze(0)
        self.encoder.eval()
        return self.encoder(image).squeeze(0)

    # ── Prediction step ───────────────────────

    def step(
        self,
        z_t: torch.Tensor,
        action_name: str,
        world_state=None,        # WorldState | None
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Predict z_{t+1} from current z, action, and (optionally) world state.
        Maintains internal history.
        """
        self._z_history.append(z_t.detach())
        if len(self._z_history) > HISTORY:
            self._z_history.pop(0)

        history = list(self._z_history)
        while len(history) < HISTORY:
            history.insert(0, history[0])

        a_vec = torch.tensor(action_to_vector(action_name), dtype=torch.float32)

        # State conditioning — zero if no world_state provided (backward compat)
        if world_state is not None:
            s_vec = world_state.to_tensor()
        else:
            s_vec = torch.zeros(STATE_DIM)

        self.action_enc.eval()
        self.state_enc.eval()
        self.predictor.eval()

        with torch.no_grad():
            a_emb  = self.action_enc(a_vec.unsqueeze(0))   # [1, 32]
            s_emb  = self.state_enc(s_vec.unsqueeze(0))    # [1, 16]
            z_hist = torch.stack(history).unsqueeze(0)     # [1, T, 192]
            z_next = self.predictor.sample(
                z_hist,
                a_emb,
                s_emb,
                deterministic=deterministic,
                temperature=temperature,
            )
            z_next = z_next.squeeze(0)                     # [192]
        return z_next

    # ── Multi-step rollout ────────────────────

    @torch.no_grad()
    def rollout_n(
        self,
        z_start: torch.Tensor,
        actions: list[str],
        world_state=None,
        deterministic: bool = True,
    ) -> list[torch.Tensor]:
        """
        Rollout N steps from z_start given a sequence of actions.
        Returns [z_{t+1}, z_{t+2}, ..., z_{t+N}].
        Preserves the model's internal history.
        """
        saved_history = list(self._z_history)
        zs = []
        z = z_start
        for a in actions:
            z = self.step(z, a, world_state=world_state, deterministic=deterministic)
            zs.append(z)
        self._z_history = saved_history
        return zs

    # ── Branching future preview ──────────────

    @torch.no_grad()
    def branch(
        self,
        z: torch.Tensor,
        candidate_actions: list[str],
        n_steps: int = 2,
        world_state=None,
    ) -> dict[str, list[torch.Tensor]]:
        """
        Simulate n_steps into the future for each candidate action.
        First step uses the candidate action, subsequent steps use 'wait'.

        Returns:
            {action_name: [z_{t+1}, z_{t+2}, ...]}
        """
        branches: dict[str, list[torch.Tensor]] = {}
        saved = list(self._z_history)

        for action in candidate_actions:
            self._z_history = list(saved)
            sequence = [action] + ["wait"] * (n_steps - 1)
            zs = []
            z_cur = z
            for a in sequence:
                z_cur = self.step(z_cur, a, world_state=world_state, deterministic=True)
                zs.append(z_cur)
            branches[action] = zs

        self._z_history = saved
        return branches

    # ── Uncertainty estimation ────────────────

    @torch.no_grad()
    def uncertainty(
        self,
        z: torch.Tensor,
        action_name: str,
        world_state=None,
        n_samples: int = 5,
    ) -> float:
        """
        Estimate epistemic uncertainty via log_sigma magnitude.
        High log_sigma → predictor is uncertain about this transition.
        """
        a_vec = torch.tensor(action_to_vector(action_name), dtype=torch.float32)
        s_vec = world_state.to_tensor() if world_state is not None else torch.zeros(STATE_DIM)

        history = list(self._z_history) or [z]
        while len(history) < HISTORY:
            history.insert(0, history[0])

        self.action_enc.eval(); self.state_enc.eval(); self.predictor.eval()

        a_emb  = self.action_enc(a_vec.unsqueeze(0))
        s_emb  = self.state_enc(s_vec.unsqueeze(0))
        z_hist = torch.stack(history).unsqueeze(0)

        _, log_sigma = self.predictor(z_hist, a_emb, s_emb)
        sigma = log_sigma.exp().clamp(0.01, 0.35)
        return float(sigma.mean())

    # ── Decoding ──────────────────────────────

    @torch.no_grad()
    def decode(self, z: torch.Tensor):
        self.decoder.eval()
        return self.decoder.decode_to_pil(z)

    # ── Checkpoint IO ─────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "encoder":    self.encoder.state_dict(),
            "state_enc":  self.state_enc.state_dict(),
            "action_enc": self.action_enc.state_dict(),
            "predictor":  self.predictor.state_dict(),
            "decoder":    self.decoder.state_dict(),
        }, path)
        print(f"LeWM saved → {path}")

    def load(self, path: str, map_location: str = "cpu") -> None:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        self.encoder.load_state_dict(ckpt["encoder"])
        # Backward compat: old checkpoints may not have state_enc
        if "state_enc" in ckpt:
            self.state_enc.load_state_dict(ckpt["state_enc"])
        if "action_enc" in ckpt:
            self.action_enc.load_state_dict(ckpt["action_enc"])
        self.predictor.load_state_dict(ckpt["predictor"])
        if "decoder" in ckpt:
            try:
                self.decoder.load_state_dict(ckpt["decoder"])
            except RuntimeError as exc:
                print(f"Decoder weights skipped ({exc.__class__.__name__}); retrain decoder for best visuals")
        print(f"LeWM loaded ← {path}")

    def reset_history(self) -> None:
        self._z_history.clear()
        self._s_history.clear()

    def n_trainable_params(self) -> dict[str, int]:
        def count(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {
            "encoder":    count(self.encoder),
            "state_enc":  count(self.state_enc),
            "action_enc": count(self.action_enc),
            "predictor":  count(self.predictor),
            "decoder":    count(self.decoder),
        }
