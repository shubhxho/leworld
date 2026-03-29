"""
Predictor: (z_t, action) → z_{t+1}

Phase 1: BrownianPredictor — deterministic action bias + small noise.
         Each action pushes z in a fixed random direction on the unit sphere.
         This makes the nearest-neighbor retrieval shift meaningfully per action
         without any training.

Phase 2: ActionConditionedPredictor — wraps the LeWM predictor with a learned
         linear action injection layer. Fine-tune only the action_proj first,
         then unfreeze the base predictor jointly.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from actions import ACTION_DIM, ACTIONS


class BrownianPredictor:
    """
    Phase 1 placeholder.
    z_{t+1} = normalize(z_t + action_bias + noise)

    action_bias: fixed random unit vector per action, scaled by `bias_scale`.
    noise:       isotropic Gaussian, scaled by `noise_scale`.

    The unit-sphere normalization keeps z from drifting to zero or exploding,
    making nearest-neighbor retrieval stable over long rollouts.
    """

    def __init__(
        self,
        z_dim: int = 256,
        bias_scale: float = 0.08,
        noise_scale: float = 0.015,
    ):
        self.z_dim = z_dim
        self.bias_scale = bias_scale
        self.noise_scale = noise_scale

        # Deterministic per-action directions (seeded so they're consistent)
        torch.manual_seed(7)
        dirs = torch.randn(ACTION_DIM, z_dim)
        self.action_dirs = dirs / dirs.norm(dim=-1, keepdim=True)  # [A, D]

    @torch.no_grad()
    def predict(self, z: torch.Tensor, action_name: str) -> torch.Tensor:
        action_id = ACTIONS[action_name]
        bias = self.action_dirs[action_id] * self.bias_scale
        noise = torch.randn(self.z_dim) * self.noise_scale
        z_next = z + bias + noise
        z_next = z_next / (z_next.norm() + 1e-8)
        return z_next

    def uncertainty(self, z: torch.Tensor, action_name: str, n_samples: int = 5) -> float:
        """Estimate uncertainty via sample variance around the predicted z."""
        samples = torch.stack([
            self.predict(z, action_name) for _ in range(n_samples)
        ])
        return float(samples.var(dim=0).mean())


class ActionConditionedPredictor(nn.Module):
    """
    Phase 2: learned predictor wrapping the LeWM base predictor.

    Usage:
        base = load_lewm_predictor(checkpoint)
        model = ActionConditionedPredictor(base, z_dim=256)
        # Fine-tune only action_proj first:
        optimizer = AdamW(model.action_proj.parameters(), lr=1e-4)
        # Then unfreeze base at 10x lower LR.
    """

    def __init__(
        self,
        base_predictor: nn.Module,
        z_dim: int = 256,
        action_dim: int = ACTION_DIM,
    ):
        super().__init__()
        self.base = base_predictor
        # Learned linear injection: action_id → z-space perturbation
        self.action_proj = nn.Linear(action_dim, z_dim, bias=True)

    def forward(self, z: torch.Tensor, action_vec: torch.Tensor) -> torch.Tensor:
        a_emb = self.action_proj(action_vec)   # [z_dim]
        z_input = z + a_emb
        z_next = self.base(z_input)
        z_next = z_next / (z_next.norm(dim=-1, keepdim=True) + 1e-8)
        return z_next

    @torch.no_grad()
    def predict(self, z: torch.Tensor, action_name: str) -> torch.Tensor:
        from actions import action_to_vector
        a_vec = torch.tensor(action_to_vector(action_name))
        return self.forward(z, a_vec)

    def uncertainty(self, z: torch.Tensor, action_name: str, n_samples: int = 5) -> float:
        from actions import action_to_vector
        a_vec = torch.tensor(action_to_vector(action_name))
        samples = torch.stack([
            self.forward(z + torch.randn_like(z) * 0.01, a_vec)
            for _ in range(n_samples)
        ])
        return float(samples.var(dim=0).mean())
