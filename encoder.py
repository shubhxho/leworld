"""
Encoder: image → latent vector z.

Phase 1: ResNet18 feature extractor (pretrained, frozen). No training needed.
Phase 2: swap self.backbone + self.projector for LeWM encoder.

The encoder is only called during index-building, not in the real-time loop.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


Z_DIM = 256


class Encoder:
    def __init__(self, z_dim: int = Z_DIM, device: str = "cpu"):
        self.z_dim = z_dim
        self.device = device

        # ── Phase 1: pretrained ResNet18 backbone ──────────────────────
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Keep everything except the final FC classifier
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # output: [N, 512, 1, 1]
        self.backbone.eval().to(device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        # Project 512 → z_dim with a fixed random projection (stable across runs via seed)
        torch.manual_seed(0)
        self.projector = nn.Linear(512, z_dim, bias=False)
        nn.init.orthogonal_(self.projector.weight)
        self.projector.eval().to(device)
        for p in self.projector.parameters():
            p.requires_grad_(False)

        # ── Phase 2 hook ────────────────────────────────────────────────
        # self.lewm_encoder = load_lewm_encoder(checkpoint_path)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def encode(self, image: Image.Image) -> torch.Tensor:
        """Encode a single PIL image → normalized z vector [z_dim]."""
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.backbone(x).squeeze()         # [512]
        z = self.projector(feat)                  # [z_dim]
        z = z / (z.norm() + 1e-8)
        return z.cpu()

    @torch.no_grad()
    def encode_batch(self, images: list[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Encode a list of PIL images → [N, z_dim] normalized."""
        all_zs: list[torch.Tensor] = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensors = torch.stack([
                self.transform(img.convert("RGB")) for img in batch
            ]).to(self.device)
            feats = self.backbone(tensors).squeeze(-1).squeeze(-1)  # [B, 512]
            zs = self.projector(feats)
            zs = zs / (zs.norm(dim=-1, keepdim=True) + 1e-8)
            all_zs.append(zs.cpu())
        return torch.cat(all_zs, dim=0)
