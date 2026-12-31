from typing import Dict

import torch
import torch.nn as nn


class PhraseEncoder(nn.Module):
    def __init__(
        self,
        *,
        segment_latent_dim: int,
        phrase_latent_dim: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        depth: int = 2,
        control_dim: int = 0,
        use_mean_pool: bool = True,
    ):
        super().__init__()
        self.segment_latent_dim = int(segment_latent_dim)
        self.phrase_latent_dim = int(phrase_latent_dim)
        self.d_model = int(d_model)
        self.control_dim = int(control_dim)
        self.use_mean_pool = bool(use_mean_pool)

        self.segment_in = nn.Linear(self.segment_latent_dim, self.d_model)
        self.control_in = nn.Linear(self.control_dim, self.d_model) if self.control_dim > 0 else None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=int(depth))
        self.norm = nn.LayerNorm(self.d_model)
        self.out = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.phrase_latent_dim),
        )

    def forward(self, member_latents: torch.Tensor, member_controls: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        x = self.segment_in(member_latents)
        if self.control_in is not None and member_controls is not None:
            x = x + self.control_in(member_controls)
        h = self.transformer(x)
        last_hidden = self.norm(h[:, -1, :])
        mean_hidden = self.norm(h.mean(dim=1))
        pooled = torch.cat([last_hidden, mean_hidden if self.use_mean_pool else last_hidden], dim=-1)
        phrase_latent = self.out(pooled)
        return {
            "phrase_latent": phrase_latent,
            "last_hidden": last_hidden,
            "mean_hidden": mean_hidden,
        }
