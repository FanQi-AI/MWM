from __future__ import annotations

import torch
import torch.nn as nn


class LatentRecoveryCorrector(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        control_dim: int,
        slow_dim: int,
        *,
        global_latent_dim: int = 32,
        bottleneck_dim: int = 64,
        horizon_bins: int = 16,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.control_dim = int(control_dim)
        self.slow_dim = int(slow_dim)
        self.global_latent_dim = int(global_latent_dim)
        self.local_latent_dim = self.latent_dim - self.global_latent_dim
        if self.local_latent_dim <= 0 or self.local_latent_dim % 3 != 0:
            raise ValueError(
                "Latent recovery corrector expects global + three equal local latent blocks."
            )
        self.num_local_members = 3
        self.local_member_dim = self.local_latent_dim // self.num_local_members
        self.bottleneck_dim = int(bottleneck_dim)
        self.horizon_bins = int(horizon_bins)
        self.global_latent_proj = nn.Linear(self.global_latent_dim, self.bottleneck_dim)
        self.global_delta_proj = nn.Linear(self.global_latent_dim, self.bottleneck_dim)
        self.global_history_proj = nn.Linear(
            self.global_latent_dim, self.bottleneck_dim
        )
        self.global_nominal_proj = nn.Linear(
            self.global_latent_dim, self.bottleneck_dim
        )
        self.slow_proj = nn.Linear(self.slow_dim, self.bottleneck_dim)
        self.control_proj = nn.Linear(self.control_dim, self.bottleneck_dim)
        self.horizon_embed = nn.Embedding(self.horizon_bins, self.bottleneck_dim)
        self.global_fuse = nn.Sequential(
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.local_latent_proj = nn.Linear(self.local_member_dim, self.bottleneck_dim)
        self.local_delta_proj = nn.Linear(self.local_member_dim, self.bottleneck_dim)
        self.local_history_proj = nn.Linear(self.local_member_dim, self.bottleneck_dim)
        self.local_nominal_proj = nn.Linear(self.local_member_dim, self.bottleneck_dim)
        self.local_fuse = nn.Sequential(
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        self.local_out = nn.Linear(self.bottleneck_dim, self.local_member_dim)
        self.global_out = nn.Linear(self.bottleneck_dim, self.global_latent_dim)
        nn.init.zeros_(self.local_out.weight)
        nn.init.zeros_(self.local_out.bias)
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)

    def forward(
        self,
        latent_history: torch.Tensor,
        nominal_latent: torch.Tensor,
        slow_history: torch.Tensor,
        target_control: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        last_latent = latent_history[:, -1, :]
        if latent_history.shape[1] > 1:
            recent_delta = last_latent - latent_history[:, -2, :]
        else:
            recent_delta = torch.zeros_like(last_latent)
        pooled_latent = latent_history.mean(dim=1)
        pooled_slow = slow_history.mean(dim=1)
        horizon = self.horizon_embed(
            torch.full(
                (latent_history.shape[0],),
                int(step) % self.horizon_bins,
                device=latent_history.device,
                dtype=torch.long,
            )
        )
        global_context = self.global_fuse(
            self.global_latent_proj(last_latent[:, : self.global_latent_dim])
            + self.global_delta_proj(recent_delta[:, : self.global_latent_dim])
            + self.global_history_proj(pooled_latent[:, : self.global_latent_dim])
            + self.global_nominal_proj(nominal_latent[:, : self.global_latent_dim])
            + self.slow_proj(pooled_slow)
            + self.control_proj(target_control)
            + horizon
        )
        local_shape = (
            latent_history.shape[0],
            self.num_local_members,
            self.local_member_dim,
        )
        last_local = last_latent[:, self.global_latent_dim :].reshape(local_shape)
        delta_local = recent_delta[:, self.global_latent_dim :].reshape(local_shape)
        pooled_local = pooled_latent[:, self.global_latent_dim :].reshape(local_shape)
        nominal_local = nominal_latent[:, self.global_latent_dim :].reshape(local_shape)
        local_context = self.local_fuse(
            self.local_latent_proj(last_local)
            + self.local_delta_proj(delta_local)
            + self.local_history_proj(pooled_local)
            + self.local_nominal_proj(nominal_local)
            + global_context[:, None, :]
        )
        global_delta = self.global_out(global_context)
        local_delta = self.local_out(local_context).reshape(
            latent_history.shape[0], self.local_latent_dim
        )
        return torch.cat([global_delta, local_delta], dim=-1)
