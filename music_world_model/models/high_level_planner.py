from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..plans import StructuredPlanState


class HighLevelPlanner(nn.Module):
    def __init__(
        self,
        *,
        phrase_latent_dim: int,
        control_dim: int,
        global_plan_dim: int,
        member_plan_dim: int,
        horizon_plan_dim: int,
        slow_plan_dim: int,
        num_members: int,
        horizon: int,
        context_member_dim: int = 0,
        d_model: int = 128,
        n_heads: int = 4,
        depth: int = 2,
        dropout: float = 0.0,
        dependent_heads: bool = False,
        dependent_head_scale: float = 1.0,
        global_slow_mlp_heads: bool = False,
        action_dim: int = 8,
    ):
        super().__init__()
        self.phrase_latent_dim = int(phrase_latent_dim)
        self.control_dim = int(control_dim)
        self.global_plan_dim = int(global_plan_dim)
        self.member_plan_dim = int(member_plan_dim)
        self.horizon_plan_dim = int(horizon_plan_dim)
        self.slow_plan_dim = int(slow_plan_dim)
        self.num_members = int(num_members)
        self.horizon = int(horizon)
        self.context_member_dim = int(context_member_dim)
        self.d_model = int(d_model)
        self.dependent_heads = bool(dependent_heads)
        self.dependent_head_scale = float(dependent_head_scale)
        self.global_slow_mlp_heads = bool(global_slow_mlp_heads)
        self.action_dim = int(action_dim)

        self.phrase_in = nn.Linear(self.phrase_latent_dim, self.d_model)
        self.control_in = nn.Linear(self.control_dim, self.d_model) if self.control_dim > 0 else None
        self.context_member_in = nn.Linear(self.context_member_dim, self.d_model) if self.context_member_dim > 0 else None
        self.action_in = nn.Linear(self.action_dim, self.d_model)
        nn.init.normal_(self.action_in.weight, std=1e-3)
        nn.init.zeros_(self.action_in.bias)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=self.d_model * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=int(depth))
        self.norm = nn.LayerNorm(self.d_model)
        if self.global_slow_mlp_heads:
            self.global_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.global_plan_dim),
            )
            self.slow_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.slow_plan_dim),
            )
        else:
            self.global_head = nn.Linear(self.d_model, self.global_plan_dim)
            self.slow_head = nn.Linear(self.d_model, self.slow_plan_dim)
        if self.dependent_heads:
            self.shared_plan = nn.Sequential(
                nn.Linear(self.d_model + self.global_plan_dim + self.slow_plan_dim, self.d_model),
                nn.GELU(),
                nn.LayerNorm(self.d_model),
            )
            self.slow_to_member = nn.Linear(self.slow_plan_dim, self.d_model)
            self.slow_to_horizon = nn.Linear(self.slow_plan_dim, self.d_model)
            self.global_to_member = nn.Linear(self.global_plan_dim, self.d_model)
            self.global_to_horizon = nn.Linear(self.global_plan_dim, self.d_model)
        else:
            self.shared_plan = None
            self.slow_to_member = None
            self.slow_to_horizon = None
            self.global_to_member = None
            self.global_to_horizon = None
        self.member_queries = nn.Parameter(torch.randn(self.num_members, self.d_model) * 0.02)
        self.horizon_queries = nn.Parameter(torch.randn(self.horizon, self.d_model) * 0.02)
        self.member_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.member_plan_dim),
        )
        self.horizon_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.horizon_plan_dim),
        )

    def forward(
        self,
        context_phrase_latents: torch.Tensor,
        context_phrase_controls: torch.Tensor,
        context_member_summary: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        *,
        observation_tokens: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor | StructuredPlanState]:
        x = self.phrase_in(context_phrase_latents)
        if self.control_in is not None:
            x = x + self.control_in(context_phrase_controls)
        if self.context_member_in is not None and context_member_summary is not None:
            x = x + self.context_member_in(context_member_summary)
        if observation_tokens is not None:
            if (observation_tokens.ndim != 3 or observation_tokens.shape[0] != x.shape[0]
                    or observation_tokens.shape[-1] != self.d_model or not observation_tokens.shape[1]):
                raise ValueError('Current musical-state tokens must be [B,T,d_model]')
            x = torch.cat([x, observation_tokens],dim=1)
        if action is not None:
            # Append an explicit action token so the high-level transition is
            # conditioned on the external phrase action.
            action_token = self.action_in(action.to(x.dtype)).unsqueeze(1)
            x = torch.cat([x, action_token], dim=1)
        steps = x.shape[1]
        mask = torch.triu(torch.ones((steps, steps), device=x.device, dtype=torch.bool), diagonal=1)
        hidden_seq = self.transformer(x, mask=mask)
        hidden = self.norm(hidden_seq[:, -1, :])
        global_plan = self.global_head(hidden)
        slow_plan = self.slow_head(hidden)
        if self.dependent_heads:
            shared_hidden = self.shared_plan(torch.cat([hidden, global_plan, slow_plan], dim=-1))
            dep_scale = self.dependent_head_scale
            member_hidden = (
                hidden[:, None, :]
                + self.member_queries[None, :, :]
                + dep_scale * (
                    shared_hidden[:, None, :]
                    + self.slow_to_member(slow_plan)[:, None, :]
                    + self.global_to_member(global_plan)[:, None, :]
                )
            )
            horizon_hidden = (
                hidden[:, None, :]
                + self.horizon_queries[None, :, :]
                + dep_scale * (
                    shared_hidden[:, None, :]
                    + self.slow_to_horizon(slow_plan)[:, None, :]
                    + self.global_to_horizon(global_plan)[:, None, :]
                )
            )
        else:
            shared_hidden = hidden
            member_hidden = hidden[:, None, :] + self.member_queries[None, :, :]
            horizon_hidden = hidden[:, None, :] + self.horizon_queries[None, :, :]
        member_plan = self.member_head(member_hidden)
        horizon_plan = self.horizon_head(horizon_hidden)
        plan = StructuredPlanState(
            global_plan=global_plan,
            member_plan=member_plan,
            horizon_plan=horizon_plan,
            slow_plan=slow_plan,
            shared_memory=shared_hidden,
        )
        return {
            "plan": plan,
            "global_plan": global_plan,
            "member_plan": member_plan,
            "horizon_plan": horizon_plan,
            "slow_plan": slow_plan,
            "hidden_state": hidden,
            "shared_memory": shared_hidden,
        }
