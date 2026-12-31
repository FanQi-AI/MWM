"""Goal-conditioned value baseline for imagined actor-critic updates."""

import torch
import torch.nn as nn


class ValueModel(nn.Module):
    def __init__(self, latent_dim=10496, slow_dim=512, planner_dim=512, hidden_dim=128):
        super().__init__()
        self.config = dict(latent_dim=latent_dim, slow_dim=slow_dim, planner_dim=planner_dim, hidden_dim=hidden_dim)
        size = latent_dim + slow_dim + planner_dim + 8 + 16
        self.net = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, state, goal):
        features = torch.cat([state.fast_latent_history.mean(1), state.adapted_slow_history.mean(1),
                               state.planner_latent_history.mean(1), state.control_history.mean(1),
                               goal.features(state)], -1)
        return self.net(features).squeeze(-1)
