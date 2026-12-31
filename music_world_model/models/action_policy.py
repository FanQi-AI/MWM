"""Bounded Gaussian/categorical policies for local E4 action selection."""

import copy

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal, kl_divergence

from ..world.action import MWMAction
from ..planning.support import ActionSupport, instrument_labels


class ActionPolicy(nn.Module):
    def __init__(
        self,
        latent_dim,
        slow_dim,
        planner_dim,
        support,
        hidden_dim=128,
        *,
        goal_conditioned=True,
    ):
        super().__init__()
        self.config = dict(
            latent_dim=int(latent_dim),
            slow_dim=int(slow_dim),
            planner_dim=int(planner_dim),
            hidden_dim=int(hidden_dim),
            goal_conditioned=bool(goal_conditioned),
        )
        self.support = copy.deepcopy(support)
        self.goal_conditioned = bool(goal_conditioned)
        size = (
            latent_dim
            + slow_dim
            + planner_dim
            + 8
            + (16 if self.goal_conditioned else 0)
        )
        self.network = nn.Sequential(
            nn.LayerNorm(size),
            nn.Linear(size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.continuous = nn.Linear(hidden_dim, 4)
        self.instruments = nn.Linear(hidden_dim, 18)

    def distributions(self, state, goal=None):
        parts = [
            state.fast_latent_history.mean(1),
            state.adapted_slow_history.mean(1),
            state.planner_latent_history.mean(1),
            state.control_history.mean(1),
        ]
        if self.goal_conditioned:
            if goal is None:
                raise ValueError("Goal-conditioned policy requires StructuredGoal")
            parts.append(goal.features(state))
        hidden = self.network(torch.cat(parts, -1))
        mean, log_std = self.continuous(hidden).chunk(2, -1)
        normal = Normal(mean, log_std.clamp(-5, 1).exp())
        logits = self.instruments(hidden).reshape(-1, 6, 3)
        categorical = Categorical(
            logits=logits.masked_fill(~self.support.instrument_allowed, -torch.inf)
        )
        return normal, categorical

    def sample(self, state, goal=None, *, deterministic=False):
        normal, categorical = self.distributions(state, goal)
        base = normal.mean if deterministic else normal.rsample()
        mid = (self.support.low + self.support.high) / 2
        half = (self.support.high - self.support.low) / 2
        continuous = mid + half * base.tanh()
        labels = (
            categorical.logits.argmax(-1) if deterministic else categorical.sample()
        )
        return MWMAction(torch.cat([continuous, labels.to(continuous.dtype) - 1], -1))

    def log_prob(self, state, goal, action):
        value = action.phrase_delta if isinstance(action, MWMAction) else action
        normal, categorical = self.distributions(state, goal)
        half = (self.support.high - self.support.low) / 2
        mid = (self.support.high + self.support.low) / 2
        active = half > 1e-8
        y = ((value[:, :2] - mid) / half.clamp_min(1e-8)).clamp(-1 + 1e-5, 1 - 1e-5)
        latent = torch.atanh(y)
        log_density = normal.log_prob(latent) - torch.log(
            half.clamp_min(1e-8) * (1 - y.square()) + 1e-12
        )
        continuous = torch.where(
            active, log_density, torch.zeros_like(log_density)
        ).sum(-1)
        result = continuous + categorical.log_prob(instrument_labels(value)).sum(-1)
        valid = (
            (value[:, :2] >= self.support.low) & (value[:, :2] <= self.support.high)
        ).all(-1)
        valid &= ((value[:, 2:] == -1) | (value[:, 2:] == 0) | (value[:, 2:] == 1)).all(
            -1
        )
        return result.masked_fill(~valid, -torch.inf)

    def behavior_kl(self, state, goal, behavior):
        p_cont, p_cat = self.distributions(state, goal)
        q_cont, q_cat = behavior.distributions(state)
        for key in ("low", "high", "instrument_allowed"):
            if not torch.equal(
                getattr(self.support, key), getattr(behavior.support, key)
            ):
                raise ValueError("KL requires identical policy and behavior support")
        active = (self.support.high - self.support.low) > 2e-8
        # Identical masked support can contain -inf logits on both sides.
        # Replace them before subtraction so 0 * (-inf - -inf) cannot
        # contaminate the backward pass even for hold-only instruments.
        allowed = self.support.instrument_allowed
        p_log = p_cat.logits.masked_fill(~allowed, 0)
        q_log = q_cat.logits.masked_fill(~allowed, 0)
        categorical = (p_cat.probs * (p_log - q_log)).sum((-1, -2))
        return (kl_divergence(p_cont, q_cont) * active).sum(-1) + categorical


class BehaviorPolicy(ActionPolicy):
    def __init__(self, latent_dim, slow_dim, planner_dim, support, hidden_dim=128):
        super().__init__(
            latent_dim,
            slow_dim,
            planner_dim,
            support,
            hidden_dim,
            goal_conditioned=False,
        )
