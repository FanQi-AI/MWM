"""Train-split action support with degenerate-axis handling."""

import torch
import torch.nn as nn


def instrument_labels(action, threshold=0.25):
    value = action[..., 2:]
    return torch.where(value <= -threshold, 0, torch.where(value >= threshold, 2, 1)).long()


class ActionSupport(nn.Module):
    def __init__(self, low, high, instrument_allowed):
        super().__init__()
        low = torch.as_tensor(low, dtype=torch.float32)
        high = torch.as_tensor(high, dtype=torch.float32)
        allowed = torch.as_tensor(instrument_allowed, dtype=torch.bool)
        if low.shape != (2,) or high.shape != (2,) or allowed.shape != (6, 3):
            raise ValueError("Support requires [2] low/high and [6,3] categorical support")
        if not torch.isfinite(low).all() or not torch.isfinite(high).all():
            raise ValueError("Support bounds must be finite")
        if (low > high).any() or not allowed.any(-1).all():
            raise ValueError("Invalid action support")
        self.register_buffer("low", low)
        self.register_buffer("high", high)
        self.register_buffer("instrument_allowed", allowed)

    @classmethod
    def fit(cls, actions):
        if actions.ndim != 2 or actions.shape[1] != 8 or len(actions) < 2:
            raise ValueError("At least two training actions [N,8] are required")
        if not torch.isfinite(actions).all():
            raise ValueError("Training actions must be finite")
        quantiles = torch.tensor([0.01, 0.99], device=actions.device, dtype=actions.dtype)
        low, high = torch.quantile(actions[:, :2], quantiles, dim=0)
        labels = instrument_labels(actions)
        allowed = torch.stack([(labels == index).any(0) for index in range(3)], -1)
        allowed[:, 1] = True
        return cls(low, high, allowed)

    def project(self, action):
        continuous = action[..., :2].clamp(self.low, self.high)
        labels = instrument_labels(action)
        allowed = self.instrument_allowed.expand(*labels.shape[:-1], 6, 3)
        valid = allowed.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        labels = torch.where(valid, labels, torch.ones_like(labels))
        return torch.cat([continuous, labels.to(action.dtype) - 1], -1)

    def to_dict(self):
        return {key: getattr(self, key).detach().cpu().tolist()
                for key in ("low", "high", "instrument_allowed")}
