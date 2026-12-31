"""Bounded phrase actions used by the local planning and actor APIs."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MWMAction:
    """Unnormalized ``[B, 8]`` phrase delta.

    The first two coordinates are tempo and density deltas.  The remaining
    six coordinates are {-1, 0, +1} instrument remove/hold/add commands.
    """

    phrase_delta: torch.Tensor

    def __post_init__(self):
        value = self.phrase_delta
        if value.ndim != 2 or value.shape[-1] != 8 or not value.is_floating_point():
            raise ValueError("MWMAction requires floating point [B,8]")
        if not torch.isfinite(value).all():
            raise ValueError("MWMAction must be finite")
        if (value[:, 2:].abs() > 1).any():
            raise ValueError("Instrument deltas must be within [-1,1]")

    def to(self, device):
        return MWMAction(self.phrase_delta.to(device))
