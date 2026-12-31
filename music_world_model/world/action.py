from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class MWMAction:
    """Unnormalized [B,8] phrase delta (tempo, density, six instruments).

    Instrument commands are -1/0/+1; observational training labels may be
    fractional differences of phrase-averaged instrument activity.
    """
    phrase_delta: torch.Tensor

    def __post_init__(self):
        x = self.phrase_delta
        if x.ndim != 2 or x.shape[-1] != 8 or not x.is_floating_point():
            raise ValueError('MWMAction requires floating point [B,8]')
        if not torch.isfinite(x).all():
            raise ValueError('MWMAction must be finite')
        if (x[:, 2:].abs() > 1).any():
            raise ValueError('Instrument deltas must be within [-1,1]')

    def to(self, device):
        return MWMAction(self.phrase_delta.to(device))
