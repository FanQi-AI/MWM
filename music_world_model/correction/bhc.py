import torch
import torch.nn as nn


class BoundaryHistoryCorrection(nn.Module):
    """Original full BHC: pre-adapter anchoring and residual propagation."""

    def __init__(
        self,
        alpha=(0.4, 0.7, 0.575, 0.35),
        beta=(1.0, 0.75, 0.5, 0.25),
        gain=0.75,
        decay=0.75,
    ):
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha))
        self.register_buffer("beta", torch.tensor(beta))
        self.gain, self.decay = gain, decay

    def forward(self, raw, history, memory=None):
        if raw.shape[1] != len(self.alpha):
            raise ValueError("BHC requires one four-segment phrase")
        start = history[:, -1:, :]
        anchored = start + self.alpha[None, :, None] * (raw - start)
        local = anchored[:, -1, :] - raw[:, -1, :]
        corrected = (
            anchored
            if memory is None
            else anchored + self.gain * self.beta[None, :, None] * memory[:, None, :]
        )
        memory = (
            local if memory is None else self.decay * memory + (1 - self.decay) * local
        )
        return corrected, memory
