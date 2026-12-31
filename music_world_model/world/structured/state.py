"""Structured phrase tensors; no model, normalization, or target ownership."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


SEGMENTS = 4
GLOBAL_DIM = 512
TRACKS = 6
TRACK_DIM = 128
LOCAL_TOKENS = 8
LOCAL_DIM = 192
LOCAL_START = GLOBAL_DIM + TRACKS * TRACK_DIM
LATENT_DIM = LOCAL_START + TRACKS * LOCAL_TOKENS * LOCAL_DIM


def _floating_tensor(value: Tensor, shape: tuple[int, ...], name: str) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if value.ndim != len(shape) + 1 or tuple(value.shape[1:]) != shape or value.shape[0] < 1:
        raise ValueError(f"{name} must have shape [B,{','.join(map(str, shape))}] with B >= 1")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")


@dataclass(frozen=True)
class PhraseState:
    """One current phrase, in caller-defined raw or standardized coordinates.

    Branches share batch, device, and dtype. Tensor values are never copied or
    detached implicitly. Flat conversion is an explicit boundary operation.
    """

    global_latent: Tensor
    track_latent: Tensor
    local_latent: Tensor

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> PhraseState:
        _floating_tensor(self.global_latent, (SEGMENTS, 1, GLOBAL_DIM), "global_latent")
        _floating_tensor(self.track_latent, (SEGMENTS, TRACKS, TRACK_DIM), "track_latent")
        _floating_tensor(self.local_latent, (SEGMENTS, TRACKS, LOCAL_TOKENS, LOCAL_DIM), "local_latent")
        reference = self.global_latent
        for name in ("track_latent", "local_latent"):
            value = getattr(self, name)
            if len(value) != len(reference) or value.device != reference.device or value.dtype != reference.dtype:
                raise ValueError("PhraseState branches must share batch size, device, and dtype")
        return self

    @property
    def batch_size(self) -> int:
        return len(self.global_latent)

    @property
    def device(self) -> torch.device:
        return self.global_latent.device

    @property
    def dtype(self) -> torch.dtype:
        return self.global_latent.dtype

    def flatten_for_metrics(self) -> Tensor:
        """Return [B,4,10496] ordered Global, Track, then track-major Local."""
        self.validate()
        return torch.cat((self.global_latent.squeeze(-2), self.track_latent.flatten(-2),
                          self.local_latent.flatten(-3)), dim=-1)

    @classmethod
    def from_flat(cls, flat: Tensor) -> PhraseState:
        """Explicit serialization/codec boundary; preserve views and autograd."""
        _floating_tensor(flat, (SEGMENTS, LATENT_DIM), "flat phrase")
        batch = len(flat)
        return cls(flat[..., :GLOBAL_DIM].unsqueeze(-2),
                   flat[..., GLOBAL_DIM:LOCAL_START].reshape(batch, SEGMENTS, TRACKS, TRACK_DIM),
                   flat[..., LOCAL_START:].reshape(batch, SEGMENTS, TRACKS, LOCAL_TOKENS, LOCAL_DIM))

    def to(self, *args, **kwargs) -> PhraseState:
        return type(self)(self.global_latent.to(*args, **kwargs), self.track_latent.to(*args, **kwargs),
                          self.local_latent.to(*args, **kwargs))


@dataclass(frozen=True)
class LocalResidualPrediction:
    """Local increment in the same coordinate system as its input state."""

    delta_local: Tensor

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> LocalResidualPrediction:
        _floating_tensor(self.delta_local, (SEGMENTS, TRACKS, LOCAL_TOKENS, LOCAL_DIM), "delta_local")
        return self


def from_flat(flat: Tensor) -> PhraseState:
    """Module-level spelling of the explicit PhraseState boundary helper."""
    return PhraseState.from_flat(flat)
