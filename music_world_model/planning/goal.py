"""Absolute structured goals in the eight observation-control coordinates."""

from dataclasses import dataclass

import torch

from ..representations.schema import CANONICAL_TRACKS


@dataclass(frozen=True)
class StructuredGoal:
    target: torch.Tensor
    mask: torch.Tensor

    def __post_init__(self):
        if self.target.ndim != 2 or self.target.shape[-1] != 8 or self.mask.shape != self.target.shape:
            raise ValueError("Goal target and mask must be [B,8]")
        if self.mask.dtype != torch.bool or self.mask.device != self.target.device:
            raise ValueError("Goal mask must be boolean and share target device")
        if not torch.isfinite(self.target).all():
            raise ValueError("Goal targets must be finite")
        if (self.target[:, :2] < 0).any() or ((self.target[:, 2:] < 0) | (self.target[:, 2:] > 1)).any():
            raise ValueError("Tempo/density must be nonnegative and instruments within [0,1]")

    def to(self, device):
        return StructuredGoal(self.target.to(device), self.mask.to(device))

    @classmethod
    def from_delta(cls, state, delta, mask=None):
        current = state.control_history.mean(1)
        if delta.shape != current.shape:
            raise ValueError("Goal delta must be [B,8]")
        target = current + delta
        target = torch.cat([target[:, :2].clamp_min(0), target[:, 2:].clamp(0, 1)], -1)
        if mask is None:
            mask = delta.abs() > 1e-6
        return cls(target, mask)

    def features(self, state):
        current = state.control_history.mean(1)
        return torch.cat([(self.target - current) * self.mask, self.mask.to(current.dtype)], -1)


def goal_from_spec(state, spec):
    if not isinstance(spec, dict) or set(spec) - {"tempo_delta_bpm", "density_delta", "instruments"}:
        raise ValueError("Goal supports tempo_delta_bpm, density_delta, instruments")
    delta = torch.zeros_like(state.control_history[:, 0])
    mask = torch.zeros_like(delta, dtype=torch.bool)
    if "tempo_delta_bpm" in spec:
        delta[:, 0] = float(spec["tempo_delta_bpm"]) / 240.0
        mask[:, 0] = True
    if "density_delta" in spec:
        delta[:, 1] = float(spec["density_delta"])
        mask[:, 1] = True
    instruments = spec.get("instruments", {})
    if not isinstance(instruments, dict) or set(instruments) - set(CANONICAL_TRACKS):
        raise ValueError(f"instruments must map names from {CANONICAL_TRACKS}")
    for name, command in instruments.items():
        if command not in ("add", "hold", "remove"):
            raise ValueError("Instrument commands must be add, hold, or remove")
        index = CANONICAL_TRACKS.index(name) + 2
        delta[:, index] = {"add": 1.0, "hold": 0.0, "remove": -1.0}[command]
        mask[:, index] = True
    if not mask.any():
        raise ValueError("Specify at least one goal")
    return StructuredGoal.from_delta(state, delta, mask)
