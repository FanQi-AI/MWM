"""Validation for the unchanged externally supplied action8 tensor."""
from __future__ import annotations

from torch import Tensor


ACTION_DIM = 8


def validate_action(action: Tensor, *, batch_size=None, device=None, dtype=None) -> Tensor:
    """Validate an action without interpreting, normalizing, copying, or detaching."""
    if not isinstance(action, Tensor):
        raise TypeError("External action must be a Tensor")
    if action.ndim != 2 or action.shape[1] != ACTION_DIM or action.shape[0] < 1:
        raise ValueError("External action must have shape [B,8] with B >= 1")
    if not action.is_floating_point():
        raise TypeError("External action must use a floating-point dtype")
    if batch_size is not None and len(action) != batch_size:
        raise ValueError("External action batch size must match the current state")
    if device is not None and action.device != device:
        raise ValueError("External action device must match the current state")
    if dtype is not None and action.dtype != dtype:
        raise ValueError("External action dtype must match the current state")
    return action
