from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


CONTROL_NAMES = (
    "tempo",
    "density",
    "melody",
    "bass",
    "chords",
    "drums",
    "accompaniment",
    "other",
)
INSTRUMENT_NAMES = CONTROL_NAMES[2:]


@dataclass(frozen=True)
class ActionConfig:
    density_min: float = 0.0
    density_max: float = 16.5
    density_delta_min: float = -1.0
    density_delta_max: float = 1.0
    active_threshold: float = 0.5


def _as_control_array(control) -> np.ndarray:
    array = np.asarray(control, dtype=np.float32)
    if array.shape[-1] != len(CONTROL_NAMES):
        raise ValueError(
            f"Expected the final control dimension to have size {len(CONTROL_NAMES)}, got {array.shape}."
        )
    return array


def _instrument_index(name: str) -> int:
    if name not in INSTRUMENT_NAMES:
        raise ValueError(f"Unsupported instrument '{name}'. Expected one of {INSTRUMENT_NAMES}.")
    return CONTROL_NAMES.index(name)


def compile_action(current_control, action: Mapping[str, object] | None, config: ActionConfig | None = None):
    """Compile a phrase-level external action into the next control state.

    The input control is an observation-derived descriptor. The returned
    control is a commanded state and is not copied from a future target.
    """
    config = config or ActionConfig()
    current = _as_control_array(current_control).copy()
    if action is None:
        action = {"type": "hold"}
    action_type = str(action.get("type", "hold"))
    if action_type == "hold":
        return current
    if action_type == "density_delta":
        if "delta" not in action:
            raise ValueError("density_delta action requires a 'delta' field.")
        delta = float(action["delta"])
        if not config.density_delta_min <= delta <= config.density_delta_max:
            raise ValueError(
                f"density delta {delta} is outside [{config.density_delta_min}, {config.density_delta_max}]."
            )
        current[..., 1] = np.clip(current[..., 1] + delta, config.density_min, config.density_max)
        return current
    if action_type in {"instrument_add", "instrument_remove"}:
        instrument = str(action.get("instrument", ""))
        index = _instrument_index(instrument)
        current[..., index] = 1.0 if action_type == "instrument_add" else 0.0
        return current
    raise ValueError(
        f"Unsupported action type '{action_type}'. Expected hold, density_delta, instrument_add, or instrument_remove."
    )


def normalize_action(action, mean, std, *, std_floor: float = 0.05) -> np.ndarray:
    value = _as_control_array(action)
    mean = _as_control_array(mean)
    std = np.maximum(_as_control_array(std), float(std_floor))
    return (value - mean) / std


def denormalize_action(action, mean, std, *, std_floor: float = 0.05) -> np.ndarray:
    value = _as_control_array(action)
    mean = _as_control_array(mean)
    std = np.maximum(_as_control_array(std), float(std_floor))
    return value * std + mean


def action_delta(current_control, commanded_control) -> np.ndarray:
    current = _as_control_array(current_control)
    commanded = _as_control_array(commanded_control)
    if current.shape != commanded.shape:
        raise ValueError(f"Control shape mismatch: {current.shape} vs {commanded.shape}.")
    return commanded - current


def action_mask(delta, *, density_threshold: float = 0.05, instrument_threshold: float = 0.25):
    delta = _as_control_array(delta)
    mask = np.zeros(delta.shape, dtype=bool)
    mask[..., 1] = np.abs(delta[..., 1]) >= density_threshold
    mask[..., 2:] = np.abs(delta[..., 2:]) >= instrument_threshold
    return mask


def serialize_action(action: Mapping[str, object] | None) -> dict[str, object]:
    if action is None:
        return {"type": "hold"}
    return {str(key): value for key, value in action.items()}
