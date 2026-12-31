"""Free predicted-state feedback, without targets, decoding, or graph detaches."""
from numbers import Integral

from torch import Tensor

from .action import ACTION_DIM, validate_action
from .protocols import DynamicsProtocol
from .state import PhraseState
from .transition import apply_local_residual


def rollout(initial_state: PhraseState, actions: Tensor, dynamics: DynamicsProtocol,
            horizon: int) -> tuple[PhraseState, ...]:
    """Return predicted endpoints 1..horizon; the initial state is not included.

    ``actions`` is externally supplied [B,available_steps,8]. Each iteration
    consumes action[:,step] and the previous prediction. Callers own grad mode.
    """
    if not isinstance(initial_state, PhraseState):
        raise TypeError("Rollout requires an initial PhraseState")
    initial_state.validate()
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 0:
        raise ValueError("Rollout horizon must be a nonnegative integer")
    if not isinstance(actions, Tensor) or actions.ndim != 3 or actions.shape[0] != initial_state.batch_size or actions.shape[2] != ACTION_DIM:
        raise ValueError("Rollout actions must have shape [B,available_steps,8]")
    if actions.shape[1] < horizon:
        raise ValueError("Not enough externally supplied actions for the rollout horizon")
    if actions.device != initial_state.device or actions.dtype != initial_state.dtype:
        raise ValueError("Rollout actions must share current state device and dtype")
    predictions = []
    current = initial_state
    for step in range(horizon):
        action = validate_action(actions[:, step], batch_size=current.batch_size,
                                 device=current.device, dtype=current.dtype)
        current = apply_local_residual(current, dynamics(current, action))
        predictions.append(current)
    return tuple(predictions)
