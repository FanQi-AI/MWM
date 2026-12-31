"""Pure same-coordinate Local residual addition with exact G/T persistence."""
from .state import PhraseState, LocalResidualPrediction


def apply_local_residual(current: PhraseState, prediction: LocalResidualPrediction) -> PhraseState:
    if not isinstance(current, PhraseState) or not isinstance(prediction, LocalResidualPrediction):
        raise TypeError("Transition requires PhraseState and LocalResidualPrediction")
    current.validate()
    prediction.validate()
    delta = prediction.delta_local
    if delta.shape != current.local_latent.shape or delta.device != current.device or delta.dtype != current.dtype:
        raise ValueError("Local residual must match current state shape, device, and dtype")
    return PhraseState(current.global_latent, current.track_latent, current.local_latent + delta)
