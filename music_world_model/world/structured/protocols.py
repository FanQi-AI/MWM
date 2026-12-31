"""The minimal callable dynamics contract shared by state transition clients."""
from typing import Protocol, runtime_checkable

from torch import Tensor

from .state import PhraseState, LocalResidualPrediction


@runtime_checkable
class DynamicsProtocol(Protocol):
    def __call__(self, state: PhraseState, action: Tensor) -> LocalResidualPrediction:
        """Return a Local increment in the same units as the current state."""
        ...
