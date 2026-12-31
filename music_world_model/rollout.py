from dataclasses import dataclass
import torch
from .plans import StructuredPlanState


@dataclass
class RolloutOutput:
    """Executor values before/after the future-slow adapter."""

    pred_latents: torch.Tensor
    raw_slow: torch.Tensor | None
    pre_adapter_slow: torch.Tensor | None
    adapted_slow: torch.Tensor | None
    controls: torch.Tensor
    planner_output: StructuredPlanState
    recovery_diagnostics: dict | None = None
