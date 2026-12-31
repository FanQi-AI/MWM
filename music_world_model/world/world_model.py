from dataclasses import dataclass
import torch
from ..plans import StructuredPlanState


def append_history(history, values):
    return torch.cat([history, values], dim=1)[:, -history.shape[1] :]


def phrase_controls(controls):
    mean = controls.mean(1)
    return torch.cat(
        [mean[:, :2], controls[:, :, 1].std(1, unbiased=False)[:, None], mean[:, 2:]],
        -1,
    )


@dataclass
class TransitionOutput:
    pred_latents: torch.Tensor
    planner_output: StructuredPlanState
    member_controls: torch.Tensor
    raw_slow: torch.Tensor
    corrected_slow: torch.Tensor | None
    adapted_slow: torch.Tensor
    decoder_logits: torch.Tensor | None = None


@dataclass
class ImaginedTrajectory:
    """States and transition outputs produced by action imagination."""

    states: list
    outputs: list
