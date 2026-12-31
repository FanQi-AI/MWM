import torch
from ..plans import StructuredPlanState
from .world_model import phrase_controls


def teacher_plan(batch, index, slow_dim=32):
    z = batch["future_latents"][:, index : index + 4]
    u = batch["future_controls"][:, index : index + 4]
    b, h = z.shape[:2]
    slow = z[..., :slow_dim].mean(2)
    ctl = phrase_controls(u.flatten(0, 1)).reshape(b, h, 9)
    return StructuredPlanState(
        torch.cat([slow[:, 0], ctl[:, 0]], -1),
        torch.cat([u[:, 0], z[:, 0]], -1),
        torch.cat([ctl, slow], -1),
        slow[:, 0],
    )
