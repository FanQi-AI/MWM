from __future__ import annotations
from dataclasses import dataclass, fields
import torch
from ..plans import StructuredPlanState


@dataclass
class MWMState:
    fast_latent_history: torch.Tensor
    control_history: torch.Tensor
    pre_adapter_slow_history: torch.Tensor
    adapted_slow_history: torch.Tensor
    planner_latent_history: torch.Tensor
    planner_control_history: torch.Tensor
    planner_member_history: torch.Tensor
    bhc_memory: torch.Tensor | None = None
    current_plan: StructuredPlanState | None = None

    def _map(self, method, *args):
        return MWMState(
            **{
                f.name: (
                    getattr(getattr(self, f.name), method)(*args)
                    if getattr(self, f.name) is not None
                    else None
                )
                for f in fields(self)
            }
        )

    def to(self, device):
        return self._map("to", device)

    def detach(self):
        return self._map("detach")

    def validate(self):
        z = self.fast_latent_history
        if z.ndim != 3 or z.shape[1] == 0:
            raise ValueError("fast_latent_history must be nonempty [B,L,Z]")
        for name in (
            "control_history",
            "pre_adapter_slow_history",
            "adapted_slow_history",
        ):
            value = getattr(self, name)
            if value.ndim != 3 or value.shape[:2] != z.shape[:2]:
                raise ValueError(f"{name} must share fast batch and history dimensions")
        p = self.planner_latent_history
        if p.ndim != 3 or p.shape[0] != z.shape[0] or p.shape[1] == 0:
            raise ValueError("planner_latent_history must be nonempty [B,Lp,P]")
        if self.planner_control_history.shape != (*p.shape[:2], 9):
            raise ValueError("planner_control_history must be [B,Lp,9]")
        if self.planner_member_history.shape != (*p.shape[:2], 4, 8):
            raise ValueError("planner_member_history must be [B,Lp,4,8]")
        if self.control_history.shape[-1] != 8:
            raise ValueError("control_history must have eight controls")
        if self.pre_adapter_slow_history.shape != self.adapted_slow_history.shape:
            raise ValueError("Both slow histories must have the same shape")
        if self.bhc_memory is not None and self.bhc_memory.shape != (
            z.shape[0],
            self.pre_adapter_slow_history.shape[-1],
        ):
            raise ValueError("bhc_memory must be [B,S]")
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor) and (
                value.device != z.device or value.dtype != z.dtype
            ):
                raise ValueError(f"{f.name} must share fast history device and dtype")
        return self
