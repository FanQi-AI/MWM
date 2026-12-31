from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass
class StructuredPlanState:
    global_plan: torch.Tensor
    member_plan: torch.Tensor
    horizon_plan: torch.Tensor
    slow_plan: torch.Tensor | None = None
    shared_memory: torch.Tensor | None = None
    plan_confidence: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "StructuredPlanState":
        return StructuredPlanState(
            global_plan=self.global_plan.to(device),
            member_plan=self.member_plan.to(device),
            horizon_plan=self.horizon_plan.to(device),
            slow_plan=None if self.slow_plan is None else self.slow_plan.to(device),
            shared_memory=(
                None if self.shared_memory is None else self.shared_memory.to(device)
            ),
            plan_confidence=(
                None
                if self.plan_confidence is None
                else self.plan_confidence.to(device)
            ),
        )

    def detach(self) -> "StructuredPlanState":
        return StructuredPlanState(
            global_plan=self.global_plan.detach(),
            member_plan=self.member_plan.detach(),
            horizon_plan=self.horizon_plan.detach(),
            slow_plan=None if self.slow_plan is None else self.slow_plan.detach(),
            shared_memory=(
                None if self.shared_memory is None else self.shared_memory.detach()
            ),
            plan_confidence=(
                None if self.plan_confidence is None else self.plan_confidence.detach()
            ),
        )

    def as_dict(self) -> dict[str, torch.Tensor | None]:
        return {
            "global_plan": self.global_plan,
            "member_plan": self.member_plan,
            "horizon_plan": self.horizon_plan,
            "slow_plan": self.slow_plan,
            "shared_memory": self.shared_memory,
            "plan_confidence": self.plan_confidence,
        }
