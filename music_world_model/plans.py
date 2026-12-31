from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
            shared_memory=None if self.shared_memory is None else self.shared_memory.to(device),
            plan_confidence=None if self.plan_confidence is None else self.plan_confidence.to(device),
        )

    def detach(self) -> "StructuredPlanState":
        return StructuredPlanState(
            global_plan=self.global_plan.detach(),
            member_plan=self.member_plan.detach(),
            horizon_plan=self.horizon_plan.detach(),
            slow_plan=None if self.slow_plan is None else self.slow_plan.detach(),
            shared_memory=None if self.shared_memory is None else self.shared_memory.detach(),
            plan_confidence=None if self.plan_confidence is None else self.plan_confidence.detach(),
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


def _to_numpy(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def build_global_plan_target(sample: dict) -> np.ndarray:
    base = sample.get("target_aux_phrase_latent", sample["target_phrase_latent"])
    return np.concatenate([_to_numpy(base), _to_numpy(sample["target_phrase_control"])], axis=0)


def build_member_plan_target(sample: dict) -> np.ndarray:
    return np.concatenate(
        [
            _to_numpy(sample["target_member_controls"]),
            _to_numpy(sample["target_member_latents"]),
        ],
        axis=-1,
    )


def build_horizon_plan_target(sample: dict) -> np.ndarray:
    future_latents = sample.get("future_phrase_latents")
    future_controls = sample.get("future_phrase_controls")
    if future_latents is None or future_controls is None:
        future_latents = _to_numpy(sample["target_phrase_latent"])[None, :]
        future_controls = _to_numpy(sample["target_phrase_control"])[None, :]
    return np.concatenate([_to_numpy(future_controls), _to_numpy(future_latents)], axis=-1)


def build_structured_plan_targets(sample: dict) -> dict[str, np.ndarray]:
    target_slow = sample.get("target_aux_phrase_latent", sample["target_phrase_latent"])
    return {
        "target_global_plan": build_global_plan_target(sample),
        "target_member_plan": build_member_plan_target(sample),
        "target_horizon_plan": build_horizon_plan_target(sample),
        "target_slow_plan": _to_numpy(target_slow),
    }


def stack_plan_state(batch: dict[str, torch.Tensor]) -> StructuredPlanState:
    return StructuredPlanState(
        global_plan=batch["target_global_plan"],
        member_plan=batch["target_member_plan"],
        horizon_plan=batch["target_horizon_plan"],
        slow_plan=batch.get("target_slow_plan"),
    )
