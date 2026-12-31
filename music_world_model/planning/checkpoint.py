"""Portable policy checkpoint helpers."""

import torch

from ..models.action_policy import ActionPolicy, BehaviorPolicy
from .support import ActionSupport


def save_policy(path, policy, behavior, *, value_model=None, extra=None):
    def cpu_state(module):
        return {key: value.detach().cpu() for key, value in module.state_dict().items()}

    torch.save(
        {
            "format": "mwm-e4-policy-v1",
            "artifact_scope": "metric_tuning",
            "config": policy.config,
            "support": policy.support.to_dict(),
            "policy": cpu_state(policy),
            "behavior": cpu_state(behavior),
            "value_config": None if value_model is None else value_model.config,
            "value": None if value_model is None else cpu_state(value_model),
            "extra": extra or {},
        },
        path,
    )


def load_policy(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") != "mwm-e4-policy-v1":
        raise ValueError("Expected mwm-e4-policy-v1 checkpoint")
    support = ActionSupport(**saved["support"])
    config = saved["config"]
    policy = ActionPolicy(**config, support=support)
    behavior = BehaviorPolicy(
        **{key: value for key, value in config.items() if key != "goal_conditioned"},
        support=support,
    )
    policy.load_state_dict(saved["policy"], strict=True)
    behavior.load_state_dict(saved["behavior"], strict=True)
    return policy.to(device), behavior.to(device), saved
