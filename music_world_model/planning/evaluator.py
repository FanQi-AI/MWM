"""Decoded symbolic reward proxy for goal-conditioned planning."""

from dataclasses import dataclass

import torch


@dataclass
class GoalEvaluator:
    density_scale: float = 1.0
    tempo_scale: float = 0.05
    offtarget_weight: float = 0.25
    action_weight: float = 0.01
    activity_threshold: float = 0.5
    track_fraction_threshold: float = 0.005

    def descriptor(self, world, output):
        probability = world.decode(output).sigmoid()
        onsets = probability[..., 0] >= self.activity_threshold
        activity = onsets | (probability[..., 1] >= self.activity_threshold)
        density = onsets.float().sum((1, 2, 3, 4)) / (onsets.shape[1] * onsets.shape[3])
        instruments = (activity.float().mean((1, 3, 4)) >= self.track_fraction_threshold).to(probability.dtype)
        tempo = output.member_controls[..., 0].mean(1)
        return torch.cat([tempo[:, None], density[:, None], instruments], -1)

    def score(self, descriptor, goal, initial_control, action):
        scale = descriptor.new_tensor([self.tempo_scale, self.density_scale, 1, 1, 1, 1, 1, 1])
        target_error = (((descriptor - goal.target) / scale).abs() * goal.mask).sum(-1) / goal.mask.sum(-1).clamp_min(1)
        off = (((descriptor - initial_control) / scale).abs() * ~goal.mask).sum(-1) / (~goal.mask).sum(-1).clamp_min(1)
        cost = (action / scale).abs().mean(-1)
        reward = -target_error - self.offtarget_weight * off - self.action_weight * cost
        return reward, {"target_error": target_error, "offtarget_error": off, "action_cost": cost,
                        "descriptor": descriptor}
