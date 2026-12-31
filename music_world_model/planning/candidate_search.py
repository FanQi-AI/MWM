"""Best-of-K receding-horizon action search over one or more worlds."""

from dataclasses import dataclass

import torch

from ..world.action import MWMAction
from .evaluator import GoalEvaluator


@dataclass
class PlanningResult:
    action: MWMAction
    actions: torch.Tensor
    candidates: torch.Tensor
    model_returns: torch.Tensor
    robust_returns: torch.Tensor
    selected_indices: torch.Tensor


@torch.no_grad()
def propose_sequences(world, policy, state, goal, *, candidates=8, horizon=2, use_bhc=False):
    if candidates < 1 or horizon < 1:
        raise ValueError("candidates/horizon must be positive")
    sequences = []
    for index in range(candidates):
        current, sequence = state, []
        for _ in range(horizon):
            if index == 1:
                delta = (goal.target - current.control_history.mean(1)) * goal.mask
                action = MWMAction(policy.support.project(delta))
            else:
                action = policy.sample(current, goal, deterministic=index == 0)
            sequence.append(action.phrase_delta)
            current, _ = world.step(current, action=action, use_bhc=use_bhc)
        sequences.append(torch.stack(sequence))
    return torch.stack(sequences)


@torch.no_grad()
def search(worlds, state, goal, sequences, *, evaluator=None, use_bhc=False, uncertainty_weight=1.0, discount=0.99):
    if not worlds or sequences.ndim != 4 or sequences.shape[-2:] != (state.fast_latent_history.shape[0], 8):
        raise ValueError("Expected candidate sequences [K,H,B,8]")
    if min(sequences.shape[:2]) < 1 or not 0 < discount <= 1 or uncertainty_weight < 0:
        raise ValueError("Invalid planning horizon/discount/uncertainty weight")
    evaluator = evaluator or GoalEvaluator()
    initial = state.control_history.mean(1)
    returns = []
    for world in worlds:
        if world.training:
            raise ValueError("Planning worlds must be in eval mode")
        scores = []
        for sequence in sequences:
            trajectory = world.imagine(state, [MWMAction(value) for value in sequence], use_bhc=use_bhc)
            total = initial.new_zeros(initial.shape[0])
            for step, output in enumerate(trajectory.outputs):
                descriptor = evaluator.descriptor(world, output)
                reward, _ = evaluator.score(descriptor, goal, initial, sequence[step])
                total += discount ** step * reward
            scores.append(total)
        returns.append(torch.stack(scores))
    model_returns = torch.stack(returns)
    robust = model_returns.mean(0) - uncertainty_weight * model_returns.std(0, unbiased=False)
    if not torch.isfinite(robust).all():
        raise FloatingPointError("Nonfinite imagined return")
    selected = robust.argmax(0)
    batch = torch.arange(initial.shape[0], device=selected.device)
    chosen = sequences[selected, :, batch].transpose(0, 1)
    return PlanningResult(MWMAction(chosen[0]), chosen, sequences, model_returns, robust, selected)


@torch.no_grad()
def plan(worlds, policy, state, goal, **kwargs):
    candidates = kwargs.pop("candidates", 8)
    horizon = kwargs.pop("horizon", 2)
    sequences = propose_sequences(worlds[0], policy, state, goal, candidates=candidates,
                                  horizon=horizon, use_bhc=kwargs.get("use_bhc", False))
    return search(worlds, state, goal, sequences, **kwargs)
