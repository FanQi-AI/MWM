"""Behavior-regularized imagination and actor-critic losses."""

import torch

from ..planning.candidate_search import plan
from ..planning.evaluator import GoalEvaluator
from ..world.action import MWMAction


def _frozen(worlds, behavior):
    if any(
        parameter.requires_grad for world in worlds for parameter in world.parameters()
    ):
        raise ValueError("World models must be frozen before imagination learning")
    if any(parameter.requires_grad for parameter in behavior.parameters()):
        raise ValueError("Behavior policy must be frozen before imagination learning")


def imagination_loss(
    worlds,
    policy,
    behavior,
    state,
    goal,
    *,
    candidates=8,
    horizon=2,
    beta=0.1,
    use_bhc=False,
):
    _frozen(worlds, behavior)
    result = plan(
        worlds,
        policy,
        state,
        goal,
        candidates=candidates,
        horizon=horizon,
        use_bhc=use_bhc,
    )
    nll = -policy.log_prob(state, goal, result.action).mean()
    kl = policy.behavior_kl(state, goal, behavior).mean()
    return nll + beta * kl, {"nll": nll, "behavior_kl": kl}, result


def actor_value_loss(
    world,
    policy,
    behavior,
    value_model,
    state,
    goal,
    *,
    horizon=2,
    discount=0.99,
    beta=0.1,
    value_weight=0.5,
    use_bhc=False,
    evaluator=None,
):
    """Score-function actor-critic update using decoded proxy rewards."""
    if horizon < 1 or not 0 < discount <= 1 or beta < 0 or value_weight < 0:
        raise ValueError("Invalid actor/value hyperparameters")
    _frozen([world], behavior)
    evaluator = evaluator or GoalEvaluator()
    initial = state.control_history.mean(1)
    log_probs, baselines, rewards, regularizers = [], [], [], []
    for _ in range(horizon):
        # REINFORCE treats the sampled action as fixed when differentiating
        # log p(a|s,g). Backpropagating through rsample would cancel the score
        # term for the Gaussian mean and bias the actor update.
        action = MWMAction(policy.sample(state, goal).phrase_delta.detach())
        log_probs.append(policy.log_prob(state, goal, action))
        baselines.append(value_model(state, goal))
        regularizers.append(policy.behavior_kl(state, goal, behavior))
        with torch.no_grad():
            state, output = world.step(state, action=action, use_bhc=use_bhc)
            descriptor = evaluator.descriptor(world, output)
            reward, _ = evaluator.score(descriptor, goal, initial, action.phrase_delta)
            rewards.append(reward)
    returns, running = [], torch.zeros_like(rewards[0])
    for reward in reversed(rewards):
        running = reward + discount * running
        returns.append(running)
    returns = torch.stack(list(reversed(returns)))
    values = torch.stack(baselines)
    actor = -(torch.stack(log_probs) * (returns - values.detach())).mean()
    critic = (values - returns).square().mean()
    kl = torch.stack(regularizers).mean()
    return actor + value_weight * critic + beta * kl, {
        "actor": actor,
        "value": critic,
        "behavior_kl": kl,
        "return": returns[0].mean(),
    }
