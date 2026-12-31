"""Small actor/critic container used by the local imagination trainer."""

from torch import nn

from .action_policy import ActionPolicy
from .value_model import ValueModel


class ActorCritic(nn.Module):
    """Pair a goal-conditioned actor with a goal-conditioned value head.

    The world model and behavior policy stay outside this container and are
    frozen by :func:`music_world_model.training.imagination.actor_value_loss`.
    """

    def __init__(self, *, policy: ActionPolicy, value: ValueModel):
        super().__init__()
        self.policy = policy
        self.value = value

    def forward(self, state, goal):
        return self.policy.distributions(state, goal), self.value(state, goal)
