"""Compatibility exports for the public actor-critic API."""

from .models.actor_critic import ActorCritic
from .models.value_model import ValueModel
from .training.imagination import actor_value_loss, imagination_loss

__all__ = ["ActorCritic", "ValueModel", "actor_value_loss", "imagination_loss"]
