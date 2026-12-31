import json
from pathlib import Path

import torch

from music_world_model.actor_critic import ActorCritic
from music_world_model.models.action_policy import ActionPolicy, BehaviorPolicy
from music_world_model.models.value_model import ValueModel
from music_world_model.planning.agent import MusicAgent
from music_world_model.planning.goal import StructuredGoal
from music_world_model.planning.support import ActionSupport
from music_world_model.world.action import MWMAction
from music_world_model.world.restored_e4 import RestoredConfig, RestoredE4World


def fixture():
    torch.manual_seed(3)
    world = RestoredE4World(
        RestoredConfig(
            latent_dim=24, slow_dim=8, context_phrases=6,
            planner_width=16, planner_depth=1, planner_heads=4,
            executor_width=16, executor_depth=1, executor_heads=4,
            global_branch_dim=8, adapter_hidden_dim=16,
        )
    ).eval()
    state = world.observe({"latents": torch.randn(1, 6, 4, 24),
                           "controls": torch.rand(1, 6, 4, 8)})
    support = ActionSupport([-0.2, -0.2], [0.2, 0.2], torch.ones(6, 3, dtype=torch.bool))
    policy = ActionPolicy(24, 8, 8, support, hidden_dim=16)
    behavior = BehaviorPolicy(24, 8, 8, support, hidden_dim=16)
    goal = StructuredGoal.from_delta(state, torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool))
    return world, state, policy, behavior, goal


def test_action_conditioning_imagination_and_agent_search():
    world, state, policy, behavior, goal = fixture()
    action = MWMAction(torch.tensor([[0.1, -0.1, 1, 0, 0, 0, 0, 0.]], dtype=torch.float32))
    _, plain = world.step(state)
    _, acted = world.step(state, action=action)
    assert not torch.equal(plain.planner_output.global_plan, acted.planner_output.global_plan)
    trajectory = world.imagine(state, [action, action], use_bhc=True)
    assert len(trajectory.states) == 3 and len(trajectory.outputs) == 2

    # Use synthetic decoded logits so the public reward/agent API is tested
    # without shipping a codec fixture in the source tree.
    world.decode = lambda output: torch.zeros(
        output.pred_latents.shape[0], output.pred_latents.shape[1], 6, 32, 128, 3
    )
    agent = MusicAgent([world], policy, candidates=2, horizon=1, use_bhc=True)
    decision = agent.act(state, goal)
    assert isinstance(decision.action, MWMAction)
    next_state, _ = agent.advance(state, decision)
    assert next_state.fast_latent_history.shape == state.fast_latent_history.shape
    assert torch.isfinite(policy.behavior_kl(state, goal, behavior)).all()


def test_actor_critic_public_container_and_value_forward():
    world, state, policy, behavior, goal = fixture()
    value = ValueModel(latent_dim=24, slow_dim=8, planner_dim=8, hidden_dim=16)
    actor_critic = ActorCritic(policy=policy, value=value)
    distributions, estimate = actor_critic(state, goal)
    assert len(distributions) == 2
    assert estimate.shape == (1,)


def test_agent_stack_is_enabled_in_public_config():
    config = json.loads((Path(__file__).parents[1] / "configs/e4.json").read_text())
    assert config["agent"]["enabled"]
    assert config["reward"]["enabled"]
    assert config["actor_critic"]["enabled"]
