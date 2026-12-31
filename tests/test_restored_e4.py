from dataclasses import replace

import pytest
import torch

from music_world_model.world.restored_e4 import (
    RestoredConfig,
    RestoredE4World,
    load_restored,
    save_restored,
)


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    c = RestoredConfig(
        latent_dim=24,
        slow_dim=8,
        context_phrases=6,
        planner_width=16,
        planner_depth=2,
        planner_heads=4,
        executor_width=16,
        executor_depth=2,
        executor_heads=4,
        global_branch_dim=8,
        adapter_hidden_dim=16,
    )
    w = RestoredE4World(c).eval()
    s = w.observe(
        dict(latents=torch.randn(2, 6, 4, 24), controls=torch.randn(2, 6, 4, 8))
    )
    return w, s


def test_e3_manual_boundary_recurrence_and_memory():
    w, state = fixture()
    z, u, slow = (
        state.fast_latent_history,
        state.control_history,
        state.pre_adapter_slow_history,
    )
    memory = None
    for _ in range(3):
        plan = w.plan(state)
        controls = torch.randn_like(u)
        _, raw = w.executor.build_slow_conditions(plan, context_len=4, target_len=4)
        anchor = slow[:, -1:] + w.bhc.alpha[None, :, None] * (raw - slow[:, -1:])
        local = anchor[:, -1] - raw[:, -1]
        used = (
            anchor
            if memory is None
            else anchor + 0.75 * w.bhc.beta[None, :, None] * memory[:, None]
        )
        memory = local if memory is None else 0.75 * memory + 0.25 * local
        expected = w.executor.rollout(
            z, u, controls, plan, context_slow_override=slow, future_slow_override=used
        )
        state, output = w.step(state, controls=controls, use_bhc=True)
        torch.testing.assert_close(output.pred_latents, expected, rtol=0, atol=0)
        torch.testing.assert_close(state.bhc_memory, memory, rtol=0, atol=0)
        assert torch.equal(state.pre_adapter_slow_history, used)
        assert torch.equal(state.control_history, controls)
        z, u, slow = expected, controls, used


def test_composed_plan_and_adapter_are_live():
    w, state = fixture()
    plan = w.plan(state)
    _, base = w.step(state, plan=plan, use_bhc=True)
    for name in ("member_plan", "horizon_plan", "slow_plan"):
        altered = replace(plan, **{name: getattr(plan, name) + 0.2})
        _, changed = w.step(state, plan=altered, use_bhc=True)
        assert not torch.equal(base.raw_slow, changed.raw_slow), name
        assert not torch.equal(base.pred_latents, changed.pred_latents), name
    # Adapter starts as identity, then must actually affect the executor.
    with torch.no_grad():
        w.executor.future_slow_adapter_net[-1].bias.fill_(0.2)
    _, changed = w.step(state, plan=plan, use_bhc=True)
    assert not torch.equal(base.pred_latents, changed.pred_latents)
    assert not torch.equal(changed.adapted_slow, changed.corrected_slow)


def test_prediction_controls_and_gradients_no_direct_action_or_flow():
    w, state = fixture()
    assert w.executor.core.action_in is None
    assert w.executor.core.target_control_in is not None
    assert not hasattr(w, "flow")
    assert not w.planner.dependent_heads
    state1, output1 = w.step(state)
    assert torch.equal(
        state1.control_history, output1.planner_output.member_plan[..., :8]
    )
    output1.pred_latents.retain_grad()
    _, output2 = w.step(state1)
    output2.pred_latents.square().mean().backward()
    assert output1.pred_latents.grad is not None
    assert output1.pred_latents.grad.abs().sum() > 0
    for module in (
        w.planner.slow_head,
        w.executor.member_to_slow,
        w.executor.horizon_to_slow,
        w.executor.future_slow_adapter_net[-1],
        w.executor.core.target_control_in,
    ):
        assert module.weight.grad is not None
        assert module.weight.grad.abs().sum() > 0


def test_partition_invariance_and_save_load(tmp_path):
    w, state = fixture()
    next_state, output = w.step(state, use_bhc=True)
    from dataclasses import fields

    for i in range(2):
        sliced = replace(
            state,
            **{
                f.name: getattr(state, f.name)[i : i + 1]
                for f in fields(state)
                if isinstance(getattr(state, f.name), torch.Tensor)
            }
        )
        _, one = w.step(sliced, use_bhc=True)
        torch.testing.assert_close(
            one.pred_latents, output.pred_latents[i : i + 1], atol=2e-6, rtol=2e-6
        )
    path = tmp_path / "restored.pt"
    save_restored(path, w, codec_checkpoint="not_loaded_in_identity_test")
    restored, _ = load_restored(path)
    restored.eval()
    actual, again = restored.step(state, use_bhc=True)
    assert torch.equal(again.pred_latents, output.pred_latents)
    assert torch.equal(actual.bhc_memory, next_state.bhc_memory)


def test_e4_complete_packing_and_dimensions():
    c = RestoredConfig(
        planner_width=16,
        planner_depth=1,
        planner_heads=4,
        executor_width=16,
        executor_depth=1,
        executor_heads=4,
        global_branch_dim=16,
        adapter_hidden_dim=16,
    )
    # Meta avoids allocating the full member-to-state matrix in this shape test.
    with torch.device("meta"):
        w = RestoredE4World(c)
    assert w.executor.core.latent_in.in_features == 10496
    assert w.executor.core.local_proj[-1].out_features == 9984
    assert (
        w.executor.core.global_proj[-1].out_features == 512
        if isinstance(w.executor.core.global_proj, torch.nn.Sequential)
        else w.executor.core.global_proj.out_features == 512
    )
    assert w.executor.future_slow_adapter_net[0].in_features == 1537
