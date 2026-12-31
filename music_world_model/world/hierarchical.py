"""Hierarchical action-conditioned planning, boundary correction, and recursive execution."""
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path

import torch
from torch import nn

from ..correction.bhc import BoundaryHistoryCorrection
from ..models.high_level_planner import HighLevelPlanner
from ..models.latent_dynamics import LatentDynamicsModel
from ..models.plan_conditioned_dynamics import PlanConditionedLatentDynamics
from ..models.target_plan_executor import TargetPlanExecutor
from .state import MWMState
from .world_model import TransitionOutput, append_history, phrase_controls


@dataclass(frozen=True)
class WorldConfig:
    latent_dim: int = 10496
    slow_dim: int = 512
    context_phrases: int = 6
    planner_width: int = 768
    planner_depth: int = 8
    planner_heads: int = 12
    executor_width: int = 768
    executor_depth: int = 12
    executor_heads: int = 12
    global_branch_dim: int = 512
    adapter_hidden_dim: int = 1024
    action_conditioned: bool = False


class HierarchicalWorldModel(nn.Module):
    def __init__(self, config=WorldConfig(), codec=None, *, residual_anchor="last", executor_routing="legacy", local_tokens=None, planner_observation="global", planner_local_reference="legacy", local_token_mode="additive"):
        super().__init__()
        c = self.config = config
        self.local_tokens = None if local_tokens is None else tuple(local_tokens)
        if planner_local_reference not in {'legacy', 'training_mean', 'current'}:
            raise ValueError('Unknown Planner Local reference')
        if planner_local_reference != 'legacy' and self.local_tokens is None:
            raise ValueError('Planner Local reference requires an explicit Local layout')
        self.planner_local_reference = planner_local_reference
        if planner_observation not in {'global','recent_full'}:
            raise ValueError('Unknown Planner observation interface')
        if planner_observation=='recent_full' and c.planner_width!=c.executor_width:
            raise ValueError('Shared observation projection requires equal Planner/Executor widths')
        self.planner_observation = planner_observation
        if self.local_tokens is not None and executor_routing != 'target_query':
            raise ValueError('Local token residuals require the target plan interface')
        if not 0 < c.slow_dim < c.latent_dim or c.context_phrases < 1:
            raise ValueError('Invalid state dimensions or prefix length')
        # The planner uses independent output heads.
        self.planner = HighLevelPlanner(
            phrase_latent_dim=c.slow_dim, control_dim=9,
            global_plan_dim=c.slow_dim + 9, member_plan_dim=c.latent_dim + 8,
            horizon_plan_dim=c.slow_dim + 9, slow_plan_dim=c.slow_dim,
            num_members=4, horizon=4, context_member_dim=32,
            d_model=c.planner_width, depth=c.planner_depth, n_heads=c.planner_heads,
            dependent_heads=False, global_slow_mlp_heads=False, dropout=0.)
        # Legacy checkpoints retain their action-free planner.
        self.planner.action_in.requires_grad_(c.action_conditioned)
        core = LatentDynamicsModel(
            latent_dim=c.latent_dim, control_dim=8, slow_dim=c.slow_dim,
            d_model=c.executor_width, depth=c.executor_depth, n_heads=c.executor_heads,
            predict_delta=True, split_global_local=True, global_latent_dim=c.slow_dim,
            global_branch_dim=c.global_branch_dim, global_delta_scale=.25,
            global_context_pool='last', local_condition_on_last_global=False,
            use_target_control=True, target_control_scale=.5,
            target_tempo_scale=0., target_density_scale=1., target_instrumentation_scale=2.,
            gated_residual=False, dropout=0., residual_anchor=residual_anchor,
            local_token_count=0 if self.local_tokens is None else self.local_tokens[0],
            local_token_dim=0 if self.local_tokens is None else self.local_tokens[1],
            local_token_mode=local_token_mode)
        if executor_routing not in {'legacy','target_query'}:
            raise ValueError('Unknown executor plan interface')
        self.executor_routing = executor_routing
        executor_class = TargetPlanExecutor if executor_routing == 'target_query' else PlanConditionedLatentDynamics
        self.executor = executor_class(
            core, global_plan_dim=c.slow_dim + 9, member_plan_dim=c.latent_dim + 8,
            horizon_plan_dim=c.slow_dim + 9, gated_residual=False,
            contextual_global_slow_gate=False, shared_memory_dim=c.planner_width,
            future_slow_adapter=True, future_slow_adapter_hidden_dim=c.adapter_hidden_dim,
            direct_action=False)
        self.bhc = BoundaryHistoryCorrection()
        self.codec = codec
        if codec is not None:
            codec.eval().requires_grad_(False)
        # Raw coordinates pass through the restored network, in the predictor.
        # Frozen latent scales are used by losses and diagnostics only.
        self.register_buffer('latent_mean', torch.zeros(c.latent_dim))
        self.register_buffer('latent_std', torch.ones(c.latent_dim))
        self.register_buffer('control_mean', torch.zeros(8))
        self.register_buffer('control_std', torch.ones(8))

    def train(self, mode=True):
        super().train(mode)
        if self.codec is not None:
            self.codec.eval()
        return self

    def set_statistics(self, statistics):
        for name in ('latent_mean', 'latent_std', 'control_mean', 'control_std'):
            value = torch.as_tensor(statistics[name], device=getattr(self, name).device)
            if value.shape != getattr(self, name).shape or not torch.isfinite(value).all():
                raise ValueError(f'Invalid frozen statistics: {name}')
            if name.endswith('_std') and (value <= 0).any():
                raise ValueError('Standard deviations must be positive')
            getattr(self, name).copy_(value)

    def normalize_latent(self, z):
        return (z-self.latent_mean)/self.latent_std

    def observe(self, prefix):
        z, u = prefix['latents'], prefix['controls']
        c = self.config
        if z.shape[1:] != (c.context_phrases, 4, c.latent_dim):
            raise ValueError('Expected complete prefix in original segment packing')
        if u.shape != (*z.shape[:3], 8):
            raise ValueError('Controls must align with prefix segments')
        slow = z[..., :c.slow_dim].mean(2)
        s = slow[:, -1:, :].expand(-1, 4, -1)
        pc = phrase_controls(u.flatten(0, 1)).reshape(len(z), c.context_phrases, 9)
        return MWMState(z[:, -1], u[:, -1], s, s, slow, pc, u).validate()

    def plan(self, state, action=None):
        state.validate()
        if self.config.action_conditioned:
            if action is None:
                action = state.control_history.new_zeros(len(state.control_history), 8)
            if action.shape != (len(state.control_history), 8) or not torch.isfinite(action).all():
                raise ValueError('Action must be a finite [batch,8] descriptor change')
        elif action is not None:
            raise ValueError('This checkpoint was trained without an action token')
        observation = None
        if self.planner_observation=='recent_full':
            # Reuse the learned full-state projection. Four current segments
            # are separate tokens; no future states or new parameters.
            observation = self.executor.core.latent_in(state.fast_latent_history)
        plan = self.planner(state.planner_latent_history, state.planner_control_history,
                            state.planner_member_history.flatten(2), action=action, observation_tokens=observation)['plan']
        if self.planner_local_reference != 'legacy':
            width = self.local_tokens[0]*self.local_tokens[1]
            reference = (state.fast_latent_history[..., -width:]
                         if self.planner_local_reference == 'current'
                         else self.latent_mean[-width:][None, None])
            # Keep controls, G/T, slow/horizon plans, and their objectives
            # unchanged. Both alternatives produce absolute member latents
            # for the executor; only the Local output reference differs.
            member = torch.cat([plan.member_plan[..., :-width],
                                reference + plan.member_plan[..., -width:]], dim=-1)
            plan = replace(plan, member_plan=member)
        return plan

    def step(self, state, *, controls=None, action=None, use_bhc=False, plan=None,
             teacher_slow=None):
        """Own-state rollout. Explicit controls define a conditional experiment.

        ``plan`` is for training supervision / labelled interventions only.
        Ordinary generation derives both plan and controls from observed state.
        """
        state.validate()
        if plan is not None and action is not None:
            raise ValueError("Pass action to plan() before supplying an explicit plan")
        plan = self.plan(state, action=action) if plan is None else plan
        controls = plan.member_plan[..., :8] if controls is None else controls
        if controls.shape != (state.fast_latent_history.shape[0], 4, 8):
            raise ValueError('A phrase requires four eight-dimensional controls')
        _, raw = self.executor.build_slow_conditions(plan, context_len=4, target_len=4)
        if teacher_slow is not None:
            if use_bhc:
                raise ValueError('TT slow replacement and BHC are separate paths')
            if teacher_slow.shape != raw.shape or not torch.isfinite(teacher_slow).all():
                raise ValueError('Teacher slow must match the finite [batch,4,slow_dim] trajectory')
        corrected, memory = None, None
        if use_bhc:
            corrected, memory = self.bhc(raw, state.pre_adapter_slow_history, state.bhc_memory)
        used = teacher_slow if teacher_slow is not None else (raw if corrected is None else corrected)
        result = self.executor.rollout(
            state.fast_latent_history, state.control_history, controls, plan,
            context_slow_override=state.pre_adapter_slow_history,
            future_slow_override=used, return_output=True)
        # Phrase boundary semantics: supplied controls and pre-adapter slow
        # become the next history. The adapted stream is recorded, not fed in
        # place of the historical pre-adapter stream.
        z = result.pred_latents
        next_state = MWMState(
            z, controls, used, result.adapted_slow,
            append_history(state.planner_latent_history, z[..., :self.config.slow_dim].mean(1)[:, None]),
            append_history(state.planner_control_history, phrase_controls(controls)[:, None]),
            append_history(state.planner_member_history, controls[:, None]), memory, plan).validate()
        return next_state, TransitionOutput(z, plan, controls, raw, corrected, result.adapted_slow)

    def decode(self, output):
        if self.codec is None:
            raise ValueError('Attach the frozen latent codec before decoding')
        z = output.pred_latents
        logits = self.codec.decoder(z.flatten(0, 1))
        output.decoder_logits = logits.reshape(*z.shape[:2], *logits.shape[1:])
        return output.decoder_logits


def save_world_model(path, world, *, codec_checkpoint, optimizer=None, extra=None):
    state = {k: v for k, v in world.state_dict().items() if not k.startswith('codec.')}
    codec_hash = None
    if Path(codec_checkpoint).is_file():
        with Path(codec_checkpoint).open('rb') as stream:
            codec_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    torch.save(dict(format='music-world-model', config=asdict(world.config),
                    residual_anchor=world.executor.core.residual_anchor,
                    executor_routing=world.executor_routing,
                    local_tokens=world.local_tokens,
                    local_token_mode=world.executor.core.local_token_mode,
                    planner_observation=world.planner_observation,
                    planner_local_reference=world.planner_local_reference,
                    world=state, codec_checkpoint=str(codec_checkpoint), codec_sha256=codec_hash, extra=extra or {},
                    optimizer=None if optimizer is None else optimizer.state_dict()), path)


def load_world_model(path, device='cpu', with_codec=False, *, codec_checkpoint=None):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('format') != 'music-world-model':
        raise ValueError('Expected a hierarchical world-model checkpoint')
    world = HierarchicalWorldModel(WorldConfig(**saved['config']),
                            residual_anchor=saved.get('residual_anchor', 'last'),
                            executor_routing=saved.get('executor_routing','legacy'),
                            local_tokens=saved.get('local_tokens'),
                            local_token_mode=saved.get('local_token_mode','additive'),
                            planner_observation=saved.get('planner_observation','global'),
                            planner_local_reference=saved.get('planner_local_reference','legacy'))
    world.load_state_dict(saved['world'], strict=True)
    if with_codec:
        from ..checkpoint import load_symbolic_codec
        expected = saved.get('codec_sha256') or saved.get('extra', {}).get('protocol', {}).get('config', {}).get('codec_sha256')
        codec_path = Path(codec_checkpoint or saved['codec_checkpoint'])
        if not codec_path.is_absolute() and (Path(path).parent/codec_path).is_file():
            codec_path = Path(path).parent/codec_path
        with codec_path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if expected is None or actual != expected:
            raise ValueError('Frozen codec content hash is missing or changed')
        world.codec, _ = load_symbolic_codec(codec_path)
        world.codec.eval().requires_grad_(False)
    return world.to(device), saved
