from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
from ..plans import StructuredPlanState
from ..correction import BoundaryHistoryCorrection
from .state import MWMState
from .action import MWMAction


def append_history(history, values):
    return torch.cat([history, values], dim=1)[:, -history.shape[1]:]


def phrase_controls(controls):
    mean = controls.mean(1)
    return torch.cat([mean[:, :2], controls[:, :, 1].std(1, unbiased=False)[:, None], mean[:, 2:]], -1)


@dataclass
class TransitionOutput:
    pred_latents: torch.Tensor
    planner_output: StructuredPlanState
    member_controls: torch.Tensor
    raw_slow: torch.Tensor
    corrected_slow: torch.Tensor | None
    adapted_slow: torch.Tensor
    decoder_logits: torch.Tensor | None = None


@dataclass
class ImaginedTrajectory:
    states: list[MWMState]
    outputs: list[TransitionOutput]


class MusicWorldModel(nn.Module):
    """Action-conditioned phrase world; deployment only requires S and a.

    Actions use raw dataset units; stored training statistics normalize them
    exactly once for both planner and executor. TT is a separate oracle method.
    """
    def __init__(self, planner, executor, codec=None, *, action_mean=None, action_std=None):
        super().__init__()
        if not executor.direct_action:
            raise ValueError('The model requires a direct-action executor')
        if (planner.num_members != 4 or planner.horizon != 4 or planner.control_dim != 9
                or planner.phrase_latent_dim != executor.slow_dim
                or executor.core.global_latent_dim != planner.phrase_latent_dim):
            raise ValueError('Expected four-member phrases and global-mean planner latents')
        self.planner, self.executor, self.codec = planner, executor, codec
        self.bhc = BoundaryHistoryCorrection()
        self.register_buffer('action_mean', torch.zeros(8) if action_mean is None else torch.as_tensor(action_mean, dtype=torch.float32))
        self.register_buffer('action_std', torch.ones(8) if action_std is None else torch.as_tensor(action_std, dtype=torch.float32).clamp_min(.05))
        if self.action_mean.shape != (8,) or self.action_std.shape != (8,):
            raise ValueError('Action normalization statistics must be [8]')

    def observe(self, prefix) -> MWMState:
        """Build state from encoded prefix histories, or segment tensors + controls.

        Symbolic input: segments [B,P,4,6,32,128,3], controls [B,P,4,8].
        No target/future tensors are read here.
        """
        if isinstance(prefix, MWMState):
            return prefix.validate()
        if 'segments' not in prefix:
            return MWMState(**prefix).validate()
        if self.codec is None:
            raise ValueError('A codec is required to observe symbolic segments')
        x, controls = prefix['segments'], prefix['controls']
        b, p, m = x.shape[:3]
        if m != 4 or controls.shape != (b, p, 4, 8):
            raise ValueError('Expected complete four-member phrase prefixes')
        encoded = self.codec.encoder(x.flatten(0, 2))
        if isinstance(encoded, dict):
            encoded = encoded['latent']
        z = encoded.reshape(b, p, m, -1)
        slow = z[..., :self.executor.slow_dim].mean(2)
        ctl = phrase_controls(controls.flatten(0, 1)).reshape(b, p, 9)
        history_slow = slow[:, -1:, :].expand(-1, 4, -1)
        return MWMState(z[:, -1], controls[:, -1], history_slow, history_slow,
                        slow, ctl, controls).validate()

    def step(self, state: MWMState, action: MWMAction, use_bhc=False):
        state.validate()
        a = self._action(state, action)
        plan = self.planner(state.planner_latent_history, state.planner_control_history,
                            state.planner_member_history.flatten(2), a)['plan']
        # Member controls are predicted, never supplied by a target schedule.
        controls = plan.member_plan[..., :8]
        return self._transition(state, a, plan, controls, use_bhc)

    def _action(self, state, action):
        a = action.phrase_delta
        if (a.shape[0] != state.fast_latent_history.shape[0] or a.device != state.fast_latent_history.device
                or a.dtype != state.fast_latent_history.dtype):
            raise ValueError('Action batch/device/dtype must match state')
        return (a - self.action_mean) / self.action_std

    def step_teacher(self, state, action, *, teacher_plan, teacher_controls, teacher_phrase_latent):
        """TT diagnostic: explicitly privileged future plan/control/summary.

        Fast latents still recurse through the same direct-action executor.
        Never use this oracle path for deployment or action selection.
        """
        state.validate()
        next_state, output = self._transition(state, self._action(state, action), teacher_plan, teacher_controls, False)
        next_state.planner_latent_history = append_history(state.planner_latent_history, teacher_phrase_latent[:, None])
        return next_state, output

    def _transition(self, state, normalized_action, plan, controls, use_bhc):
        _, raw = self.executor.build_slow_conditions(plan, context_len=state.fast_latent_history.shape[1], target_len=4)
        corrected, memory = None, None
        if use_bhc:
            corrected, memory = self.bhc(raw, state.pre_adapter_slow_history, state.bhc_memory)
        used = raw if corrected is None else corrected
        result = self.executor.rollout(
            state.fast_latent_history, state.control_history, controls, plan,
            context_slow_override=state.pre_adapter_slow_history,
            adapted_context_slow_override=state.adapted_slow_history,
            future_slow_override=used, future_actions=normalized_action, return_output=True,
        )
        z, u = result.pred_latents, result.controls
        summary = z[..., :self.planner.phrase_latent_dim].mean(1)
        next_state = MWMState(
            append_history(state.fast_latent_history, z),
            append_history(state.control_history, u),
            append_history(state.pre_adapter_slow_history, used),
            append_history(state.adapted_slow_history, result.adapted_slow),
            append_history(state.planner_latent_history, summary[:, None]),
            append_history(state.planner_control_history, phrase_controls(u)[:, None]),
            append_history(state.planner_member_history, u[:, None]), memory, plan,
        )
        return next_state, TransitionOutput(z, plan, u, raw, corrected, result.adapted_slow)

    def decode(self, output):
        if self.codec is None:
            raise ValueError('A codec is required to decode')
        z = output.pred_latents
        logits = self.codec.decoder(z.flatten(0, 1))
        output.decoder_logits = logits.reshape(*z.shape[:2], *logits.shape[1:])
        return output.decoder_logits

    def imagine(self, state, actions, use_bhc=False):
        states, outputs = [state], []
        for action in actions:
            state, output = self.step(state, action, use_bhc=use_bhc)
            states.append(state)
            outputs.append(output)
        return ImaginedTrajectory(states, outputs)
