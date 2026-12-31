from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..plans import StructuredPlanState
from ..rollout import RolloutOutput
from .latent_dynamics import LatentDynamicsModel
from .latent_recovery_corrector import LatentRecoveryCorrector


class LatentResidualCorrector(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        control_dim: int,
        slow_dim: int,
        *,
        hidden_dim: int = 0,
        num_layers: int = 2,
        horizon_bins: int = 16,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.control_dim = int(control_dim)
        self.slow_dim = int(slow_dim)
        self.horizon_bins = int(horizon_bins)
        self.current_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.base_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.control_proj = (
            nn.Linear(self.control_dim, self.latent_dim)
            if self.control_dim > 0
            else None
        )
        self.slow_proj = (
            nn.Linear(self.slow_dim, self.latent_dim) if self.slow_dim > 0 else None
        )
        self.horizon_embed = nn.Embedding(self.horizon_bins, self.latent_dim)
        input_dim = self.latent_dim * 3
        if self.control_proj is not None:
            input_dim += self.latent_dim
        if self.slow_proj is not None:
            input_dim += self.latent_dim
        hidden_dim = (
            int(hidden_dim) if int(hidden_dim) > 0 else max(self.latent_dim, 64)
        )
        layers = []
        in_dim = input_dim
        depth = max(1, int(num_layers))
        for layer_idx in range(max(0, depth - 1)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, self.latent_dim))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        current_latent: torch.Tensor,
        base_latent: torch.Tensor,
        target_control: torch.Tensor | None,
        current_slow: torch.Tensor | None,
        step: int,
    ) -> torch.Tensor:
        parts = [
            self.current_proj(current_latent),
            self.base_proj(base_latent),
            self.horizon_embed(
                torch.full(
                    (current_latent.shape[0],),
                    int(step) % self.horizon_bins,
                    device=current_latent.device,
                    dtype=torch.long,
                )
            ),
        ]
        if self.control_proj is not None:
            control = (
                target_control
                if target_control is not None
                else torch.zeros(
                    (current_latent.shape[0], self.control_dim),
                    device=current_latent.device,
                    dtype=current_latent.dtype,
                )
            )
            parts.append(self.control_proj(control))
        if self.slow_proj is not None:
            slow = (
                current_slow
                if current_slow is not None
                else torch.zeros(
                    (current_latent.shape[0], self.slow_dim),
                    device=current_latent.device,
                    dtype=current_latent.dtype,
                )
            )
            parts.append(self.slow_proj(slow))
        return self.net(torch.cat(parts, dim=-1))


class PlanConditionedLatentDynamics(nn.Module):
    def __init__(
        self,
        core: LatentDynamicsModel,
        *,
        global_plan_dim: int,
        member_plan_dim: int,
        horizon_plan_dim: int,
        gated_residual: bool = False,
        contextual_global_slow_gate: bool = False,
        shared_memory_dim: int = 0,
        future_slow_adapter: bool = False,
        future_slow_adapter_hidden_dim: int = 0,
        latent_corrector: bool = False,
        latent_corrector_hidden_dim: int = 0,
        latent_corrector_layers: int = 2,
        latent_corrector_horizon_bins: int = 16,
        latent_recovery_corrector: bool = False,
        latent_recovery_bottleneck_dim: int = 64,
        latent_recovery_global_latent_dim: int = 32,
        latent_recovery_horizon_bins: int = 16,
        latent_recovery_start_step: int = 0,
        latent_recovery_history_only: bool = False,
        direct_action: bool = False,
        action_scale: float = 1.0,
    ):
        super().__init__()
        self.core = core
        self.control_dim = int(core.control_dim)
        self.slow_dim = int(core.slow_dim)
        self.global_plan_dim = int(global_plan_dim)
        self.member_plan_dim = int(member_plan_dim)
        self.horizon_plan_dim = int(horizon_plan_dim)
        self.gated_residual = bool(gated_residual)
        self.contextual_global_slow_gate = bool(contextual_global_slow_gate)
        self.shared_memory_dim = int(shared_memory_dim)
        self.future_slow_adapter = bool(future_slow_adapter) and self.slow_dim > 0
        self.future_slow_adapter_hidden_dim = int(future_slow_adapter_hidden_dim)
        self.latent_corrector = bool(latent_corrector)
        self.latent_corrector_hidden_dim = int(latent_corrector_hidden_dim)
        self.latent_corrector_layers = int(latent_corrector_layers)
        self.latent_corrector_horizon_bins = int(latent_corrector_horizon_bins)
        self.latent_recovery_corrector = bool(latent_recovery_corrector)
        self.latent_recovery_bottleneck_dim = int(latent_recovery_bottleneck_dim)
        self.latent_recovery_global_latent_dim = int(latent_recovery_global_latent_dim)
        self.latent_recovery_horizon_bins = int(latent_recovery_horizon_bins)
        self.latent_recovery_start_step = int(latent_recovery_start_step)
        self.latent_recovery_history_only = bool(latent_recovery_history_only)
        self.direct_action = bool(direct_action)
        self.action_scale = float(action_scale)
        if self.direct_action:
            self.core.enable_direct_action(
                self.control_dim, action_scale=self.action_scale
            )
        if self.slow_dim > 0:
            self.global_to_slow = nn.Linear(self.global_plan_dim, self.slow_dim)
            self.member_to_slow = nn.Linear(self.member_plan_dim, self.slow_dim)
            self.horizon_to_slow = nn.Linear(self.horizon_plan_dim, self.slow_dim)
            self.slow_context_gate = (
                nn.Linear(self.slow_dim, self.slow_dim) if self.gated_residual else None
            )
        else:
            self.global_to_slow = None
            self.member_to_slow = None
            self.horizon_to_slow = None
            self.slow_context_gate = None
        self.member_latent_scale = nn.Linear(self.member_plan_dim, core.latent_dim)
        self.member_control_bias = (
            nn.Linear(self.member_plan_dim, core.control_dim)
            if core.control_dim > 0
            else None
        )
        self.global_control_bias = (
            nn.Linear(self.global_plan_dim, core.control_dim)
            if core.control_dim > 0
            else None
        )
        self.horizon_control_bias = (
            nn.Linear(self.horizon_plan_dim, core.control_dim)
            if core.control_dim > 0
            else None
        )
        self.horizon_latent_bias = nn.Linear(self.horizon_plan_dim, core.latent_dim)
        self.slow_to_member_gate = (
            nn.Linear(self.slow_dim, core.latent_dim)
            if self.gated_residual and self.slow_dim > 0
            else None
        )
        self.slow_to_horizon_gate = (
            nn.Linear(self.slow_dim, core.latent_dim)
            if self.gated_residual and self.slow_dim > 0
            else None
        )
        self.slow_to_member_control_gate = (
            nn.Linear(self.slow_dim, core.control_dim)
            if self.gated_residual and self.slow_dim > 0 and core.control_dim > 0
            else None
        )
        self.slow_to_horizon_control_gate = (
            nn.Linear(self.slow_dim, core.control_dim)
            if self.gated_residual and self.slow_dim > 0 and core.control_dim > 0
            else None
        )
        if self.contextual_global_slow_gate and self.shared_memory_dim > 0:
            self.shared_to_slow_gate = (
                nn.Linear(self.shared_memory_dim, self.slow_dim)
                if self.slow_dim > 0
                else None
            )
            self.shared_to_control_gate = (
                nn.Linear(self.shared_memory_dim, core.control_dim)
                if core.control_dim > 0
                else None
            )
        else:
            self.shared_to_slow_gate = None
            self.shared_to_control_gate = None
        if self.future_slow_adapter:
            adapter_hidden = (
                self.future_slow_adapter_hidden_dim
                if self.future_slow_adapter_hidden_dim > 0
                else max(64, self.slow_dim * 2)
            )
            self.future_slow_adapter_net = nn.Sequential(
                nn.Linear(self.slow_dim * 3 + 1, adapter_hidden),
                nn.GELU(),
                nn.Linear(adapter_hidden, self.slow_dim),
            )
            nn.init.zeros_(self.future_slow_adapter_net[-1].weight)
            nn.init.zeros_(self.future_slow_adapter_net[-1].bias)
        else:
            self.future_slow_adapter_net = None
        if self.latent_corrector:
            self.latent_corrector_net = LatentResidualCorrector(
                self.core.latent_dim,
                self.core.control_dim,
                self.slow_dim,
                hidden_dim=self.latent_corrector_hidden_dim,
                num_layers=self.latent_corrector_layers,
                horizon_bins=self.latent_corrector_horizon_bins,
            )
        else:
            self.latent_corrector_net = None
        if self.latent_recovery_corrector:
            self.latent_recovery_net = LatentRecoveryCorrector(
                self.core.latent_dim,
                self.core.control_dim,
                self.slow_dim,
                global_latent_dim=self.latent_recovery_global_latent_dim,
                bottleneck_dim=self.latent_recovery_bottleneck_dim,
                horizon_bins=self.latent_recovery_horizon_bins,
            )
        else:
            self.latent_recovery_net = None

    @staticmethod
    def _resample_plan(plan_seq: torch.Tensor, target_len: int) -> torch.Tensor:
        if plan_seq.shape[1] == target_len:
            return plan_seq
        if target_len <= 0:
            raise ValueError("target_len must be positive.")
        if plan_seq.shape[1] == 1:
            return plan_seq.expand(-1, target_len, -1)
        x = plan_seq.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x.transpose(1, 2).contiguous()

    def _contextual_global_gates(
        self,
        plan: StructuredPlanState,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.contextual_global_slow_gate or plan.shared_memory is None:
            return None, None
        shared = plan.shared_memory
        slow_gate = (
            torch.sigmoid(self.shared_to_slow_gate(shared))
            if self.shared_to_slow_gate is not None
            else None
        )
        control_gate = (
            torch.sigmoid(self.shared_to_control_gate(shared))
            if self.shared_to_control_gate is not None
            else None
        )
        return slow_gate, control_gate

    def build_slow_conditions(
        self,
        plan: StructuredPlanState,
        *,
        context_len: int,
        target_len: int,
        member_scale: float = 1.0,
        horizon_scale: float = 1.0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.slow_dim <= 0:
            return None, None
        slow_gate, _ = self._contextual_global_gates(plan)
        if plan.slow_plan is not None:
            global_slow = plan.slow_plan
        else:
            global_slow = self.global_to_slow(plan.global_plan)
        if slow_gate is not None:
            global_slow = global_slow * slow_gate
        member_slow = float(member_scale) * self.member_to_slow(plan.member_plan).mean(
            dim=1
        )
        horizon_plan = self._resample_plan(plan.horizon_plan, target_len)
        horizon_slow = float(horizon_scale) * self.horizon_to_slow(horizon_plan)
        base_slow = global_slow + member_slow
        if self.slow_context_gate is not None:
            base_slow = base_slow * torch.sigmoid(self.slow_context_gate(global_slow))
        context_slow = base_slow[:, None, :].expand(-1, context_len, -1).contiguous()
        future_slow = horizon_slow + base_slow[:, None, :]
        return context_slow, future_slow

    def condition_context(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None,
        plan: StructuredPlanState,
        *,
        slow_only: bool = False,
        member_scale: float = 1.0,
        disable_global_control_bias: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if slow_only:
            return latent_seq, control_seq
        member_plan = self._resample_plan(plan.member_plan, latent_seq.shape[1])
        member_residual = torch.tanh(self.member_latent_scale(member_plan))
        if self.slow_to_member_gate is not None:
            slow_plan = (
                plan.slow_plan
                if plan.slow_plan is not None
                else self.global_to_slow(plan.global_plan)
            )
            member_gate = torch.sigmoid(self.slow_to_member_gate(slow_plan))[:, None, :]
            member_residual = member_residual * member_gate
        if self.gated_residual:
            conditioned_latent = (
                latent_seq + float(member_scale) * 0.05 * member_residual
            )
        else:
            conditioned_latent = (
                latent_seq + float(member_scale) * 0.1 * member_residual * latent_seq
            )
        if control_seq is None or self.member_control_bias is None:
            return conditioned_latent, control_seq
        _, control_gate = self._contextual_global_gates(plan)
        global_bias = 0.0
        if not disable_global_control_bias and self.global_control_bias is not None:
            global_bias = self.global_control_bias(plan.global_plan)[:, None, :]
        if isinstance(global_bias, torch.Tensor) and control_gate is not None:
            global_bias = global_bias * control_gate[:, None, :]
        member_bias = self.member_control_bias(member_plan)
        if self.slow_to_member_control_gate is not None:
            slow_plan = (
                plan.slow_plan
                if plan.slow_plan is not None
                else self.global_to_slow(plan.global_plan)
            )
            control_gate = torch.sigmoid(self.slow_to_member_control_gate(slow_plan))[
                :, None, :
            ]
            member_bias = member_bias * control_gate
        scale = 0.05 if self.gated_residual else 0.1
        conditioned_control = control_seq + float(member_scale) * scale * (
            member_bias + global_bias
        )
        return conditioned_latent, conditioned_control

    def condition_future_controls(
        self,
        future_controls: torch.Tensor,
        plan: StructuredPlanState,
        *,
        slow_only: bool = False,
        horizon_scale: float = 1.0,
        disable_global_control_bias: bool = False,
    ) -> torch.Tensor:
        if slow_only or self.horizon_control_bias is None:
            return future_controls
        horizon_plan = self._resample_plan(plan.horizon_plan, future_controls.shape[1])
        _, control_gate = self._contextual_global_gates(plan)
        global_bias = 0.0
        if not disable_global_control_bias and self.global_control_bias is not None:
            global_bias = self.global_control_bias(plan.global_plan)[:, None, :]
        if isinstance(global_bias, torch.Tensor) and control_gate is not None:
            global_bias = global_bias * control_gate[:, None, :]
        horizon_bias = self.horizon_control_bias(horizon_plan)
        if self.slow_to_horizon_control_gate is not None:
            slow_plan = (
                plan.slow_plan
                if plan.slow_plan is not None
                else self.global_to_slow(plan.global_plan)
            )
            horizon_slow = self._resample_plan(
                slow_plan[:, None, :], future_controls.shape[1]
            )
            horizon_bias = horizon_bias * torch.sigmoid(
                self.slow_to_horizon_control_gate(horizon_slow)
            )
        scale = 0.05 if self.gated_residual else 0.1
        return future_controls + float(horizon_scale) * scale * (
            horizon_bias + global_bias
        )

    def adapt_future_slow(
        self,
        future_slow: torch.Tensor | None,
        context_slow: torch.Tensor | None,
        plan: StructuredPlanState,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if (
            not self.future_slow_adapter
            or future_slow is None
            or context_slow is None
            or self.future_slow_adapter_net is None
        ):
            return future_slow, None
        last_context_slow = context_slow[:, -1:, :].expand(-1, future_slow.shape[1], -1)
        if plan.slow_plan is not None:
            plan_slow = plan.slow_plan[:, None, :].expand_as(future_slow)
        else:
            plan_slow = self.global_to_slow(plan.global_plan)[:, None, :].expand_as(
                future_slow
            )
        step_position = torch.linspace(
            0.0,
            1.0,
            future_slow.shape[1],
            device=future_slow.device,
            dtype=future_slow.dtype,
        )[None, :, None].expand(future_slow.shape[0], -1, -1)
        adapter_input = torch.cat(
            [future_slow, last_context_slow, plan_slow, step_position], dim=-1
        )
        adapter_delta = self.future_slow_adapter_net(adapter_input)
        return future_slow + adapter_delta, adapter_delta

    def correct_latent(
        self,
        current_latent: torch.Tensor,
        base_latent: torch.Tensor,
        target_control: torch.Tensor | None,
        current_slow: torch.Tensor | None,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.latent_corrector_net is None:
            return base_latent, None
        delta = self.latent_corrector_net(
            current_latent[:, -1, :], base_latent, target_control, current_slow, step
        )
        return base_latent + delta, delta

    def recover_latent(
        self,
        latent_history: torch.Tensor,
        base_latent: torch.Tensor,
        slow_history: torch.Tensor,
        target_control: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.latent_recovery_net is None:
            return base_latent, None
        delta = self.latent_recovery_net(
            latent_history, base_latent, slow_history, target_control, step
        )
        return base_latent + delta, delta

    def rollout(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None,
        future_controls: torch.Tensor,
        plan: StructuredPlanState,
        *,
        slow_only: bool = False,
        member_scale: float = 1.0,
        horizon_scale: float = 1.0,
        context_slow_override: torch.Tensor | None = None,
        future_slow_override: torch.Tensor | None = None,
        future_actions: torch.Tensor | None = None,
        disable_global_control_bias: bool = False,
        disable_latent_recovery: bool = False,
        return_recovery_diagnostics: bool = False,
        return_output: bool = False,
        adapted_context_slow_override: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Dict[str, torch.Tensor]] | RolloutOutput:
        conditioned_latent, conditioned_control = self.condition_context(
            latent_seq,
            control_seq,
            plan,
            slow_only=slow_only,
            member_scale=member_scale,
            disable_global_control_bias=disable_global_control_bias,
        )
        conditioned_future_controls = self.condition_future_controls(
            future_controls,
            plan,
            slow_only=slow_only,
            horizon_scale=horizon_scale,
            disable_global_control_bias=disable_global_control_bias,
        )
        slow_seq, future_slow = self.build_slow_conditions(
            plan,
            context_len=conditioned_latent.shape[1],
            target_len=conditioned_future_controls.shape[1],
            member_scale=member_scale,
            horizon_scale=horizon_scale,
        )
        raw_slow = future_slow
        if context_slow_override is not None:
            slow_seq = context_slow_override
        if future_slow_override is not None:
            future_slow = future_slow_override
        pre_adapter_slow = future_slow
        future_slow, _ = self.adapt_future_slow(future_slow, slow_seq, plan)
        if adapted_context_slow_override is not None:
            slow_seq = adapted_context_slow_override

        def finish(pred, diagnostics=None):
            if return_output:
                return RolloutOutput(
                    pred_latents=pred,
                    raw_slow=raw_slow,
                    pre_adapter_slow=pre_adapter_slow,
                    adapted_slow=future_slow,
                    controls=conditioned_future_controls,
                    planner_output=plan,
                    recovery_diagnostics=diagnostics,
                )
            if return_recovery_diagnostics and diagnostics is not None:
                return pred, diagnostics
            return pred

        if self.latent_corrector_net is None and self.latent_recovery_net is None:
            if self.direct_action:
                cur_lat = conditioned_latent
                cur_ctl = conditioned_control
                cur_slow = slow_seq
                preds = []
                for step in range(conditioned_future_controls.shape[1]):
                    next_ctrl = conditioned_future_controls[:, step, :]
                    if future_actions is None:
                        action = future_controls.mean(dim=1) - control_seq.mean(dim=1)
                    elif future_actions.ndim == 2:
                        action = future_actions
                    else:
                        action = future_actions[:, step, :]
                    pred = self.core(cur_lat, cur_ctl, cur_slow, target_action=action)[
                        "pred_latent"
                    ]
                    if not slow_only:
                        horizon_plan = self._resample_plan(
                            plan.horizon_plan, conditioned_future_controls.shape[1]
                        )
                        horizon_residual = self.horizon_latent_bias(
                            horizon_plan[:, step, :]
                        )
                        scale = 0.025 if self.gated_residual else 0.05
                        pred = pred + float(horizon_scale) * scale * horizon_residual
                    preds.append(pred)
                    cur_lat = torch.cat([cur_lat[:, 1:, :], pred[:, None, :]], dim=1)
                    cur_ctl = torch.cat(
                        [cur_ctl[:, 1:, :], next_ctrl[:, None, :]], dim=1
                    )
                    if cur_slow is not None and future_slow is not None:
                        cur_slow = torch.cat(
                            [cur_slow[:, 1:, :], future_slow[:, step : step + 1, :]],
                            dim=1,
                        )
                return finish(torch.stack(preds, dim=1))
            pred = self.core.rollout(
                conditioned_latent,
                conditioned_control,
                conditioned_future_controls,
                slow_seq=slow_seq,
                future_slow=future_slow,
            )
            if not slow_only:
                horizon_plan = self._resample_plan(plan.horizon_plan, pred.shape[1])
                horizon_residual = self.horizon_latent_bias(horizon_plan)
                if self.slow_to_horizon_gate is not None:
                    slow_plan = (
                        plan.slow_plan
                        if plan.slow_plan is not None
                        else self.global_to_slow(plan.global_plan)
                    )
                    horizon_slow = self._resample_plan(
                        slow_plan[:, None, :], pred.shape[1]
                    )
                    horizon_residual = horizon_residual * torch.sigmoid(
                        self.slow_to_horizon_gate(horizon_slow)
                    )
                scale = 0.025 if self.gated_residual else 0.05
                pred = pred + float(horizon_scale) * scale * horizon_residual
            return finish(pred)

        cur_lat = conditioned_latent
        cur_ctl = conditioned_control
        cur_slow = slow_seq
        preds = []
        recovery_norms = []
        recovery_gates = []
        for step in range(conditioned_future_controls.shape[1]):
            next_ctrl = conditioned_future_controls[:, step, :]
            if self.direct_action:
                if future_actions is None:
                    action = future_controls.mean(dim=1) - control_seq.mean(dim=1)
                elif future_actions.ndim == 2:
                    action = future_actions
                else:
                    action = future_actions[:, step, :]
                outputs = self.core.forward(
                    cur_lat, cur_ctl, cur_slow, target_action=action
                )
            else:
                outputs = self.core.forward(cur_lat, cur_ctl, cur_slow, next_ctrl)
            pred = outputs["pred_latent"]
            append_pred = pred
            recovery_norm = torch.zeros(
                pred.shape[0], device=pred.device, dtype=pred.dtype
            )
            if not slow_only:
                horizon_plan = self._resample_plan(plan.horizon_plan, 1)[:, 0, :]
                horizon_residual = self.horizon_latent_bias(horizon_plan)
                if self.slow_to_horizon_gate is not None:
                    slow_plan = (
                        plan.slow_plan
                        if plan.slow_plan is not None
                        else self.global_to_slow(plan.global_plan)
                    )
                    horizon_residual = horizon_residual * torch.sigmoid(
                        self.slow_to_horizon_gate(slow_plan)
                    )
                scale = 0.025 if self.gated_residual else 0.05
                pred = pred + float(horizon_scale) * scale * horizon_residual
                append_pred = pred
                if (
                    self.latent_recovery_net is not None
                    and not disable_latent_recovery
                    and step >= self.latent_recovery_start_step
                    and (
                        not self.latent_recovery_history_only
                        or step + 1 < conditioned_future_controls.shape[1]
                    )
                ):
                    repaired, _ = self.recover_latent(
                        cur_lat, pred, cur_slow, next_ctrl, step
                    )
                    recovery_norm = (repaired - pred).pow(2).mean(dim=-1).sqrt()
                    if self.latent_recovery_history_only:
                        append_pred = repaired
                    else:
                        pred = repaired
                        append_pred = pred
                elif (
                    self.latent_corrector_net is not None
                    and not disable_latent_recovery
                ):
                    current_slow = cur_slow[:, -1, :] if cur_slow is not None else None
                    pred, _ = self.correct_latent(
                        cur_lat, pred, next_ctrl, current_slow, step
                    )
                    append_pred = pred
            preds.append(pred)
            recovery_norms.append(recovery_norm)
            recovery_gates.append((recovery_norm > 0).to(pred.dtype))
            cur_lat = torch.cat([cur_lat[:, 1:, :], append_pred[:, None, :]], dim=1)
            if cur_ctl is not None:
                cur_ctl = torch.cat([cur_ctl[:, 1:, :], next_ctrl[:, None, :]], dim=1)
            if cur_slow is not None and future_slow is not None:
                cur_slow = torch.cat(
                    [cur_slow[:, 1:, :], future_slow[:, step : step + 1, :]], dim=1
                )
        pred = torch.stack(preds, dim=1)
        if return_recovery_diagnostics or return_output:
            diagnostics = {
                "recovery_norm": torch.stack(recovery_norms, dim=1),
                "recovery_applied": torch.stack(recovery_gates, dim=1),
            }
            return finish(pred, diagnostics)
        return finish(pred)

    def forward(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None,
        target_control: torch.Tensor | None,
        plan: StructuredPlanState,
        *,
        slow_only: bool = False,
        member_scale: float = 1.0,
        horizon_scale: float = 1.0,
        context_slow_override: torch.Tensor | None = None,
        disable_global_control_bias: bool = False,
    ) -> Dict[str, torch.Tensor]:
        conditioned_latent, conditioned_control = self.condition_context(
            latent_seq,
            control_seq,
            plan,
            slow_only=slow_only,
            member_scale=member_scale,
            disable_global_control_bias=disable_global_control_bias,
        )
        conditioned_target_control = target_control
        if (
            not slow_only
            and target_control is not None
            and self.horizon_control_bias is not None
        ):
            horizon_plan = self._resample_plan(plan.horizon_plan, 1)[:, 0, :]
            conditioned_target_control = target_control + float(
                horizon_scale
            ) * 0.1 * self.horizon_control_bias(horizon_plan)
            if not disable_global_control_bias and self.global_control_bias is not None:
                _, control_gate = self._contextual_global_gates(plan)
                global_bias = self.global_control_bias(plan.global_plan)
                if control_gate is not None:
                    global_bias = global_bias * control_gate
                conditioned_target_control = (
                    conditioned_target_control
                    + float(horizon_scale) * 0.1 * global_bias
                )
        slow_seq, _ = self.build_slow_conditions(
            plan,
            context_len=conditioned_latent.shape[1],
            target_len=1,
            member_scale=member_scale,
            horizon_scale=horizon_scale,
        )
        if context_slow_override is not None:
            slow_seq = context_slow_override
        out = self.core.forward(
            conditioned_latent,
            conditioned_control,
            slow_seq=slow_seq,
            target_control=conditioned_target_control,
        )
        if not slow_only:
            horizon_plan = self._resample_plan(plan.horizon_plan, 1)[:, 0, :]
            horizon_residual = self.horizon_latent_bias(horizon_plan)
            if self.slow_to_horizon_gate is not None:
                slow_plan = (
                    plan.slow_plan
                    if plan.slow_plan is not None
                    else self.global_to_slow(plan.global_plan)
                )
                horizon_residual = horizon_residual * torch.sigmoid(
                    self.slow_to_horizon_gate(slow_plan)
                )
            scale = 0.025 if self.gated_residual else 0.05
            out["pred_latent"] = (
                out["pred_latent"] + float(horizon_scale) * scale * horizon_residual
            )
            out["base_pred_latent"] = out["pred_latent"].clone()
            if self.latent_recovery_net is not None:
                corrected, delta = self.recover_latent(
                    conditioned_latent,
                    out["pred_latent"],
                    slow_seq,
                    conditioned_target_control,
                    0,
                )
                out["pred_latent"] = corrected
                out["latent_recovery_delta"] = delta
                out["latent_corrector_delta"] = None
            elif self.latent_corrector_net is not None:
                current_slow = slow_seq[:, -1, :] if slow_seq is not None else None
                corrected, delta = self.correct_latent(
                    conditioned_latent,
                    out["pred_latent"],
                    conditioned_target_control,
                    current_slow,
                    0,
                )
                out["pred_latent"] = corrected
                out["latent_corrector_delta"] = delta
            else:
                out["latent_corrector_delta"] = None
                out["latent_recovery_delta"] = None
        else:
            out["base_pred_latent"] = out["pred_latent"]
            out["latent_corrector_delta"] = None
        out["plan_global_plan"] = plan.global_plan
        out["plan_member_plan"] = plan.member_plan
        out["plan_horizon_plan"] = plan.horizon_plan
        return out
