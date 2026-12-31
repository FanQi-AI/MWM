from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentDynamicsModel(nn.Module):
    def __init__(
        self,
        *,
        latent_dim: int,
        control_dim: int,
        slow_dim: int = 0,
        d_model: int = 256,
        n_heads: int = 4,
        depth: int = 4,
        dropout: float = 0.0,
        predict_delta: bool = True,
        gated_residual: bool = False,
        deviation_gate: bool = False,
        split_global_local: bool = False,
        global_latent_dim: int = 0,
        global_branch_dim: int = 0,
        global_delta_scale: float = 1.0,
        global_context_pool: str = "last",
        local_condition_on_last_global: bool = False,
        use_target_control: bool = False,
        target_control_scale: float = 1.0,
        target_tempo_scale: float = 1.0,
        target_density_scale: float = 1.0,
        target_instrumentation_scale: float = 1.0,
        action_dim: int = 0,
        action_scale: float = 1.0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.control_dim = int(control_dim)
        self.slow_dim = int(slow_dim)
        self.d_model = int(d_model)
        self.predict_delta = bool(predict_delta)
        self.gated_residual = bool(gated_residual)
        self.deviation_gate = bool(deviation_gate) and self.predict_delta
        self.split_global_local = bool(split_global_local) and self.predict_delta
        self.global_latent_dim = int(global_latent_dim)
        self.local_latent_dim = self.latent_dim - self.global_latent_dim
        self.global_branch_dim = int(global_branch_dim)
        self.global_delta_scale = float(global_delta_scale)
        self.global_context_pool = str(global_context_pool)
        self.local_condition_on_last_global = bool(local_condition_on_last_global)
        self.use_target_control = bool(use_target_control) and self.control_dim > 0
        self.target_control_scale = float(target_control_scale)
        self.target_tempo_scale = float(target_tempo_scale)
        self.target_density_scale = float(target_density_scale)
        self.target_instrumentation_scale = float(target_instrumentation_scale)
        self.action_dim = int(action_dim)
        self.action_scale = float(action_scale)
        if self.split_global_local:
            if self.global_latent_dim <= 0 or self.global_latent_dim >= self.latent_dim:
                raise ValueError(
                    "split_global_local requires global_latent_dim in the open interval (0, latent_dim)."
                )
            if self.global_context_pool not in {"last", "mean"}:
                raise ValueError("global_context_pool must be one of: 'last', 'mean'.")

        self.latent_in = nn.Linear(self.latent_dim, self.d_model)
        self.control_in = (
            nn.Linear(self.control_dim, self.d_model) if self.control_dim > 0 else None
        )
        self.target_control_in = (
            nn.Linear(self.control_dim, self.d_model)
            if self.use_target_control
            else None
        )
        self.action_in = (
            nn.Linear(self.action_dim, self.d_model) if self.action_dim > 0 else None
        )
        self.control_out = (
            nn.Linear(self.d_model, self.control_dim) if self.control_dim > 0 else None
        )
        self.slow_in = (
            nn.Linear(self.slow_dim, self.d_model) if self.slow_dim > 0 else None
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=self.d_model * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=int(depth))
        self.norm = nn.LayerNorm(self.d_model)
        self.out = (
            nn.Linear(self.d_model, self.latent_dim)
            if not self.split_global_local
            else None
        )
        if self.split_global_local:
            global_hidden = (
                self.global_branch_dim if self.global_branch_dim > 0 else self.d_model
            )
            self.global_proj = (
                nn.Sequential(
                    nn.Linear(self.d_model, global_hidden),
                    nn.GELU(),
                    nn.Linear(global_hidden, self.global_latent_dim),
                )
                if global_hidden != self.d_model
                else nn.Linear(self.d_model, self.global_latent_dim)
            )
            local_input_dim = self.d_model + self.global_latent_dim
            if self.local_condition_on_last_global:
                local_input_dim += self.global_latent_dim
            self.local_proj = nn.Sequential(
                nn.Linear(local_input_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.local_latent_dim),
            )
        else:
            self.global_proj = None
            self.local_proj = None
        self.gate = (
            nn.Linear(self.d_model, self.latent_dim)
            if self.gated_residual and self.predict_delta
            else None
        )
        self.global_gate = (
            nn.Linear(self.d_model, self.global_latent_dim)
            if self.gated_residual and self.predict_delta and self.split_global_local
            else None
        )
        self.local_gate = (
            nn.Linear(
                self.d_model
                + self.global_latent_dim
                + (
                    self.global_latent_dim if self.local_condition_on_last_global else 0
                ),
                self.local_latent_dim,
            )
            if self.gated_residual and self.predict_delta and self.split_global_local
            else None
        )
        self.deviation_gate_head = (
            nn.Linear(self.d_model, 1) if self.deviation_gate else None
        )

    def forward(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None = None,
        slow_seq: torch.Tensor | None = None,
        target_control: torch.Tensor | None = None,
        target_action: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        action_embedding = None
        if self.action_in is not None:
            action = target_action if target_action is not None else target_control
            if action is not None:
                action_embedding = self.action_scale * self.action_in(action)
        x = self.latent_in(latent_seq)
        if self.control_in is not None and control_seq is not None:
            x = x + self.control_in(control_seq)
        if (
            self.action_in is None
            and self.target_control_in is not None
            and target_control is not None
        ):
            scaled_target_control = target_control.clone()
            if scaled_target_control.shape[-1] >= 1:
                scaled_target_control[:, 0] = (
                    scaled_target_control[:, 0] * self.target_tempo_scale
                )
            if scaled_target_control.shape[-1] >= 2:
                scaled_target_control[:, 1] = (
                    scaled_target_control[:, 1] * self.target_density_scale
                )
            if scaled_target_control.shape[-1] > 2:
                scaled_target_control[:, 2:] = (
                    scaled_target_control[:, 2:] * self.target_instrumentation_scale
                )
            x = (
                x
                + self.target_control_scale
                * self.target_control_in(scaled_target_control)[:, None, :]
            )
        if self.slow_in is not None and slow_seq is not None:
            x = x + self.slow_in(slow_seq)
        T = x.shape[1]
        mask = torch.triu(
            torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.transformer(x, mask=mask)
        hidden = self.norm(h[:, -1, :])
        pooled_hidden = self.norm(h.mean(dim=1))
        if action_embedding is not None:
            hidden = hidden + action_embedding
            pooled_hidden = pooled_hidden + action_embedding
        if self.split_global_local:
            last = latent_seq[:, -1, :]
            last_global = last[:, : self.global_latent_dim]
            last_local = last[:, self.global_latent_dim :]
            global_hidden = (
                pooled_hidden if self.global_context_pool == "mean" else hidden
            )
            raw_global_delta = self.global_proj(global_hidden)
            global_gate = (
                torch.sigmoid(self.global_gate(global_hidden))
                if self.global_gate is not None
                else None
            )
            global_delta = raw_global_delta * self.global_delta_scale
            if global_gate is not None:
                global_delta = global_delta * global_gate
            local_features = [hidden, global_delta]
            if self.local_condition_on_last_global:
                local_features.append(last_global)
            local_hidden = torch.cat(local_features, dim=-1)
            raw_local_delta = self.local_proj(local_hidden)
            local_gate = (
                torch.sigmoid(self.local_gate(local_hidden))
                if self.local_gate is not None
                else None
            )
            local_delta = (
                raw_local_delta if local_gate is None else raw_local_delta * local_gate
            )
            update = torch.cat([global_delta, local_delta], dim=-1)
        else:
            last = latent_seq[:, -1, :]
            last_global = None
            last_local = None
            global_delta = None
            local_delta = None
            update = self.out(hidden)
        gate = torch.sigmoid(self.gate(hidden)) if self.gate is not None else None
        deviation_logit = (
            self.deviation_gate_head(hidden)
            if self.deviation_gate_head is not None
            else None
        )
        deviation_prob = (
            torch.sigmoid(deviation_logit) if deviation_logit is not None else None
        )
        if self.predict_delta:
            effective_update = update * gate if gate is not None else update
            if deviation_prob is not None:
                effective_update = effective_update * deviation_prob
            pred = last + effective_update
        else:
            effective_update = update
            pred = update
        pred_global = (
            pred[:, : self.global_latent_dim] if self.split_global_local else None
        )
        pred_local = (
            pred[:, self.global_latent_dim :] if self.split_global_local else None
        )
        pred_control = (
            self.control_out(hidden) if self.control_out is not None else None
        )
        return {
            "pred_latent": pred,
            "pred_global": pred_global,
            "pred_local": pred_local,
            "pred_control": pred_control,
            "delta": update,
            "global_delta": global_delta,
            "local_delta": local_delta,
            "effective_delta": effective_update,
            "gate": gate,
            "global_gate": global_gate if self.split_global_local else None,
            "local_gate": local_gate if self.split_global_local else None,
            "last_global": last_global,
            "last_local": last_local,
            "deviation_logit": deviation_logit,
            "deviation_prob": deviation_prob,
        }

    def enable_direct_action(
        self, action_dim: int, *, action_scale: float = 1.0
    ) -> None:
        action_dim = int(action_dim)
        if action_dim <= 0:
            raise ValueError(
                "action_dim must be positive for direct action conditioning."
            )
        if self.action_in is None or self.action_dim != action_dim:
            self.action_dim = action_dim
            self.action_in = nn.Linear(action_dim, self.d_model).to(
                self.latent_in.weight.device
            )
            nn.init.zeros_(self.action_in.weight)
            nn.init.zeros_(self.action_in.bias)
        self.action_scale = float(action_scale)

    def rollout(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None,
        future_controls: torch.Tensor,
        slow_seq: torch.Tensor | None = None,
        future_slow: torch.Tensor | None = None,
    ) -> torch.Tensor:
        preds = []
        cur_latents = latent_seq
        cur_controls = control_seq
        cur_slow = slow_seq
        horizon = future_controls.shape[1]
        for step in range(horizon):
            next_ctrl = (
                future_controls[:, step, :] if future_controls is not None else None
            )
            pred = self.forward(cur_latents, cur_controls, cur_slow, next_ctrl)[
                "pred_latent"
            ]
            preds.append(pred)
            cur_latents = torch.cat([cur_latents[:, 1:, :], pred[:, None, :]], dim=1)
            if cur_controls is not None:
                cur_controls = torch.cat(
                    [cur_controls[:, 1:, :], next_ctrl[:, None, :]], dim=1
                )
            if cur_slow is not None and future_slow is not None:
                next_slow = future_slow[:, step : step + 1, :]
                cur_slow = torch.cat([cur_slow[:, 1:, :], next_slow], dim=1)
        return torch.stack(preds, dim=1)

    def loss(
        self,
        pred_latent: torch.Tensor,
        target_latent: torch.Tensor,
        *,
        last_latent: torch.Tensor | None = None,
        global_delta: torch.Tensor | None = None,
        deviation_logit: torch.Tensor | None = None,
        deviation_target_threshold: float = 0.0,
        deviation_loss_weight: float = 0.0,
        deviation_focus_weight: float = 0.0,
        global_delta_l2_weight: float = 0.0,
        global_latent_dim: int = 0,
        global_loss_weight: float = 1.0,
        local_loss_weight: float = 1.0,
        pred_control: torch.Tensor | None = None,
        target_control: torch.Tensor | None = None,
        control_loss_weight: float = 0.0,
        tempo_control_weight: float = 1.0,
        density_control_weight: float = 1.0,
        instrumentation_control_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        global_mse = torch.zeros((), device=pred_latent.device)
        local_mse = torch.zeros((), device=pred_latent.device)
        if global_latent_dim > 0 and global_latent_dim < pred_latent.shape[-1]:
            pred_global = pred_latent[:, :global_latent_dim]
            pred_local = pred_latent[:, global_latent_dim:]
            target_global = target_latent[:, :global_latent_dim]
            target_local = target_latent[:, global_latent_dim:]
            global_mse = F.mse_loss(pred_global, target_global)
            local_mse = F.mse_loss(pred_local, target_local)
            mse = (
                float(global_loss_weight) * global_mse
                + float(local_loss_weight) * local_mse
            )
        else:
            mse = F.mse_loss(pred_latent, target_latent)
        cosine = 1.0 - F.cosine_similarity(pred_latent, target_latent, dim=-1).mean()
        loss = mse + 0.1 * cosine
        deviation_bce = torch.zeros((), device=pred_latent.device)
        target_deviation_rate = torch.zeros((), device=pred_latent.device)
        pred_deviation_rate = torch.zeros((), device=pred_latent.device)
        global_delta_l2 = torch.zeros((), device=pred_latent.device)
        control_loss = torch.zeros((), device=pred_latent.device)
        tempo_control_loss = torch.zeros((), device=pred_latent.device)
        density_control_loss = torch.zeros((), device=pred_latent.device)
        instrumentation_control_loss = torch.zeros((), device=pred_latent.device)
        control_mse = torch.zeros((), device=pred_latent.device)
        control_bce = torch.zeros((), device=pred_latent.device)
        if last_latent is not None:
            residual_norm = torch.linalg.vector_norm(
                target_latent - last_latent, dim=-1
            )
            deviation_target = (residual_norm >= float(deviation_target_threshold)).to(
                dtype=pred_latent.dtype
            )
            target_deviation_rate = deviation_target.mean()
            if deviation_focus_weight > 0:
                weights = 1.0 + float(deviation_focus_weight) * deviation_target
                weighted_sqerr = ((pred_latent - target_latent) ** 2) * weights[:, None]
                mse = weighted_sqerr.mean()
                loss = mse + 0.1 * cosine
            if deviation_logit is not None and deviation_loss_weight > 0:
                pos = deviation_target.mean().clamp_min(1e-4)
                neg = (1.0 - deviation_target).mean().clamp_min(1e-4)
                pos_weight = (neg / pos).clamp_min(1.0)
                deviation_bce = F.binary_cross_entropy_with_logits(
                    deviation_logit.squeeze(-1),
                    deviation_target,
                    pos_weight=pos_weight,
                )
                pred_deviation_rate = torch.sigmoid(deviation_logit).mean()
                loss = loss + float(deviation_loss_weight) * deviation_bce
        if global_delta is not None and global_delta_l2_weight > 0:
            global_delta_l2 = global_delta.pow(2).mean()
            loss = loss + float(global_delta_l2_weight) * global_delta_l2
        if (
            pred_control is not None
            and target_control is not None
            and control_loss_weight > 0
        ):
            tempo_control_loss = F.mse_loss(pred_control[:, :1], target_control[:, :1])
            density_control_loss = F.mse_loss(
                pred_control[:, 1:2], target_control[:, 1:2]
            )
            control_mse = (
                float(tempo_control_weight) * tempo_control_loss
                + float(density_control_weight) * density_control_loss
            )
            if pred_control.shape[-1] > 2:
                control_bce = float(
                    instrumentation_control_weight
                ) * F.binary_cross_entropy_with_logits(
                    pred_control[:, 2:],
                    target_control[:, 2:],
                )
                instrumentation_control_loss = control_bce
            control_loss = control_mse + control_bce
            loss = loss + float(control_loss_weight) * control_loss
        return {
            "loss": loss,
            "mse": mse,
            "global_mse": global_mse,
            "local_mse": local_mse,
            "cosine": cosine,
            "control_loss": control_loss,
            "tempo_control_loss": tempo_control_loss,
            "density_control_loss": density_control_loss,
            "instrumentation_control_loss": instrumentation_control_loss,
            "control_mse": control_mse,
            "control_bce": control_bce,
            "deviation_bce": deviation_bce,
            "target_deviation_rate": target_deviation_rate,
            "pred_deviation_rate": pred_deviation_rate,
            "global_delta_l2": global_delta_l2,
        }
