from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhraseDynamicsModel(nn.Module):
    def __init__(
        self,
        *,
        phrase_latent_dim: int,
        control_dim: int,
        member_control_dim: int = 0,
        member_pattern_dim: int = 0,
        contrastive_dim: int = 0,
        d_model: int = 128,
        n_heads: int = 4,
        depth: int = 2,
        dropout: float = 0.0,
        predict_delta: bool = True,
        aux_slow_dim: int = 0,
        aux_phrase_dim: int = 0,
        model_type: str = "transformer",
        slow_bridge_mode: str = "direct",
        stoch_latent_dim: int = 32,
        posterior_target_mode: str = "phrase",
        detach_slow_from_phrase_head: bool = False,
    ):
        super().__init__()
        self.phrase_latent_dim = int(phrase_latent_dim)
        self.control_dim = int(control_dim)
        self.member_control_dim = int(member_control_dim)
        self.member_pattern_dim = int(member_pattern_dim)
        self.contrastive_dim = int(contrastive_dim)
        self.d_model = int(d_model)
        self.predict_delta = bool(predict_delta)
        self.aux_slow_dim = int(aux_slow_dim)
        self.aux_phrase_dim = int(aux_phrase_dim)
        self.model_type = str(model_type)
        self.slow_bridge_mode = str(slow_bridge_mode)
        self.stoch_latent_dim = int(stoch_latent_dim)
        self.posterior_target_mode = str(posterior_target_mode)
        self.detach_slow_from_phrase_head = bool(detach_slow_from_phrase_head)
        if self.model_type not in {"transformer", "rssm", "rssm_stochastic", "rssm_hybrid", "stochastic_slow"}:
            raise ValueError(f"Unsupported model_type: {self.model_type}")
        if self.slow_bridge_mode not in {"direct", "residual_last"}:
            raise ValueError(f"Unsupported slow_bridge_mode: {self.slow_bridge_mode}")
        if self.posterior_target_mode not in {"phrase", "slow", "both"}:
            raise ValueError(f"Unsupported posterior_target_mode: {self.posterior_target_mode}")
        if self.model_type in {"rssm_stochastic", "rssm_hybrid", "stochastic_slow"} and self.stoch_latent_dim <= 0:
            raise ValueError("stochastic models require stoch_latent_dim > 0.")
        if self.model_type == "stochastic_slow" and self.aux_slow_dim <= 0:
            raise ValueError("stochastic_slow requires aux_slow_dim > 0.")

        if self.model_type in {"transformer", "stochastic_slow"}:
            self.latent_in = nn.Linear(self.phrase_latent_dim, self.d_model)
            self.control_in = nn.Linear(self.control_dim, self.d_model) if self.control_dim > 0 else None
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
            self.out = nn.Linear(
                self.d_model if self.model_type == "transformer" else self.d_model + self.aux_slow_dim + self.stoch_latent_dim,
                self.phrase_latent_dim,
            )
            self.rnn = None
            self.rnn_in = None
            self.rnn_norm = None
            self.rssm_out = None
            if self.model_type == "stochastic_slow":
                self.prior_net = nn.Linear(self.d_model, self.stoch_latent_dim * 2)
                posterior_in_dim = self.phrase_latent_dim
                if self.posterior_target_mode == "slow":
                    posterior_in_dim = self.aux_slow_dim
                elif self.posterior_target_mode == "both":
                    posterior_in_dim = self.phrase_latent_dim + self.aux_slow_dim
                self.posterior_in = nn.Linear(posterior_in_dim, self.d_model)
                self.posterior_net = nn.Linear(self.d_model * 2, self.stoch_latent_dim * 2)
                self.slow_stoch_out = nn.Linear(self.d_model + self.stoch_latent_dim, self.aux_slow_dim)
            else:
                self.prior_net = None
                self.posterior_net = None
                self.posterior_in = None
                self.slow_stoch_out = None
            self.rnn_cell_in = None
            self.rnn_cell = None
        else:
            self.latent_in = None
            self.control_in = None
            self.transformer = None
            self.norm = None
            self.out = None
            if self.model_type == "rssm_hybrid":
                self.rnn_in = None
                self.rnn = None
                self.rnn_norm = nn.LayerNorm(self.d_model)
                self.rnn_cell_in = nn.Linear(self.phrase_latent_dim + self.control_dim + self.stoch_latent_dim, self.d_model)
                self.rnn_cell = nn.GRUCell(self.d_model, self.d_model)
            else:
                self.rnn_in = nn.Linear(self.phrase_latent_dim + self.control_dim, self.d_model)
                self.rnn = nn.GRU(
                    input_size=self.d_model,
                    hidden_size=self.d_model,
                    num_layers=int(depth),
                    batch_first=True,
                    dropout=float(dropout) if int(depth) > 1 else 0.0,
                )
                self.rnn_norm = nn.LayerNorm(self.d_model)
            self.rnn_cell_in = None
            self.rnn_cell = None
            self.slow_stoch_out = None
            out_dim = self.d_model + self.aux_slow_dim
            if self.model_type in {"rssm_stochastic", "rssm_hybrid"}:
                self.prior_net = nn.Linear(self.d_model, self.stoch_latent_dim * 2)
                self.posterior_in = nn.Linear(self.phrase_latent_dim, self.d_model)
                self.posterior_net = nn.Linear(self.d_model * 2, self.stoch_latent_dim * 2)
                out_dim += self.stoch_latent_dim
            else:
                self.prior_net = None
                self.posterior_in = None
                self.posterior_net = None
            self.rssm_out = nn.Linear(out_dim, self.phrase_latent_dim)
        self.slow_out = (
            nn.Linear(self.d_model, self.aux_slow_dim)
            if self.aux_slow_dim > 0 and self.model_type != "stochastic_slow"
            else None
        )
        self.aux_phrase_out = nn.Linear(self.d_model, self.aux_phrase_dim) if self.aux_phrase_dim > 0 else None
        self.control_out = nn.Linear(self.d_model, self.control_dim) if self.control_dim > 0 else None
        self.member_control_out = nn.Linear(self.d_model, self.member_control_dim) if self.member_control_dim > 0 else None
        self.member_pattern_out = nn.Linear(self.d_model, self.member_pattern_dim) if self.member_pattern_dim > 0 else None
        self.contrastive_query_out = nn.Linear(self.d_model, self.contrastive_dim) if self.contrastive_dim > 0 else None
        self.contrastive_target_in = (
            nn.Linear(self.phrase_latent_dim, self.contrastive_dim) if self.contrastive_dim > 0 else None
        )

    @staticmethod
    def _split_stats(stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = torch.chunk(stats, 2, dim=-1)
        logvar = logvar.clamp(min=-8.0, max=8.0)
        return mean, logvar

    @staticmethod
    def _sample_diag_gaussian(mean: torch.Tensor, logvar: torch.Tensor, *, sample: bool) -> torch.Tensor:
        if not sample:
            return mean
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    @staticmethod
    def _kl_diag_gaussians(
        posterior_mean: torch.Tensor,
        posterior_logvar: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_logvar: torch.Tensor,
    ) -> torch.Tensor:
        posterior_var = torch.exp(posterior_logvar)
        prior_var = torch.exp(prior_logvar)
        kl = 0.5 * (
            prior_logvar
            - posterior_logvar
            + (posterior_var + (posterior_mean - prior_mean) ** 2) / prior_var
            - 1.0
        )
        return kl.sum(dim=-1).mean()

    def forward(
        self,
        latent_seq: torch.Tensor,
        control_seq: torch.Tensor | None = None,
        aux_slow_context_seq: torch.Tensor | None = None,
        target_latent: torch.Tensor | None = None,
        sample: bool = True,
    ) -> Dict[str, torch.Tensor]:
        out = {
            "delta": None,
        }
        if self.model_type in {"transformer", "stochastic_slow"}:
            x = self.latent_in(latent_seq)
            if self.control_in is not None and control_seq is not None:
                x = x + self.control_in(control_seq)
            T = x.shape[1]
            mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
            h = self.transformer(x, mask=mask)
            hidden = self.norm(h[:, -1, :])
        elif self.model_type == "rssm_hybrid":
            batch, steps, _ = latent_seq.shape
            if control_seq is None:
                if self.control_dim > 0:
                    control_seq = torch.zeros(
                        batch,
                        steps,
                        self.control_dim,
                        device=latent_seq.device,
                        dtype=latent_seq.dtype,
                    )
                else:
                    control_seq = latent_seq.new_zeros(batch, steps, 0)
            deter = torch.zeros((batch, self.d_model), device=latent_seq.device, dtype=latent_seq.dtype)
            stoch = torch.zeros((batch, self.stoch_latent_dim), device=latent_seq.device, dtype=latent_seq.dtype)
            context_kls = []
            for step_idx in range(steps):
                step_in = torch.cat([latent_seq[:, step_idx, :], control_seq[:, step_idx, :], stoch], dim=-1)
                deter = self.rnn_cell(self.rnn_cell_in(step_in), deter)
                deter = self.rnn_norm(deter)
                prior_mean_ctx, prior_logvar_ctx = self._split_stats(self.prior_net(deter))
                posterior_ctx = self.posterior_net(torch.cat([deter, self.posterior_in(latent_seq[:, step_idx, :])], dim=-1))
                posterior_mean_ctx, posterior_logvar_ctx = self._split_stats(posterior_ctx)
                stoch = self._sample_diag_gaussian(posterior_mean_ctx, posterior_logvar_ctx, sample=sample)
                context_kls.append(
                    self._kl_diag_gaussians(
                        posterior_mean_ctx,
                        posterior_logvar_ctx,
                        prior_mean_ctx,
                        prior_logvar_ctx,
                    )
                )
            hidden = deter
            out["context_kl_loss"] = (
                torch.stack(context_kls).mean() if context_kls else torch.zeros((), device=latent_seq.device)
            )
        else:
            if control_seq is None:
                if self.control_dim > 0:
                    control_seq = torch.zeros(
                        latent_seq.shape[0],
                        latent_seq.shape[1],
                        self.control_dim,
                        device=latent_seq.device,
                        dtype=latent_seq.dtype,
                    )
                else:
                    control_seq = latent_seq.new_zeros(latent_seq.shape[0], latent_seq.shape[1], 0)
            rnn_in = torch.cat([latent_seq, control_seq], dim=-1)
            rnn_in = self.rnn_in(rnn_in)
            _, h_n = self.rnn(rnn_in)
            hidden = self.rnn_norm(h_n[-1])

        pred_slow = None
        if self.model_type == "stochastic_slow":
            prior_mean, prior_logvar = self._split_stats(self.prior_net(hidden))
            prior_stoch_state = self._sample_diag_gaussian(prior_mean, prior_logvar, sample=sample)
            prior_pred_slow = self.slow_stoch_out(torch.cat([hidden, prior_stoch_state], dim=-1))
            if self.slow_bridge_mode == "residual_last":
                if aux_slow_context_seq is None:
                    raise ValueError("slow_bridge_mode=residual_last requires aux_slow_context_seq.")
                prior_pred_slow = aux_slow_context_seq[:, -1, :] + prior_pred_slow
            prior_phrase_slow = prior_pred_slow.detach() if self.detach_slow_from_phrase_head else prior_pred_slow
            prior_phrase_features = [hidden, prior_phrase_slow, prior_stoch_state]
            prior_update = self.out(torch.cat(prior_phrase_features, dim=-1))
            last = latent_seq[:, -1, :]
            prior_pred_phrase = last + prior_update if self.predict_delta else prior_update
            if target_latent is not None:
                posterior_in = self.posterior_in(target_latent)
                posterior_stats = self.posterior_net(torch.cat([hidden, posterior_in], dim=-1))
                posterior_mean, posterior_logvar = self._split_stats(posterior_stats)
                stoch_state = self._sample_diag_gaussian(posterior_mean, posterior_logvar, sample=sample)
                kl_loss = self._kl_diag_gaussians(
                    posterior_mean,
                    posterior_logvar,
                    prior_mean,
                    prior_logvar,
                )
            else:
                posterior_mean = None
                posterior_logvar = None
                stoch_state = self._sample_diag_gaussian(prior_mean, prior_logvar, sample=sample)
                kl_loss = None
            pred_slow = self.slow_stoch_out(torch.cat([hidden, stoch_state], dim=-1))
            if self.slow_bridge_mode == "residual_last":
                if aux_slow_context_seq is None:
                    raise ValueError("slow_bridge_mode=residual_last requires aux_slow_context_seq.")
                pred_slow = aux_slow_context_seq[:, -1, :] + pred_slow
            out["pred_slow_latent"] = pred_slow
            out["prior_pred_slow_latent"] = prior_pred_slow
            out["prior_mean"] = prior_mean
            out["prior_logvar"] = prior_logvar
            out["prior_stoch_state"] = prior_stoch_state
            out["posterior_mean"] = posterior_mean
            out["posterior_logvar"] = posterior_logvar
            out["stoch_state"] = stoch_state
            out["kl_loss"] = kl_loss
        elif self.slow_out is not None:
            pred_slow = self.slow_out(hidden)
            if self.slow_bridge_mode == "residual_last":
                if aux_slow_context_seq is None:
                    raise ValueError("slow_bridge_mode=residual_last requires aux_slow_context_seq.")
                if aux_slow_context_seq.shape[-1] != self.aux_slow_dim:
                    raise ValueError(
                        f"Expected aux_slow_context_seq dim {self.aux_slow_dim}, got {aux_slow_context_seq.shape[-1]}."
                    )
                pred_slow = aux_slow_context_seq[:, -1, :] + pred_slow
            out["pred_slow_latent"] = pred_slow
        if self.model_type == "transformer":
            update = self.out(hidden)
            last = latent_seq[:, -1, :]
            pred = last + update if self.predict_delta else update
            out["delta"] = update
        elif self.model_type == "stochastic_slow":
            phrase_slow = pred_slow.detach() if self.detach_slow_from_phrase_head else pred_slow
            phrase_features = [hidden, phrase_slow, out["stoch_state"]]
            update = self.out(torch.cat(phrase_features, dim=-1))
            last = latent_seq[:, -1, :]
            pred = last + update if self.predict_delta else update
            out["delta"] = update
            out["prior_pred_phrase_latent"] = prior_pred_phrase
            out["prior_delta"] = prior_update
        else:
            phrase_features = [hidden]
            if pred_slow is not None:
                phrase_features.append(pred_slow)
            prior_mean = None
            prior_logvar = None
            posterior_mean = None
            posterior_logvar = None
            stoch_state = None
            kl_loss = None
            if self.model_type in {"rssm_stochastic", "rssm_hybrid"}:
                prior_mean, prior_logvar = self._split_stats(self.prior_net(hidden))
                if target_latent is not None:
                    posterior_in = self.posterior_in(target_latent)
                    posterior_stats = self.posterior_net(torch.cat([hidden, posterior_in], dim=-1))
                    posterior_mean, posterior_logvar = self._split_stats(posterior_stats)
                    stoch_state = self._sample_diag_gaussian(posterior_mean, posterior_logvar, sample=sample)
                    kl_loss = self._kl_diag_gaussians(
                        posterior_mean,
                        posterior_logvar,
                        prior_mean,
                        prior_logvar,
                    )
                else:
                    stoch_state = self._sample_diag_gaussian(prior_mean, prior_logvar, sample=sample)
                phrase_features.append(stoch_state)
                out["prior_mean"] = prior_mean
                out["prior_logvar"] = prior_logvar
                out["posterior_mean"] = posterior_mean
                out["posterior_logvar"] = posterior_logvar
                out["stoch_state"] = stoch_state
                context_kl = out.get("context_kl_loss")
                if context_kl is None:
                    out["kl_loss"] = kl_loss
                elif kl_loss is None:
                    out["kl_loss"] = context_kl
                else:
                    out["kl_loss"] = kl_loss + context_kl
            phrase_features = torch.cat(phrase_features, dim=-1)
            update = self.rssm_out(phrase_features)
            last = latent_seq[:, -1, :]
            pred = last + update if self.predict_delta else update
            out["delta"] = update
        out["pred_phrase_latent"] = pred
        out["hidden_state"] = hidden
        if self.aux_phrase_out is not None:
            out["pred_aux_phrase_latent"] = self.aux_phrase_out(hidden)
        if self.control_out is not None:
            out["pred_control"] = self.control_out(hidden)
        if self.member_control_out is not None:
            out["pred_member_control"] = self.member_control_out(hidden)
        if self.member_pattern_out is not None:
            out["pred_member_pattern"] = self.member_pattern_out(hidden)
        if self.contrastive_query_out is not None:
            out["pred_contrastive_query"] = self.contrastive_query_out(hidden)
        return out

    def project_contrastive_target(self, target_phrase_latent: torch.Tensor) -> torch.Tensor:
        if self.contrastive_target_in is None:
            raise ValueError("Contrastive target projection requested but contrastive_dim <= 0.")
        return self.contrastive_target_in(target_phrase_latent)

    def loss(self, pred_phrase_latent: torch.Tensor, target_phrase_latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        mse = F.mse_loss(pred_phrase_latent, target_phrase_latent)
        cosine = 1.0 - F.cosine_similarity(pred_phrase_latent, target_phrase_latent, dim=-1).mean()
        loss = mse + 0.1 * cosine
        return {
            "loss": loss,
            "mse": mse,
            "cosine": cosine,
        }
