from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import SegmentDecoder
from .encoder import SegmentEncoder


class MusicSegmentCodec(nn.Module):
    def __init__(
        self,
        *,
        n_tracks: int = 6,
        n_steps: int = 32,
        pitch_dim: int = 128,
        feature_channels: int = 3,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        global_latent_dim: int = 0,
        activity_pos_weight: float = 12.0,
        onset_loss_weight: float = 1.5,
        sustain_loss_weight: float = 1.0,
        velocity_loss_weight: float = 1.0,
        density_loss_weight: float = 2.0,
        sustain_context_weight: float = 0.5,
        density_excess_only: bool = True,
        activity_gamma: float = 0.0,
    ):
        super().__init__()
        self.activity_pos_weight = float(activity_pos_weight)
        self.onset_loss_weight = float(onset_loss_weight)
        self.sustain_loss_weight = float(sustain_loss_weight)
        self.velocity_loss_weight = float(velocity_loss_weight)
        self.density_loss_weight = float(density_loss_weight)
        self.sustain_context_weight = float(sustain_context_weight)
        self.density_excess_only = bool(density_excess_only)
        self.activity_gamma = float(activity_gamma)
        self.global_latent_dim = int(global_latent_dim)
        self.local_latent_dim = int(latent_dim) - self.global_latent_dim
        self.encoder = SegmentEncoder(
            n_tracks=n_tracks,
            n_steps=n_steps,
            pitch_dim=pitch_dim,
            feature_channels=feature_channels,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            global_latent_dim=global_latent_dim,
        )
        self.decoder = SegmentDecoder(
            n_tracks=n_tracks,
            n_steps=n_steps,
            pitch_dim=pitch_dim,
            feature_channels=feature_channels,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
        )

    def activity_onset_loss(
        self,
        recon_logits: torch.Tensor,
        target: torch.Tensor,
        *,
        onset_weight: float = 1.0,
        activity_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        onset_target = target[..., 0]
        sustain_target = target[..., 1]
        activity_target = ((onset_target + sustain_target) > 0).to(dtype=target.dtype)
        onset_logits = recon_logits[..., 0]
        sustain_logits = recon_logits[..., 1]
        pos_weight = torch.full(
            (1,),
            self.activity_pos_weight,
            dtype=target.dtype,
            device=target.device,
        )
        onset_bce = F.binary_cross_entropy_with_logits(
            onset_logits,
            onset_target,
            pos_weight=pos_weight,
        )
        onset_prob = torch.sigmoid(onset_logits)
        sustain_prob = torch.sigmoid(sustain_logits)
        # Approximate note activity as the probability that either onset or sustain is active.
        activity_prob = 1.0 - (1.0 - onset_prob) * (1.0 - sustain_prob)
        activity_prob = activity_prob.clamp(min=1e-6, max=1.0 - 1e-6)
        activity_bce = F.binary_cross_entropy(
            activity_prob,
            activity_target,
            weight=torch.where(activity_target > 0, pos_weight, torch.ones_like(activity_target)),
        )
        loss = float(onset_weight) * onset_bce + float(activity_weight) * activity_bce
        return {
            "loss": loss,
            "onset_bce": onset_bce,
            "activity_bce": activity_bce,
        }

    def loss_terms(self, recon_logits: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        onset_target = target[..., 0]
        sustain_target = target[..., 1]
        velocity_target = target[..., 2]
        activity_target = ((onset_target + sustain_target) > 0).to(dtype=target.dtype)
        onset_logits = recon_logits[..., 0]
        sustain_logits = recon_logits[..., 1]
        velocity_logits = recon_logits[..., 2]
        pos_weight = torch.full(
            (1,),
            self.activity_pos_weight,
            dtype=target.dtype,
            device=target.device,
        )
        onset_bce_raw = F.binary_cross_entropy_with_logits(
            onset_logits,
            onset_target,
            pos_weight=pos_weight,
            reduction="none",
        )
        sustain_bce_raw = F.binary_cross_entropy_with_logits(
            sustain_logits,
            sustain_target,
            pos_weight=pos_weight,
            reduction="none",
        )
        if self.activity_gamma > 0:
            onset_probs = torch.sigmoid(onset_logits)
            sustain_probs = torch.sigmoid(sustain_logits)
            onset_pt = torch.where(onset_target > 0, onset_probs, 1.0 - onset_probs)
            sustain_pt = torch.where(sustain_target > 0, sustain_probs, 1.0 - sustain_probs)
            onset_bce = (onset_bce_raw * (1.0 - onset_pt).pow(self.activity_gamma)).mean()
            sustain_bce = (sustain_bce_raw * (1.0 - sustain_pt).pow(self.activity_gamma)).mean()
        else:
            onset_bce = onset_bce_raw.mean()
            sustain_bce = sustain_bce_raw.mean()
        activity_bce = self.onset_loss_weight * onset_bce + self.sustain_loss_weight * sustain_bce

        onset_recon = torch.sigmoid(onset_logits)
        sustain_recon = torch.sigmoid(sustain_logits)
        velocity_recon = torch.sigmoid(velocity_logits)
        active_mask = activity_target
        active_count = active_mask.sum().clamp_min(1.0)
        velocity_l1 = (((velocity_recon - velocity_target).abs() * active_mask).sum() / active_count)
        velocity_l1 = self.velocity_loss_weight * velocity_l1

        prev_onset = torch.zeros_like(onset_recon)
        prev_onset[:, :, 1:, :] = onset_recon[:, :, :-1, :]
        sustain_context = torch.maximum(onset_recon, prev_onset)
        sustain_violation = (sustain_recon * (1.0 - sustain_context)).mean()

        pred_activity = torch.maximum(onset_recon, sustain_recon)
        pred_density = pred_activity.mean(dim=(1, 2, 3))
        true_density = activity_target.mean(dim=(1, 2, 3))
        density_diff = pred_density - true_density
        if self.density_excess_only:
            density_loss = density_diff.clamp_min(0.0).mean()
        else:
            density_loss = density_diff.abs().mean()

        time_smooth = (velocity_recon[:, :, 1:, :] - velocity_recon[:, :, :-1, :]).abs().mean()
        pitch_smooth = (velocity_recon[:, :, :, 1:] - velocity_recon[:, :, :, :-1]).abs().mean()
        smoothness = 0.5 * (time_smooth + pitch_smooth)

        loss = (
            activity_bce
            + velocity_l1
            + self.density_loss_weight * density_loss
            + self.sustain_context_weight * sustain_violation
            + 0.01 * smoothness
        )
        recon = torch.stack([onset_recon, sustain_recon, velocity_recon], dim=-1)
        return {
            "loss": loss,
            "activity_bce": activity_bce,
            "onset_bce": onset_bce,
            "sustain_bce": sustain_bce,
            "velocity_l1": velocity_l1,
            "density_loss": density_loss,
            "sustain_violation": sustain_violation,
            "smoothness": smoothness,
            "recon": recon,
        }

    def forward(self, segment_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.encoder(segment_tensor)
        if isinstance(enc, dict):
            z = enc["latent"]
            global_latent = enc["global_latent"]
            local_latent = enc["local_latent"]
        else:
            z = enc
            global_latent = None
            local_latent = None
        recon_logits = self.decoder(z)
        losses = self.loss_terms(recon_logits, segment_tensor)
        out = {
            "latents": z,
            "recon_logits": recon_logits,
            "recon": losses["recon"],
            "loss": losses["loss"],
            "activity_bce": losses["activity_bce"],
            "onset_bce": losses["onset_bce"],
            "sustain_bce": losses["sustain_bce"],
            "velocity_l1": losses["velocity_l1"],
            "density_loss": losses["density_loss"],
            "sustain_violation": losses["sustain_violation"],
            "smoothness": losses["smoothness"],
        }
        if global_latent is not None:
            out["global_latent"] = global_latent
            out["local_latent"] = local_latent
        return out
