"""Lossless packing of global, track, and local hierarchical codec states."""

import torch
from torch import nn
from .hierarchical_codec import HierarchicalLatent
from ..training.codec_experiment import objective


class HierarchicalCodecAdapter(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.codec = codec
        self.global_latent_dim = codec.global_dim
        self.latent_dim = (
            codec.global_dim
            + codec.tracks * codec.track_dim
            + codec.tracks * codec.local_tokens * codec.local_dim
        )

    def encoder(self, x):
        return {"latent": self.codec.flatten(self.codec.encode(x))}

    def unpack(self, z):
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected [B,{self.latent_dim}]")
        c = self.codec
        g = c.global_dim
        t = g + c.tracks * c.track_dim
        return HierarchicalLatent(
            z[:, :g],
            z[:, g:t].reshape(-1, c.tracks, c.track_dim),
            z[:, t:].reshape(-1, c.tracks, c.local_tokens, c.local_dim),
        )

    def decoder(self, z):
        return self.codec.decode(self.unpack(z))

    def activity_onset_loss(self, logits, target):
        return {"loss": objective(logits, target)}
