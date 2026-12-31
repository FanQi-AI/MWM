"""Hierarchical symbolic music codec prototype.

The representation keeps phrase/global, per-track and local temporal states
separate. It is deliberately independent from the v3 codec so old latent
caches and checkpoints remain reproducible.
"""

from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class HierarchicalLatent:
    global_latent: torch.Tensor  # [B,G]
    track_latents: torch.Tensor  # [B,M,T]
    local_tokens: torch.Tensor  # [B,M,L,D]


class TrackTimeTokenDecoder(nn.Module):
    """192 track/time queries attend to global, track and local latent tokens."""

    def __init__(
        self,
        tracks,
        steps,
        pitch,
        channels,
        global_dim,
        track_dim,
        local_tokens,
        local_dim,
        width=192,
        depth=3,
        heads=6,
    ):
        super().__init__()
        self.tracks, self.steps, self.pitch, self.channels = (
            tracks,
            steps,
            pitch,
            channels,
        )
        self.local_tokens = local_tokens
        self.global_in = nn.Linear(global_dim, width)
        self.track_in = nn.Linear(track_dim, width)
        self.local_in = nn.Linear(local_dim, width)
        self.track_position = nn.Parameter(torch.randn(tracks, width) * 0.02)
        self.time_position = nn.Parameter(torch.randn(steps, width) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.types = nn.Parameter(torch.randn(3, width) * 0.02)
        layer = nn.TransformerDecoderLayer(
            width,
            heads,
            width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, depth, norm=nn.LayerNorm(width))
        self.output = nn.Linear(width, pitch * channels)

    def forward(self, latent):
        b = latent.global_latent.shape[0]
        g = self.global_in(latent.global_latent)[:, None] + self.types[0]
        t = (
            self.track_in(latent.track_latents)
            + self.track_position[None]
            + self.types[1]
        )
        local_time = self.time_position.reshape(
            self.local_tokens, -1, self.time_position.shape[-1]
        ).mean(1)
        local = (
            self.local_in(latent.local_tokens)
            + self.track_position[None, :, None]
            + local_time[None, None]
            + self.types[2]
        )
        memory = torch.cat([g, t, local.flatten(1, 2)], dim=1)
        q = self.query + self.track_position[:, None] + self.time_position[None]
        q = q.reshape(1, self.tracks * self.steps, -1).expand(b, -1, -1)
        decoded = self.transformer(q, memory)
        return self.output(decoded).reshape(
            b, self.tracks, self.steps, self.pitch, self.channels
        )


class HierarchicalMusicCodec(nn.Module):
    def __init__(
        self,
        tracks=6,
        steps=32,
        pitch=128,
        channels=3,
        global_dim=256,
        track_dim=96,
        local_tokens=8,
        local_dim=128,
        hidden=256,
        local_mode="mean",
        decoder_type="flat",
        decoder_width=192,
        decoder_depth=3,
        decoder_heads=6,
    ):
        super().__init__()
        if (
            min(
                tracks,
                steps,
                pitch,
                channels,
                global_dim,
                track_dim,
                local_tokens,
                local_dim,
                hidden,
            )
            < 1
        ):
            raise ValueError("All codec dimensions must be positive")
        self.tracks, self.steps, self.pitch, self.channels = (
            tracks,
            steps,
            pitch,
            channels,
        )
        self.global_dim, self.track_dim = global_dim, track_dim
        self.local_tokens, self.local_dim = local_tokens, local_dim
        if steps % local_tokens:
            raise ValueError("steps must be divisible by local_tokens")
        if local_mode not in ("mean", "concat"):
            raise ValueError("local_mode must be 'mean' or 'concat'")
        self.local_mode = local_mode
        if decoder_type not in ("flat", "token"):
            raise ValueError("decoder_type must be flat or token")
        self.decoder_type = decoder_type
        self.track_in = nn.Linear(steps * pitch * channels, hidden)
        self.track_norm = nn.LayerNorm(hidden)
        self.track_head = nn.Linear(hidden, track_dim)
        self.global_head = nn.Sequential(
            nn.Linear(hidden * tracks, hidden * 2),
            nn.GELU(),
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, global_dim),
        )
        local_input = (
            pitch * channels
            if local_mode == "mean"
            else (steps // local_tokens) * pitch * channels
        )
        self.local_in = nn.Linear(local_input, local_dim)
        self.local_pos = nn.Parameter(torch.randn(local_tokens, local_dim) * 0.02)
        self.local_norm = nn.LayerNorm(local_dim)
        self.local_head = nn.Linear(local_dim, local_dim)
        self.global_to_track = nn.Linear(global_dim, track_dim)
        self.track_to_local = nn.Linear(track_dim, local_dim)
        if decoder_type == "flat":
            self.decoder = nn.Sequential(
                nn.Linear(
                    global_dim + tracks * track_dim + tracks * local_tokens * local_dim,
                    hidden * 4,
                ),
                nn.GELU(),
                nn.LayerNorm(hidden * 4),
                nn.Linear(hidden * 4, tracks * steps * pitch * channels),
            )
        else:
            self.decoder = TrackTimeTokenDecoder(
                tracks,
                steps,
                pitch,
                channels,
                global_dim,
                track_dim,
                local_tokens,
                local_dim,
                decoder_width,
                decoder_depth,
                decoder_heads,
            )

    def encode(self, x):
        if x.ndim != 5 or x.shape[1:] != (
            self.tracks,
            self.steps,
            self.pitch,
            self.channels,
        ):
            raise ValueError(
                f"Expected [B,{self.tracks},{self.steps},{self.pitch},{self.channels}]"
            )
        b = x.shape[0]
        track_grid = x.reshape(b, self.tracks, -1)
        track_hidden = self.track_norm(self.track_in(track_grid))
        global_latent = self.global_head(track_hidden.reshape(b, -1))
        # Global context conditions every track before local token formation.
        track = (
            self.track_head(track_hidden)
            + self.global_to_track(global_latent)[:, None, :]
        )
        local_grid = x.reshape(b, self.tracks, self.steps, self.pitch * self.channels)
        # V4.1 concat mode preserves all timesteps inside each local token.
        chunks = torch.chunk(local_grid, self.local_tokens, dim=2)
        if self.local_mode == "concat":
            local = torch.stack(
                [self.local_in(c.reshape(b, self.tracks, -1)) for c in chunks], dim=2
            )
        else:
            local = torch.stack([self.local_in(c.mean(2)) for c in chunks], dim=2)
        local = self.local_norm(local + self.local_pos[None, None])
        local = local + self.track_to_local(track)[:, :, None]
        return HierarchicalLatent(global_latent, track, self.local_head(local))

    def flatten(self, latent):
        return torch.cat(
            [
                latent.global_latent,
                latent.track_latents.flatten(1),
                latent.local_tokens.flatten(1),
            ],
            -1,
        )

    def decode(self, latent):
        if self.decoder_type == "token":
            return self.decoder(latent)
        b = latent.global_latent.shape[0]
        out = self.decoder(self.flatten(latent))
        return out.reshape(b, self.tracks, self.steps, self.pitch, self.channels)

    def forward(self, x):
        latent = self.encode(x)
        logits = self.decode(latent)
        return {"latent": latent, "logits": logits}
