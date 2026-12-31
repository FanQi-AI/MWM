import torch
import torch.nn as nn


class SegmentEncoder(nn.Module):
    def __init__(
        self,
        *,
        n_tracks: int = 6,
        n_steps: int = 32,
        pitch_dim: int = 128,
        feature_channels: int = 3,
        hidden_dim: int = 128,
        latent_dim: int = 256,
        global_latent_dim: int = 0,
    ):
        super().__init__()
        self.n_tracks = int(n_tracks)
        self.n_steps = int(n_steps)
        self.pitch_dim = int(pitch_dim)
        self.feature_channels = int(feature_channels)
        self.latent_dim = int(latent_dim)
        self.global_latent_dim = int(global_latent_dim)
        self.local_latent_dim = self.latent_dim - self.global_latent_dim

        channels = int(hidden_dim)
        in_channels = self.n_tracks * self.feature_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, stride=(2, 2), padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=(2, 2), padding=1),
            nn.GroupNorm(8, channels * 2),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels * 4, kernel_size=3, stride=(2, 2), padding=1),
            nn.GroupNorm(8, channels * 4),
            nn.GELU(),
        )
        conv_out_dim = (channels * 4) * (self.n_steps // 8) * (self.pitch_dim // 8)
        self.to_latent = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_dim, channels * 8),
            nn.GELU(),
            nn.LayerNorm(channels * 8),
            nn.Linear(channels * 8, latent_dim),
        )

    def forward(self, segment_tensor: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        batch = segment_tensor.shape[0]
        x = segment_tensor.permute(0, 1, 4, 2, 3).reshape(
            batch,
            self.n_tracks * self.feature_channels,
            self.n_steps,
            self.pitch_dim,
        )
        x = self.conv(x)
        latent = self.to_latent(x)
        if self.global_latent_dim > 0:
            global_latent = latent[:, : self.global_latent_dim]
            local_latent = latent[:, self.global_latent_dim :]
            return {
                "latent": latent,
                "global_latent": global_latent,
                "local_latent": local_latent,
            }
        return latent
