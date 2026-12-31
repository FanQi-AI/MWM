import torch
import torch.nn as nn


class SegmentDecoder(nn.Module):
    def __init__(
        self,
        *,
        n_tracks: int = 6,
        n_steps: int = 32,
        pitch_dim: int = 128,
        feature_channels: int = 3,
        hidden_dim: int = 128,
        latent_dim: int = 256,
    ):
        super().__init__()
        self.n_tracks = int(n_tracks)
        self.n_steps = int(n_steps)
        self.pitch_dim = int(pitch_dim)
        self.feature_channels = int(feature_channels)

        channels = int(hidden_dim)
        self.seed_channels = channels * 4
        self.seed_h = self.n_steps // 8
        self.seed_w = self.pitch_dim // 8
        seed_dim = self.seed_channels * self.seed_h * self.seed_w

        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, channels * 8),
            nn.GELU(),
            nn.LayerNorm(channels * 8),
            nn.Linear(channels * 8, seed_dim),
            nn.GELU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(self.seed_channels, channels * 2, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, channels * 2),
            nn.GELU(),
            nn.ConvTranspose2d(channels * 2, channels, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.ConvTranspose2d(channels, self.n_tracks * self.feature_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        x = self.from_latent(latents)
        x = x.view(latents.shape[0], self.seed_channels, self.seed_h, self.seed_w)
        x = self.deconv(x)
        batch = latents.shape[0]
        return x.view(batch, self.n_tracks, self.feature_channels, self.n_steps, self.pitch_dim).permute(0, 1, 3, 4, 2)
