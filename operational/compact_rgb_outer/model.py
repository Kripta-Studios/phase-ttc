"""Small teacher-free causal RGB producer and phase head."""

from __future__ import annotations

import torch
from torch import nn


class CompactRGBProducer(nn.Module):
    """Encode three right-aligned 32x32 luminance frames into 16 features."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.SiLU(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class PhaseModel(nn.Module):
    """Predict official phase directly from G10, optionally plus raw RGB."""

    def __init__(self, rgb: bool) -> None:
        super().__init__()
        self.producer = CompactRGBProducer() if rgb else None
        width = 26 if rgb else 10
        self.head = nn.Sequential(
            nn.Linear(width, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, images: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        values = geometry
        if self.producer is not None:
            # Input is fixed uint8-derived luminance. No fitted image normalization.
            values = torch.cat((self.producer(images.float().div(255.0).sub(0.5)), geometry), 1)
        return self.head(values).squeeze(1)
