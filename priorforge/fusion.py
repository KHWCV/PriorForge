"""Occupancy-aware multi-scale Cross-Gated Fusion (CGF) module (Eq. 6)."""

import torch
import torch.nn as nn


class CrossGatedFusion(nn.Module):
    """Injects color-invariant BEV geometry into visual features at observed locations."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.gate = nn.Conv2d(channels * 2 + 1, channels, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self,
        visual: torch.Tensor,
        geometry: torch.Tensor,
        occupancy: torch.Tensor,
    ) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(torch.cat((visual, geometry, occupancy), dim=1)))
        return visual + gate * occupancy * geometry
