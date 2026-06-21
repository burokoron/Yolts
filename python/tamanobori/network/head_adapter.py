from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tamanobori.network.config import NetworkConfig


class HeadAdapter(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config

        self.conv3x3 = nn.Conv2d(
            in_channels=config.channels,
            out_channels=config.adapter_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn3x3 = nn.BatchNorm2d(config.adapter_channels)

        self.conv1x1 = nn.Conv2d(
            in_channels=config.adapter_channels,
            out_channels=config.adapter_channels,
            kernel_size=1,
            bias=False,
        )
        self.bn1x1 = nn.BatchNorm2d(config.adapter_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn3x3(self.conv3x3(x)))
        return F.silu(self.bn1x1(self.conv1x1(x)))
