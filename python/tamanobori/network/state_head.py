from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tamanobori.network.config import NetworkConfig
from tamanobori.versions import BOARD_SQUARES


class StateHead(nn.Module):
    def __init__(self, config: NetworkConfig, output_size: int) -> None:
        super().__init__()
        self.config = config

        self.conv1x1 = nn.Conv2d(
            in_channels=config.adapter_channels,
            out_channels=config.state_head_channels,
            kernel_size=1,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(config.state_head_channels)

        flatten_dim = config.state_head_channels * BOARD_SQUARES
        self.fc1 = nn.Linear(flatten_dim, config.state_head_hidden_dim)
        self.fc2 = nn.Linear(config.state_head_hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn(self.conv1x1(x)))
        x = x.reshape(x.size(0), -1)
        x = F.silu(self.fc1(x))
        output = self.fc2(x)
        assert output.shape == (x.size(0), self.fc2.out_features)
        return output
