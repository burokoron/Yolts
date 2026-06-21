from __future__ import annotations

import torch
import torch.nn as nn

from tamanobori.network.config import NetworkConfig
from tamanobori.versions import MOVE_LABEL_PLANES, MOVE_LABEL_SIZE


class MoveLabelHead(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config

        self.conv1x1 = nn.Conv2d(
            in_channels=config.adapter_channels,
            out_channels=MOVE_LABEL_PLANES,
            kernel_size=1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1x1(x)
        return x.reshape(x.size(0), MOVE_LABEL_SIZE)
