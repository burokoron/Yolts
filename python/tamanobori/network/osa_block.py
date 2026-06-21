from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tamanobori.network.config import NetworkConfig
from tamanobori.network.effective_se import EffectiveSE


class OSABlock(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config
        layers = config.layers_per_osa_block

        self.conv_layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    config.channels,
                    config.channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(config.channels),
            )
            for _ in range(layers)
        )

        concat_in_channels = (layers + 1) * config.channels
        self.concat_conv = nn.Conv2d(
            concat_in_channels,
            config.channels,
            kernel_size=1,
            bias=False,
        )
        self.concat_bn = nn.BatchNorm2d(config.channels)
        self.effective_se = EffectiveSE(config.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        outputs = [x0]

        for conv_layer in self.conv_layers:
            x = F.silu(conv_layer(x))
            outputs.append(x)

        x = torch.cat(outputs, dim=1)
        x = self.concat_bn(self.concat_conv(x))
        x = self.effective_se(x)
        return F.silu(x0 + x)
