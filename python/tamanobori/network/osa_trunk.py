from __future__ import annotations

import torch
import torch.nn as nn

from tamanobori.network.config import NetworkConfig
from tamanobori.network.osa_block import OSABlock


class OSATrunk(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(OSABlock(config) for _ in config.block_schedule)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x
