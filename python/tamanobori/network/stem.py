from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tamanobori.network.config import NetworkConfig
from tamanobori.versions import BOARD_SIZE


def _validate_dual_input_features(
    features1: torch.Tensor,
    features2: torch.Tensor,
    config: NetworkConfig,
) -> None:
    if features1.ndim != 4:
        msg = f"features1 must be rank 4, got rank {features1.ndim}"
        raise ValueError(msg)
    if features2.ndim != 4:
        msg = f"features2 must be rank 4, got rank {features2.ndim}"
        raise ValueError(msg)

    batch_size = features1.shape[0]
    if features2.shape[0] != batch_size:
        msg = (
            "features1 and features2 batch sizes must match: "
            f"{features1.shape[0]} != {features2.shape[0]}"
        )
        raise ValueError(msg)

    expected_spatial = (BOARD_SIZE, BOARD_SIZE)
    if features1.shape[2:] != expected_spatial:
        msg = (
            "features1 spatial size must be "
            f"{expected_spatial}, got {tuple(features1.shape[2:])}"
        )
        raise ValueError(msg)
    if features2.shape[2:] != expected_spatial:
        msg = (
            "features2 spatial size must be "
            f"{expected_spatial}, got {tuple(features2.shape[2:])}"
        )
        raise ValueError(msg)

    if features1.shape[1] != config.features1_num:
        msg = (
            "features1 channel count must be "
            f"{config.features1_num}, got {features1.shape[1]}"
        )
        raise ValueError(msg)
    if features2.shape[1] != config.features2_num:
        msg = (
            "features2 channel count must be "
            f"{config.features2_num}, got {features2.shape[1]}"
        )
        raise ValueError(msg)


class DualInputStem(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config

        self.conv1_3x3 = nn.Conv2d(
            in_channels=config.features1_num,
            out_channels=config.channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1_3x3 = nn.BatchNorm2d(config.channels)

        self.conv1_1x1 = nn.Conv2d(
            in_channels=config.features1_num,
            out_channels=config.channels,
            kernel_size=1,
            bias=False,
        )
        self.bn1_1x1 = nn.BatchNorm2d(config.channels)

        self.conv2 = nn.Conv2d(
            in_channels=config.features2_num,
            out_channels=config.channels,
            kernel_size=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(config.channels)

    def forward(self, features1: torch.Tensor, features2: torch.Tensor) -> torch.Tensor:
        _validate_dual_input_features(features1, features2, self.config)

        branch1 = self.bn1_3x3(self.conv1_3x3(features1))
        branch2 = self.bn1_1x1(self.conv1_1x1(features1))
        branch3 = self.bn2(self.conv2(features2))

        return F.silu(branch1 + branch2 + branch3)
