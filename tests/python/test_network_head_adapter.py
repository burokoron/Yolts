from __future__ import annotations

import pytest
import torch

from tamanobori.network import HeadAdapter, NetworkConfig
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM


def _make_config(*, channels: int = 128, adapter_channels: int = 128) -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=channels,
        adapter_channels=adapter_channels,
    )


def _random_adapter_input(batch_size: int, channels: int) -> torch.Tensor:
    return torch.randn(batch_size, channels, BOARD_SIZE, BOARD_SIZE)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("channels", [64, 128])
@pytest.mark.parametrize("adapter_channels", [64, 128])
def test_head_adapter_output_shape(
    batch_size: int,
    channels: int,
    adapter_channels: int,
) -> None:
    config = _make_config(channels=channels, adapter_channels=adapter_channels)
    adapter = HeadAdapter(config)
    x = _random_adapter_input(batch_size, channels)

    output = adapter(x)

    assert output.shape == (batch_size, adapter_channels, BOARD_SIZE, BOARD_SIZE)


def test_head_adapter_projects_channels() -> None:
    config = _make_config(channels=64, adapter_channels=128)
    adapter = HeadAdapter(config)

    assert adapter.conv3x3.in_channels == 64
    assert adapter.conv3x3.out_channels == 128
    assert adapter.conv1x1.in_channels == 128
    assert adapter.conv1x1.out_channels == 128


def test_network_config_adapter_channels_default() -> None:
    config = NetworkConfig.default()

    assert config.adapter_channels == 128
