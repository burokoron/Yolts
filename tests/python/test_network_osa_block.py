from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tamanobori.network import EffectiveSE, NetworkConfig, OSABlock
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM


def _make_config(*, channels: int = 128) -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=channels,
    )


def _random_osa_input(batch_size: int, channels: int) -> torch.Tensor:
    return torch.randn(batch_size, channels, BOARD_SIZE, BOARD_SIZE)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("channels", [64, 128])
def test_osa_block_output_shape(batch_size: int, channels: int) -> None:
    config = _make_config(channels=channels)
    block = OSABlock(config)
    x = _random_osa_input(batch_size, channels)

    output = block(x)

    assert output.shape == (batch_size, channels, BOARD_SIZE, BOARD_SIZE)


def test_osa_block_concat_input_channels() -> None:
    config = _make_config()
    block = OSABlock(config)

    expected = (config.layers_per_osa_block + 1) * config.channels
    assert block.concat_conv.in_channels == expected


def test_effective_se_applies_gate() -> None:
    channels = 8
    ese = EffectiveSE(channels)
    x = torch.randn(2, channels, BOARD_SIZE, BOARD_SIZE)

    with torch.no_grad():
        gate = torch.sigmoid(ese.fc(ese.pool(x)))
        expected = x * gate
        actual = ese(x)

    assert torch.allclose(expected, actual)


def _zero_osa_internal_convs(block: OSABlock) -> None:
    with torch.no_grad():
        for conv_layer in block.conv_layers:
            conv = cast(nn.Conv2d, cast(nn.Sequential, conv_layer)[0])
            conv.weight.zero_()
        block.concat_conv.weight.zero_()


def test_osa_block_identity_path_with_zeroed_convs() -> None:
    config = _make_config()
    block = OSABlock(config)
    x = _random_osa_input(batch_size=1, channels=config.channels)

    _zero_osa_internal_convs(block)
    block.eval()

    with torch.no_grad():
        expected = F.silu(x)
        actual = block(x)

    assert torch.allclose(expected, actual)


def test_osa_block_is_deterministic_in_eval_mode() -> None:
    config = _make_config()
    block = OSABlock(config)
    x = _random_osa_input(batch_size=2, channels=config.channels)

    block.eval()
    with torch.no_grad():
        first = block(x)
        second = block(x)

    assert torch.equal(first, second)


def test_network_config_layers_per_osa_block() -> None:
    config = NetworkConfig.default()

    assert config.layers_per_osa_block == 4
