from __future__ import annotations

import pytest
import torch

from tamanobori.network import MoveLabelHead, NetworkConfig
from tamanobori.versions import (
    BOARD_SIZE,
    BOARD_SQUARES,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_PLANES,
    MOVE_LABEL_SIZE,
)


def _make_config(*, adapter_channels: int = 128) -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=128,
        adapter_channels=adapter_channels,
    )


def _random_adapter_features(batch_size: int, adapter_channels: int) -> torch.Tensor:
    return torch.randn(batch_size, adapter_channels, BOARD_SIZE, BOARD_SIZE)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("adapter_channels", [64, 128])
def test_move_label_head_output_shape(batch_size: int, adapter_channels: int) -> None:
    config = _make_config(adapter_channels=adapter_channels)
    head = MoveLabelHead(config)
    x = _random_adapter_features(batch_size, adapter_channels)

    output = head(x)

    assert output.shape == (batch_size, MOVE_LABEL_SIZE)


@pytest.mark.parametrize("adapter_channels", [64, 128])
def test_move_label_head_conv_channels(adapter_channels: int) -> None:
    config = _make_config(adapter_channels=adapter_channels)
    head = MoveLabelHead(config)

    assert head.conv1x1.in_channels == adapter_channels
    assert head.conv1x1.out_channels == MOVE_LABEL_PLANES
    assert head.conv1x1.bias is not None


def test_move_label_head_plane_major_flatten() -> None:
    config = _make_config(adapter_channels=1)
    head = MoveLabelHead(config)

    with torch.no_grad():
        head.conv1x1.weight.zero_()
        bias = head.conv1x1.bias
        assert bias is not None
        bias.copy_(torch.arange(MOVE_LABEL_PLANES, dtype=torch.float32))

    x = torch.ones(1, 1, BOARD_SIZE, BOARD_SIZE)
    output = head(x)

    assert output.shape == (1, MOVE_LABEL_SIZE)
    for plane in range(MOVE_LABEL_PLANES):
        for square in range(BOARD_SQUARES):
            label = plane * BOARD_SQUARES + square
            assert output[0, label].item() == pytest.approx(float(plane))


def test_move_label_head_matches_docs_tensor_order() -> None:
    config = _make_config(adapter_channels=1)
    head = MoveLabelHead(config)

    with torch.no_grad():
        head.conv1x1.weight.fill_(1.0)
        bias = head.conv1x1.bias
        assert bias is not None
        bias.zero_()

    x = torch.arange(BOARD_SQUARES, dtype=torch.float32).reshape(
        1, 1, BOARD_SIZE, BOARD_SIZE
    )
    output = head(x)

    for plane in range(MOVE_LABEL_PLANES):
        for rank_index in range(BOARD_SIZE):
            for file_index in range(BOARD_SIZE):
                label = plane * BOARD_SQUARES + rank_index * BOARD_SIZE + file_index
                expected = float(rank_index * BOARD_SIZE + file_index)
                assert output[0, label].item() == pytest.approx(expected)


def test_move_label_head_returns_raw_values() -> None:
    config = _make_config(adapter_channels=1)
    head = MoveLabelHead(config)

    with torch.no_grad():
        head.conv1x1.weight.fill_(1.0)
        bias = head.conv1x1.bias
        assert bias is not None
        bias.zero_()

    negative_output = head(torch.full((1, 1, BOARD_SIZE, BOARD_SIZE), -2.5))
    positive_output = head(torch.full((1, 1, BOARD_SIZE, BOARD_SIZE), 2.0))

    assert negative_output.min().item() < 0
    assert positive_output.max().item() > 1.0
