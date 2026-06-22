from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tamanobori.network import NetworkConfig, StateHead
from tamanobori.versions import (
    BOARD_SIZE,
    BOARD_SQUARES,
    FEATURES1_NUM,
    FEATURES2_NUM,
    OUTCOME_CAUSE_ORDER,
)


def _make_config(
    *,
    adapter_channels: int = 128,
    state_head_channels: int = 27,
    state_head_hidden_dim: int = 256,
) -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=128,
        adapter_channels=adapter_channels,
        state_head_channels=state_head_channels,
        state_head_hidden_dim=state_head_hidden_dim,
    )


def _random_adapter_features(batch_size: int, adapter_channels: int) -> torch.Tensor:
    return torch.randn(batch_size, adapter_channels, BOARD_SIZE, BOARD_SIZE)


def _set_batchnorm_identity(bn: torch.nn.BatchNorm2d) -> None:
    running_mean = bn.running_mean
    running_var = bn.running_var
    assert running_mean is not None
    assert running_var is not None
    with torch.no_grad():
        bn.weight.fill_(1.0)
        bn.bias.zero_()
        running_mean.zero_()
        running_var.fill_(1.0)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("adapter_channels", [64, 128])
@pytest.mark.parametrize("state_head_channels", [9, 27])
@pytest.mark.parametrize("state_head_hidden_dim", [128, 256])
@pytest.mark.parametrize("output_size", [1, 5])
def test_state_head_output_shape(
    batch_size: int,
    adapter_channels: int,
    state_head_channels: int,
    state_head_hidden_dim: int,
    output_size: int,
) -> None:
    config = _make_config(
        adapter_channels=adapter_channels,
        state_head_channels=state_head_channels,
        state_head_hidden_dim=state_head_hidden_dim,
    )
    head = StateHead(config, output_size)
    x = _random_adapter_features(batch_size, adapter_channels)

    output = head(x)

    assert output.shape == (batch_size, output_size)


def test_state_head_outcome_cause_shape() -> None:
    config = _make_config()
    head = StateHead(config, len(OUTCOME_CAUSE_ORDER))
    x = _random_adapter_features(2, config.adapter_channels)

    output = head(x)

    assert output.shape == (2, len(OUTCOME_CAUSE_ORDER))


def test_state_head_moves_left_shape() -> None:
    config = _make_config()
    head = StateHead(config, 1)
    x = _random_adapter_features(2, config.adapter_channels)

    output = head(x)

    assert output.shape == (2, 1)


def test_state_head_conv_and_mlp_dims() -> None:
    config = _make_config(
        adapter_channels=64,
        state_head_channels=27,
        state_head_hidden_dim=256,
    )
    head = StateHead(config, 5)

    assert head.conv1x1.in_channels == 64
    assert head.conv1x1.out_channels == 27
    assert head.conv1x1.bias is None
    assert head.fc1.in_features == 27 * BOARD_SQUARES
    assert head.fc1.out_features == 256
    assert head.fc2.in_features == 256
    assert head.fc2.out_features == 5


def test_state_head_distinguishes_spatial_positions() -> None:
    config = _make_config(
        adapter_channels=1,
        state_head_channels=1,
        state_head_hidden_dim=2,
    )
    head = StateHead(config, 2)
    head.eval()
    _set_batchnorm_identity(head.bn)

    with torch.no_grad():
        head.conv1x1.weight.fill_(1.0)
        head.fc1.weight.zero_()
        head.fc1.bias.zero_()
        head.fc1.weight[0, 0] = 1.0
        head.fc1.weight[1, BOARD_SQUARES - 1] = 1.0
        head.fc2.weight.zero_()
        head.fc2.bias.zero_()
        head.fc2.weight[0, 0] = 1.0
        head.fc2.weight[1, 1] = 1.0

    x = torch.zeros(1, 1, BOARD_SIZE, BOARD_SIZE)
    x[0, 0, 0, 0] = 1.0
    x[0, 0, BOARD_SIZE - 1, BOARD_SIZE - 1] = 5.0
    output = head(x)

    assert output[0, 0].item() == pytest.approx(
        F.silu(F.silu(torch.tensor(1.0))).item(), rel=1e-4, abs=1e-4
    )
    assert output[0, 1].item() == pytest.approx(
        F.silu(F.silu(torch.tensor(5.0))).item(), rel=1e-4, abs=1e-4
    )
    assert output[0, 0].item() != pytest.approx(output[0, 1].item())


def test_state_head_matches_docs_tensor_order() -> None:
    config = _make_config(
        adapter_channels=1,
        state_head_channels=2,
        state_head_hidden_dim=2 * BOARD_SQUARES,
    )
    head = StateHead(config, 2 * BOARD_SQUARES)
    head.eval()
    _set_batchnorm_identity(head.bn)

    with torch.no_grad():
        head.conv1x1.weight.zero_()
        head.conv1x1.weight[0, 0, 0, 0] = 1.0
        head.conv1x1.weight[1, 0, 0, 0] = 1.0
        head.fc1.weight.zero_()
        head.fc1.bias.zero_()
        head.fc2.weight.zero_()
        head.fc2.bias.zero_()
        for channel in range(2):
            for square in range(BOARD_SQUARES):
                flatten_index = channel * BOARD_SQUARES + square
                head.fc1.weight[flatten_index, flatten_index] = 1.0
                head.fc2.weight[flatten_index, flatten_index] = 1.0

    x = torch.arange(BOARD_SQUARES, dtype=torch.float32).reshape(
        1, 1, BOARD_SIZE, BOARD_SIZE
    )
    output = head(x)

    for channel in range(2):
        for rank_index in range(BOARD_SIZE):
            for file_index in range(BOARD_SIZE):
                label = channel * BOARD_SQUARES + rank_index * BOARD_SIZE + file_index
                expected = float(rank_index * BOARD_SIZE + file_index)
                expected_tensor = torch.tensor(expected)
                assert output[0, label].item() == pytest.approx(
                    F.silu(F.silu(expected_tensor)).item(), rel=1e-4, abs=1e-4
                )


def test_state_head_returns_raw_values() -> None:
    config = _make_config(
        adapter_channels=1,
        state_head_channels=1,
        state_head_hidden_dim=8,
    )
    head = StateHead(config, 1)
    head.eval()
    _set_batchnorm_identity(head.bn)

    with torch.no_grad():
        head.conv1x1.weight.fill_(1.0)
        head.fc1.weight.fill_(1.0)
        head.fc1.bias.zero_()
        head.fc2.bias.zero_()

    x = torch.full((1, 1, BOARD_SIZE, BOARD_SIZE), 2.0)

    with torch.no_grad():
        head.fc2.weight.fill_(-1.0)
    negative_output = head(x)
    assert negative_output.max().item() < -1.0

    with torch.no_grad():
        head.fc2.weight.fill_(1.0)
    positive_output = head(x)
    assert positive_output.min().item() > 1.0
