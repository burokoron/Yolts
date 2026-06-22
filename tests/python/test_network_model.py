from __future__ import annotations

import pytest
import torch

from tamanobori.network import (
    BakuretsuTamanoboriNetwork,
    NetworkConfig,
    NetworkOutputShape,
)
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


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
def test_bakuretsu_tamanobori_network_output_shapes(batch_size: int) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    features1, features2 = _random_features(batch_size)

    output = network(features1, features2)
    expected = NetworkOutputShape.for_batch(batch_size)

    assert output.policy_normal_logits.shape == expected.policy_normal
    assert output.policy_style_logits.shape == expected.policy_style
    assert output.q_normal_result_raw.shape == expected.q_normal_result
    assert output.q_nyugyoku_raw.shape == expected.q_nyugyoku
    assert output.outcome_cause_logits.shape == expected.outcome_cause
    assert output.moves_left_pred.shape == expected.moves_left


def test_bakuretsu_tamanobori_network_modules_do_not_share_weights() -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)

    adapters = [network.policy_adapter, network.q_adapter, network.state_adapter]
    for left_index, left_adapter in enumerate(adapters):
        for right_index, right_adapter in enumerate(adapters):
            if left_index == right_index:
                continue
            assert left_adapter.conv3x3.weight is not right_adapter.conv3x3.weight
            assert left_adapter.conv1x1.weight is not right_adapter.conv1x1.weight

    move_label_heads = [
        network.policy_normal_head,
        network.policy_style_head,
        network.q_normal_result_head,
        network.q_nyugyoku_head,
    ]
    for left_index, left_head in enumerate(move_label_heads):
        for right_index, right_head in enumerate(move_label_heads):
            if left_index == right_index:
                continue
            assert left_head.conv1x1.weight is not right_head.conv1x1.weight
            assert left_head.conv1x1.bias is not right_head.conv1x1.bias

    moves_left_params = dict(network.moves_left_head.named_parameters())
    for name, left_param in network.outcome_cause_head.named_parameters():
        assert left_param is not moves_left_params[name]


def test_bakuretsu_tamanobori_network_shares_state_adapter() -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)

    features1, features2 = _random_features(batch_size=1)
    shared = network.trunk(network.stem(features1, features2))
    state_features = network.state_adapter(shared)

    with torch.no_grad():
        expected_outcome = network.outcome_cause_head(state_features)
        expected_moves_left = network.moves_left_head(state_features)

    output = network(features1, features2)

    assert torch.equal(output.outcome_cause_logits, expected_outcome)
    assert torch.equal(output.moves_left_pred, expected_moves_left)


def test_bakuretsu_tamanobori_network_is_deterministic_in_eval_mode() -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    features1, features2 = _random_features(batch_size=2)

    network.eval()
    with torch.no_grad():
        first = network(features1, features2)
        second = network(features1, features2)

    assert torch.equal(first.policy_normal_logits, second.policy_normal_logits)
    assert torch.equal(first.policy_style_logits, second.policy_style_logits)
    assert torch.equal(first.q_normal_result_raw, second.q_normal_result_raw)
    assert torch.equal(first.q_nyugyoku_raw, second.q_nyugyoku_raw)
    assert torch.equal(first.outcome_cause_logits, second.outcome_cause_logits)
    assert torch.equal(first.moves_left_pred, second.moves_left_pred)


def test_bakuretsu_tamanobori_network_returns_raw_q_values() -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    network.eval()

    with torch.no_grad():
        network.q_normal_result_head.conv1x1.weight.zero_()
        q_bias = network.q_normal_result_head.conv1x1.bias
        assert q_bias is not None
        q_bias.fill_(2.5)

        network.q_nyugyoku_head.conv1x1.weight.zero_()
        nyugyoku_bias = network.q_nyugyoku_head.conv1x1.bias
        assert nyugyoku_bias is not None
        nyugyoku_bias.fill_(-3.0)

    features1, features2 = _random_features(batch_size=1)
    output = network(features1, features2)

    assert output.q_normal_result_raw.min().item() > 1.0
    assert output.q_nyugyoku_raw.max().item() < -1.0


def test_bakuretsu_tamanobori_network_returns_raw_state_head_values() -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    network.eval()

    controlled_state_features = torch.full(
        (1, config.adapter_channels, BOARD_SIZE, BOARD_SIZE),
        2.0,
    )
    for head in (network.outcome_cause_head, network.moves_left_head):
        _set_batchnorm_identity(head.bn)
    with torch.no_grad():
        for head in (network.outcome_cause_head, network.moves_left_head):
            head.conv1x1.weight.fill_(1.0)
            head.fc1.weight.fill_(1.0)
            head.fc1.bias.zero_()
            head.fc2.bias.zero_()

        network.outcome_cause_head.fc2.weight.fill_(-1.0)
        network.moves_left_head.fc2.weight.fill_(1.0)

    outcome_raw = network.outcome_cause_head(controlled_state_features)
    moves_left_raw = network.moves_left_head(controlled_state_features)

    assert outcome_raw.max().item() < -1.0
    assert outcome_raw.min().item() < -1.0
    assert moves_left_raw.min().item() > 1.0
    assert moves_left_raw.max().item() > 1.0


@pytest.mark.parametrize(
    ("features1_shape", "features2_shape", "match"),
    [
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "batch sizes must match",
        ),
        (
            (1, FEATURES1_NUM - 1, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 channel count must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM - 1, BOARD_SIZE, BOARD_SIZE),
            "features2 channel count must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE - 1, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 spatial size must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE - 1, BOARD_SIZE),
            "features2 spatial size must be",
        ),
        (
            (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 must be rank 4",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features2 must be rank 4",
        ),
    ],
)
def test_bakuretsu_tamanobori_network_rejects_invalid_inputs(
    features1_shape: tuple[int, ...],
    features2_shape: tuple[int, ...],
    match: str,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    features1 = torch.randn(*features1_shape)
    features2 = torch.randn(*features2_shape)

    with pytest.raises(ValueError, match=match):
        network(features1, features2)
