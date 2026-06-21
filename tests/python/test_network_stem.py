from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tamanobori.network import DualInputStem, NetworkConfig
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


@pytest.mark.parametrize("batch_size", [1, 2])
def test_dual_input_stem_output_shape(batch_size: int) -> None:
    config = NetworkConfig.default()
    stem = DualInputStem(config)
    features1, features2 = _random_features(batch_size)

    output = stem(features1, features2)

    assert output.shape == (batch_size, config.channels, BOARD_SIZE, BOARD_SIZE)


def test_dual_input_stem_sums_branches_before_silu() -> None:
    config = NetworkConfig.default()
    stem = DualInputStem(config)
    features1, features2 = _random_features(batch_size=1)

    with torch.no_grad():
        branch1 = stem.bn1_3x3(stem.conv1_3x3(features1))
        branch2 = stem.bn1_1x1(stem.conv1_1x1(features1))
        branch3 = stem.bn2(stem.conv2(features2))
        expected = F.silu(branch1 + branch2 + branch3)
        actual = stem(features1, features2)

    assert torch.allclose(expected, actual)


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
def test_dual_input_stem_rejects_invalid_inputs(
    features1_shape: tuple[int, ...],
    features2_shape: tuple[int, ...],
    match: str,
) -> None:
    config = NetworkConfig.default()
    stem = DualInputStem(config)
    features1 = torch.randn(*features1_shape)
    features2 = torch.randn(*features2_shape)

    with pytest.raises(ValueError, match=match):
        stem(features1, features2)


def test_dual_input_stem_is_deterministic_in_eval_mode() -> None:
    config = NetworkConfig.default()
    stem = DualInputStem(config)
    features1, features2 = _random_features(batch_size=2)

    stem.eval()
    with torch.no_grad():
        first = stem(features1, features2)
        second = stem(features1, features2)

    assert torch.equal(first, second)


def test_network_config_uses_shared_feature_constants() -> None:
    config = NetworkConfig.default()

    assert config.features1_num == FEATURES1_NUM
    assert config.features2_num == FEATURES2_NUM
    assert config.channels == 128
