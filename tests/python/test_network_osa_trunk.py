from __future__ import annotations

import pytest
import torch

from tamanobori.network import NetworkConfig, OSABlock, OSATrunk
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM


def _make_config(*, channels: int = 128) -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=channels,
    )


def _random_trunk_input(batch_size: int, channels: int) -> torch.Tensor:
    return torch.randn(batch_size, channels, BOARD_SIZE, BOARD_SIZE)


def test_osa_trunk_default_schedule_has_four_osa_blocks() -> None:
    config = NetworkConfig.default()
    trunk = OSATrunk(config)

    assert config.block_schedule == ("O", "O", "O", "O")
    assert len(trunk.blocks) == 4
    assert all(isinstance(block, OSABlock) for block in trunk.blocks)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("channels", [64, 128])
def test_osa_trunk_output_shape(batch_size: int, channels: int) -> None:
    config = _make_config(channels=channels)
    trunk = OSATrunk(config)
    x = _random_trunk_input(batch_size, channels)

    output = trunk(x)

    assert output.shape == (batch_size, channels, BOARD_SIZE, BOARD_SIZE)


def test_osa_trunk_forward_matches_sequential_block_application() -> None:
    config = _make_config()
    trunk = OSATrunk(config)
    x = _random_trunk_input(batch_size=2, channels=config.channels)

    trunk.eval()
    with torch.no_grad():
        expected = x
        for block in trunk.blocks:
            expected = block(expected)
        actual = trunk(x)

    assert torch.allclose(expected, actual)


def test_osa_trunk_is_deterministic_in_eval_mode() -> None:
    config = _make_config()
    trunk = OSATrunk(config)
    x = _random_trunk_input(batch_size=2, channels=config.channels)

    trunk.eval()
    with torch.no_grad():
        first = trunk(x)
        second = trunk(x)

    assert torch.equal(first, second)


@pytest.mark.parametrize(
    ("block_schedule", "exc_type", "match"),
    [
        ((), ValueError, "block_schedule must not be empty"),
        (("I",), NotImplementedError, "InceptionBlock is not implemented"),
        (("T",), NotImplementedError, "TransformerBlock is not implemented"),
        (("O", "X"), ValueError, "unsupported block type"),
    ],
)
def test_network_config_rejects_invalid_block_schedule(
    block_schedule: tuple[str, ...],
    exc_type: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exc_type, match=match):
        NetworkConfig(
            features1_num=FEATURES1_NUM,
            features2_num=FEATURES2_NUM,
            block_schedule=block_schedule,
        )
