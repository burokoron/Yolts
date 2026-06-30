from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from tamanobori import _rust
from tamanobori.data import TrainingSampleBatch
from tamanobori.network import BakuretsuTamanoboriNetwork
from tamanobori.network.output import NetworkOutput
from tamanobori.training import (
    RustFeatureProvider,
    TrainingLossConfig,
    TrainingStepConfig,
    train_one_batch,
    train_one_sample_batch,
)
from tamanobori.training.batch import TrainingBatch
from tamanobori.training.loss import TrainingLossBreakdown
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
)
from training_helpers import (
    assert_params_unchanged,
    empty_training_batch,
    make_training_batch,
    make_training_sample,
    param_snapshot,
    policy_target,
    small_network_config,
    toy_training_setup,
)


def test_train_one_batch_updates_parameters_and_returns_finite_metrics() -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    result = train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert math.isfinite(result.metrics.total)
    assert result.metrics.policy_normal is not None
    assert math.isfinite(result.metrics.policy_normal)
    assert math.isfinite(result.grad_norm)


def test_train_one_batch_without_grad_clipping() -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    config = TrainingStepConfig(grad_clip_norm=None)

    result = train_one_batch(network, optimizer, batch, config=config)

    assert math.isfinite(result.metrics.total)
    assert math.isfinite(result.grad_norm)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda network, optimizer, batch: (
                network,
                optimizer,
                batch,
                TrainingStepConfig(
                    loss_config=TrainingLossConfig(policy_normal=float("nan")),
                ),
            ),
            "policy_normal must be finite",
        ),
        (
            lambda network, optimizer, batch: (
                network,
                optimizer,
                empty_training_batch(),
                TrainingStepConfig(),
            ),
            "samples must not be empty",
        ),
        (
            lambda network, optimizer, batch: (
                network,
                optimizer,
                make_training_batch(
                    batch.features1,
                    batch.features2,
                    [make_training_sample()],
                ),
                TrainingStepConfig(),
            ),
            "no training loss terms",
        ),
    ],
)
def test_train_one_batch_does_not_optimizer_step_on_compute_loss_errors(
    mutator: Callable[..., tuple[Any, ...]],
    match: str,
) -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)
    args = mutator(network, optimizer, batch)

    with pytest.raises(ValueError, match=match):
        train_one_batch(*args)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


def _nan_loss_breakdown() -> TrainingLossBreakdown:
    return TrainingLossBreakdown(
        total=torch.tensor(float("nan")),
        policy_normal=None,
        policy_style=None,
        q_normal_result=None,
        q_nyugyoku=None,
        outcome=None,
        moves_left=None,
    )


def test_train_one_batch_rejects_non_finite_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    def fake_compute_training_loss(
        _output: NetworkOutput,
        _batch: TrainingBatch,
        _config: TrainingLossConfig | None = None,
    ) -> TrainingLossBreakdown:
        return _nan_loss_breakdown()

    monkeypatch.setattr(
        "tamanobori.training.trainer.compute_training_loss",
        fake_compute_training_loss,
    )

    with pytest.raises(ValueError, match="loss.total must be finite"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


def test_train_one_batch_rejects_non_finite_grad_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    def fake_clip_grad_norm_(_parameters, _max_norm: float) -> float:
        return float("inf")

    monkeypatch.setattr(
        "tamanobori.training.trainer.torch.nn.utils.clip_grad_norm_",
        fake_clip_grad_norm_,
    )

    with pytest.raises(ValueError, match="grad_norm must be finite"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


@pytest.mark.parametrize(
    ("features1_shape", "features2_shape", "match"),
    [
        (
            (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "batch size must match len\\(samples\\)",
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
        (
            (1, 1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 must be rank 4",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, 1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features2 must be rank 4",
        ),
    ],
)
def test_train_one_batch_rejects_invalid_feature_shapes(
    features1_shape: tuple[int, ...],
    features2_shape: tuple[int, ...],
    match: str,
) -> None:
    network, optimizer, _, _, samples = toy_training_setup()
    features1 = torch.randn(*features1_shape)
    features2 = torch.randn(*features2_shape)
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    with pytest.raises(ValueError, match=match):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


@pytest.mark.parametrize(
    ("feature_name", "value"),
    [
        ("features1", float("nan")),
        ("features1", float("inf")),
        ("features2", float("nan")),
        ("features2", float("inf")),
    ],
)
def test_train_one_batch_rejects_non_finite_features(
    feature_name: str,
    value: float,
) -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    channel_count = FEATURES1_NUM if feature_name == "features1" else FEATURES2_NUM
    bad_features = torch.full(
        (1, channel_count, BOARD_SIZE, BOARD_SIZE),
        value,
    )
    if feature_name == "features1":
        features1 = bad_features
    else:
        features2 = bad_features
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    with pytest.raises(ValueError, match=f"{feature_name} must not contain NaN or inf"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


@pytest.mark.parametrize(
    ("feature_name", "dtype"),
    [
        ("features1", torch.int64),
        ("features2", torch.int64),
    ],
)
def test_train_one_batch_rejects_non_floating_features(
    feature_name: str,
    dtype: torch.dtype,
) -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    channel_count = FEATURES1_NUM if feature_name == "features1" else FEATURES2_NUM
    bad_features = torch.ones(
        (1, channel_count, BOARD_SIZE, BOARD_SIZE),
        dtype=dtype,
    )
    if feature_name == "features1":
        features1 = bad_features
    else:
        features2 = bad_features
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    with pytest.raises(
        ValueError, match=f"{feature_name} dtype must be floating point"
    ):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


@pytest.mark.cuda
def test_train_one_batch_rejects_feature_device_mismatch() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    network, optimizer, features1, features2, samples = toy_training_setup()
    features2 = features2.to("cuda")
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    with pytest.raises(ValueError, match="features1 and features2 devices must match"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


@pytest.mark.cuda
def test_train_one_batch_rejects_network_feature_device_mismatch() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    network, optimizer, features1, features2, samples = toy_training_setup()
    network = network.to("cuda")
    batch = make_training_batch(features1, features2, samples)
    before = param_snapshot(network)

    with pytest.raises(ValueError, match="features1 device must match network device"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


def test_train_one_batch_rejects_invalid_training_sample() -> None:
    network, optimizer, features1, features2, samples = toy_training_setup()
    invalid_sample = make_training_sample(legal_moves=())
    batch = make_training_batch(features1, features2, [invalid_sample])
    before = param_snapshot(network)

    with pytest.raises(ValueError, match="legal_moves must not be empty"):
        train_one_batch(network, optimizer, batch)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


def test_train_one_sample_batch_updates_parameters_with_rust_feature_provider() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = make_training_sample(
        legal_moves=legal_moves,
        policy_normal_target=policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    before = param_snapshot(network)

    result = train_one_sample_batch(network, optimizer, sample_batch, provider)

    after = param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert math.isfinite(result.metrics.total)
    assert result.metrics.policy_normal is not None
    assert math.isfinite(result.metrics.policy_normal)
    assert math.isfinite(result.grad_norm)


def test_train_one_sample_batch_does_not_optimizer_step_on_feature_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = make_training_sample(
        legal_moves=legal_moves,
        policy_normal_target=policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    before = param_snapshot(network)

    def _wrong_version(_sfen: str) -> tuple[str, bytes, bytes]:
        size1 = FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE
        size2 = FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE
        return (
            "feature_v0_other",
            bytes(size1),
            bytes(size2),
        )

    monkeypatch.setattr(_rust, "encode_input_features", _wrong_version)

    with pytest.raises(ValueError, match="feature_version mismatch"):
        train_one_sample_batch(network, optimizer, sample_batch, provider)

    after = param_snapshot(network)
    assert_params_unchanged(before, after)


def test_train_one_sample_batch_forwards_training_step_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = make_training_sample(
        legal_moves=legal_moves,
        policy_normal_target=policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    config = TrainingStepConfig(grad_clip_norm=0.5)
    captured_configs: list[TrainingStepConfig | None] = []
    original_train_one_batch = train_one_batch

    def spy_train_one_batch(
        network_arg: BakuretsuTamanoboriNetwork,
        optimizer_arg: torch.optim.Optimizer,
        batch: TrainingBatch,
        config: TrainingStepConfig | None = None,
    ):
        captured_configs.append(config)
        return original_train_one_batch(
            network_arg,
            optimizer_arg,
            batch,
            config=config,
        )

    monkeypatch.setattr(
        "tamanobori.training.trainer.train_one_batch",
        spy_train_one_batch,
    )

    result = train_one_sample_batch(
        network,
        optimizer,
        sample_batch,
        provider,
        config=config,
    )

    assert len(captured_configs) == 1
    assert captured_configs[0] is config
    assert math.isfinite(result.metrics.total)
    assert math.isfinite(result.grad_norm)
