from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from tamanobori import _rust
from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    SparseMoveDistribution,
    TargetLossWeights,
    TrainingSample,
    TrainingSampleBatch,
)
from tamanobori.network import BakuretsuTamanoboriNetwork, NetworkConfig
from tamanobori.network.output import NetworkOutput
from tamanobori.training import (
    CheckpointMetadata,
    LoadedTrainingCheckpoint,
    RustFeatureProvider,
    TrainingEpochResult,
    TrainingLossConfig,
    TrainingStepConfig,
    load_training_checkpoint,
    resume_training_epoch,
    save_training_checkpoint,
    train_one_batch,
    train_one_epoch,
    train_one_sample_batch,
    train_one_step,
)
from tamanobori.training.batch import (
    TrainingBatch,
    training_batch_from_samples_and_features,
)
from tamanobori.training.loss import TrainingLossBreakdown
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
)


def _policy_target(
    moves: tuple[int, ...],
    probs: tuple[float, ...],
) -> SparseMoveDistribution:
    return SparseMoveDistribution(moves=moves, probs=probs)


def _make_sample(
    *,
    sample_id: str = "sample-1",
    legal_moves: tuple[int, ...] = (0, MOVE_LABEL_SIZE - 1),
    policy_normal_target: SparseMoveDistribution | None = None,
    sample_weight: float = 1.0,
    loss_weights: TargetLossWeights | None = None,
) -> TrainingSample:
    return TrainingSample(
        sample_id=sample_id,
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=legal_moves,
        policy_normal_target=policy_normal_target,
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
        sample_weight=sample_weight,
        loss_weights=loss_weights or TargetLossWeights(),
        source="selfplay",
        source_game_id="game-1",
        source_step_index=0,
        source_ply=10,
        absolute_ply=10,
        terminal_ply=120,
        model_version="model-v0",
        feature_version=FEATURE_VERSION,
        move_label_version=MOVE_LABEL_VERSION,
        search_config_id="search-v0",
        mode_id="normal",
        target_policy_head="normal",
        start_position_source="initial",
        tags=("normal_mode",),
    )


def _small_network_config() -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=8,
        adapter_channels=8,
        block_schedule=("O",),
        layers_per_osa_block=1,
        state_head_channels=4,
        state_head_hidden_dim=8,
    )


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


def _param_snapshot(network: BakuretsuTamanoboriNetwork) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in network.named_parameters()}


def _assert_params_unchanged(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> None:
    for name, before_param in before.items():
        torch.testing.assert_close(before_param, after[name])


def _toy_training_setup(
    batch_size: int = 1,
) -> tuple[
    BakuretsuTamanoboriNetwork,
    torch.optim.Optimizer,
    torch.Tensor,
    torch.Tensor,
    list[TrainingSample],
]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    network = BakuretsuTamanoboriNetwork(_small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    features1, features2 = _random_features(batch_size)
    samples = [
        _make_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
        )
        for index in range(batch_size)
    ]
    return network, optimizer, features1, features2, samples


def _make_batch(
    features1: torch.Tensor,
    features2: torch.Tensor,
    samples: list[TrainingSample],
) -> TrainingBatch:
    return training_batch_from_samples_and_features(features1, features2, samples)


def test_train_one_step_updates_parameters_and_returns_finite_metrics() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    result = train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert math.isfinite(result.metrics.total)
    assert result.metrics.policy_normal is not None
    assert math.isfinite(result.metrics.policy_normal)
    assert math.isfinite(result.grad_norm)


def test_train_one_step_without_grad_clipping() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    config = TrainingStepConfig(grad_clip_norm=None)

    result = train_one_step(
        network,
        optimizer,
        features1,
        features2,
        samples,
        config=config,
    )

    assert math.isfinite(result.metrics.total)
    assert math.isfinite(result.grad_norm)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                samples,
                TrainingStepConfig(
                    loss_config=TrainingLossConfig(policy_normal=float("nan")),
                ),
            ),
            "policy_normal must be finite",
        ),
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                [],
                TrainingStepConfig(),
            ),
            "samples must not be empty",
        ),
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                [_make_sample()],
                TrainingStepConfig(),
            ),
            "no training loss terms",
        ),
    ],
)
def test_train_one_step_does_not_optimizer_step_on_compute_loss_errors(
    mutator: Callable[..., tuple[Any, ...]],
    match: str,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)
    args = mutator(network, optimizer, features1, features2, samples)

    with pytest.raises(ValueError, match=match):
        train_one_step(*args)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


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


def test_train_one_step_rejects_non_finite_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    def fake_compute_training_loss(
        _output: NetworkOutput,
        _batch: TrainingBatch | list[TrainingSample],
        _config: TrainingLossConfig | None = None,
    ) -> TrainingLossBreakdown:
        return _nan_loss_breakdown()

    monkeypatch.setattr(
        "tamanobori.training.trainer.compute_training_loss",
        fake_compute_training_loss,
    )

    with pytest.raises(ValueError, match="loss.total must be finite"):
        train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_step_rejects_non_finite_grad_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    def fake_clip_grad_norm_(_parameters, _max_norm: float) -> float:
        return float("inf")

    monkeypatch.setattr(
        "tamanobori.training.trainer.torch.nn.utils.clip_grad_norm_",
        fake_clip_grad_norm_,
    )

    with pytest.raises(ValueError, match="grad_norm must be finite"):
        train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_batch_updates_parameters_and_returns_finite_metrics() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    result = train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert math.isfinite(result.metrics.total)
    assert result.metrics.policy_normal is not None
    assert math.isfinite(result.metrics.policy_normal)
    assert math.isfinite(result.grad_norm)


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
    network, optimizer, _, _, samples = _toy_training_setup()
    features1 = torch.randn(*features1_shape)
    features2 = torch.randn(*features2_shape)
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    with pytest.raises(ValueError, match=match):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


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
    network, optimizer, features1, features2, samples = _toy_training_setup()
    channel_count = FEATURES1_NUM if feature_name == "features1" else FEATURES2_NUM
    bad_features = torch.full(
        (1, channel_count, BOARD_SIZE, BOARD_SIZE),
        value,
    )
    if feature_name == "features1":
        features1 = bad_features
    else:
        features2 = bad_features
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    with pytest.raises(ValueError, match=f"{feature_name} must not contain NaN or inf"):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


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
    network, optimizer, features1, features2, samples = _toy_training_setup()
    channel_count = FEATURES1_NUM if feature_name == "features1" else FEATURES2_NUM
    bad_features = torch.ones(
        (1, channel_count, BOARD_SIZE, BOARD_SIZE),
        dtype=dtype,
    )
    if feature_name == "features1":
        features1 = bad_features
    else:
        features2 = bad_features
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    with pytest.raises(
        ValueError, match=f"{feature_name} dtype must be floating point"
    ):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


@pytest.mark.cuda
def test_train_one_batch_rejects_feature_device_mismatch() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    network, optimizer, features1, features2, samples = _toy_training_setup()
    features2 = features2.to("cuda")
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    with pytest.raises(ValueError, match="features1 and features2 devices must match"):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


@pytest.mark.cuda
def test_train_one_batch_rejects_network_feature_device_mismatch() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    network, optimizer, features1, features2, samples = _toy_training_setup()
    network = network.to("cuda")
    batch = _make_batch(features1, features2, samples)
    before = _param_snapshot(network)

    with pytest.raises(ValueError, match="features1 device must match network device"):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_batch_rejects_invalid_training_sample() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    invalid_sample = _make_sample(legal_moves=())
    batch = _make_batch(features1, features2, [invalid_sample])
    before = _param_snapshot(network)

    with pytest.raises(ValueError, match="legal_moves must not be empty"):
        train_one_batch(network, optimizer, batch)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_sample_batch_updates_parameters_with_rust_feature_provider() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(_small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    before = _param_snapshot(network)

    result = train_one_sample_batch(network, optimizer, sample_batch, provider)

    after = _param_snapshot(network)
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
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(_small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    before = _param_snapshot(network)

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

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_sample_batch_forwards_training_step_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
    )
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    network = BakuretsuTamanoboriNetwork(_small_network_config())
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


def _policy_samples(count: int) -> tuple[TrainingSample, ...]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return tuple(
        _make_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
        )
        for index in range(count)
    )


def _epoch_training_setup(
    *,
    sample_count: int = 5,
    batch_size: int = 2,
) -> tuple[
    BakuretsuTamanoboriNetwork,
    torch.optim.Optimizer,
    DatasetSampler,
    RustFeatureProvider,
]:
    samples = _policy_samples(sample_count)
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(batch_size=batch_size, shuffle=False),
    )
    network = BakuretsuTamanoboriNetwork(_small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    return network, optimizer, sampler, provider


def test_train_one_epoch_runs_batches_in_sampler_order() -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=5,
        batch_size=2,
    )
    epoch = 0
    initial_global_step = 0
    before = _param_snapshot(network)

    result = train_one_epoch(
        network,
        optimizer,
        sampler,
        provider,
        epoch=epoch,
        initial_global_step=initial_global_step,
    )

    after = _param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert result.epoch == epoch
    assert result.initial_global_step == initial_global_step
    assert result.num_optimizer_steps == 3
    assert result.num_samples == 5
    assert result.next_global_step == initial_global_step + 3

    assert len(result.steps) == 3
    assert [step.batch_index for step in result.steps] == [0, 1, 2]
    assert [step.global_step for step in result.steps] == [0, 1, 2]
    assert [step.num_samples for step in result.steps] == [2, 2, 1]
    assert [step.epoch for step in result.steps] == [epoch, epoch, epoch]

    for step in result.steps:
        assert math.isfinite(step.result.metrics.total)
        assert math.isfinite(step.result.grad_norm)


def test_train_one_epoch_honors_initial_global_step() -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    epoch = 0
    initial_global_step = 10

    result = train_one_epoch(
        network,
        optimizer,
        sampler,
        provider,
        epoch=epoch,
        initial_global_step=initial_global_step,
    )

    assert result.initial_global_step == initial_global_step
    assert result.next_global_step == 12
    assert result.num_optimizer_steps == 2
    assert [step.global_step for step in result.steps] == [10, 11]


def test_train_one_epoch_rejects_negative_initial_global_step() -> None:
    network, optimizer, sampler, provider = _epoch_training_setup()
    epoch = 0

    with pytest.raises(ValueError, match="initial_global_step must be non-negative"):
        train_one_epoch(
            network,
            optimizer,
            sampler,
            provider,
            epoch=epoch,
            initial_global_step=-1,
        )


def test_train_one_epoch_forwards_training_step_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    epoch = 0
    initial_global_step = 0
    config = TrainingStepConfig(grad_clip_norm=0.5)
    captured_configs: list[TrainingStepConfig | None] = []
    original_train_one_sample_batch = train_one_sample_batch

    def spy_train_one_sample_batch(
        network_arg: BakuretsuTamanoboriNetwork,
        optimizer_arg: torch.optim.Optimizer,
        sample_batch: TrainingSampleBatch,
        feature_provider: RustFeatureProvider,
        config: TrainingStepConfig | None = None,
    ):
        captured_configs.append(config)
        return original_train_one_sample_batch(
            network_arg,
            optimizer_arg,
            sample_batch,
            feature_provider,
            config=config,
        )

    monkeypatch.setattr(
        "tamanobori.training.trainer.train_one_sample_batch",
        spy_train_one_sample_batch,
    )

    result = train_one_epoch(
        network,
        optimizer,
        sampler,
        provider,
        epoch=epoch,
        initial_global_step=initial_global_step,
        config=config,
    )

    assert result.num_optimizer_steps == 2
    assert len(captured_configs) == 2
    assert all(captured is config for captured in captured_configs)


def test_train_one_epoch_propagates_batch_errors_without_running_later_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=5,
        batch_size=2,
    )
    epoch = 0
    initial_global_step = 0
    before = _param_snapshot(network)
    call_count = 0
    original_train_one_sample_batch = train_one_sample_batch

    def failing_on_second_batch(
        network_arg: BakuretsuTamanoboriNetwork,
        optimizer_arg: torch.optim.Optimizer,
        sample_batch: TrainingSampleBatch,
        feature_provider: RustFeatureProvider,
        config: TrainingStepConfig | None = None,
    ):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            msg = "synthetic batch failure"
            raise ValueError(msg)
        return original_train_one_sample_batch(
            network_arg,
            optimizer_arg,
            sample_batch,
            feature_provider,
            config=config,
        )

    monkeypatch.setattr(
        "tamanobori.training.trainer.train_one_sample_batch",
        failing_on_second_batch,
    )

    with pytest.raises(ValueError, match="synthetic batch failure"):
        train_one_epoch(
            network,
            optimizer,
            sampler,
            provider,
            epoch=epoch,
            initial_global_step=initial_global_step,
        )

    assert call_count == 2

    after = _param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed


def _assert_optimizer_state_dicts_equal(
    actual: dict[str, object],
    expected: dict[str, object],
) -> None:
    assert actual["param_groups"] == expected["param_groups"]

    actual_state_obj = actual["state"]
    expected_state_obj = expected["state"]
    assert isinstance(actual_state_obj, dict)
    assert isinstance(expected_state_obj, dict)
    actual_state = cast(dict[int, dict[str, Any]], actual_state_obj)
    expected_state = cast(dict[int, dict[str, Any]], expected_state_obj)
    assert actual_state.keys() == expected_state.keys()

    for param_id, actual_param_state in actual_state.items():
        expected_param_state = expected_state[param_id]
        assert actual_param_state.keys() == expected_param_state.keys()
        for key, value in actual_param_state.items():
            expected_value = expected_param_state[key]
            if isinstance(value, torch.Tensor):
                assert isinstance(expected_value, torch.Tensor)
                torch.testing.assert_close(value, expected_value)
            else:
                assert value == expected_value


def _make_checkpoint_metadata(*, optimizer_step: int = 0) -> CheckpointMetadata:
    return CheckpointMetadata(
        checkpoint_id="ckpt-1",
        model_config_id="default",
        dataset_ids=("dataset-a",),
        optimizer_step=optimizer_step,
    )


def test_resume_training_epoch_honors_checkpoint_optimizer_step(
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=5,
        batch_size=2,
    )
    epoch = 0
    initial_global_step = 7
    metadata = _make_checkpoint_metadata(optimizer_step=initial_global_step)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)
    resume_optimizer = torch.optim.SGD(loaded.network.parameters(), lr=0.1)

    result = resume_training_epoch(
        loaded,
        resume_optimizer,
        sampler,
        provider,
        epoch=epoch,
    )

    assert result.epoch == epoch
    assert result.initial_global_step == initial_global_step
    assert result.num_optimizer_steps == 3
    assert result.num_samples == 5
    assert result.next_global_step == initial_global_step + 3
    assert [step.global_step for step in result.steps] == [7, 8, 9]
    assert [step.batch_index for step in result.steps] == [0, 1, 2]


def test_resume_training_epoch_loads_optimizer_state_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    epoch = 0
    sample_batch = next(sampler.iter_epoch(epoch=epoch))
    train_one_sample_batch(network, optimizer, sample_batch, provider)
    expected_optimizer_state = optimizer.state_dict()
    metadata = _make_checkpoint_metadata(optimizer_step=3)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    resume_network = loaded.network
    resume_optimizer = torch.optim.SGD(
        resume_network.parameters(),
        lr=0.1,
        momentum=0.9,
    )
    captured_optimizer_states: list[dict[str, object]] = []
    original_train_one_epoch = train_one_epoch

    def spy_train_one_epoch(
        network_arg: BakuretsuTamanoboriNetwork,
        optimizer_arg: torch.optim.Optimizer,
        sampler_arg: DatasetSampler,
        feature_provider: RustFeatureProvider,
        *,
        epoch: int = 0,
        initial_global_step: int = 0,
        config: TrainingStepConfig | None = None,
    ) -> TrainingEpochResult:
        captured_optimizer_states.append(optimizer_arg.state_dict())
        return original_train_one_epoch(
            network_arg,
            optimizer_arg,
            sampler_arg,
            feature_provider,
            epoch=epoch,
            initial_global_step=initial_global_step,
            config=config,
        )

    monkeypatch.setattr(
        "tamanobori.training.trainer.train_one_epoch",
        spy_train_one_epoch,
    )

    resume_training_epoch(
        loaded,
        resume_optimizer,
        sampler,
        provider,
        epoch=epoch,
    )

    assert len(captured_optimizer_states) == 1
    _assert_optimizer_state_dicts_equal(
        captured_optimizer_states[0],
        expected_optimizer_state,
    )


def test_resume_training_epoch_rejects_negative_optimizer_step() -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    metadata = _make_checkpoint_metadata(optimizer_step=-1)
    loaded = LoadedTrainingCheckpoint(
        network=network,
        metadata=metadata,
        optimizer_state_dict=optimizer.state_dict(),
    )
    resume_optimizer = torch.optim.SGD(network.parameters(), lr=0.99)
    before_state = resume_optimizer.state_dict()

    with pytest.raises(ValueError, match="metadata.optimizer_step must be >= 0"):
        resume_training_epoch(
            loaded,
            resume_optimizer,
            sampler,
            provider,
        )

    _assert_optimizer_state_dicts_equal(resume_optimizer.state_dict(), before_state)


def test_resume_training_epoch_rejects_optimizer_bound_to_different_network(
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    metadata = _make_checkpoint_metadata(optimizer_step=2)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    other_network = BakuretsuTamanoboriNetwork(_small_network_config())
    wrong_optimizer = torch.optim.SGD(other_network.parameters(), lr=0.1)
    before_state = wrong_optimizer.state_dict()

    with pytest.raises(
        ValueError,
        match="optimizer must be bound to loaded_checkpoint.network parameters",
    ):
        resume_training_epoch(
            loaded,
            wrong_optimizer,
            sampler,
            provider,
        )

    _assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)


def test_resume_training_epoch_rejects_optimizer_bound_to_preload_network(
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    metadata = _make_checkpoint_metadata(optimizer_step=2)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    wrong_optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    before_state = wrong_optimizer.state_dict()

    with pytest.raises(
        ValueError,
        match="optimizer must be bound to loaded_checkpoint.network parameters",
    ):
        resume_training_epoch(
            loaded,
            wrong_optimizer,
            sampler,
            provider,
        )

    _assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)


def test_resume_training_epoch_rejects_optimizer_with_reversed_parameter_order(
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup(
        sample_count=4,
        batch_size=2,
    )
    metadata = _make_checkpoint_metadata(optimizer_step=2)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    reversed_params = list(reversed(tuple(loaded.network.parameters())))
    wrong_optimizer = torch.optim.SGD(reversed_params, lr=0.1)
    before_state = wrong_optimizer.state_dict()

    with pytest.raises(
        ValueError,
        match="optimizer must be bound to loaded_checkpoint.network parameters",
    ):
        resume_training_epoch(
            loaded,
            wrong_optimizer,
            sampler,
            provider,
        )

    _assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)
