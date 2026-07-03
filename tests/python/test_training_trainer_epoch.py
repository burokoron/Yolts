from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    SparseMoveDistribution,
    TrainingSample,
    TrainingSampleBatch,
)
from tamanobori.network import BakuretsuTamanoboriNetwork
from tamanobori.training import (
    RustFeatureProvider,
    TrainingStepConfig,
    train_one_epoch,
    train_one_sample_batch,
)
from tamanobori.versions import MOVE_LABEL_SIZE
from training_helpers import (
    make_training_sample,
    param_snapshot,
    small_network_config,
)


def _policy_samples(count: int) -> tuple[TrainingSample, ...]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return tuple(
        make_training_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=SparseMoveDistribution(
                moves=legal_moves,
                probs=(0.7, 0.3),
            ),
        )
        for index in range(count)
    )


def _mixed_batch_summary_samples() -> tuple[TrainingSample, ...]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    policy_target = SparseMoveDistribution(moves=legal_moves, probs=(0.7, 0.3))
    return (
        replace(
            make_training_sample(
                sample_id="sample-selfplay-normal",
                legal_moves=legal_moves,
                policy_normal_target=policy_target,
                outcome_cause_target=0,
            ),
            source="selfplay",
            mode_id="normal",
            start_position_source="initial",
            tags=("boost", "opening"),
        ),
        replace(
            make_training_sample(
                sample_id="sample-reanalyse-missing",
                legal_moves=legal_moves,
                policy_normal_target=policy_target,
            ),
            source="reanalyse",
            mode_id=None,
            outcome_cause_target=None,
            start_position_source=None,
            tags=(),
        ),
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
    network = BakuretsuTamanoboriNetwork(small_network_config())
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
    before = param_snapshot(network)

    result = train_one_epoch(
        network,
        optimizer,
        sampler,
        provider,
        epoch=epoch,
        initial_global_step=initial_global_step,
    )

    after = param_snapshot(network)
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


def test_train_one_epoch_records_batch_summaries_per_step() -> None:
    samples = _mixed_batch_summary_samples()
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(batch_size=1, shuffle=False),
    )
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()

    result = train_one_epoch(
        network,
        optimizer,
        sampler,
        provider,
        epoch=0,
        initial_global_step=0,
    )

    assert len(result.steps) == 2

    first_step, second_step = result.steps
    assert first_step.source_counts == {"selfplay": 1}
    assert first_step.mode_counts == {"normal": 1}
    assert first_step.outcome_counts == {"win_normal": 1}
    assert first_step.start_position_source_counts == {"initial": 1}
    assert first_step.tag_counts == {"boost": 1, "opening": 1}

    assert second_step.source_counts == {"reanalyse": 1}
    assert second_step.mode_counts == {"missing": 1}
    assert second_step.outcome_counts == {"missing": 1}
    assert second_step.start_position_source_counts == {"missing": 1}
    assert second_step.tag_counts == {}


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
    before = param_snapshot(network)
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

    after = param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed
