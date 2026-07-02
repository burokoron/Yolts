from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    SparseMoveDistribution,
    TrainingSample,
)
from tamanobori.network import BakuretsuTamanoboriNetwork
from tamanobori.training import (
    CheckpointMetadata,
    LoadedTrainingCheckpoint,
    RustFeatureProvider,
    TrainingEpochResult,
    TrainingStepConfig,
    load_training_checkpoint,
    resume_training_epoch,
    save_training_checkpoint,
    train_one_epoch,
    train_one_sample_batch,
)
from tamanobori.versions import MOVE_LABEL_SIZE
from training_helpers import (
    assert_optimizer_state_dicts_equal,
    make_training_sample,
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
    assert_optimizer_state_dicts_equal(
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

    assert_optimizer_state_dicts_equal(resume_optimizer.state_dict(), before_state)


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

    other_network = BakuretsuTamanoboriNetwork(small_network_config())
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

    assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)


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

    assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)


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

    assert_optimizer_state_dicts_equal(wrong_optimizer.state_dict(), before_state)
