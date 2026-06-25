from __future__ import annotations

import pytest

from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    TargetLossWeights,
    TrainingDataset,
    TrainingDatasetSplitConfig,
    TrainingSample,
    build_dataset_registry_entry,
    split_training_dataset,
)
from tamanobori.versions import FEATURE_VERSION, MOVE_LABEL_SIZE, MOVE_LABEL_VERSION


def _make_sample(
    *,
    sample_id: str,
    source_game_id: str = "game-1",
    source_step_index: int = 0,
) -> TrainingSample:
    return TrainingSample(
        sample_id=sample_id,
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=(0, MOVE_LABEL_SIZE - 1),
        policy_normal_target=None,
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
        sample_weight=1.0,
        loss_weights=TargetLossWeights(),
        source="selfplay",
        source_game_id=source_game_id,
        source_step_index=source_step_index,
        source_ply=10 + source_step_index,
        absolute_ply=10 + source_step_index,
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


def _samples(count: int) -> tuple[TrainingSample, ...]:
    return tuple(_make_sample(sample_id=f"s{i}") for i in range(count))


def _collect_batches(
    sampler: DatasetSampler,
    *,
    epoch: int = 0,
) -> list[tuple[TrainingSample, ...]]:
    return [batch.samples for batch in sampler.iter_epoch(epoch=epoch)]


def test_shuffle_false_preserves_original_order_in_batches() -> None:
    samples = _samples(7)
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(batch_size=3, shuffle=False),
    )

    batches = _collect_batches(sampler)

    assert [sample.sample_id for batch in batches for sample in batch] == [
        f"s{i}" for i in range(7)
    ]
    assert [len(batch) for batch in batches] == [3, 3, 1]


def test_shuffle_true_is_stable_for_same_seed_and_epoch() -> None:
    samples = _samples(10)
    config = DatasetSamplerConfig(batch_size=2, shuffle=True, seed=42)

    order_a = [
        sample.sample_id
        for batch in DatasetSampler(samples, config).iter_epoch(epoch=3)
        for sample in batch.samples
    ]
    order_b = [
        sample.sample_id
        for batch in DatasetSampler(samples, config).iter_epoch(epoch=3)
        for sample in batch.samples
    ]

    assert order_a == order_b


def test_shuffle_true_changes_order_for_different_seed_or_epoch() -> None:
    samples = _samples(10)
    base_config = DatasetSamplerConfig(batch_size=2, shuffle=True, seed=0)

    order_epoch_0 = [
        sample.sample_id
        for batch in DatasetSampler(samples, base_config).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    order_epoch_1 = [
        sample.sample_id
        for batch in DatasetSampler(samples, base_config).iter_epoch(epoch=1)
        for sample in batch.samples
    ]
    order_seed_1 = [
        sample.sample_id
        for batch in DatasetSampler(
            samples,
            DatasetSamplerConfig(batch_size=2, shuffle=True, seed=1),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert order_epoch_1 != order_epoch_0
    assert order_seed_1 != order_epoch_0


def test_drop_last_false_returns_remainder_batch() -> None:
    sampler = DatasetSampler(
        _samples(7),
        DatasetSamplerConfig(batch_size=3, shuffle=False, drop_last=False),
    )

    batches = _collect_batches(sampler)

    assert [len(batch) for batch in batches] == [3, 3, 1]


def test_drop_last_true_discards_remainder_batch() -> None:
    sampler = DatasetSampler(
        _samples(7),
        DatasetSamplerConfig(batch_size=3, shuffle=False, drop_last=True),
    )

    batches = _collect_batches(sampler)

    assert [len(batch) for batch in batches] == [3, 3]


def test_batch_includes_epoch_and_batch_index() -> None:
    sampler = DatasetSampler(
        _samples(5),
        DatasetSamplerConfig(batch_size=2, shuffle=False),
    )

    batches = list(sampler.iter_epoch(epoch=7))

    assert [(batch.epoch, batch.batch_index) for batch in batches] == [
        (7, 0),
        (7, 1),
        (7, 2),
    ]


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rejects_non_positive_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        DatasetSampler(_samples(3), DatasetSamplerConfig(batch_size=batch_size))


def test_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="samples must not be empty"):
        DatasetSampler((), DatasetSamplerConfig(batch_size=2))


def test_rejects_negative_epoch() -> None:
    sampler = DatasetSampler(_samples(3), DatasetSamplerConfig(batch_size=2))

    with pytest.raises(ValueError, match="epoch must be non-negative"):
        sampler.iter_epoch(epoch=-1)


def test_rejects_drop_last_when_no_full_batch_fits() -> None:
    sampler = DatasetSampler(
        _samples(3),
        DatasetSamplerConfig(batch_size=5, drop_last=True),
    )

    with pytest.raises(
        ValueError,
        match="drop_last=True requires at least one full batch",
    ):
        sampler.iter_epoch()


def test_accepts_training_dataset_split_train_samples() -> None:
    samples = tuple(
        _make_sample(
            sample_id=f"g{game}-s0",
            source_game_id=f"game-{game}",
        )
        for game in range(1, 9)
    )
    registry = build_dataset_registry_entry(
        dataset_id="dataset-001",
        shard_ids=("shard-a",),
        samples=samples,
    )
    dataset = TrainingDataset(registry=registry, samples=samples)
    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.25, seed=0),
    )

    sampler = DatasetSampler(
        split.train_samples,
        DatasetSamplerConfig(batch_size=2, shuffle=False),
    )
    batches = _collect_batches(sampler)

    assert batches
    assert sum(len(batch) for batch in batches) == len(split.train_samples)
