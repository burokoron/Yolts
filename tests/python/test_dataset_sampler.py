from __future__ import annotations

import pytest

from tamanobori.data import (
    DatasetMixConfig,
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
    source: str = "selfplay",
    mode_id: str | None = "normal",
    outcome_cause_target: int | None = None,
    start_position_source: str | None = "initial",
    sample_weight: float = 1.0,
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
        outcome_cause_target=outcome_cause_target,
        moves_left_target=None,
        sample_weight=sample_weight,
        loss_weights=TargetLossWeights(),
        source=source,
        source_game_id=source_game_id,
        source_step_index=source_step_index,
        source_ply=10 + source_step_index,
        absolute_ply=10 + source_step_index,
        terminal_ply=120,
        model_version="model-v0",
        feature_version=FEATURE_VERSION,
        move_label_version=MOVE_LABEL_VERSION,
        search_config_id="search-v0",
        mode_id=mode_id,
        target_policy_head="normal",
        start_position_source=start_position_source,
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


def _weighted_samples() -> tuple[TrainingSample, ...]:
    return (
        _make_sample(sample_id="selfplay-normal", source="selfplay", mode_id="normal"),
        _make_sample(
            sample_id="selfplay-nyugyoku", source="selfplay", mode_id="nyugyoku"
        ),
        _make_sample(
            sample_id="teacher-normal", source="teacher_search", mode_id="normal"
        ),
        _make_sample(
            sample_id="missing-mode",
            source="selfplay",
            mode_id=None,
            start_position_source=None,
            outcome_cause_target=None,
        ),
    )


def test_weighted_sampling_is_stable_for_same_seed_and_epoch() -> None:
    samples = _weighted_samples()
    config = DatasetSamplerConfig(
        batch_size=2,
        seed=42,
        mix_config=DatasetMixConfig(epoch_size=8),
    )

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
    assert len(order_a) == 8


def test_weighted_sampling_changes_order_for_different_seed_or_epoch() -> None:
    samples = _weighted_samples()
    base_config = DatasetSamplerConfig(
        batch_size=2,
        seed=0,
        mix_config=DatasetMixConfig(epoch_size=8),
    )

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
            DatasetSamplerConfig(
                batch_size=2,
                seed=1,
                mix_config=DatasetMixConfig(epoch_size=8),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert order_epoch_1 != order_epoch_0
    assert order_seed_1 != order_epoch_0


@pytest.mark.parametrize(
    ("weight_field", "weight_key", "excluded_sample_id"),
    [
        ("source_weights", "teacher_search", "teacher-normal"),
        ("mode_weights", "nyugyoku", "selfplay-nyugyoku"),
        ("outcome_weights", "win_normal", "selfplay-normal"),
        ("start_position_source_weights", "initial", "selfplay-normal"),
    ],
)
def test_zero_category_weight_excludes_matching_samples(
    weight_field: str,
    weight_key: str,
    excluded_sample_id: str,
) -> None:
    samples = (
        _make_sample(
            sample_id="selfplay-normal",
            source="selfplay",
            outcome_cause_target=0,
            start_position_source="initial",
        ),
        _make_sample(
            sample_id="selfplay-nyugyoku",
            source="selfplay",
            mode_id="nyugyoku",
            outcome_cause_target=1,
            start_position_source="shuffled",
        ),
        _make_sample(
            sample_id="teacher-normal",
            source="teacher_search",
            outcome_cause_target=0,
            start_position_source="initial",
        ),
    )
    mix_config = DatasetMixConfig(
        **{weight_field: {weight_key: 0.0}},
        epoch_size=12,
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(batch_size=3, seed=0, mix_config=mix_config),
    )

    drawn_ids = [
        sample.sample_id
        for batch in sampler.iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert excluded_sample_id not in drawn_ids
    assert len(drawn_ids) == 12


def test_zero_mode_weight_excludes_missing_mode_samples() -> None:
    samples = (
        _make_sample(sample_id="with-mode", mode_id="normal"),
        _make_sample(sample_id="missing-mode", mode_id=None),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=2,
            seed=0,
            mix_config=DatasetMixConfig(
                mode_weights={"__missing__": 0.0},
                epoch_size=6,
            ),
        ),
    )

    drawn_ids = [
        sample.sample_id
        for batch in sampler.iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert drawn_ids == ["with-mode"] * 6


def test_missing_sentinel_does_not_collide_with_literal_missing_mode_id() -> None:
    samples = (
        _make_sample(sample_id="null-mode", mode_id=None),
        _make_sample(sample_id="literal-missing", mode_id="missing"),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=1,
            seed=0,
            mix_config=DatasetMixConfig(
                mode_weights={"__missing__": 0.0},
                epoch_size=4,
            ),
        ),
    )

    drawn_ids = [
        sample.sample_id
        for batch in sampler.iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert drawn_ids == ["literal-missing"] * 4


def test_rejects_shuffle_false_with_mix_config() -> None:
    with pytest.raises(ValueError, match="shuffle=False is not supported"):
        DatasetSampler(
            _samples(3),
            DatasetSamplerConfig(
                batch_size=2,
                shuffle=False,
                mix_config=DatasetMixConfig(),
            ),
        )


def test_epoch_size_controls_batch_count_and_allows_replacement() -> None:
    samples = _samples(3)
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=2,
            drop_last=False,
            mix_config=DatasetMixConfig(epoch_size=7),
        ),
    )

    batches = _collect_batches(sampler)

    assert [len(batch) for batch in batches] == [2, 2, 2, 1]
    drawn_ids = [sample.sample_id for batch in batches for sample in batch]
    assert len(drawn_ids) == 7
    assert len(set(drawn_ids)) < 3


def test_epoch_size_drop_last_uses_epoch_size_not_raw_sample_count() -> None:
    sampler = DatasetSampler(
        _samples(10),
        DatasetSamplerConfig(
            batch_size=3,
            drop_last=True,
            mix_config=DatasetMixConfig(epoch_size=7),
        ),
    )

    batches = _collect_batches(sampler)

    assert [len(batch) for batch in batches] == [3, 3]


def test_default_epoch_size_is_len_samples() -> None:
    samples = _samples(5)
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=2,
            mix_config=DatasetMixConfig(),
        ),
    )

    drawn_ids = [
        sample.sample_id
        for batch in sampler.iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert len(drawn_ids) == 5


@pytest.mark.parametrize("epoch_size", [0, -1])
def test_rejects_non_positive_epoch_size(epoch_size: int) -> None:
    with pytest.raises(ValueError, match="epoch_size must be positive"):
        DatasetSampler(
            _samples(3),
            DatasetSamplerConfig(
                batch_size=2,
                mix_config=DatasetMixConfig(epoch_size=epoch_size),
            ),
        )


@pytest.mark.parametrize("invalid_weight", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_category_weights(invalid_weight: float) -> None:
    with pytest.raises(ValueError, match="must be a finite non-negative float"):
        DatasetSampler(
            _samples(3),
            DatasetSamplerConfig(
                batch_size=2,
                mix_config=DatasetMixConfig(
                    source_weights={"selfplay": invalid_weight}
                ),
            ),
        )


def test_rejects_all_zero_effective_weights() -> None:
    samples = (
        _make_sample(sample_id="a", source="selfplay"),
        _make_sample(sample_id="b", source="teacher_search"),
    )
    with pytest.raises(
        ValueError, match="all samples have zero effective sampling weight"
    ):
        DatasetSampler(
            samples,
            DatasetSamplerConfig(
                batch_size=2,
                mix_config=DatasetMixConfig(
                    source_weights={"selfplay": 0.0, "teacher_search": 0.0},
                ),
            ),
        )


def test_sample_weight_does_not_affect_sampling_weight() -> None:
    samples = (
        _make_sample(sample_id="light", sample_weight=0.1),
        _make_sample(sample_id="heavy", sample_weight=100.0),
    )
    config = DatasetSamplerConfig(
        batch_size=1,
        seed=0,
        mix_config=DatasetMixConfig(epoch_size=20),
    )

    order_a = [
        sample.sample_id
        for batch in DatasetSampler(samples, config).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    order_b = [
        sample.sample_id
        for batch in DatasetSampler(
            (
                _make_sample(sample_id="light", sample_weight=1.0),
                _make_sample(sample_id="heavy", sample_weight=1.0),
            ),
            config,
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert order_a == order_b
