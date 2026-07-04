from __future__ import annotations

import warnings
from typing import Any, cast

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
    source_game_id: str | None = "game-1",
    source_step_index: int = 0,
    source: str = "selfplay",
    mode_id: str | None = "normal",
    outcome_cause_target: int | None = None,
    start_position_source: str | None = "initial",
    sample_weight: float = 1.0,
    tags: tuple[str, ...] = ("normal_mode",),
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
        tags=tags,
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
        **cast(Any, {weight_field: {weight_key: 0.0}}),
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


def test_zero_tag_weight_excludes_matching_samples() -> None:
    samples = (
        _make_sample(sample_id="tagged", tags=("boost",)),
        _make_sample(sample_id="untagged", tags=()),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=2,
            seed=0,
            mix_config=DatasetMixConfig(
                tag_weights={"boost": 0.0},
                epoch_size=6,
            ),
        ),
    )

    drawn_ids = [
        sample.sample_id
        for batch in sampler.iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert drawn_ids == ["untagged"] * 6


def test_empty_tags_use_default_tag_weight() -> None:
    tagged_samples = (
        _make_sample(sample_id="target", tags=("boost",)),
        _make_sample(sample_id="other", tags=()),
    )
    reference_samples = (
        _make_sample(sample_id="target", tags=("weighted",)),
        _make_sample(sample_id="other", tags=()),
    )
    batch_size = 1
    seed = 0
    epoch_size = 20

    tagged_order = [
        sample.sample_id
        for batch in DatasetSampler(
            tagged_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"boost": 2.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    reference_order = [
        sample.sample_id
        for batch in DatasetSampler(
            reference_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"weighted": 2.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert tagged_order == reference_order


def test_duplicate_tag_weights_multiply_per_occurrence() -> None:
    duplicate_samples = (
        _make_sample(sample_id="target", tags=("boost", "boost")),
        _make_sample(sample_id="other", tags=()),
    )
    reference_samples = (
        _make_sample(sample_id="target", tags=("quad",)),
        _make_sample(sample_id="other", tags=()),
    )
    batch_size = 1
    seed = 0
    epoch_size = 20

    duplicate_order = [
        sample.sample_id
        for batch in DatasetSampler(
            duplicate_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"boost": 2.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    reference_order = [
        sample.sample_id
        for batch in DatasetSampler(
            reference_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"quad": 4.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert duplicate_order == reference_order


def test_multiple_tag_weights_are_multiplied() -> None:
    product_samples = (
        _make_sample(sample_id="target", tags=("tag_a", "tag_b")),
        _make_sample(sample_id="other", tags=()),
    )
    reference_samples = (
        _make_sample(sample_id="target", tags=("combined",)),
        _make_sample(sample_id="other", tags=()),
    )
    batch_size = 1
    seed = 0
    epoch_size = 20

    product_order = [
        sample.sample_id
        for batch in DatasetSampler(
            product_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"tag_a": 2.0, "tag_b": 3.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    reference_order = [
        sample.sample_id
        for batch in DatasetSampler(
            reference_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    tag_weights={"combined": 6.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert product_order == reference_order


@pytest.mark.parametrize("invalid_weight", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_tag_weights(invalid_weight: float) -> None:
    with pytest.raises(ValueError, match="must be a finite non-negative float"):
        DatasetSampler(
            _samples(3),
            DatasetSamplerConfig(
                batch_size=2,
                mix_config=DatasetMixConfig(
                    tag_weights={"boost": invalid_weight},
                ),
            ),
        )


def test_tag_weights_combine_with_category_weights() -> None:
    combined_samples = (
        _make_sample(
            sample_id="target",
            source="selfplay",
            tags=("boost",),
        ),
        _make_sample(sample_id="other", source="teacher_search", tags=()),
    )
    reference_samples = (
        _make_sample(sample_id="target", source="selfplay", tags=()),
        _make_sample(sample_id="other", source="teacher_search", tags=()),
    )
    batch_size = 1
    seed = 0
    epoch_size = 20

    combined_order = [
        sample.sample_id
        for batch in DatasetSampler(
            combined_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    source_weights={"selfplay": 2.0},
                    tag_weights={"boost": 3.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]
    reference_order = [
        sample.sample_id
        for batch in DatasetSampler(
            reference_samples,
            DatasetSamplerConfig(
                batch_size=batch_size,
                seed=seed,
                mix_config=DatasetMixConfig(
                    source_weights={"selfplay": 6.0},
                    epoch_size=epoch_size,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert combined_order == reference_order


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


def _game_capped_samples() -> tuple[TrainingSample, ...]:
    return tuple(
        _make_sample(
            sample_id=f"game-{game}-step-{step}",
            source_game_id=f"game-{game}",
            source_step_index=step,
        )
        for game in range(1, 5)
        for step in range(3)
    )


def _count_game_ids_per_batch(
    batches: list[tuple[TrainingSample, ...]],
) -> list[dict[str, int]]:
    counts_per_batch: list[dict[str, int]] = []
    for batch in batches:
        counts: dict[str, int] = {}
        for sample in batch:
            if sample.source_game_id is None:
                continue
            counts[sample.source_game_id] = counts.get(sample.source_game_id, 0) + 1
        counts_per_batch.append(counts)
    return counts_per_batch


def test_max_samples_per_game_per_batch_limits_same_game_in_batch() -> None:
    samples = _game_capped_samples()
    cap = 2
    config = DatasetSamplerConfig(
        batch_size=4,
        seed=42,
        mix_config=DatasetMixConfig(
            epoch_size=16,
            max_samples_per_game_per_batch=cap,
        ),
    )
    batches = _collect_batches(DatasetSampler(samples, config))

    for counts in _count_game_ids_per_batch(batches):
        assert all(count <= cap for count in counts.values())


def test_max_samples_per_game_per_batch_is_stable_for_same_seed_and_epoch() -> None:
    samples = _game_capped_samples()
    config = DatasetSamplerConfig(
        batch_size=4,
        seed=42,
        mix_config=DatasetMixConfig(
            epoch_size=16,
            max_samples_per_game_per_batch=2,
        ),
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


def test_max_samples_per_game_per_batch_changes_order_for_different_seed_or_epoch() -> (
    None
):
    samples = _game_capped_samples()
    base_config = DatasetSamplerConfig(
        batch_size=4,
        seed=0,
        mix_config=DatasetMixConfig(
            epoch_size=16,
            max_samples_per_game_per_batch=2,
        ),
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
                batch_size=4,
                seed=1,
                mix_config=DatasetMixConfig(
                    epoch_size=16,
                    max_samples_per_game_per_batch=2,
                ),
            ),
        ).iter_epoch(epoch=0)
        for sample in batch.samples
    ]

    assert order_epoch_1 != order_epoch_0
    assert order_seed_1 != order_epoch_0


def test_max_samples_per_game_per_batch_preserves_epoch_size_and_batch_count() -> None:
    samples = _game_capped_samples()
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=4,
            drop_last=False,
            mix_config=DatasetMixConfig(
                epoch_size=17,
                max_samples_per_game_per_batch=2,
            ),
        ),
    )

    batches = _collect_batches(sampler)

    assert [len(batch) for batch in batches] == [4, 4, 4, 4, 1]
    assert sum(len(batch) for batch in batches) == 17


@pytest.mark.parametrize("max_samples_per_game_per_batch", [0, -1])
def test_rejects_non_positive_max_samples_per_game_per_batch(
    max_samples_per_game_per_batch: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="max_samples_per_game_per_batch must be positive when set",
    ):
        DatasetSampler(
            _game_capped_samples(),
            DatasetSamplerConfig(
                batch_size=2,
                mix_config=DatasetMixConfig(
                    max_samples_per_game_per_batch=max_samples_per_game_per_batch,
                ),
            ),
        )


def test_max_samples_per_game_per_batch_ignores_none_source_game_id() -> None:
    samples = (
        _make_sample(sample_id="with-game", source_game_id="game-1"),
        _make_sample(sample_id="without-game", source_game_id=None),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=2,
            seed=0,
            mix_config=DatasetMixConfig(
                epoch_size=8,
                max_samples_per_game_per_batch=1,
            ),
        ),
    )

    batches = _collect_batches(sampler)

    assert len(batches) == 4
    for counts in _count_game_ids_per_batch(batches):
        assert all(count <= 1 for count in counts.values())


def test_max_samples_per_game_per_batch_respects_cap_with_skewed_weights() -> None:
    samples = (
        _make_sample(
            sample_id="game-1-a",
            source_game_id="game-1",
            tags=("boost",),
        ),
        _make_sample(
            sample_id="game-1-b",
            source_game_id="game-1",
            tags=("boost",),
        ),
        _make_sample(sample_id="game-2-a", source_game_id="game-2"),
        _make_sample(sample_id="game-3-a", source_game_id="game-3"),
        _make_sample(sample_id="game-4-a", source_game_id="game-4"),
    )
    cap = 2
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=4,
            seed=0,
            mix_config=DatasetMixConfig(
                tag_weights={"boost": 1e9},
                epoch_size=32,
                max_samples_per_game_per_batch=cap,
            ),
        ),
    )

    batches = _collect_batches(sampler)

    for counts in _count_game_ids_per_batch(batches):
        assert all(count <= cap for count in counts.values())


def test_game_cap_drop_last_does_not_warn_for_discarded_batch() -> None:
    samples = (
        _make_sample(sample_id="game-1-a", source_game_id="game-1"),
        _make_sample(sample_id="game-1-b", source_game_id="game-1"),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=4,
            drop_last=True,
            seed=0,
            mix_config=DatasetMixConfig(
                epoch_size=6,
                max_samples_per_game_per_batch=1,
            ),
        ),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        batches = _collect_batches(sampler)

    runtime_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "relaxing cap" in str(warning.message)
    ]

    assert len(batches) == 1
    assert len(batches[0]) == 4
    assert runtime_warnings
    assert all("batch 0" in str(warning.message) for warning in runtime_warnings)
    assert not any("batch 1" in str(warning.message) for warning in runtime_warnings)


def test_game_cap_warns_and_completes_when_unsatisfiable() -> None:
    samples = (
        _make_sample(sample_id="game-1-a", source_game_id="game-1"),
        _make_sample(sample_id="game-1-b", source_game_id="game-1"),
    )
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(
            batch_size=4,
            seed=0,
            mix_config=DatasetMixConfig(
                epoch_size=8,
                max_samples_per_game_per_batch=1,
            ),
        ),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        batches = _collect_batches(sampler)

    runtime_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "relaxing cap" in str(warning.message)
    ]
    assert len(runtime_warnings) == 2
    assert all("3 sample(s)" in str(warning.message) for warning in runtime_warnings)
    assert sum(len(batch) for batch in batches) == 8
