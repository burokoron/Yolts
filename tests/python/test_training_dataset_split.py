from __future__ import annotations

from dataclasses import replace

import pytest

from tamanobori.data import (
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
    source: str = "selfplay",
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
        mode_id="normal",
        target_policy_head="normal",
        start_position_source="initial",
        tags=("normal_mode",),
    )


def _make_dataset(
    samples: tuple[TrainingSample, ...],
    *,
    dataset_id: str = "dataset-001",
) -> TrainingDataset:
    registry = build_dataset_registry_entry(
        dataset_id=dataset_id,
        shard_ids=("shard-a",),
        samples=samples,
    )
    return TrainingDataset(registry=registry, samples=samples)


def _multi_game_samples() -> tuple[TrainingSample, ...]:
    return (
        _make_sample(sample_id="g1-s0", source_game_id="game-1", source_step_index=0),
        _make_sample(sample_id="g1-s1", source_game_id="game-1", source_step_index=1),
        _make_sample(sample_id="g2-s0", source_game_id="game-2", source_step_index=0),
        _make_sample(sample_id="g3-s0", source_game_id="game-3", source_step_index=0),
        _make_sample(sample_id="g3-s1", source_game_id="game-3", source_step_index=1),
        _make_sample(sample_id="g4-s0", source_game_id="game-4", source_step_index=0),
        _make_sample(sample_id="g5-s0", source_game_id="game-5", source_step_index=0),
        _make_sample(sample_id="g6-s0", source_game_id="game-6", source_step_index=0),
        _make_sample(sample_id="g7-s0", source_game_id="game-7", source_step_index=0),
        _make_sample(sample_id="g8-s0", source_game_id="game-8", source_step_index=0),
    )


def test_split_does_not_leak_source_game_id_across_train_and_validation() -> None:
    dataset = _make_dataset(_multi_game_samples())
    split = split_training_dataset(dataset)

    train_game_ids = {sample.source_game_id for sample in split.train_samples}
    validation_game_ids = {sample.source_game_id for sample in split.validation_samples}

    assert train_game_ids.isdisjoint(validation_game_ids)
    assert train_game_ids | validation_game_ids == {
        f"game-{index}" for index in range(1, 9)
    }


def test_split_is_stable_for_same_seed_and_changes_for_different_seed() -> None:
    dataset = _make_dataset(_multi_game_samples())

    split_a = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.25, seed=0),
    )
    split_b = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.25, seed=0),
    )
    split_c = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.25, seed=1),
    )

    assert split_a.validation_group_keys == split_b.validation_group_keys
    assert split_a.train_group_keys == split_b.train_group_keys
    assert split_c.validation_group_keys != split_a.validation_group_keys


def test_split_keeps_both_sides_non_empty_for_small_validation_ratio() -> None:
    dataset = _make_dataset(_multi_game_samples())

    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.01, seed=0),
    )

    assert split.train_samples
    assert split.validation_samples
    assert split.train_group_keys
    assert split.validation_group_keys


def test_split_rejects_none_source_game_id() -> None:
    broken_sample = replace(
        _make_sample(sample_id="missing-game-id", source_game_id="game-1"),
        source_game_id=None,
    )
    dataset = _make_dataset(
        (broken_sample, _make_sample(sample_id="ok", source_game_id="game-2"))
    )

    with pytest.raises(ValueError, match="source_game_id must not be None"):
        split_training_dataset(dataset)


@pytest.mark.parametrize("validation_ratio", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_invalid_validation_ratio(validation_ratio: float) -> None:
    dataset = _make_dataset(_multi_game_samples())

    with pytest.raises(
        ValueError, match="validation_ratio must be in the open interval"
    ):
        split_training_dataset(
            dataset,
            TrainingDatasetSplitConfig(validation_ratio=validation_ratio),
        )


def test_split_rejects_single_group_dataset() -> None:
    samples = (
        _make_sample(sample_id="g1-s0", source_game_id="game-1", source_step_index=0),
        _make_sample(sample_id="g1-s1", source_game_id="game-1", source_step_index=1),
    )
    dataset = _make_dataset(samples)

    with pytest.raises(ValueError, match="group count must be at least 2"):
        split_training_dataset(dataset)


def test_split_preserves_original_sample_order_within_each_side() -> None:
    samples = _multi_game_samples()
    dataset = _make_dataset(samples)
    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.25, seed=0),
    )

    original_order = [sample.sample_id for sample in samples]

    train_positions = [
        original_order.index(sample_id)
        for sample_id in (sample.sample_id for sample in split.train_samples)
    ]
    validation_positions = [
        original_order.index(sample_id)
        for sample_id in (sample.sample_id for sample in split.validation_samples)
    ]

    assert train_positions == sorted(train_positions)
    assert validation_positions == sorted(validation_positions)


def test_split_clamps_validation_group_count_at_upper_bound() -> None:
    samples = (
        _make_sample(sample_id="g1-s0", source_game_id="game-1", source_step_index=0),
        _make_sample(sample_id="g2-s0", source_game_id="game-2", source_step_index=0),
    )
    dataset = _make_dataset(samples)
    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.75, seed=0),
    )

    assert len(split.validation_group_keys) == 1
    assert len(split.train_group_keys) == 1
    assert split.train_samples
    assert split.validation_samples


def test_split_group_keys_follow_first_seen_order_within_each_side() -> None:
    samples = (
        _make_sample(sample_id="g2-s0", source_game_id="game-2", source_step_index=0),
        _make_sample(sample_id="g1-s0", source_game_id="game-1", source_step_index=0),
        _make_sample(sample_id="g2-s1", source_game_id="game-2", source_step_index=1),
        _make_sample(sample_id="g3-s0", source_game_id="game-3", source_step_index=0),
        _make_sample(sample_id="g1-s1", source_game_id="game-1", source_step_index=1),
    )
    dataset = _make_dataset(samples)
    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.34, seed=0),
    )

    train_keys = list(split.train_group_keys)
    validation_keys = list(split.validation_group_keys)

    for keys in (train_keys, validation_keys):
        seen: set[tuple[str, str]] = set()
        for key in keys:
            assert key not in seen
            seen.add(key)

    train_first_seen = []
    validation_first_seen = []
    train_seen: set[tuple[str, str]] = set()
    validation_seen: set[tuple[str, str]] = set()
    validation_group_set = frozenset(validation_keys)

    for sample in samples:
        assert sample.source_game_id is not None
        key = (sample.source, sample.source_game_id)
        if key in validation_group_set:
            if key not in validation_seen:
                validation_first_seen.append(key)
                validation_seen.add(key)
        else:
            if key not in train_seen:
                train_first_seen.append(key)
                train_seen.add(key)

    assert train_keys == train_first_seen
    assert validation_keys == validation_first_seen


def test_split_uses_source_and_source_game_id_as_group_key() -> None:
    samples = (
        _make_sample(
            sample_id="selfplay-g1",
            source="selfplay",
            source_game_id="shared-id",
        ),
        _make_sample(
            sample_id="reanalyse-g1",
            source="reanalyse",
            source_game_id="shared-id",
        ),
        _make_sample(
            sample_id="selfplay-g2",
            source="selfplay",
            source_game_id="game-2",
        ),
    )
    dataset = _make_dataset(samples)
    split = split_training_dataset(
        dataset,
        TrainingDatasetSplitConfig(validation_ratio=0.34, seed=0),
    )

    assert len(split.train_group_keys) + len(split.validation_group_keys) == 3
