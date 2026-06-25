from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TypeAlias

from tamanobori.data.training_dataset import TrainingDataset
from tamanobori.data.training_sample import TrainingSample

GroupKey: TypeAlias = tuple[str, str]


@dataclass(frozen=True)
class TrainingDatasetSplitConfig:
    validation_ratio: float = 0.05
    seed: int = 0


@dataclass(frozen=True)
class TrainingDatasetSplit:
    train_samples: tuple[TrainingSample, ...]
    validation_samples: tuple[TrainingSample, ...]
    train_group_keys: tuple[GroupKey, ...]
    validation_group_keys: tuple[GroupKey, ...]


def split_training_dataset(
    dataset: TrainingDataset,
    config: TrainingDatasetSplitConfig | None = None,
) -> TrainingDatasetSplit:
    if config is None:
        config = TrainingDatasetSplitConfig()

    if config.validation_ratio <= 0.0 or config.validation_ratio >= 1.0:
        msg = (
            "validation_ratio must be in the open interval (0.0, 1.0); "
            f"got {config.validation_ratio}"
        )
        raise ValueError(msg)

    group_order: list[GroupKey] = []
    seen_groups: set[GroupKey] = set()

    for sample in dataset.samples:
        group_key = _group_key_from_sample(sample)
        if group_key not in seen_groups:
            group_order.append(group_key)
            seen_groups.add(group_key)

    group_count = len(group_order)
    if group_count < 2:
        msg = f"group count must be at least 2; got {group_count}"
        raise ValueError(msg)

    validation_group_count = round(group_count * config.validation_ratio)
    validation_group_count = max(1, min(group_count - 1, validation_group_count))

    dataset_id = dataset.registry.dataset_id
    sorted_groups = sorted(
        group_order,
        key=lambda group_key: _stable_group_hash(
            dataset_id=dataset_id,
            seed=config.seed,
            group_key=group_key,
        ),
    )
    validation_groups = frozenset(sorted_groups[:validation_group_count])

    train_samples: list[TrainingSample] = []
    validation_samples: list[TrainingSample] = []
    train_group_keys: list[GroupKey] = []
    validation_group_keys: list[GroupKey] = []
    train_group_keys_seen: set[GroupKey] = set()
    validation_group_keys_seen: set[GroupKey] = set()

    for sample in dataset.samples:
        group_key = _group_key_from_sample(sample)
        if group_key in validation_groups:
            validation_samples.append(sample)
            if group_key not in validation_group_keys_seen:
                validation_group_keys.append(group_key)
                validation_group_keys_seen.add(group_key)
        else:
            train_samples.append(sample)
            if group_key not in train_group_keys_seen:
                train_group_keys.append(group_key)
                train_group_keys_seen.add(group_key)

    return TrainingDatasetSplit(
        train_samples=tuple(train_samples),
        validation_samples=tuple(validation_samples),
        train_group_keys=tuple(train_group_keys),
        validation_group_keys=tuple(validation_group_keys),
    )


def _group_key_from_sample(sample: TrainingSample) -> GroupKey:
    if sample.source_game_id is None:
        msg = "source_game_id must not be None for train / validation split"
        raise ValueError(msg)
    return (sample.source, sample.source_game_id)


def _stable_group_hash(*, dataset_id: str, seed: int, group_key: GroupKey) -> int:
    source, source_game_id = group_key
    payload = f"{dataset_id}\0{seed}\0{source}\0{source_game_id}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
