from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from tamanobori.data.dataset_registry import (
    DatasetRegistryEntry,
    build_dataset_registry_entry,
    read_dataset_registry_json,
)
from tamanobori.data.training_sample import TrainingSample
from tamanobori.data.training_sample_shard import read_training_sample_jsonl

PathLike: TypeAlias = str | Path

# Fields that build_dataset_registry_entry re-aggregates from shard samples.
# dataset_version, target_version, outcome_class_order are already checked when
# reading registry JSON. Lineage ids are registry metadata and are not derivable
# from shards, so they are not compared here.
_REGISTRY_FIELDS_AGGREGATED_FROM_SAMPLES = (
    "sample_count",
    "source_counts",
    "mode_counts",
    "outcome_counts",
    "start_position_source_counts",
    "tag_counts",
    "feature_version",
    "move_label_version",
)


@dataclass(frozen=True)
class TrainingDataset:
    registry: DatasetRegistryEntry
    samples: tuple[TrainingSample, ...]


def read_training_dataset(
    registry_path: PathLike,
    shard_paths: Mapping[str, PathLike],
) -> TrainingDataset:
    registry = read_dataset_registry_json(registry_path)
    _validate_shard_paths(registry.shard_ids, shard_paths)

    samples: list[TrainingSample] = []
    for shard_id in registry.shard_ids:
        shard_samples = read_training_sample_jsonl(shard_paths[shard_id])
        if not shard_samples:
            msg = f"shard {shard_id!r} must not be empty"
            raise ValueError(msg)
        samples.extend(shard_samples)

    sample_tuple = tuple(samples)

    rebuilt = build_dataset_registry_entry(
        dataset_id=registry.dataset_id,
        shard_ids=registry.shard_ids,
        samples=sample_tuple,
        source_checkpoint_ids=registry.source_checkpoint_ids,
        source_selfplay_run_ids=registry.source_selfplay_run_ids,
        source_reanalyse_run_ids=registry.source_reanalyse_run_ids,
    )
    _validate_rebuilt_registry_matches(registry, rebuilt)

    return TrainingDataset(registry=registry, samples=sample_tuple)


def _validate_shard_paths(
    shard_ids: tuple[str, ...],
    shard_paths: Mapping[str, PathLike],
) -> None:
    registry_shard_ids = frozenset(shard_ids)
    provided_shard_ids = frozenset(shard_paths.keys())

    missing_shard_ids = sorted(registry_shard_ids - provided_shard_ids)
    if missing_shard_ids:
        msg = f"missing shard_paths keys: {missing_shard_ids}"
        raise ValueError(msg)

    unknown_shard_ids = sorted(provided_shard_ids - registry_shard_ids)
    if unknown_shard_ids:
        msg = f"unknown shard_paths keys: {unknown_shard_ids}"
        raise ValueError(msg)


def _validate_rebuilt_registry_matches(
    registry: DatasetRegistryEntry,
    rebuilt: DatasetRegistryEntry,
) -> None:
    for field_name in _REGISTRY_FIELDS_AGGREGATED_FROM_SAMPLES:
        expected = getattr(registry, field_name)
        actual = getattr(rebuilt, field_name)
        if expected != actual:
            msg = f"{field_name} mismatch: expected {expected!r}, got {actual!r}"
            raise ValueError(msg)
