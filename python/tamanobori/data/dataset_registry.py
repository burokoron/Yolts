from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeAlias, cast

from tamanobori.data.training_sample import TrainingSample
from tamanobori.versions import (
    DATASET_VERSION,
    FEATURE_VERSION,
    MOVE_LABEL_VERSION,
    OUTCOME_CAUSE_ORDER,
    TARGET_VERSION,
)

PathLike: TypeAlias = str | Path

# Reserved aggregation key for missing optional string fields such as mode_id and
# start_position_source. Callers must not use "unknown" as an actual field value.
_UNKNOWN_COUNT_KEY = "unknown"

_COUNT_FIELDS_MATCHING_SAMPLE_COUNT = (
    "source_counts",
    "mode_counts",
    "outcome_counts",
    "start_position_source_counts",
)


@dataclass(frozen=True)
class DatasetRegistryEntry:
    dataset_id: str
    dataset_version: str
    shard_ids: tuple[str, ...]
    sample_count: int

    source_counts: dict[str, int]
    mode_counts: dict[str, int]
    outcome_counts: dict[str, int]
    start_position_source_counts: dict[str, int]
    tag_counts: dict[str, int]

    feature_version: str
    move_label_version: str
    target_version: str
    outcome_class_order: tuple[str, ...]

    source_checkpoint_ids: tuple[str, ...]
    source_selfplay_run_ids: tuple[str, ...]
    source_reanalyse_run_ids: tuple[str, ...]


_DATASET_REGISTRY_ENTRY_FIELD_NAMES = frozenset(
    field.name for field in fields(DatasetRegistryEntry)
)


def build_dataset_registry_entry(
    *,
    dataset_id: str,
    shard_ids: Iterable[str],
    samples: Iterable[TrainingSample],
    source_checkpoint_ids: Iterable[str] = (),
    source_selfplay_run_ids: Iterable[str] = (),
    source_reanalyse_run_ids: Iterable[str] = (),
) -> DatasetRegistryEntry:
    if not dataset_id:
        msg = "dataset_id must not be empty"
        raise ValueError(msg)

    shard_id_tuple = tuple(shard_ids)
    _validate_non_empty_identifier_tuple(shard_id_tuple, field_name="shard_ids")

    source_checkpoint_id_tuple = tuple(source_checkpoint_ids)
    source_selfplay_run_id_tuple = tuple(source_selfplay_run_ids)
    source_reanalyse_run_id_tuple = tuple(source_reanalyse_run_ids)
    _validate_identifier_tuple(
        source_checkpoint_id_tuple,
        field_name="source_checkpoint_ids",
    )
    _validate_identifier_tuple(
        source_selfplay_run_id_tuple,
        field_name="source_selfplay_run_ids",
    )
    _validate_identifier_tuple(
        source_reanalyse_run_id_tuple,
        field_name="source_reanalyse_run_ids",
    )

    sample_tuple = tuple(samples)
    if not sample_tuple:
        msg = "samples must not be empty"
        raise ValueError(msg)

    feature_version = _require_uniform_version(
        (sample.feature_version for sample in sample_tuple),
        field_name="feature_version",
    )
    move_label_version = _require_uniform_version(
        (sample.move_label_version for sample in sample_tuple),
        field_name="move_label_version",
    )
    _validate_version_field("feature_version", feature_version, FEATURE_VERSION)
    _validate_version_field(
        "move_label_version", move_label_version, MOVE_LABEL_VERSION
    )

    source_counts = Counter(sample.source for sample in sample_tuple)
    mode_counts = Counter(
        _normalize_optional_count_key(sample.mode_id, field_name="mode_id")
        for sample in sample_tuple
    )
    start_position_source_counts = Counter(
        _normalize_optional_count_key(
            sample.start_position_source,
            field_name="start_position_source",
        )
        for sample in sample_tuple
    )
    outcome_counts = Counter(
        _outcome_count_key(sample.outcome_cause_target) for sample in sample_tuple
    )
    tag_counts: Counter[str] = Counter()
    for sample in sample_tuple:
        tag_counts.update(sample.tags)

    return DatasetRegistryEntry(
        dataset_id=dataset_id,
        dataset_version=DATASET_VERSION,
        shard_ids=shard_id_tuple,
        sample_count=len(sample_tuple),
        source_counts=dict(source_counts),
        mode_counts=dict(mode_counts),
        outcome_counts=dict(outcome_counts),
        start_position_source_counts=dict(start_position_source_counts),
        tag_counts=dict(tag_counts),
        feature_version=feature_version,
        move_label_version=move_label_version,
        target_version=TARGET_VERSION,
        outcome_class_order=OUTCOME_CAUSE_ORDER,
        source_checkpoint_ids=source_checkpoint_id_tuple,
        source_selfplay_run_ids=source_selfplay_run_id_tuple,
        source_reanalyse_run_ids=source_reanalyse_run_id_tuple,
    )


def dataset_registry_entry_to_dict(entry: DatasetRegistryEntry) -> dict[str, object]:
    return {
        "dataset_id": entry.dataset_id,
        "dataset_version": entry.dataset_version,
        "shard_ids": list(entry.shard_ids),
        "sample_count": entry.sample_count,
        "source_counts": dict(entry.source_counts),
        "mode_counts": dict(entry.mode_counts),
        "outcome_counts": dict(entry.outcome_counts),
        "start_position_source_counts": dict(entry.start_position_source_counts),
        "tag_counts": dict(entry.tag_counts),
        "feature_version": entry.feature_version,
        "move_label_version": entry.move_label_version,
        "target_version": entry.target_version,
        "outcome_class_order": list(entry.outcome_class_order),
        "source_checkpoint_ids": list(entry.source_checkpoint_ids),
        "source_selfplay_run_ids": list(entry.source_selfplay_run_ids),
        "source_reanalyse_run_ids": list(entry.source_reanalyse_run_ids),
    }


def dataset_registry_entry_from_dict(
    payload: Mapping[str, object],
) -> DatasetRegistryEntry:
    _validate_top_level_keys(payload)

    dataset_version = _require_str(payload, "dataset_version")
    _validate_version_field("dataset_version", dataset_version, DATASET_VERSION)

    feature_version = _require_str(payload, "feature_version")
    _validate_version_field("feature_version", feature_version, FEATURE_VERSION)

    move_label_version = _require_str(payload, "move_label_version")
    _validate_version_field(
        "move_label_version", move_label_version, MOVE_LABEL_VERSION
    )

    target_version = _require_str(payload, "target_version")
    _validate_version_field("target_version", target_version, TARGET_VERSION)

    outcome_class_order = _require_str_tuple(payload, "outcome_class_order")
    if outcome_class_order != OUTCOME_CAUSE_ORDER:
        msg = (
            "outcome_class_order mismatch: "
            f"expected {list(OUTCOME_CAUSE_ORDER)!r}, got {list(outcome_class_order)!r}"
        )
        raise ValueError(msg)

    sample_count = _require_int(payload, "sample_count")
    if sample_count < 1:
        msg = f"sample_count must be at least 1, got {sample_count}"
        raise ValueError(msg)

    dataset_id = _require_str(payload, "dataset_id")
    if not dataset_id:
        msg = "dataset_id must not be empty"
        raise ValueError(msg)

    shard_ids = _require_str_tuple(payload, "shard_ids")
    _validate_non_empty_identifier_tuple(shard_ids, field_name="shard_ids")

    source_counts = _parse_count_dict(
        payload["source_counts"], field_name="source_counts"
    )
    mode_counts = _parse_count_dict(payload["mode_counts"], field_name="mode_counts")
    outcome_counts = _parse_count_dict(
        payload["outcome_counts"],
        field_name="outcome_counts",
    )
    start_position_source_counts = _parse_count_dict(
        payload["start_position_source_counts"],
        field_name="start_position_source_counts",
    )
    tag_counts = _parse_count_dict(payload["tag_counts"], field_name="tag_counts")
    _validate_count_totals(
        {
            "source_counts": source_counts,
            "mode_counts": mode_counts,
            "outcome_counts": outcome_counts,
            "start_position_source_counts": start_position_source_counts,
        },
        sample_count=sample_count,
    )

    source_checkpoint_ids = _require_str_tuple(payload, "source_checkpoint_ids")
    source_selfplay_run_ids = _require_str_tuple(payload, "source_selfplay_run_ids")
    source_reanalyse_run_ids = _require_str_tuple(payload, "source_reanalyse_run_ids")
    _validate_identifier_tuple(
        source_checkpoint_ids,
        field_name="source_checkpoint_ids",
    )
    _validate_identifier_tuple(
        source_selfplay_run_ids,
        field_name="source_selfplay_run_ids",
    )
    _validate_identifier_tuple(
        source_reanalyse_run_ids,
        field_name="source_reanalyse_run_ids",
    )

    return DatasetRegistryEntry(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        shard_ids=shard_ids,
        sample_count=sample_count,
        source_counts=source_counts,
        mode_counts=mode_counts,
        outcome_counts=outcome_counts,
        start_position_source_counts=start_position_source_counts,
        tag_counts=tag_counts,
        feature_version=feature_version,
        move_label_version=move_label_version,
        target_version=target_version,
        outcome_class_order=outcome_class_order,
        source_checkpoint_ids=source_checkpoint_ids,
        source_selfplay_run_ids=source_selfplay_run_ids,
        source_reanalyse_run_ids=source_reanalyse_run_ids,
    )


def write_dataset_registry_json(path: PathLike, entry: DatasetRegistryEntry) -> None:
    output_path = Path(path)
    payload = json.dumps(
        dataset_registry_entry_to_dict(entry),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.write("\n")


def read_dataset_registry_json(path: PathLike) -> DatasetRegistryEntry:
    input_path = Path(path)
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        msg = f"malformed JSON: {exc.msg}"
        raise ValueError(msg) from exc

    if not isinstance(payload, dict):
        payload_type = type(payload).__name__
        msg = f"JSON object expected, got {payload_type}"
        raise ValueError(msg)

    return dataset_registry_entry_from_dict(payload)


def _normalize_optional_count_key(value: str | None, *, field_name: str) -> str:
    if value is None:
        return _UNKNOWN_COUNT_KEY
    if value == _UNKNOWN_COUNT_KEY:
        msg = (
            f"{field_name} must not be the reserved aggregation key "
            f"{_UNKNOWN_COUNT_KEY!r}"
        )
        raise ValueError(msg)
    return value


def _outcome_count_key(outcome_cause_target: int | None) -> str:
    if outcome_cause_target is None:
        return _UNKNOWN_COUNT_KEY

    max_class = len(OUTCOME_CAUSE_ORDER) - 1
    if outcome_cause_target < 0 or outcome_cause_target > max_class:
        msg = (
            "outcome_cause_target must be in "
            f"[0, {max_class}], got {outcome_cause_target}"
        )
        raise ValueError(msg)
    return OUTCOME_CAUSE_ORDER[outcome_cause_target]


def _validate_count_totals(
    counts: Mapping[str, dict[str, int]],
    *,
    sample_count: int,
) -> None:
    for field_name in _COUNT_FIELDS_MATCHING_SAMPLE_COUNT:
        total = sum(counts[field_name].values())
        if total != sample_count:
            msg = (
                f"{field_name} total ({total}) does not match "
                f"sample_count ({sample_count})"
            )
            raise ValueError(msg)


def _validate_non_empty_identifier_tuple(
    values: tuple[str, ...],
    *,
    field_name: str,
) -> None:
    if not values:
        msg = f"{field_name} must not be empty"
        raise ValueError(msg)
    _validate_identifier_tuple(values, field_name=field_name)


def _validate_identifier_tuple(
    values: tuple[str, ...],
    *,
    field_name: str,
) -> None:
    for index, value in enumerate(values):
        if not value:
            msg = f"{field_name}[{index}] must not be empty"
            raise ValueError(msg)
    if len(values) != len(set(values)):
        msg = f"{field_name} must not contain duplicates"
        raise ValueError(msg)


def _require_uniform_version(
    versions: Iterable[str],
    *,
    field_name: str,
) -> str:
    version_tuple = tuple(versions)
    unique_versions = frozenset(version_tuple)
    if len(unique_versions) != 1:
        msg = (
            f"{field_name} mismatch across samples: "
            f"expected one value, got {sorted(unique_versions)!r}"
        )
        raise ValueError(msg)
    return version_tuple[0]


def _validate_version_field(name: str, actual: str, expected: str) -> None:
    if actual != expected:
        msg = f"{name} mismatch: expected {expected!r}, got {actual!r}"
        raise ValueError(msg)


def _validate_top_level_keys(payload: Mapping[str, object]) -> None:
    missing_keys = sorted(_DATASET_REGISTRY_ENTRY_FIELD_NAMES - payload.keys())
    if missing_keys:
        msg = f"missing keys: {missing_keys}"
        raise ValueError(msg)

    unknown_keys = sorted(set(payload.keys()) - _DATASET_REGISTRY_ENTRY_FIELD_NAMES)
    if unknown_keys:
        msg = f"unknown keys: {unknown_keys}"
        raise ValueError(msg)


def _parse_count_dict(value: object, *, field_name: str) -> dict[str, int]:
    if not isinstance(value, dict):
        msg = f"{field_name} must be an object, got {type(value).__name__}"
        raise ValueError(msg)

    object_mapping = cast(Mapping[str, object], value)
    out: dict[str, int] = {}
    for key, count in object_mapping.items():
        if not isinstance(key, str):
            msg = f"{field_name} keys must be strings, got {type(key).__name__}"
            raise ValueError(msg)
        if isinstance(count, bool) or not isinstance(count, int):
            msg = (
                f"{field_name}[{key!r}] must be an integer, got {type(count).__name__}"
            )
            raise ValueError(msg)
        if count < 0:
            msg = f"{field_name}[{key!r}] must be non-negative, got {count}"
            raise ValueError(msg)
        out[key] = count
    return out


def _require_str(payload: Mapping[str, object], field_name: str) -> str:
    value = payload[field_name]
    if not isinstance(value, str):
        msg = f"{field_name} must be a string, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_int(payload: Mapping[str, object], field_name: str) -> int:
    value = payload[field_name]
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{field_name} must be an integer, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_str_tuple(
    payload: Mapping[str, object], field_name: str
) -> tuple[str, ...]:
    return _parse_str_sequence(payload[field_name], field_name=field_name)


def _parse_str_sequence(value: object, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            msg = f"{field_name}[{index}] must be a string, got {type(item).__name__}"
            raise ValueError(msg)
        out.append(item)
    return tuple(out)
