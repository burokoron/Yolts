from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import TypeAlias, cast

from tamanobori.data.training_sample import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.versions import MOVE_LABEL_SIZE

PathLike: TypeAlias = str | Path

_TRAINING_SAMPLE_FIELD_NAMES = frozenset(field.name for field in fields(TrainingSample))
_TARGET_LOSS_WEIGHT_FIELD_NAMES = frozenset(
    field.name for field in fields(TargetLossWeights)
)
_SPARSE_MOVE_DISTRIBUTION_KEYS = frozenset({"moves", "probs"})
_SPARSE_MOVE_VALUES_KEYS = frozenset({"moves", "values"})


def training_sample_to_dict(sample: TrainingSample) -> dict[str, object]:
    return {
        "sample_id": sample.sample_id,
        "features_ref": sample.features_ref,
        "sfen": sample.sfen,
        "side_to_move": sample.side_to_move,
        "legal_moves": list(sample.legal_moves),
        "policy_normal_target": _sparse_move_distribution_to_dict(
            sample.policy_normal_target
        ),
        "policy_style_target": _sparse_move_distribution_to_dict(
            sample.policy_style_target
        ),
        "q_normal_result_target": _sparse_move_values_to_dict(
            sample.q_normal_result_target
        ),
        "q_nyugyoku_target": _sparse_move_values_to_dict(sample.q_nyugyoku_target),
        "outcome_cause_target": sample.outcome_cause_target,
        "moves_left_target": sample.moves_left_target,
        "sample_weight": sample.sample_weight,
        "loss_weights": _target_loss_weights_to_dict(sample.loss_weights),
        "source": sample.source,
        "source_game_id": sample.source_game_id,
        "source_step_index": sample.source_step_index,
        "source_ply": sample.source_ply,
        "absolute_ply": sample.absolute_ply,
        "terminal_ply": sample.terminal_ply,
        "model_version": sample.model_version,
        "feature_version": sample.feature_version,
        "move_label_version": sample.move_label_version,
        "search_config_id": sample.search_config_id,
        "mode_id": sample.mode_id,
        "target_policy_head": sample.target_policy_head,
        "start_position_source": sample.start_position_source,
        "tags": list(sample.tags),
    }


def training_sample_from_dict(payload: Mapping[str, object]) -> TrainingSample:
    _validate_top_level_keys(payload)

    sample = TrainingSample(
        sample_id=_require_str(payload, "sample_id"),
        features_ref=_require_optional_str(payload, "features_ref"),
        sfen=_require_str(payload, "sfen"),
        side_to_move=_require_int(payload, "side_to_move"),
        legal_moves=_require_int_tuple(payload, "legal_moves"),
        policy_normal_target=_parse_sparse_move_distribution(
            payload["policy_normal_target"],
            field_name="policy_normal_target",
        ),
        policy_style_target=_parse_sparse_move_distribution(
            payload["policy_style_target"],
            field_name="policy_style_target",
        ),
        q_normal_result_target=_parse_sparse_move_values(
            payload["q_normal_result_target"],
            field_name="q_normal_result_target",
        ),
        q_nyugyoku_target=_parse_sparse_move_values(
            payload["q_nyugyoku_target"],
            field_name="q_nyugyoku_target",
        ),
        outcome_cause_target=_require_optional_int(payload, "outcome_cause_target"),
        moves_left_target=_require_optional_float(payload, "moves_left_target"),
        sample_weight=_require_float(payload, "sample_weight"),
        loss_weights=_parse_target_loss_weights(payload["loss_weights"]),
        source=_require_str(payload, "source"),
        source_game_id=_require_optional_str(payload, "source_game_id"),
        source_step_index=_require_optional_int(payload, "source_step_index"),
        source_ply=_require_optional_int(payload, "source_ply"),
        absolute_ply=_require_optional_int(payload, "absolute_ply"),
        terminal_ply=_require_optional_int(payload, "terminal_ply"),
        model_version=_require_optional_str(payload, "model_version"),
        feature_version=_require_str(payload, "feature_version"),
        move_label_version=_require_str(payload, "move_label_version"),
        search_config_id=_require_optional_str(payload, "search_config_id"),
        mode_id=_require_optional_str(payload, "mode_id"),
        target_policy_head=_require_optional_str(payload, "target_policy_head"),
        start_position_source=_require_optional_str(payload, "start_position_source"),
        tags=_require_str_tuple(payload, "tags"),
    )
    sample.validate(MOVE_LABEL_SIZE)
    return sample


def write_training_sample_jsonl(
    path: PathLike,
    samples: Iterable[TrainingSample],
) -> int:
    output_path = Path(path)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            line = json.dumps(
                training_sample_to_dict(sample),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            handle.write(line)
            handle.write("\n")
            count += 1
    return count


def read_training_sample_jsonl(path: PathLike) -> tuple[TrainingSample, ...]:
    input_path = Path(path)
    samples: list[TrainingSample] = []
    with input_path.open(encoding="utf-8", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"line {line_number}: malformed JSON: {exc.msg}"
                raise ValueError(msg) from exc
            if not isinstance(payload, dict):
                payload_type = type(payload).__name__
                msg = f"line {line_number}: JSON object expected, got {payload_type}"
                raise ValueError(msg)
            try:
                sample = training_sample_from_dict(payload)
            except ValueError as exc:
                msg = f"line {line_number}: {exc}"
                raise ValueError(msg) from exc
            samples.append(sample)
    return tuple(samples)


def _sparse_move_distribution_to_dict(
    distribution: SparseMoveDistribution | None,
) -> dict[str, list[int] | list[float]] | None:
    if distribution is None:
        return None
    return {
        "moves": list(distribution.moves),
        "probs": list(distribution.probs),
    }


def _sparse_move_values_to_dict(
    values: SparseMoveValues | None,
) -> dict[str, list[int] | list[float]] | None:
    if values is None:
        return None
    return {
        "moves": list(values.moves),
        "values": list(values.values),
    }


def _target_loss_weights_to_dict(weights: TargetLossWeights) -> dict[str, float]:
    return {field.name: getattr(weights, field.name) for field in fields(weights)}


def _validate_top_level_keys(payload: Mapping[str, object]) -> None:
    missing_keys = sorted(_TRAINING_SAMPLE_FIELD_NAMES - payload.keys())
    if missing_keys:
        msg = f"missing keys: {missing_keys}"
        raise ValueError(msg)

    unknown_keys = sorted(set(payload.keys()) - _TRAINING_SAMPLE_FIELD_NAMES)
    if unknown_keys:
        msg = f"unknown keys: {unknown_keys}"
        raise ValueError(msg)


def _as_object_mapping(
    value: object,
    *,
    field_name: str,
    allow_null: bool = False,
) -> Mapping[str, object]:
    if not isinstance(value, dict):
        null_suffix = " or null" if allow_null else ""
        msg = f"{field_name} must be an object{null_suffix}, got {type(value).__name__}"
        raise ValueError(msg)
    return cast(Mapping[str, object], value)


def _parse_sparse_move_distribution(
    value: object,
    *,
    field_name: str,
) -> SparseMoveDistribution | None:
    if value is None:
        return None

    object_mapping = _as_object_mapping(
        value,
        field_name=field_name,
        allow_null=True,
    )
    keys = frozenset(object_mapping.keys())
    missing_keys = sorted(_SPARSE_MOVE_DISTRIBUTION_KEYS - keys)
    if missing_keys:
        msg = f"{field_name} missing keys: {missing_keys}"
        raise ValueError(msg)
    unknown_keys = sorted(keys - _SPARSE_MOVE_DISTRIBUTION_KEYS)
    if unknown_keys:
        msg = f"{field_name} unknown keys: {unknown_keys}"
        raise ValueError(msg)

    moves = _parse_int_sequence(
        object_mapping["moves"],
        field_name=f"{field_name}.moves",
    )
    probs = _parse_float_sequence(
        object_mapping["probs"],
        field_name=f"{field_name}.probs",
    )
    return SparseMoveDistribution(moves=moves, probs=probs)


def _parse_sparse_move_values(
    value: object,
    *,
    field_name: str,
) -> SparseMoveValues | None:
    if value is None:
        return None

    object_mapping = _as_object_mapping(
        value,
        field_name=field_name,
        allow_null=True,
    )
    keys = frozenset(object_mapping.keys())
    missing_keys = sorted(_SPARSE_MOVE_VALUES_KEYS - keys)
    if missing_keys:
        msg = f"{field_name} missing keys: {missing_keys}"
        raise ValueError(msg)
    unknown_keys = sorted(keys - _SPARSE_MOVE_VALUES_KEYS)
    if unknown_keys:
        msg = f"{field_name} unknown keys: {unknown_keys}"
        raise ValueError(msg)

    moves = _parse_int_sequence(
        object_mapping["moves"],
        field_name=f"{field_name}.moves",
    )
    values = _parse_float_sequence(
        object_mapping["values"],
        field_name=f"{field_name}.values",
    )
    return SparseMoveValues(moves=moves, values=values)


def _parse_target_loss_weights(value: object) -> TargetLossWeights:
    object_mapping = _as_object_mapping(value, field_name="loss_weights")
    keys = frozenset(object_mapping.keys())
    missing_keys = sorted(_TARGET_LOSS_WEIGHT_FIELD_NAMES - keys)
    if missing_keys:
        msg = f"loss_weights missing keys: {missing_keys}"
        raise ValueError(msg)
    unknown_keys = sorted(keys - _TARGET_LOSS_WEIGHT_FIELD_NAMES)
    if unknown_keys:
        msg = f"loss_weights unknown keys: {unknown_keys}"
        raise ValueError(msg)

    return TargetLossWeights(
        **{
            field.name: _require_float_value(
                object_mapping[field.name],
                field_name=f"loss_weights.{field.name}",
            )
            for field in fields(TargetLossWeights)
        }
    )


def _require_str(payload: Mapping[str, object], field_name: str) -> str:
    value = payload[field_name]
    if not isinstance(value, str):
        msg = f"{field_name} must be a string, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_optional_str(payload: Mapping[str, object], field_name: str) -> str | None:
    value = payload[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"{field_name} must be a string or null, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_int(payload: Mapping[str, object], field_name: str) -> int:
    return _require_int_value(payload[field_name], field_name=field_name)


def _require_optional_int(payload: Mapping[str, object], field_name: str) -> int | None:
    value = payload[field_name]
    if value is None:
        return None
    return _require_int_value(value, field_name=field_name)


def _require_float(payload: Mapping[str, object], field_name: str) -> float:
    return _require_float_value(payload[field_name], field_name=field_name)


def _require_optional_float(
    payload: Mapping[str, object],
    field_name: str,
) -> float | None:
    value = payload[field_name]
    if value is None:
        return None
    return _require_float_value(value, field_name=field_name)


def _require_int_tuple(
    payload: Mapping[str, object], field_name: str
) -> tuple[int, ...]:
    return _parse_int_sequence(payload[field_name], field_name=field_name)


def _require_str_tuple(
    payload: Mapping[str, object], field_name: str
) -> tuple[str, ...]:
    return _parse_str_sequence(payload[field_name], field_name=field_name)


def _require_int_value(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{field_name} must be an integer, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _require_float_value(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{field_name} must be a number, got {type(value).__name__}"
        raise ValueError(msg)
    return float(value)


def _parse_int_sequence(value: object, *, field_name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    return tuple(
        _require_int_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(value)
    )


def _parse_float_sequence(value: object, *, field_name: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        msg = f"{field_name} must be an array, got {type(value).__name__}"
        raise ValueError(msg)
    return tuple(
        _require_float_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(value)
    )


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
