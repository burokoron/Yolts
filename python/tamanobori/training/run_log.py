from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeAlias

from tamanobori._json import (
    _require_float_value,
    _require_int_value,
    _require_non_negative_int,
    _require_optional_str,
    _require_str,
    _require_str_tuple,
    _validate_object_keys,
)
from tamanobori.training.trainer import (
    TrainingEpochResult,
    TrainingEpochStepResult,
)

PathLike: TypeAlias = str | Path

_LOSS_METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("total", "train/loss_total"),
    ("policy_normal", "train/loss_policy_normal"),
    ("policy_style", "train/loss_policy_style"),
    ("q_normal_result", "train/loss_q_normal_result"),
    ("q_nyugyoku", "train/loss_q_nyugyoku"),
    ("outcome", "train/loss_outcome"),
    ("moves_left", "train/loss_moves_left"),
)

_COUNT_FIELD_NAMES = (
    "source_counts",
    "mode_counts",
    "outcome_counts",
    "start_position_source_counts",
    "tag_counts",
)


@dataclass(frozen=True)
class TrainingRunLog:
    training_run_id: str
    config_id: str
    phase_id: str
    start_time: str
    end_time: str | None

    input_checkpoint_id: str | None
    output_checkpoint_ids: tuple[str, ...]
    dataset_ids: tuple[str, ...]

    total_optimizer_steps: int
    total_seen_samples: int
    total_seen_positions: int

    metrics: dict[str, tuple[tuple[int, float], ...]]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]

    def validate(self) -> None:
        for field_name in ("training_run_id", "config_id", "phase_id", "start_time"):
            value = getattr(self, field_name)
            if not value:
                msg = f"{field_name} must not be empty"
                raise ValueError(msg)

        if self.total_optimizer_steps < 0:
            msg = (
                "total_optimizer_steps must be non-negative; "
                f"got {self.total_optimizer_steps}"
            )
            raise ValueError(msg)
        if self.total_seen_samples < 0:
            msg = (
                "total_seen_samples must be non-negative; "
                f"got {self.total_seen_samples}"
            )
            raise ValueError(msg)
        if self.total_seen_positions < 0:
            msg = (
                "total_seen_positions must be non-negative; "
                f"got {self.total_seen_positions}"
            )
            raise ValueError(msg)

        for metric_name, points in self.metrics.items():
            if not metric_name:
                msg = "metric names must not be empty"
                raise ValueError(msg)
            for step, value in points:
                if step < 0:
                    msg = (
                        f"metric {metric_name!r} step must be non-negative; got {step}"
                    )
                    raise ValueError(msg)
                if not math.isfinite(value):
                    msg = f"metric {metric_name!r} value must be finite; got {value}"
                    raise ValueError(msg)


_TRAINING_RUN_LOG_FIELD_NAMES = frozenset(
    field.name for field in fields(TrainingRunLog)
)


def build_training_run_log(
    *,
    training_run_id: str,
    config_id: str,
    phase_id: str,
    start_time: str,
    epoch_results: Iterable[TrainingEpochResult],
    end_time: str | None = None,
    input_checkpoint_id: str | None = None,
    output_checkpoint_ids: Iterable[str] = (),
    dataset_ids: Iterable[str] = (),
    warnings: Iterable[str] = (),
    errors: Iterable[str] = (),
) -> TrainingRunLog:
    """Build a v0 training run log from one or more epoch results."""
    epoch_result_tuple = tuple(epoch_results)
    steps = tuple(
        step for epoch_result in epoch_result_tuple for step in epoch_result.steps
    )

    total_optimizer_steps = sum(
        epoch_result.num_optimizer_steps for epoch_result in epoch_result_tuple
    )
    total_seen_samples = sum(
        epoch_result.num_samples for epoch_result in epoch_result_tuple
    )

    metrics = _build_metrics(steps, total_seen_samples=total_seen_samples)

    log = TrainingRunLog(
        training_run_id=training_run_id,
        config_id=config_id,
        phase_id=phase_id,
        start_time=start_time,
        end_time=end_time,
        input_checkpoint_id=input_checkpoint_id,
        output_checkpoint_ids=tuple(output_checkpoint_ids),
        dataset_ids=tuple(dataset_ids),
        total_optimizer_steps=total_optimizer_steps,
        total_seen_samples=total_seen_samples,
        total_seen_positions=total_seen_samples,
        metrics=metrics,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
    log.validate()
    return log


def training_run_log_to_dict(log: TrainingRunLog) -> dict[str, object]:
    return {
        "training_run_id": log.training_run_id,
        "config_id": log.config_id,
        "phase_id": log.phase_id,
        "start_time": log.start_time,
        "end_time": log.end_time,
        "input_checkpoint_id": log.input_checkpoint_id,
        "output_checkpoint_ids": list(log.output_checkpoint_ids),
        "dataset_ids": list(log.dataset_ids),
        "total_optimizer_steps": log.total_optimizer_steps,
        "total_seen_samples": log.total_seen_samples,
        "total_seen_positions": log.total_seen_positions,
        "metrics": {
            metric_name: [[step, value] for step, value in points]
            for metric_name, points in log.metrics.items()
        },
        "warnings": list(log.warnings),
        "errors": list(log.errors),
    }


def training_run_log_from_dict(payload: Mapping[str, object]) -> TrainingRunLog:
    _validate_object_keys(payload, expected_field_names=_TRAINING_RUN_LOG_FIELD_NAMES)

    metrics_payload = payload["metrics"]
    if not isinstance(metrics_payload, dict):
        msg = "metrics must be a JSON object"
        raise ValueError(msg)

    metrics: dict[str, tuple[tuple[int, float], ...]] = {}
    for metric_name, points_payload in metrics_payload.items():
        if not isinstance(metric_name, str):
            msg = "metric names must be strings"
            raise ValueError(msg)
        metrics[metric_name] = _parse_metric_points(points_payload, metric_name)

    log = TrainingRunLog(
        training_run_id=_require_str(payload, "training_run_id"),
        config_id=_require_str(payload, "config_id"),
        phase_id=_require_str(payload, "phase_id"),
        start_time=_require_str(payload, "start_time"),
        end_time=_require_optional_str(payload, "end_time"),
        input_checkpoint_id=_require_optional_str(payload, "input_checkpoint_id"),
        output_checkpoint_ids=_require_str_tuple(payload, "output_checkpoint_ids"),
        dataset_ids=_require_str_tuple(payload, "dataset_ids"),
        total_optimizer_steps=_require_non_negative_int(
            payload,
            "total_optimizer_steps",
        ),
        total_seen_samples=_require_non_negative_int(payload, "total_seen_samples"),
        total_seen_positions=_require_non_negative_int(
            payload,
            "total_seen_positions",
        ),
        metrics=metrics,
        warnings=_require_str_tuple(payload, "warnings"),
        errors=_require_str_tuple(payload, "errors"),
    )
    log.validate()
    return log


def write_training_run_log_json(path: PathLike, log: TrainingRunLog) -> None:
    output_path = Path(path)
    payload = json.dumps(
        training_run_log_to_dict(log),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.write("\n")


def read_training_run_log_json(path: PathLike) -> TrainingRunLog:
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

    return training_run_log_from_dict(payload)


def _build_metrics(
    steps: tuple[TrainingEpochStepResult, ...],
    *,
    total_seen_samples: int,
) -> dict[str, tuple[tuple[int, float], ...]]:
    metrics: dict[str, list[tuple[int, float]]] = {}

    for step in steps:
        _append_loss_metrics(metrics, step)

    if total_seen_samples > 0 and steps:
        ratio_step = steps[-1].global_step
        merged_counts = _merge_step_counts(steps)
        _append_ratio_metrics(
            metrics,
            merged_counts,
            ratio_step=ratio_step,
            total_seen_samples=total_seen_samples,
        )

    return {metric_name: tuple(points) for metric_name, points in metrics.items()}


def _append_loss_metrics(
    metrics: dict[str, list[tuple[int, float]]],
    step: TrainingEpochStepResult,
) -> None:
    step_metrics = step.result.metrics
    for field_name, metric_name in _LOSS_METRIC_SPECS:
        value = getattr(step_metrics, field_name)
        if value is None:
            continue
        metrics.setdefault(metric_name, []).append((step.global_step, value))


def _merge_step_counts(
    steps: tuple[TrainingEpochStepResult, ...],
) -> dict[str, Counter[str]]:
    merged: dict[str, Counter[str]] = {
        field_name: Counter() for field_name in _COUNT_FIELD_NAMES
    }
    for step in steps:
        for field_name in _COUNT_FIELD_NAMES:
            counts = getattr(step, field_name)
            merged[field_name].update(counts)
    return merged


def _append_ratio_metrics(
    metrics: dict[str, list[tuple[int, float]]],
    merged_counts: dict[str, Counter[str]],
    *,
    ratio_step: int,
    total_seen_samples: int,
) -> None:
    ratio_specs = (
        ("source_counts", "batch/source_ratio"),
        ("mode_counts", "batch/mode_ratio"),
        ("outcome_counts", "batch/outcome_ratio"),
        ("start_position_source_counts", "batch/start_position_source_ratio"),
        ("tag_counts", "batch/tag_ratio"),
    )
    for field_name, metric_prefix in ratio_specs:
        for key, count in sorted(merged_counts[field_name].items()):
            ratio = count / total_seen_samples
            metric_name = f"{metric_prefix}/{key}"
            metrics.setdefault(metric_name, []).append((ratio_step, ratio))


def _parse_metric_points(
    points_payload: object,
    metric_name: str,
) -> tuple[tuple[int, float], ...]:
    if not isinstance(points_payload, list):
        msg = f"metric {metric_name!r} must be a list"
        raise ValueError(msg)

    points: list[tuple[int, float]] = []
    for index, point_payload in enumerate(points_payload):
        if not isinstance(point_payload, list) or len(point_payload) != 2:
            msg = (
                f"metric {metric_name!r} point at index {index} "
                "must be a [step, value] pair"
            )
            raise ValueError(msg)

        step_payload, value_payload = point_payload
        step_field = f"metric {metric_name!r} step at index {index}"
        value_field = f"metric {metric_name!r} value at index {index}"
        step = _require_int_value(step_payload, field_name=step_field)
        if step < 0:
            msg = f"{step_field} must be non-negative; got {step}"
            raise ValueError(msg)

        value = _require_float_value(value_payload, field_name=value_field)
        if not math.isfinite(value):
            msg = f"{value_field} must be finite"
            raise ValueError(msg)

        points.append((step, value))

    return tuple(points)
