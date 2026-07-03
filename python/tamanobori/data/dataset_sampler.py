from __future__ import annotations

import bisect
import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from tamanobori.data.training_sample import TrainingSample
from tamanobori.versions import OUTCOME_CAUSE_ORDER

_MISSING_CATEGORY_KEY = "__missing__"


@dataclass(frozen=True)
class DatasetMixConfig:
    source_weights: dict[str, float] = field(default_factory=dict)
    mode_weights: dict[str, float] = field(default_factory=dict)
    outcome_weights: dict[str, float] = field(default_factory=dict)
    start_position_source_weights: dict[str, float] = field(default_factory=dict)
    tag_weights: dict[str, float] = field(default_factory=dict)
    epoch_size: int | None = None


@dataclass(frozen=True)
class DatasetSamplerConfig:
    batch_size: int
    seed: int = 0
    shuffle: bool = True
    drop_last: bool = False
    mix_config: DatasetMixConfig | None = None


@dataclass(frozen=True)
class TrainingSampleBatch:
    samples: tuple[TrainingSample, ...]
    epoch: int
    batch_index: int


class DatasetSampler:
    def __init__(
        self,
        samples: Sequence[TrainingSample],
        config: DatasetSamplerConfig,
    ) -> None:
        if config.batch_size <= 0:
            msg = f"batch_size must be positive; got {config.batch_size}"
            raise ValueError(msg)
        if not samples:
            msg = "samples must not be empty"
            raise ValueError(msg)
        self._samples = tuple(samples)
        self._config = config
        self._eligible_indices: tuple[int, ...] = ()
        self._cumulative_weights: tuple[float, ...] = ()
        self._total_eligible_weight = 0.0
        self._epoch_size: int | None = None
        if config.mix_config is not None:
            if not config.shuffle:
                msg = (
                    "shuffle=False is not supported when mix_config is set; "
                    "weighted mode always uses deterministic with-replacement "
                    "sampling"
                )
                raise ValueError(msg)
            self._init_weighted_sampling(config.mix_config)

    def iter_epoch(self, *, epoch: int = 0) -> Iterator[TrainingSampleBatch]:
        self._validate_epoch(epoch)
        return self._iter_epoch_batches(epoch)

    def _init_weighted_sampling(self, mix_config: DatasetMixConfig) -> None:
        _validate_category_weights(
            mix_config.source_weights,
            field_name="source_weights",
        )
        _validate_category_weights(
            mix_config.mode_weights,
            field_name="mode_weights",
        )
        _validate_category_weights(
            mix_config.outcome_weights,
            field_name="outcome_weights",
        )
        _validate_category_weights(
            mix_config.start_position_source_weights,
            field_name="start_position_source_weights",
        )
        _validate_category_weights(
            mix_config.tag_weights,
            field_name="tag_weights",
        )

        epoch_size = mix_config.epoch_size
        if epoch_size is None:
            epoch_size = len(self._samples)
        if epoch_size <= 0:
            msg = f"epoch_size must be positive; got {epoch_size}"
            raise ValueError(msg)
        self._epoch_size = epoch_size

        eligible_indices: list[int] = []
        cumulative_weights: list[float] = []
        total_weight = 0.0
        for index, sample in enumerate(self._samples):
            weight = _sample_effective_weight(sample, mix_config)
            if weight <= 0.0:
                continue
            total_weight += weight
            eligible_indices.append(index)
            cumulative_weights.append(total_weight)

        if total_weight <= 0.0:
            msg = "all samples have zero effective sampling weight"
            raise ValueError(msg)

        self._eligible_indices = tuple(eligible_indices)
        self._cumulative_weights = tuple(cumulative_weights)
        self._total_eligible_weight = total_weight

    def _validate_epoch(self, epoch: int) -> None:
        if epoch < 0:
            msg = f"epoch must be non-negative; got {epoch}"
            raise ValueError(msg)
        epoch_sample_count = self._epoch_sample_count()
        if self._config.drop_last and epoch_sample_count < self._config.batch_size:
            msg = (
                "drop_last=True requires at least one full batch; "
                f"got {epoch_sample_count} samples with batch_size "
                f"{self._config.batch_size}"
            )
            raise ValueError(msg)

    def _epoch_sample_count(self) -> int:
        if self._config.mix_config is not None:
            assert self._epoch_size is not None
            return self._epoch_size
        return len(self._samples)

    def _iter_epoch_batches(self, epoch: int) -> Iterator[TrainingSampleBatch]:
        ordered_indices = self._ordered_indices(epoch)
        batch_size = self._config.batch_size

        for batch_index, start in enumerate(range(0, len(ordered_indices), batch_size)):
            chunk_indices = ordered_indices[start : start + batch_size]
            if len(chunk_indices) < batch_size and self._config.drop_last:
                break
            batch_samples = tuple(self._samples[index] for index in chunk_indices)
            yield TrainingSampleBatch(
                samples=batch_samples,
                epoch=epoch,
                batch_index=batch_index,
            )

    def _ordered_indices(self, epoch: int) -> list[int]:
        if self._config.mix_config is not None:
            return self._weighted_epoch_indices(epoch)
        indices = list(range(len(self._samples)))
        if not self._config.shuffle:
            return indices
        return sorted(
            indices,
            key=lambda original_index: _stable_sample_hash(
                seed=self._config.seed,
                epoch=epoch,
                sample_id=self._samples[original_index].sample_id,
                original_index=original_index,
            ),
        )

    def _weighted_epoch_indices(self, epoch: int) -> list[int]:
        epoch_size = self._epoch_sample_count()
        return [
            self._weighted_draw(epoch=epoch, draw_index=draw_index)
            for draw_index in range(epoch_size)
        ]

    def _weighted_draw(self, *, epoch: int, draw_index: int) -> int:
        payload = f"{self._config.seed}\0{epoch}\0{draw_index}"
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        unit = int.from_bytes(digest[:8], "big") / float(2**64)
        target = unit * self._total_eligible_weight
        position = bisect.bisect_right(self._cumulative_weights, target)
        if position >= len(self._eligible_indices):
            position = len(self._eligible_indices) - 1
        return self._eligible_indices[position]


def _validate_category_weights(
    weights: Mapping[str, float], *, field_name: str
) -> None:
    for key, value in weights.items():
        if not math.isfinite(value) or value < 0.0:
            msg = (
                f"{field_name}[{key!r}] must be a finite non-negative float; "
                f"got {value}"
            )
            raise ValueError(msg)


def _category_weight(weights: Mapping[str, float], key: str) -> float:
    return weights.get(key, 1.0)


def _tag_weight(weights: Mapping[str, float], tags: tuple[str, ...]) -> float:
    weight = 1.0
    for tag in tags:
        weight *= _category_weight(weights, tag)
    return weight


def _reject_reserved_category_value(value: str, *, field_name: str) -> None:
    if value == _MISSING_CATEGORY_KEY:
        msg = (
            f"{field_name} must not be the reserved sampling key "
            f"{_MISSING_CATEGORY_KEY!r}"
        )
        raise ValueError(msg)


def _mode_category_key(mode_id: str | None) -> str:
    if mode_id is None:
        return _MISSING_CATEGORY_KEY
    _reject_reserved_category_value(mode_id, field_name="mode_id")
    return mode_id


def _outcome_category_key(outcome_cause_target: int | None) -> str:
    if outcome_cause_target is None:
        return _MISSING_CATEGORY_KEY

    max_class = len(OUTCOME_CAUSE_ORDER) - 1
    if outcome_cause_target < 0 or outcome_cause_target > max_class:
        msg = (
            "outcome_cause_target must be in "
            f"[0, {max_class}], got {outcome_cause_target}"
        )
        raise ValueError(msg)
    return OUTCOME_CAUSE_ORDER[outcome_cause_target]


def _start_position_source_category_key(start_position_source: str | None) -> str:
    if start_position_source is None:
        return _MISSING_CATEGORY_KEY
    _reject_reserved_category_value(
        start_position_source,
        field_name="start_position_source",
    )
    return start_position_source


def _sample_effective_weight(
    sample: TrainingSample,
    mix_config: DatasetMixConfig,
) -> float:
    weight = _category_weight(mix_config.source_weights, sample.source)
    weight *= _category_weight(
        mix_config.mode_weights,
        _mode_category_key(sample.mode_id),
    )
    weight *= _category_weight(
        mix_config.outcome_weights,
        _outcome_category_key(sample.outcome_cause_target),
    )
    weight *= _category_weight(
        mix_config.start_position_source_weights,
        _start_position_source_category_key(sample.start_position_source),
    )
    weight *= _tag_weight(mix_config.tag_weights, sample.tags)
    return weight


def _stable_sample_hash(
    *,
    seed: int,
    epoch: int,
    sample_id: str,
    original_index: int,
) -> int:
    payload = f"{seed}\0{epoch}\0{sample_id}\0{original_index}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
