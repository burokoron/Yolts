from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from tamanobori.data.training_sample import TrainingSample


@dataclass(frozen=True)
class DatasetSamplerConfig:
    batch_size: int
    seed: int = 0
    shuffle: bool = True
    drop_last: bool = False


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

    def iter_epoch(self, *, epoch: int = 0) -> Iterator[TrainingSampleBatch]:
        self._validate_epoch(epoch)
        return self._iter_epoch_batches(epoch)

    def _validate_epoch(self, epoch: int) -> None:
        if epoch < 0:
            msg = f"epoch must be non-negative; got {epoch}"
            raise ValueError(msg)
        if self._config.drop_last and len(self._samples) < self._config.batch_size:
            msg = (
                "drop_last=True requires at least one full batch; "
                f"got {len(self._samples)} samples with batch_size "
                f"{self._config.batch_size}"
            )
            raise ValueError(msg)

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
