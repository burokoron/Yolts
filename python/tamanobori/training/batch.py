from __future__ import annotations

from dataclasses import dataclass

import torch

from tamanobori.data import TrainingSample
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
)


@dataclass(frozen=True)
class TrainingBatch:
    features1: torch.Tensor
    features2: torch.Tensor
    samples: tuple[TrainingSample, ...]

    def validate(self) -> None:
        if not self.samples:
            msg = "samples must not be empty"
            raise ValueError(msg)

        batch_size = len(self.samples)
        _validate_encoded_features(
            self.features1,
            name="features1",
            expected_channels=FEATURES1_NUM,
            batch_size=batch_size,
        )
        _validate_encoded_features(
            self.features2,
            name="features2",
            expected_channels=FEATURES2_NUM,
            batch_size=batch_size,
        )

        if self.features1.device != self.features2.device:
            msg = (
                "features1 and features2 devices must match: "
                f"{self.features1.device} != {self.features2.device}"
            )
            raise ValueError(msg)

        for sample in self.samples:
            sample.validate(MOVE_LABEL_SIZE)


def _validate_encoded_features(
    features: torch.Tensor,
    *,
    name: str,
    expected_channels: int,
    batch_size: int,
) -> None:
    if features.ndim != 4:
        msg = f"{name} must be rank 4, got rank {features.ndim}"
        raise ValueError(msg)

    if features.shape[0] != batch_size:
        msg = (
            f"{name} batch size must match len(samples): "
            f"{features.shape[0]} != {batch_size}"
        )
        raise ValueError(msg)

    if features.shape[1] != expected_channels:
        msg = (
            f"{name} channel count must be {expected_channels}, got {features.shape[1]}"
        )
        raise ValueError(msg)

    expected_spatial = (BOARD_SIZE, BOARD_SIZE)
    if features.shape[2:] != expected_spatial:
        msg = (
            f"{name} spatial size must be "
            f"{expected_spatial}, got {tuple(features.shape[2:])}"
        )
        raise ValueError(msg)

    if not features.is_floating_point():
        msg = f"{name} dtype must be floating point, got {features.dtype}"
        raise ValueError(msg)

    with torch.no_grad():
        if not torch.isfinite(features.detach()).all():
            msg = f"{name} must not contain NaN or inf"
            raise ValueError(msg)
