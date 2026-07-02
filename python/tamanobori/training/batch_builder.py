from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tamanobori.data import TrainingSample
from tamanobori.data.dataset_sampler import TrainingSampleBatch
from tamanobori.training.batch import TrainingBatch, build_training_batch_from_features
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM

_EXPECTED_FEATURES1_SHAPE = (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
_EXPECTED_FEATURES2_SHAPE = (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)


@dataclass(frozen=True)
class EncodedFeaturePair:
    features1: torch.Tensor
    features2: torch.Tensor


class RustFeatureProvider:
    def __init__(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        self._dtype = dtype
        self._device = _resolve_device(device)

    def load_for_sample(self, sample: TrainingSample) -> EncodedFeaturePair:
        from tamanobori import _rust

        feature_version, features1_flat, features2_flat = _rust.encode_input_features(
            sample.sfen
        )
        if feature_version != sample.feature_version:
            msg = (
                f"feature_version mismatch for sample {sample.sample_id!r}: "
                f"expected {sample.feature_version!r}, got {feature_version!r}"
            )
            raise ValueError(msg)

        features1 = _bytes_flat_to_tensor(
            features1_flat,
            expected_shape=_EXPECTED_FEATURES1_SHAPE,
            field_name="features1",
            sample_id=sample.sample_id,
            dtype=self._dtype,
            device=self._device,
        )
        features2 = _bytes_flat_to_tensor(
            features2_flat,
            expected_shape=_EXPECTED_FEATURES2_SHAPE,
            field_name="features2",
            sample_id=sample.sample_id,
            dtype=self._dtype,
            device=self._device,
        )
        return EncodedFeaturePair(features1=features1, features2=features2)


def build_training_batch(
    sample_batch: TrainingSampleBatch,
    feature_provider: RustFeatureProvider,
) -> TrainingBatch:
    if not sample_batch.samples:
        msg = "sample_batch.samples must not be empty"
        raise ValueError(msg)

    feature_pairs: list[EncodedFeaturePair] = []
    for sample in sample_batch.samples:
        feature_pairs.append(feature_provider.load_for_sample(sample))

    features1 = torch.stack([pair.features1 for pair in feature_pairs], dim=0)
    features2 = torch.stack([pair.features2 for pair in feature_pairs], dim=0)
    return build_training_batch_from_features(
        features1,
        features2,
        sample_batch.samples,
    )


def _resolve_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _bytes_flat_to_tensor(
    flat: bytes,
    *,
    expected_shape: tuple[int, int, int],
    field_name: str,
    sample_id: str,
    dtype: torch.dtype,
    device: torch.device | None,
) -> torch.Tensor:
    expected_size = expected_shape[0] * expected_shape[1] * expected_shape[2]
    if len(flat) != expected_size:
        msg = (
            f"{field_name} for sample {sample_id!r} must have length {expected_size}, "
            f"got {len(flat)}"
        )
        raise ValueError(msg)

    array = np.frombuffer(flat, dtype=np.uint8)
    if (array > 1).any():
        msg = f"{field_name} for sample {sample_id!r} must contain only 0 or 1 bytes"
        raise ValueError(msg)

    tensor = torch.from_numpy(array.reshape(expected_shape).copy()).to(dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor
