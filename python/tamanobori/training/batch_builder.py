from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from tamanobori.data import TrainingSample
from tamanobori.data.dataset_sampler import TrainingSampleBatch
from tamanobori.training.batch import (
    TrainingBatch,
    build_batch_targets_from_samples,
    training_batch_from_features_and_targets,
)
from tamanobori.versions import BOARD_SIZE, FEATURES1_NUM, FEATURES2_NUM

_REQUIRED_NPZ_KEYS = (
    "features1",
    "features2",
    "feature_version",
    "encoder_config_id",
)
_EXPECTED_FEATURES1_SHAPE = (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
_EXPECTED_FEATURES2_SHAPE = (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)


@dataclass(frozen=True)
class EncodedFeaturePair:
    features1: torch.Tensor
    features2: torch.Tensor


@runtime_checkable
class FeatureTensorProvider(Protocol):
    def load_for_sample(self, sample: TrainingSample) -> EncodedFeaturePair: ...


class NpzFeatureProvider:
    def __init__(
        self,
        root: Path | str,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        root_path = Path(root)
        if not root_path.is_dir():
            msg = f"root must be an existing directory: {root_path}"
            raise ValueError(msg)
        self._root = root_path
        self._dtype = dtype
        self._device = _resolve_device(device)

    def load_for_sample(self, sample: TrainingSample) -> EncodedFeaturePair:
        if sample.features_ref is None:
            msg = (
                f"sample {sample.sample_id!r} has features_ref=None; "
                "precomputed features are required"
            )
            raise ValueError(msg)
        return self.load(
            sample.features_ref,
            expected_feature_version=sample.feature_version,
        )

    def load(
        self,
        features_ref: str,
        *,
        expected_feature_version: str,
    ) -> EncodedFeaturePair:
        _validate_features_ref(features_ref)
        artifact_path = self._root / features_ref
        if not artifact_path.is_file():
            msg = f"feature artifact not found: {artifact_path}"
            raise ValueError(msg)

        with np.load(artifact_path) as archive:
            return _encoded_pair_from_npz_archive(
                archive,
                dtype=self._dtype,
                device=self._device,
                expected_feature_version=expected_feature_version,
                artifact_path=artifact_path,
            )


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
    feature_provider: FeatureTensorProvider,
) -> TrainingBatch:
    if not sample_batch.samples:
        msg = "sample_batch.samples must not be empty"
        raise ValueError(msg)

    feature_pairs: list[EncodedFeaturePair] = []
    for sample in sample_batch.samples:
        feature_pairs.append(feature_provider.load_for_sample(sample))

    features1 = torch.stack([pair.features1 for pair in feature_pairs], dim=0)
    features2 = torch.stack([pair.features2 for pair in feature_pairs], dim=0)
    targets = build_batch_targets_from_samples(
        sample_batch.samples,
        device=features1.device,
    )
    batch = training_batch_from_features_and_targets(
        features1,
        features2,
        sample_batch.samples,
        targets,
    )
    batch.validate()
    return batch


def _resolve_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _validate_features_ref(features_ref: str) -> None:
    if not features_ref:
        msg = "features_ref must not be empty"
        raise ValueError(msg)

    ref_path = Path(features_ref)
    if _is_absolute_features_ref(features_ref, ref_path):
        msg = (
            "features_ref must be relative to provider root, "
            f"got absolute path: {features_ref!r}"
        )
        raise ValueError(msg)

    if ".." in ref_path.parts:
        msg = f"features_ref must not contain parent traversal: {features_ref!r}"
        raise ValueError(msg)


def _is_absolute_features_ref(features_ref: str, ref_path: Path) -> bool:
    if ref_path.is_absolute():
        return True
    if features_ref.startswith(("/", "\\")):
        return True
    return len(features_ref) >= 2 and features_ref[1] == ":"


def _encoded_pair_from_npz_archive(
    archive: np.lib.npyio.NpzFile,
    *,
    dtype: torch.dtype,
    device: torch.device | None,
    expected_feature_version: str,
    artifact_path: Path,
) -> EncodedFeaturePair:
    missing_keys = [key for key in _REQUIRED_NPZ_KEYS if key not in archive]
    if missing_keys:
        msg = (
            f"feature artifact {artifact_path} is missing required keys: {missing_keys}"
        )
        raise ValueError(msg)

    feature_version = _read_non_empty_string(
        archive["feature_version"],
        field_name="feature_version",
        artifact_path=artifact_path,
    )
    if feature_version != expected_feature_version:
        msg = (
            f"feature_version mismatch in {artifact_path}: "
            f"expected {expected_feature_version!r}, got {feature_version!r}"
        )
        raise ValueError(msg)

    _read_non_empty_string(
        archive["encoder_config_id"],
        field_name="encoder_config_id",
        artifact_path=artifact_path,
    )

    features1 = _feature_array_to_tensor(
        archive["features1"],
        expected_shape=_EXPECTED_FEATURES1_SHAPE,
        field_name="features1",
        artifact_path=artifact_path,
        dtype=dtype,
        device=device,
    )
    features2 = _feature_array_to_tensor(
        archive["features2"],
        expected_shape=_EXPECTED_FEATURES2_SHAPE,
        field_name="features2",
        artifact_path=artifact_path,
        dtype=dtype,
        device=device,
    )
    return EncodedFeaturePair(features1=features1, features2=features2)


def _read_non_empty_string(
    value: object,
    *,
    field_name: str,
    artifact_path: Path,
) -> str:
    if isinstance(value, bytes):
        msg = (
            f"{field_name} in {artifact_path} must be a string, "
            f"got {type(value).__name__}"
        )
        raise ValueError(msg)

    if isinstance(value, str):
        text = value
    elif isinstance(value, np.ndarray):
        if value.shape != ():
            msg = (
                f"{field_name} in {artifact_path} must be a scalar string, "
                f"got shape {value.shape}"
            )
            raise ValueError(msg)
        if value.dtype.kind == "U":
            text = str(value)
        else:
            msg = (
                f"{field_name} in {artifact_path} must be a string, "
                f"got dtype {value.dtype}"
            )
            raise ValueError(msg)
    else:
        msg = (
            f"{field_name} in {artifact_path} must be a string, "
            f"got {type(value).__name__}"
        )
        raise ValueError(msg)

    if not text:
        msg = f"{field_name} in {artifact_path} must not be empty"
        raise ValueError(msg)

    return text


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
    if bool((array > 1).any()):
        msg = f"{field_name} for sample {sample_id!r} must contain only 0 or 1 bytes"
        raise ValueError(msg)

    array = array.reshape(expected_shape).astype(np.float32)
    tensor = torch.from_numpy(array).to(dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def _feature_array_to_tensor(
    value: object,
    *,
    expected_shape: tuple[int, int, int],
    field_name: str,
    artifact_path: Path,
    dtype: torch.dtype,
    device: torch.device | None,
) -> torch.Tensor:
    if not isinstance(value, np.ndarray):
        msg = (
            f"{field_name} in {artifact_path} must be a numpy array, "
            f"got {type(value).__name__}"
        )
        raise ValueError(msg)

    if value.shape != expected_shape:
        msg = (
            f"{field_name} in {artifact_path} must have shape {expected_shape}, "
            f"got {value.shape}"
        )
        raise ValueError(msg)

    array = value
    if np.issubdtype(array.dtype, np.bool_):
        array = np.asarray(array, dtype=np.float32)
    elif np.issubdtype(array.dtype, np.integer) or np.issubdtype(
        array.dtype, np.floating
    ):
        if not np.isfinite(array).all():
            msg = f"{field_name} in {artifact_path} must not contain NaN or inf"
            raise ValueError(msg)
        array = np.asarray(array, dtype=np.float32)
    else:
        msg = (
            f"{field_name} in {artifact_path} must be bool or numeric, "
            f"got dtype {array.dtype}"
        )
        raise ValueError(msg)

    tensor = torch.from_numpy(array).to(dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor
