"""玉登太郎のリポジトリ内部向け network checkpoint を保存・読み込みする。

``NetworkConfig`` と ``CheckpointMetadata`` を pickle から復元するため、
読み込み時は ``weights_only=False`` を使う。この形式の checkpoint は、
このプロジェクト内で作成した信頼できるファイルだけを読み込む。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tamanobori.network.config import NetworkConfig
from tamanobori.network.model import BakuretsuTamanoboriNetwork
from tamanobori.versions import (
    CHECKPOINT_VERSION,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_PLANES,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
    NETWORK_OUTPUT_VERSION,
    OUTCOME_CAUSE_ORDER,
    TARGET_VERSION,
)

NETWORK_CHECKPOINT_REQUIRED_KEYS = (
    "checkpoint_version",
    "network_output_version",
    "feature_version",
    "move_label_version",
    "target_version",
    "features1_num",
    "features2_num",
    "move_label_size",
    "move_label_planes",
    "outcome_cause_order",
    "network_config",
    "state_dict",
    "metadata",
)

TRAINING_CHECKPOINT_REQUIRED_KEYS = (
    *NETWORK_CHECKPOINT_REQUIRED_KEYS,
    "optimizer_state_dict",
)


@dataclass(frozen=True)
class CheckpointMetadata:
    checkpoint_id: str
    model_config_id: str
    dataset_ids: tuple[str, ...]
    optimizer_step: int
    network_output_version: str = NETWORK_OUTPUT_VERSION
    feature_version: str = FEATURE_VERSION
    move_label_version: str = MOVE_LABEL_VERSION
    target_version: str = TARGET_VERSION


@dataclass(frozen=True)
class LoadedNetworkCheckpoint:
    network: BakuretsuTamanoboriNetwork
    metadata: CheckpointMetadata


@dataclass(frozen=True)
class LoadedTrainingCheckpoint:
    network: BakuretsuTamanoboriNetwork
    metadata: CheckpointMetadata
    optimizer_state_dict: dict[str, Any]


def _validate_version_field(name: str, actual: object, expected: object) -> None:
    if actual != expected:
        msg = f"checkpoint {name} mismatch: expected {expected!r}, got {actual!r}"
        raise ValueError(msg)


def _validate_metadata_versions(metadata: CheckpointMetadata) -> None:
    _validate_version_field(
        "metadata.network_output_version",
        metadata.network_output_version,
        NETWORK_OUTPUT_VERSION,
    )
    _validate_version_field(
        "metadata.feature_version",
        metadata.feature_version,
        FEATURE_VERSION,
    )
    _validate_version_field(
        "metadata.move_label_version",
        metadata.move_label_version,
        MOVE_LABEL_VERSION,
    )
    _validate_version_field(
        "metadata.target_version",
        metadata.target_version,
        TARGET_VERSION,
    )


def _validate_network_config_contract(config: NetworkConfig) -> None:
    _validate_version_field(
        "network_config.features1_num",
        config.features1_num,
        FEATURES1_NUM,
    )
    _validate_version_field(
        "network_config.features2_num",
        config.features2_num,
        FEATURES2_NUM,
    )


def _build_network_checkpoint_payload(
    network: BakuretsuTamanoboriNetwork,
    metadata: CheckpointMetadata,
) -> dict[str, Any]:
    config = network.config
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "network_output_version": NETWORK_OUTPUT_VERSION,
        "feature_version": FEATURE_VERSION,
        "move_label_version": MOVE_LABEL_VERSION,
        "target_version": TARGET_VERSION,
        "features1_num": config.features1_num,
        "features2_num": config.features2_num,
        "move_label_size": MOVE_LABEL_SIZE,
        "move_label_planes": MOVE_LABEL_PLANES,
        "outcome_cause_order": OUTCOME_CAUSE_ORDER,
        "network_config": config,
        "state_dict": network.state_dict(),
        "metadata": metadata,
    }


def _validate_required_keys(
    payload: dict[str, Any],
    required_keys: tuple[str, ...],
) -> None:
    missing = [key for key in required_keys if key not in payload]
    if missing:
        msg = f"missing required checkpoint keys: {', '.join(missing)}"
        raise ValueError(msg)


def _validate_optimizer_step_for_resume(metadata: CheckpointMetadata) -> None:
    if metadata.optimizer_step < 0:
        msg = "metadata.optimizer_step must be >= 0"
        raise ValueError(msg)


def _validate_outcome_cause_order(value: object) -> None:
    if isinstance(value, tuple):
        actual = value
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        actual = tuple(value)
    else:
        msg = "outcome_cause_order must be an iterable sequence"
        raise ValueError(msg)
    _validate_version_field("outcome_cause_order", actual, OUTCOME_CAUSE_ORDER)


def _validate_payload_compatibility(payload: dict[str, Any]) -> None:
    _validate_version_field(
        "checkpoint_version",
        payload["checkpoint_version"],
        CHECKPOINT_VERSION,
    )
    _validate_version_field(
        "network_output_version",
        payload["network_output_version"],
        NETWORK_OUTPUT_VERSION,
    )
    _validate_version_field(
        "feature_version",
        payload["feature_version"],
        FEATURE_VERSION,
    )
    _validate_version_field(
        "move_label_version",
        payload["move_label_version"],
        MOVE_LABEL_VERSION,
    )
    _validate_version_field(
        "target_version",
        payload["target_version"],
        TARGET_VERSION,
    )
    _validate_version_field(
        "features1_num",
        payload["features1_num"],
        FEATURES1_NUM,
    )
    _validate_version_field(
        "features2_num",
        payload["features2_num"],
        FEATURES2_NUM,
    )
    _validate_version_field(
        "move_label_size",
        payload["move_label_size"],
        MOVE_LABEL_SIZE,
    )
    _validate_version_field(
        "move_label_planes",
        payload["move_label_planes"],
        MOVE_LABEL_PLANES,
    )
    _validate_outcome_cause_order(payload["outcome_cause_order"])


def _validate_payload_network_config_consistency(
    payload: dict[str, Any],
    network_config: NetworkConfig,
) -> None:
    _validate_version_field(
        "features1_num",
        payload["features1_num"],
        network_config.features1_num,
    )
    _validate_version_field(
        "features2_num",
        payload["features2_num"],
        network_config.features2_num,
    )


def _validate_state_dict_shapes(
    network: BakuretsuTamanoboriNetwork,
    state_dict: dict[str, object],
) -> None:
    expected_state = network.state_dict()
    for key, value in state_dict.items():
        if key not in expected_state:
            msg = f"unexpected state_dict key: {key}"
            raise ValueError(msg)
        if not isinstance(value, torch.Tensor):
            msg = f"state_dict value for {key} must be a torch.Tensor"
            raise ValueError(msg)
        expected_shape = expected_state[key].shape
        actual_shape = value.shape
        if expected_shape != actual_shape:
            msg = (
                f"state_dict shape mismatch for {key}: "
                f"expected {tuple(expected_shape)}, got {tuple(actual_shape)}"
            )
            raise ValueError(msg)

    missing_keys = [key for key in expected_state if key not in state_dict]
    if missing_keys:
        msg = f"missing state_dict keys: {', '.join(missing_keys)}"
        raise ValueError(msg)


def _load_checkpoint_payload(
    path: str | Path,
    *,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        msg = "checkpoint payload must be a mapping"
        raise ValueError(msg)
    return payload


def _restore_network_from_payload(payload: dict[str, Any]) -> LoadedNetworkCheckpoint:
    network_config = payload["network_config"]
    if not isinstance(network_config, NetworkConfig):
        msg = "checkpoint network_config must be NetworkConfig"
        raise ValueError(msg)

    metadata = payload["metadata"]
    if not isinstance(metadata, CheckpointMetadata):
        msg = "checkpoint metadata must be CheckpointMetadata"
        raise ValueError(msg)

    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict):
        msg = "checkpoint state_dict must be a mapping"
        raise ValueError(msg)

    _validate_payload_network_config_consistency(payload, network_config)
    _validate_metadata_versions(metadata)

    network = BakuretsuTamanoboriNetwork(network_config)
    _validate_state_dict_shapes(network, state_dict)
    network.load_state_dict(state_dict)

    return LoadedNetworkCheckpoint(network=network, metadata=metadata)


def save_network_checkpoint(
    path: str | Path,
    network: BakuretsuTamanoboriNetwork,
    metadata: CheckpointMetadata,
) -> None:
    _validate_metadata_versions(metadata)
    _validate_network_config_contract(network.config)
    payload = _build_network_checkpoint_payload(network, metadata)
    torch.save(payload, path)


def load_network_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device | None = None,
) -> LoadedNetworkCheckpoint:
    payload = _load_checkpoint_payload(path, map_location=map_location)
    _validate_required_keys(payload, NETWORK_CHECKPOINT_REQUIRED_KEYS)
    _validate_payload_compatibility(payload)
    return _restore_network_from_payload(payload)


def save_training_checkpoint(
    path: str | Path,
    network: BakuretsuTamanoboriNetwork,
    optimizer: torch.optim.Optimizer,
    metadata: CheckpointMetadata,
) -> None:
    _validate_metadata_versions(metadata)
    _validate_network_config_contract(network.config)
    _validate_optimizer_step_for_resume(metadata)
    payload = _build_network_checkpoint_payload(network, metadata)
    payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_training_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device | None = None,
) -> LoadedTrainingCheckpoint:
    payload = _load_checkpoint_payload(path, map_location=map_location)
    _validate_required_keys(payload, TRAINING_CHECKPOINT_REQUIRED_KEYS)
    _validate_payload_compatibility(payload)

    loaded = _restore_network_from_payload(payload)
    _validate_optimizer_step_for_resume(loaded.metadata)

    optimizer_state_dict = payload["optimizer_state_dict"]
    if not isinstance(optimizer_state_dict, dict):
        msg = "checkpoint optimizer_state_dict must be a mapping"
        raise ValueError(msg)

    return LoadedTrainingCheckpoint(
        network=loaded.network,
        metadata=loaded.metadata,
        optimizer_state_dict=optimizer_state_dict,
    )
