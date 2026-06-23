from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tamanobori.network import BakuretsuTamanoboriNetwork, NetworkConfig
from tamanobori.training import (
    CheckpointMetadata,
    load_network_checkpoint,
    save_network_checkpoint,
)
from tamanobori.versions import (
    BOARD_SIZE,
    CHECKPOINT_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    NETWORK_OUTPUT_VERSION,
    OUTCOME_CAUSE_ORDER,
)


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


def _make_metadata() -> CheckpointMetadata:
    return CheckpointMetadata(
        checkpoint_id="ckpt-1",
        model_config_id="default",
        dataset_ids=("dataset-a", "dataset-b"),
        optimizer_step=1000,
    )


def _save_and_load_payload(
    tmp_path: Path,
    network: BakuretsuTamanoboriNetwork,
    metadata: CheckpointMetadata,
) -> dict[str, object]:
    path = tmp_path / "network.pt"
    save_network_checkpoint(path, network, metadata)
    payload = torch.load(path, weights_only=False)
    assert isinstance(payload, dict)
    return payload


def _tamper_and_load(
    tmp_path: Path,
    payload: dict[str, object],
    *,
    filename: str = "tampered.pt",
) -> None:
    tampered_path = tmp_path / filename
    torch.save(payload, tampered_path)
    load_network_checkpoint(tampered_path)


def test_save_load_network_checkpoint_preserves_outputs(tmp_path: Path) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    network.eval()
    metadata = _make_metadata()
    features1, features2 = _random_features(batch_size=2)

    with torch.no_grad():
        expected = network(features1, features2)

    path = tmp_path / "network.pt"
    save_network_checkpoint(path, network, metadata)
    loaded = load_network_checkpoint(path)

    assert loaded.metadata == metadata
    assert loaded.network.config == config

    loaded.network.eval()
    with torch.no_grad():
        actual = loaded.network(features1, features2)

    assert torch.equal(actual.policy_normal_logits, expected.policy_normal_logits)
    assert torch.equal(actual.policy_style_logits, expected.policy_style_logits)
    assert torch.equal(actual.q_normal_result_raw, expected.q_normal_result_raw)
    assert torch.equal(actual.q_nyugyoku_raw, expected.q_nyugyoku_raw)
    assert torch.equal(actual.outcome_cause_logits, expected.outcome_cause_logits)
    assert torch.equal(actual.moves_left_pred, expected.moves_left_pred)


def test_checkpoint_metadata_round_trips_version_defaults(tmp_path: Path) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()

    path = tmp_path / "network.pt"
    save_network_checkpoint(path, network, metadata)
    loaded = load_network_checkpoint(path)

    assert loaded.metadata.network_output_version == NETWORK_OUTPUT_VERSION
    assert loaded.metadata.feature_version == metadata.feature_version
    assert loaded.metadata.move_label_version == metadata.move_label_version
    assert loaded.metadata.target_version == metadata.target_version


def test_save_network_checkpoint_rejects_metadata_version_mismatch(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = CheckpointMetadata(
        checkpoint_id="ckpt-1",
        model_config_id="default",
        dataset_ids=("dataset-a",),
        optimizer_step=1,
        network_output_version="network_output_v999",
    )

    with pytest.raises(ValueError, match="metadata.network_output_version mismatch"):
        save_network_checkpoint(tmp_path / "network.pt", network, metadata)


def test_save_network_checkpoint_rejects_non_contract_network_config(
    tmp_path: Path,
) -> None:
    config = NetworkConfig(
        features1_num=FEATURES1_NUM + 1,
        features2_num=FEATURES2_NUM,
    )
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()

    with pytest.raises(ValueError, match="network_config.features1_num mismatch"):
        save_network_checkpoint(tmp_path / "network.pt", network, metadata)


@pytest.mark.parametrize(
    ("field_name", "tampered_value", "match"),
    [
        ("move_label_size", MOVE_LABEL_SIZE + 1, "move_label_size mismatch"),
        (
            "outcome_cause_order",
            (*OUTCOME_CAUSE_ORDER[:-1], "tampered"),
            "outcome_cause_order mismatch",
        ),
        ("features1_num", FEATURES1_NUM + 1, "features1_num mismatch"),
        (
            "network_output_version",
            "network_output_v999",
            "network_output_version mismatch",
        ),
    ],
)
def test_load_network_checkpoint_rejects_tampered_compatibility_fields(
    tmp_path: Path,
    field_name: str,
    tampered_value: object,
    match: str,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)
    payload[field_name] = tampered_value

    with pytest.raises(ValueError, match=match):
        _tamper_and_load(tmp_path, payload)


def test_load_network_checkpoint_rejects_features1_num_network_config_mismatch(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)
    payload["network_config"] = NetworkConfig(
        features1_num=FEATURES1_NUM + 1,
        features2_num=FEATURES2_NUM,
    )

    with pytest.raises(ValueError, match="features1_num mismatch"):
        _tamper_and_load(tmp_path, payload)


def test_load_network_checkpoint_rejects_metadata_version_mismatch(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)

    saved_metadata = payload["metadata"]
    assert isinstance(saved_metadata, CheckpointMetadata)
    payload["metadata"] = replace(
        saved_metadata,
        network_output_version="network_output_v999",
    )

    with pytest.raises(ValueError, match="metadata.network_output_version mismatch"):
        _tamper_and_load(tmp_path, payload, filename="metadata-version-tampered.pt")


def test_load_network_checkpoint_rejects_missing_required_keys(tmp_path: Path) -> None:
    path = tmp_path / "invalid.pt"
    torch.save({"checkpoint_version": CHECKPOINT_VERSION}, path)

    with pytest.raises(ValueError, match="missing required checkpoint keys"):
        load_network_checkpoint(path)


@pytest.mark.parametrize(
    ("field_name", "tampered_value", "match"),
    [
        (
            "network_config",
            {"features1_num": FEATURES1_NUM},
            "network_config must be NetworkConfig",
        ),
        (
            "metadata",
            {"checkpoint_id": "ckpt-1"},
            "metadata must be CheckpointMetadata",
        ),
        ("state_dict", ("not", "a", "mapping"), "state_dict must be a mapping"),
    ],
)
def test_load_network_checkpoint_rejects_invalid_payload_types(
    tmp_path: Path,
    field_name: str,
    tampered_value: object,
    match: str,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)
    payload[field_name] = tampered_value

    with pytest.raises(ValueError, match=match):
        _tamper_and_load(tmp_path, payload, filename=f"{field_name}-tampered.pt")


def test_load_network_checkpoint_rejects_non_tensor_state_dict_value(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)

    state_dict_obj = payload["state_dict"]
    assert isinstance(state_dict_obj, dict)
    first_key = str(next(iter(state_dict_obj)))
    tampered_state_dict = dict(state_dict_obj)
    tampered_state_dict[first_key] = "not-a-tensor"
    payload["state_dict"] = tampered_state_dict

    with pytest.raises(ValueError, match="must be a torch.Tensor"):
        _tamper_and_load(tmp_path, payload, filename="non-tensor-state-dict.pt")


def test_load_network_checkpoint_rejects_state_dict_shape_mismatch(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)

    state_dict_obj = payload["state_dict"]
    assert isinstance(state_dict_obj, dict)
    state_dict: dict[str, torch.Tensor] = {
        str(key): value
        for key, value in state_dict_obj.items()
        if isinstance(value, torch.Tensor)
    }
    tamper_key = next(key for key, tensor in state_dict.items() if tensor.dim() >= 2)
    state_dict[tamper_key] = state_dict[tamper_key][:, :1]
    payload["state_dict"] = state_dict

    with pytest.raises(ValueError, match="state_dict shape mismatch"):
        _tamper_and_load(tmp_path, payload, filename="shape-mismatch.pt")
