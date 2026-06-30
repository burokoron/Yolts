from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from tamanobori.data import SparseMoveDistribution, TargetLossWeights, TrainingSample
from tamanobori.network import BakuretsuTamanoboriNetwork, NetworkConfig
from tamanobori.training import (
    CheckpointMetadata,
    load_network_checkpoint,
    load_training_checkpoint,
    save_network_checkpoint,
    save_training_checkpoint,
    train_one_step,
)
from tamanobori.versions import (
    BOARD_SIZE,
    CHECKPOINT_VERSION,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
    NETWORK_OUTPUT_VERSION,
    OUTCOME_CAUSE_ORDER,
)


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


def _assert_optimizer_state_dicts_equal(
    actual: dict[str, object],
    expected: dict[str, object],
) -> None:
    assert actual["param_groups"] == expected["param_groups"]

    actual_state_obj = actual["state"]
    expected_state_obj = expected["state"]
    assert isinstance(actual_state_obj, dict)
    assert isinstance(expected_state_obj, dict)
    actual_state = cast(dict[int, dict[str, Any]], actual_state_obj)
    expected_state = cast(dict[int, dict[str, Any]], expected_state_obj)
    assert actual_state.keys() == expected_state.keys()

    for param_id, actual_param_state in actual_state.items():
        expected_param_state = expected_state[param_id]
        assert actual_param_state.keys() == expected_param_state.keys()
        for key, value in actual_param_state.items():
            expected_value = expected_param_state[key]
            if isinstance(value, torch.Tensor):
                assert isinstance(expected_value, torch.Tensor)
                torch.testing.assert_close(value, expected_value)
            else:
                assert value == expected_value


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


def _toy_training_setup() -> tuple[
    BakuretsuTamanoboriNetwork,
    torch.optim.SGD,
    torch.Tensor,
    torch.Tensor,
    tuple[TrainingSample, ...],
]:
    config = NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=8,
        adapter_channels=8,
        block_schedule=("O",),
        layers_per_osa_block=1,
        state_head_channels=4,
        state_head_hidden_dim=8,
    )
    network = BakuretsuTamanoboriNetwork(config)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1, momentum=0.9)
    features1, features2 = _random_features(batch_size=1)

    sample = TrainingSample(
        sample_id="sample-1",
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=(0, MOVE_LABEL_SIZE - 1),
        policy_normal_target=SparseMoveDistribution(
            moves=(0, MOVE_LABEL_SIZE - 1),
            probs=(0.6, 0.4),
        ),
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
        sample_weight=1.0,
        loss_weights=TargetLossWeights(),
        source="selfplay",
        source_game_id="game-1",
        source_step_index=0,
        source_ply=10,
        absolute_ply=10,
        terminal_ply=120,
        model_version="model-v0",
        feature_version=FEATURE_VERSION,
        move_label_version=MOVE_LABEL_VERSION,
        search_config_id="search-v0",
        mode_id="normal",
        target_policy_head="normal",
        start_position_source="initial",
        tags=("normal_mode",),
    )
    return network, optimizer, features1, features2, (sample,)


def test_save_load_training_checkpoint_preserves_outputs(tmp_path: Path) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    network.eval()
    metadata = _make_metadata()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
    features1, features2 = _random_features(batch_size=2)

    with torch.no_grad():
        expected = network(features1, features2)

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    assert loaded.metadata == metadata
    assert loaded.network.config == config
    assert isinstance(loaded.optimizer_state_dict, dict)

    loaded.network.eval()
    with torch.no_grad():
        actual = loaded.network(features1, features2)

    assert torch.equal(actual.policy_normal_logits, expected.policy_normal_logits)
    assert torch.equal(actual.policy_style_logits, expected.policy_style_logits)
    assert torch.equal(actual.q_normal_result_raw, expected.q_normal_result_raw)
    assert torch.equal(actual.q_nyugyoku_raw, expected.q_nyugyoku_raw)
    assert torch.equal(actual.outcome_cause_logits, expected.outcome_cause_logits)
    assert torch.equal(actual.moves_left_pred, expected.moves_left_pred)


def test_save_load_training_checkpoint_restores_optimizer_state(
    tmp_path: Path,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    train_one_step(network, optimizer, features1, features2, samples)
    expected_state = optimizer.state_dict()
    metadata = _make_metadata()

    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)
    loaded = load_training_checkpoint(path)

    fresh_optimizer = torch.optim.SGD(network.parameters(), lr=0.1, momentum=0.9)
    fresh_optimizer.load_state_dict(loaded.optimizer_state_dict)

    _assert_optimizer_state_dicts_equal(
        fresh_optimizer.state_dict(),
        expected_state,
    )


def test_load_training_checkpoint_rejects_missing_optimizer_state_dict(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    payload = _save_and_load_payload(tmp_path, network, metadata)
    path = tmp_path / "network-only.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="missing required checkpoint keys"):
        load_training_checkpoint(path)


@pytest.mark.parametrize(
    ("tampered_value", "match"),
    [
        (("not", "a", "mapping"), "optimizer_state_dict must be a mapping"),
        ("not-a-mapping", "optimizer_state_dict must be a mapping"),
    ],
)
def test_load_training_checkpoint_rejects_invalid_optimizer_state_dict(
    tmp_path: Path,
    tampered_value: object,
    match: str,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)

    payload = torch.load(path, weights_only=False)
    assert isinstance(payload, dict)
    payload["optimizer_state_dict"] = tampered_value
    tampered_path = tmp_path / "invalid-optimizer-state-dict.pt"
    torch.save(payload, tampered_path)

    with pytest.raises(ValueError, match=match):
        load_training_checkpoint(tampered_path)


def test_load_training_checkpoint_rejects_negative_optimizer_step(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = _make_metadata()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
    path = tmp_path / "training.pt"
    save_training_checkpoint(path, network, optimizer, metadata)

    payload = torch.load(path, weights_only=False)
    assert isinstance(payload, dict)
    saved_metadata = payload["metadata"]
    assert isinstance(saved_metadata, CheckpointMetadata)
    payload["metadata"] = replace(saved_metadata, optimizer_step=-1)
    tampered_path = tmp_path / "negative-optimizer-step.pt"
    torch.save(payload, tampered_path)

    with pytest.raises(ValueError, match="metadata.optimizer_step must be >= 0"):
        load_training_checkpoint(tampered_path)


def test_save_training_checkpoint_rejects_negative_optimizer_step(
    tmp_path: Path,
) -> None:
    config = NetworkConfig.default()
    network = BakuretsuTamanoboriNetwork(config)
    metadata = CheckpointMetadata(
        checkpoint_id="ckpt-1",
        model_config_id="default",
        dataset_ids=("dataset-a",),
        optimizer_step=-1,
    )
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="metadata.optimizer_step must be >= 0"):
        save_training_checkpoint(tmp_path / "training.pt", network, optimizer, metadata)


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
