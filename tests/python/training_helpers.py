from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.network import BakuretsuTamanoboriNetwork, NetworkConfig
from tamanobori.training.batch import (
    BatchTargetFields,
    TargetLossWeightsBatch,
    TargetMasks,
    TrainingBatch,
    build_batch_targets_from_samples,
    training_batch_from_features_and_targets,
)
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
)


def policy_target(
    moves: tuple[int, ...],
    probs: tuple[float, ...],
) -> SparseMoveDistribution:
    return SparseMoveDistribution(moves=moves, probs=probs)


def q_target(
    moves: tuple[int, ...],
    values: tuple[float, ...],
) -> SparseMoveValues:
    return SparseMoveValues(moves=moves, values=values)


def make_training_sample(
    *,
    sample_id: str = "sample-1",
    legal_moves: tuple[int, ...] = (0, MOVE_LABEL_SIZE - 1),
    policy_normal_target: SparseMoveDistribution | None = None,
    policy_style_target: SparseMoveDistribution | None = None,
    q_normal_result_target: SparseMoveValues | None = None,
    q_nyugyoku_target: SparseMoveValues | None = None,
    outcome_cause_target: int | None = None,
    moves_left_target: float | None = None,
    sample_weight: float = 1.0,
    loss_weights: TargetLossWeights | None = None,
) -> TrainingSample:
    return TrainingSample(
        sample_id=sample_id,
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=legal_moves,
        policy_normal_target=policy_normal_target,
        policy_style_target=policy_style_target,
        q_normal_result_target=q_normal_result_target,
        q_nyugyoku_target=q_nyugyoku_target,
        outcome_cause_target=outcome_cause_target,
        moves_left_target=moves_left_target,
        sample_weight=sample_weight,
        loss_weights=loss_weights or TargetLossWeights(),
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


def small_network_config() -> NetworkConfig:
    return NetworkConfig(
        features1_num=FEATURES1_NUM,
        features2_num=FEATURES2_NUM,
        channels=8,
        adapter_channels=8,
        block_schedule=("O",),
        layers_per_osa_block=1,
        state_head_channels=4,
        state_head_hidden_dim=8,
    )


def random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


def empty_training_batch(
    *,
    device: torch.device | None = None,
) -> TrainingBatch:
    if device is None:
        device = torch.device("cpu")

    batch_size = 0
    empty_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    empty_weights = torch.zeros(batch_size, dtype=torch.float32, device=device)
    targets = BatchTargetFields(
        legal_move_mask=torch.zeros(
            batch_size,
            MOVE_LABEL_SIZE,
            dtype=torch.bool,
            device=device,
        ),
        policy_normal_target=None,
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
        sample_weights=empty_weights,
        target_loss_weights=TargetLossWeightsBatch(
            policy_normal=empty_weights,
            policy_style=empty_weights,
            q_normal_result=empty_weights,
            q_nyugyoku=empty_weights,
            outcome=empty_weights,
            moves_left=empty_weights,
        ),
        target_masks=TargetMasks(
            policy_normal=empty_mask,
            policy_style=empty_mask,
            q_normal_result=empty_mask,
            q_nyugyoku=empty_mask,
            outcome=empty_mask,
            moves_left=empty_mask,
        ),
    )
    return training_batch_from_features_and_targets(
        torch.zeros(
            batch_size,
            FEATURES1_NUM,
            BOARD_SIZE,
            BOARD_SIZE,
            device=device,
        ),
        torch.zeros(
            batch_size,
            FEATURES2_NUM,
            BOARD_SIZE,
            BOARD_SIZE,
            device=device,
        ),
        (),
        targets,
    )


def make_training_batch(
    features1: torch.Tensor,
    features2: torch.Tensor,
    samples: Sequence[TrainingSample],
) -> TrainingBatch:
    device = features1.device
    targets = build_batch_targets_from_samples(samples, device=device)
    return training_batch_from_features_and_targets(
        features1,
        features2,
        tuple(samples),
        targets,
    )


def param_snapshot(network: BakuretsuTamanoboriNetwork) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in network.named_parameters()}


def assert_params_unchanged(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> None:
    for name, before_param in before.items():
        torch.testing.assert_close(before_param, after[name])


def assert_optimizer_state_dicts_equal(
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


def toy_training_setup(
    batch_size: int = 1,
) -> tuple[
    BakuretsuTamanoboriNetwork,
    torch.optim.Optimizer,
    torch.Tensor,
    torch.Tensor,
    list[TrainingSample],
]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    features1, features2 = random_features(batch_size)
    samples = [
        make_training_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=policy_target(legal_moves, (0.7, 0.3)),
        )
        for index in range(batch_size)
    ]
    return network, optimizer, features1, features2, samples
