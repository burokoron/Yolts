from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from tamanobori.data import (
    SparseMoveDistribution,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.network import BakuretsuTamanoboriNetwork, NetworkConfig
from tamanobori.network.output import NetworkOutput
from tamanobori.training import (
    TrainingLossConfig,
    TrainingStepConfig,
    train_one_step,
)
from tamanobori.training.loss import TrainingLossBreakdown
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
)


def _policy_target(
    moves: tuple[int, ...],
    probs: tuple[float, ...],
) -> SparseMoveDistribution:
    return SparseMoveDistribution(moves=moves, probs=probs)


def _make_sample(
    *,
    sample_id: str = "sample-1",
    legal_moves: tuple[int, ...] = (0, MOVE_LABEL_SIZE - 1),
    policy_normal_target: SparseMoveDistribution | None = None,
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
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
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


def _small_network_config() -> NetworkConfig:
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


def _random_features(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    features1 = torch.randn(batch_size, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(batch_size, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    return features1, features2


def _param_snapshot(network: BakuretsuTamanoboriNetwork) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in network.named_parameters()}


def _assert_params_unchanged(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> None:
    for name, before_param in before.items():
        torch.testing.assert_close(before_param, after[name])


def _toy_training_setup(
    batch_size: int = 1,
) -> tuple[
    BakuretsuTamanoboriNetwork,
    torch.optim.Optimizer,
    torch.Tensor,
    torch.Tensor,
    list[TrainingSample],
]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    network = BakuretsuTamanoboriNetwork(_small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    features1, features2 = _random_features(batch_size)
    samples = [
        _make_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
        )
        for index in range(batch_size)
    ]
    return network, optimizer, features1, features2, samples


def test_train_one_step_updates_parameters_and_returns_finite_metrics() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    result = train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed

    assert math.isfinite(result.metrics.total)
    assert result.metrics.policy_normal is not None
    assert math.isfinite(result.metrics.policy_normal)
    assert math.isfinite(result.grad_norm)


def test_train_one_step_without_grad_clipping() -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    config = TrainingStepConfig(grad_clip_norm=None)

    result = train_one_step(
        network,
        optimizer,
        features1,
        features2,
        samples,
        config=config,
    )

    assert math.isfinite(result.metrics.total)
    assert math.isfinite(result.grad_norm)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                samples,
                TrainingStepConfig(
                    loss_config=TrainingLossConfig(policy_normal=float("nan")),
                ),
            ),
            "policy_normal must be finite",
        ),
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                [],
                TrainingStepConfig(),
            ),
            "samples must not be empty",
        ),
        (
            lambda network, optimizer, features1, features2, samples: (
                network,
                optimizer,
                features1,
                features2,
                [_make_sample()],
                TrainingStepConfig(),
            ),
            "no training loss terms",
        ),
    ],
)
def test_train_one_step_does_not_optimizer_step_on_compute_loss_errors(
    mutator: Callable[..., tuple[Any, ...]],
    match: str,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)
    args = mutator(network, optimizer, features1, features2, samples)

    with pytest.raises(ValueError, match=match):
        train_one_step(*args)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def _nan_loss_breakdown() -> TrainingLossBreakdown:
    return TrainingLossBreakdown(
        total=torch.tensor(float("nan")),
        policy_normal=None,
        policy_style=None,
        q_normal_result=None,
        q_nyugyoku=None,
        outcome=None,
        moves_left=None,
    )


def test_train_one_step_rejects_non_finite_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    def fake_compute_training_loss(
        _output: NetworkOutput,
        _samples: list[TrainingSample],
        _config: TrainingLossConfig | None = None,
    ) -> TrainingLossBreakdown:
        return _nan_loss_breakdown()

    monkeypatch.setattr(
        "tamanobori.training.trainer.compute_training_loss",
        fake_compute_training_loss,
    )

    with pytest.raises(ValueError, match="loss.total must be finite"):
        train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)


def test_train_one_step_rejects_non_finite_grad_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, optimizer, features1, features2, samples = _toy_training_setup()
    before = _param_snapshot(network)

    def fake_clip_grad_norm_(_parameters, _max_norm: float) -> float:
        return float("inf")

    monkeypatch.setattr(
        "tamanobori.training.trainer.torch.nn.utils.clip_grad_norm_",
        fake_clip_grad_norm_,
    )

    with pytest.raises(ValueError, match="grad_norm must be finite"):
        train_one_step(network, optimizer, features1, features2, samples)

    after = _param_snapshot(network)
    _assert_params_unchanged(before, after)
