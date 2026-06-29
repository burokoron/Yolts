from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.network.output import NetworkOutput
from tamanobori.training import training_batch_from_samples_and_features
from tamanobori.training.loss import (
    TrainingLossConfig,
    compute_training_loss,
)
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


def _q_target(
    moves: tuple[int, ...],
    values: tuple[float, ...],
) -> SparseMoveValues:
    return SparseMoveValues(moves=moves, values=values)


def _make_sample(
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


def _mask_illegal_logits(
    logits: torch.Tensor,
    legal_moves: tuple[int, ...],
) -> torch.Tensor:
    legal_mask = torch.zeros_like(logits, dtype=torch.bool)
    legal_mask[list(legal_moves)] = True
    return logits.masked_fill(~legal_mask, float("-inf"))


def _expected_policy_loss(
    logits: torch.Tensor,
    legal_moves: tuple[int, ...],
    target: SparseMoveDistribution,
) -> torch.Tensor:
    masked_logits = _mask_illegal_logits(logits, legal_moves)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    moves = torch.tensor(list(target.moves), device=logits.device, dtype=torch.long)
    probs = logits.new_tensor(target.probs)
    return -(probs * log_probs[moves]).sum()


def _expected_q_loss(
    q_raw: torch.Tensor,
    target: SparseMoveValues,
) -> torch.Tensor:
    moves = torch.tensor(list(target.moves), device=q_raw.device, dtype=torch.long)
    q_pred = torch.tanh(q_raw[moves])
    q_target = q_raw.new_tensor(target.values)
    return F.smooth_l1_loss(q_pred, q_target)


def _weighted_mean(
    losses: list[torch.Tensor],
    weights: list[float],
) -> torch.Tensor:
    total_weight = sum(weights)
    weighted_sum = losses[0] * weights[0]
    for loss, weight in zip(losses[1:], weights[1:], strict=True):
        weighted_sum = weighted_sum + loss * weight
    return weighted_sum / total_weight


def _make_toy_output(batch_size: int) -> tuple[NetworkOutput, list[TrainingSample]]:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    illegal_move = 1

    policy_normal_logits = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    policy_style_logits = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    q_normal_result_raw = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    q_nyugyoku_raw = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    outcome_cause_logits = torch.zeros(batch_size, 5)
    moves_left_pred = torch.zeros(batch_size, 1)

    samples: list[TrainingSample] = []
    for index in range(batch_size):
        policy_normal_logits[index, 0] = 2.0
        policy_normal_logits[index, legal_moves[1]] = 1.0
        policy_normal_logits[index, illegal_move] = 100.0

        policy_style_logits[index, legal_moves[0]] = 0.5
        policy_style_logits[index, legal_moves[1]] = 0.0

        q_normal_result_raw[index, 0] = 0.5
        q_normal_result_raw[index, legal_moves[1]] = -0.25

        q_nyugyoku_raw[index, 0] = 1.0

        outcome_cause_logits[index, index % 5] = 3.0
        outcome_cause_logits[index, (index + 1) % 5] = 1.0

        moves_left_pred[index, 0] = math.log1p(40 + index)

        samples.append(
            _make_sample(
                sample_id=f"sample-{index}",
                legal_moves=legal_moves,
                policy_normal_target=_policy_target(legal_moves, (0.6, 0.4)),
                policy_style_target=_policy_target((legal_moves[0],), (1.0,)),
                q_normal_result_target=_q_target(legal_moves, (0.5, -0.3)),
                q_nyugyoku_target=_q_target((0,), (0.25,)),
                outcome_cause_target=index % 5,
                moves_left_target=math.log1p(50 + index),
            )
        )

    output = NetworkOutput(
        policy_normal_logits=policy_normal_logits,
        policy_style_logits=policy_style_logits,
        q_normal_result_raw=q_normal_result_raw,
        q_nyugyoku_raw=q_nyugyoku_raw,
        outcome_cause_logits=outcome_cause_logits,
        moves_left_pred=moves_left_pred,
    )
    return output, samples


def _expected_breakdown(
    output: NetworkOutput,
    samples: list[TrainingSample],
    config: TrainingLossConfig,
) -> dict[str, torch.Tensor | None]:
    policy_normal_losses = [
        _expected_policy_loss(
            output.policy_normal_logits[index],
            sample.legal_moves,
            sample.policy_normal_target,
        )
        for index, sample in enumerate(samples)
        if sample.policy_normal_target is not None
    ]
    policy_style_losses = [
        _expected_policy_loss(
            output.policy_style_logits[index],
            sample.legal_moves,
            sample.policy_style_target,
        )
        for index, sample in enumerate(samples)
        if sample.policy_style_target is not None
    ]
    q_normal_losses = [
        _expected_q_loss(
            output.q_normal_result_raw[index], sample.q_normal_result_target
        )
        for index, sample in enumerate(samples)
        if sample.q_normal_result_target is not None
    ]
    q_nyugyoku_losses = [
        _expected_q_loss(output.q_nyugyoku_raw[index], sample.q_nyugyoku_target)
        for index, sample in enumerate(samples)
        if sample.q_nyugyoku_target is not None
    ]
    outcome_losses = [
        F.cross_entropy(
            output.outcome_cause_logits[index].unsqueeze(0),
            output.outcome_cause_logits.new_tensor(
                sample.outcome_cause_target,
                dtype=torch.long,
            ).unsqueeze(0),
        )
        for index, sample in enumerate(samples)
        if sample.outcome_cause_target is not None
    ]
    moves_left_losses = [
        F.smooth_l1_loss(
            output.moves_left_pred[index].squeeze(-1),
            output.moves_left_pred.new_tensor(sample.moves_left_target),
        )
        for index, sample in enumerate(samples)
        if sample.moves_left_target is not None
    ]

    head_losses = {
        "policy_normal": torch.stack(policy_normal_losses).mean()
        if policy_normal_losses
        else None,
        "policy_style": torch.stack(policy_style_losses).mean()
        if policy_style_losses
        else None,
        "q_normal_result": torch.stack(q_normal_losses).mean()
        if q_normal_losses
        else None,
        "q_nyugyoku": torch.stack(q_nyugyoku_losses).mean()
        if q_nyugyoku_losses
        else None,
        "outcome": torch.stack(outcome_losses).mean() if outcome_losses else None,
        "moves_left": torch.stack(moves_left_losses).mean()
        if moves_left_losses
        else None,
    }

    total_terms = []
    for head_name, head_weight in (
        ("policy_normal", config.policy_normal),
        ("policy_style", config.policy_style),
        ("q_normal_result", config.q_normal_result),
        ("q_nyugyoku", config.q_nyugyoku),
        ("outcome", config.outcome),
        ("moves_left", config.moves_left),
    ):
        head_loss = head_losses[head_name]
        if head_loss is not None and head_weight != 0.0:
            total_terms.append(head_weight * head_loss)

    return {
        **head_losses,
        "total": torch.stack(total_terms).sum(),
    }


def _training_batch_from_samples(
    output: NetworkOutput,
    samples: list[TrainingSample],
):
    batch_size = len(samples)
    device = output.policy_normal_logits.device
    features1 = torch.zeros(
        batch_size,
        FEATURES1_NUM,
        BOARD_SIZE,
        BOARD_SIZE,
        device=device,
    )
    features2 = torch.zeros(
        batch_size,
        FEATURES2_NUM,
        BOARD_SIZE,
        BOARD_SIZE,
        device=device,
    )
    return training_batch_from_samples_and_features(features1, features2, samples)


def test_compute_training_loss_matches_hand_calculated_toy_batch() -> None:
    output, samples = _make_toy_output(batch_size=2)
    config = TrainingLossConfig()
    breakdown = compute_training_loss(output, samples, config)
    expected = _expected_breakdown(output, samples, config)

    assert breakdown.policy_normal is not None
    assert breakdown.policy_style is not None
    assert breakdown.q_normal_result is not None
    assert breakdown.q_nyugyoku is not None
    assert breakdown.outcome is not None
    assert breakdown.moves_left is not None

    torch.testing.assert_close(breakdown.policy_normal, expected["policy_normal"])
    torch.testing.assert_close(breakdown.policy_style, expected["policy_style"])
    torch.testing.assert_close(breakdown.q_normal_result, expected["q_normal_result"])
    torch.testing.assert_close(breakdown.q_nyugyoku, expected["q_nyugyoku"])
    torch.testing.assert_close(breakdown.outcome, expected["outcome"])
    torch.testing.assert_close(breakdown.moves_left, expected["moves_left"])
    torch.testing.assert_close(breakdown.total, expected["total"])


def test_compute_training_loss_with_training_batch_matches_samples_entry() -> None:
    output, samples = _make_toy_output(batch_size=2)
    config = TrainingLossConfig()
    batch = _training_batch_from_samples(output, samples)

    samples_breakdown = compute_training_loss(output, samples, config)
    batch_breakdown = compute_training_loss(output, batch, config)

    for field_name in (
        "total",
        "policy_normal",
        "policy_style",
        "q_normal_result",
        "q_nyugyoku",
        "outcome",
        "moves_left",
    ):
        samples_value = getattr(samples_breakdown, field_name)
        batch_value = getattr(batch_breakdown, field_name)
        if samples_value is None:
            assert batch_value is None
        else:
            torch.testing.assert_close(samples_value, batch_value)


def test_policy_loss_masks_illegal_moves() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    illegal_move = 1
    logits = torch.zeros(MOVE_LABEL_SIZE)
    logits[0] = 1.0
    logits[legal_moves[1]] = 2.0
    logits[illegal_move] = 100.0

    target = _policy_target(legal_moves, (0.7, 0.3))
    expected = _expected_policy_loss(logits, legal_moves, target)

    output = NetworkOutput(
        policy_normal_logits=logits.unsqueeze(0),
        policy_style_logits=torch.zeros(1, MOVE_LABEL_SIZE),
        q_normal_result_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        q_nyugyoku_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(1, 5),
        moves_left_pred=torch.zeros(1, 1),
    )
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=target,
    )
    breakdown = compute_training_loss(output, [sample])

    assert breakdown.policy_normal is not None
    torch.testing.assert_close(breakdown.policy_normal, expected)
    assert breakdown.policy_style is None
    assert breakdown.q_normal_result is None
    assert breakdown.q_nyugyoku is None
    assert breakdown.outcome is None
    assert breakdown.moves_left is None


def test_q_loss_uses_tanh_and_target_moves_only() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    q_raw = torch.zeros(MOVE_LABEL_SIZE)
    q_raw[0] = 0.5
    q_raw[legal_moves[1]] = 2.0
    q_raw[1] = 4.0

    target = _q_target((0,), (0.5,))
    expected = _expected_q_loss(q_raw, target)

    output = NetworkOutput(
        policy_normal_logits=torch.zeros(1, MOVE_LABEL_SIZE),
        policy_style_logits=torch.zeros(1, MOVE_LABEL_SIZE),
        q_normal_result_raw=q_raw.unsqueeze(0),
        q_nyugyoku_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(1, 5),
        moves_left_pred=torch.zeros(1, 1),
    )
    sample = _make_sample(
        legal_moves=legal_moves,
        q_normal_result_target=target,
    )
    breakdown = compute_training_loss(output, [sample])

    assert breakdown.q_normal_result is not None
    torch.testing.assert_close(breakdown.q_normal_result, expected)


def test_none_targets_are_excluded_from_loss() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    output, full_samples = _make_toy_output(batch_size=1)
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (1.0, 0.0)),
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
    )

    breakdown = compute_training_loss(output, [sample])

    assert breakdown.policy_normal is not None
    assert breakdown.policy_style is None
    assert breakdown.q_normal_result is None
    assert breakdown.q_nyugyoku is None
    assert breakdown.outcome is None
    assert breakdown.moves_left is None
    torch.testing.assert_close(breakdown.total, breakdown.policy_normal)


def test_zero_policy_target_is_distinct_from_none_target() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    logits = torch.zeros(1, MOVE_LABEL_SIZE)
    logits[0, 0] = 1.0
    logits[0, legal_moves[1]] = 2.0

    zero_target_sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target((0,), (1.0,)),
    )
    none_target_sample = _make_sample(
        sample_id="sample-none",
        legal_moves=legal_moves,
        policy_normal_target=None,
    )

    output = NetworkOutput(
        policy_normal_logits=logits,
        policy_style_logits=torch.zeros(1, MOVE_LABEL_SIZE),
        q_normal_result_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        q_nyugyoku_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(1, 5),
        moves_left_pred=torch.zeros(1, 1),
    )

    zero_breakdown = compute_training_loss(output, [zero_target_sample])
    with pytest.raises(ValueError, match="no training loss terms"):
        compute_training_loss(output, [none_target_sample])

    assert zero_breakdown.policy_normal is not None
    zero_target = zero_target_sample.policy_normal_target
    assert zero_target is not None
    expected = _expected_policy_loss(logits[0], legal_moves, zero_target)
    torch.testing.assert_close(zero_breakdown.policy_normal, expected)


def test_sample_and_head_weights_are_reflected() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    logits = torch.zeros(2, MOVE_LABEL_SIZE)
    logits[:, 0] = 2.0
    logits[:, legal_moves[1]] = 1.0

    target = _policy_target(legal_moves, (0.6, 0.4))
    sample_a = _make_sample(
        sample_id="a",
        legal_moves=legal_moves,
        policy_normal_target=target,
        sample_weight=2.0,
        loss_weights=TargetLossWeights(policy_normal=1.0),
    )
    sample_b = _make_sample(
        sample_id="b",
        legal_moves=legal_moves,
        policy_normal_target=target,
        sample_weight=1.0,
        loss_weights=TargetLossWeights(policy_normal=0.5),
    )

    output = NetworkOutput(
        policy_normal_logits=logits,
        policy_style_logits=torch.zeros(2, MOVE_LABEL_SIZE),
        q_normal_result_raw=torch.zeros(2, MOVE_LABEL_SIZE),
        q_nyugyoku_raw=torch.zeros(2, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(2, 5),
        moves_left_pred=torch.zeros(2, 1),
    )

    per_sample_losses = [
        _expected_policy_loss(logits[0], legal_moves, target),
        _expected_policy_loss(logits[1], legal_moves, target),
    ]
    expected_head = _weighted_mean(per_sample_losses, [2.0, 0.5])
    config = TrainingLossConfig(
        policy_style=0.0,
        q_normal_result=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )
    breakdown = compute_training_loss(output, [sample_a, sample_b], config)

    assert breakdown.policy_normal is not None
    torch.testing.assert_close(breakdown.policy_normal, expected_head)
    torch.testing.assert_close(breakdown.total, expected_head)


def test_training_loss_config_weights_scale_total() -> None:
    output, samples = _make_toy_output(batch_size=1)
    base_config = TrainingLossConfig(
        policy_style=0.0,
        q_normal_result=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )
    scaled_config = TrainingLossConfig(
        policy_normal=2.0,
        policy_style=0.0,
        q_normal_result=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )

    base_breakdown = compute_training_loss(output, samples, base_config)
    scaled_breakdown = compute_training_loss(output, samples, scaled_config)

    assert base_breakdown.policy_normal is not None
    torch.testing.assert_close(
        base_breakdown.policy_normal, scaled_breakdown.policy_normal
    )
    torch.testing.assert_close(
        scaled_breakdown.total,
        2.0 * base_breakdown.total,
    )


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda output, samples: (
                NetworkOutput(
                    policy_normal_logits=output.policy_normal_logits[:1],
                    policy_style_logits=output.policy_style_logits,
                    q_normal_result_raw=output.q_normal_result_raw,
                    q_nyugyoku_raw=output.q_nyugyoku_raw,
                    outcome_cause_logits=output.outcome_cause_logits,
                    moves_left_pred=output.moves_left_pred,
                ),
                samples,
            ),
            "policy_normal_logits shape mismatch",
        ),
        (
            lambda output, samples: (output, samples[:1]),
            "policy_normal_logits shape mismatch",
        ),
    ],
)
def test_compute_training_loss_rejects_batch_shape_mismatch(
    mutator,
    match: str,
) -> None:
    output, samples = _make_toy_output(batch_size=2)
    bad_output, bad_samples = mutator(output, samples)

    with pytest.raises(ValueError, match=match):
        compute_training_loss(bad_output, bad_samples)


def test_compute_training_loss_rejects_empty_batch() -> None:
    output, _ = _make_toy_output(batch_size=1)

    with pytest.raises(ValueError, match="samples must not be empty"):
        compute_training_loss(output, [])


def test_compute_training_loss_rejects_all_missing_targets() -> None:
    output, _ = _make_toy_output(batch_size=1)
    sample = _make_sample()

    with pytest.raises(ValueError, match="no training loss terms"):
        compute_training_loss(output, [sample])


def test_zero_sample_weight_excludes_head_from_average() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    target = _policy_target(legal_moves, (1.0, 0.0))
    logits = torch.zeros(2, MOVE_LABEL_SIZE)
    logits[:, 0] = 1.0
    logits[:, legal_moves[1]] = 2.0

    included_sample = _make_sample(
        sample_id="included",
        legal_moves=legal_moves,
        policy_normal_target=target,
        sample_weight=1.0,
    )
    excluded_sample = _make_sample(
        sample_id="excluded",
        legal_moves=legal_moves,
        policy_normal_target=target,
        sample_weight=0.0,
    )

    output = NetworkOutput(
        policy_normal_logits=logits,
        policy_style_logits=torch.zeros(2, MOVE_LABEL_SIZE),
        q_normal_result_raw=torch.zeros(2, MOVE_LABEL_SIZE),
        q_nyugyoku_raw=torch.zeros(2, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(2, 5),
        moves_left_pred=torch.zeros(2, 1),
    )
    config = TrainingLossConfig(
        policy_style=0.0,
        q_normal_result=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )

    breakdown = compute_training_loss(
        output,
        [included_sample, excluded_sample],
        config,
    )
    expected = _expected_policy_loss(logits[0], legal_moves, target)

    assert breakdown.policy_normal is not None
    torch.testing.assert_close(breakdown.policy_normal, expected)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            TrainingLossConfig(policy_normal=float("nan")),
            "policy_normal must be finite",
        ),
        (
            TrainingLossConfig(policy_style=float("inf")),
            "policy_style must be finite",
        ),
        (
            TrainingLossConfig(q_normal_result=-0.1),
            "q_normal_result must be non-negative",
        ),
        (
            TrainingLossConfig(q_nyugyoku=-1.0),
            "q_nyugyoku must be non-negative",
        ),
        (
            TrainingLossConfig(outcome=-0.5),
            "outcome must be non-negative",
        ),
        (
            TrainingLossConfig(moves_left=-0.01),
            "moves_left must be non-negative",
        ),
    ],
)
def test_training_loss_config_rejects_invalid_weights(
    config: TrainingLossConfig,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        config.validate()


def test_compute_training_loss_rejects_invalid_config() -> None:
    output, samples = _make_toy_output(batch_size=1)
    config = TrainingLossConfig(policy_normal=float("nan"))

    with pytest.raises(ValueError, match="policy_normal must be finite"):
        compute_training_loss(output, samples, config)


def test_vectorized_loss_mixed_present_and_missing_targets() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    batch_size = 4
    logits = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    logits[:, 0] = 2.0
    logits[:, legal_moves[1]] = 1.0

    samples = [
        _make_sample(
            sample_id="with-policy",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.6, 0.4)),
        ),
        _make_sample(
            sample_id="without-policy",
            legal_moves=legal_moves,
            policy_normal_target=None,
        ),
        _make_sample(
            sample_id="with-q",
            legal_moves=legal_moves,
            q_normal_result_target=_q_target((0,), (0.5,)),
        ),
        _make_sample(
            sample_id="without-q",
            legal_moves=legal_moves,
            q_normal_result_target=None,
        ),
    ]
    q_raw = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    q_raw[2, 0] = 0.5

    output = NetworkOutput(
        policy_normal_logits=logits,
        policy_style_logits=torch.zeros(batch_size, MOVE_LABEL_SIZE),
        q_normal_result_raw=q_raw,
        q_nyugyoku_raw=torch.zeros(batch_size, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(batch_size, 5),
        moves_left_pred=torch.zeros(batch_size, 1),
    )
    config = TrainingLossConfig(
        policy_style=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )

    breakdown = compute_training_loss(output, samples, config)
    batch = _training_batch_from_samples(output, samples)
    batch_breakdown = compute_training_loss(output, batch, config)

    policy_target = samples[0].policy_normal_target
    q_target = samples[2].q_normal_result_target
    assert policy_target is not None
    assert q_target is not None
    expected_policy = _expected_policy_loss(logits[0], legal_moves, policy_target)
    expected_q = _expected_q_loss(q_raw[2], q_target)

    assert breakdown.policy_normal is not None
    assert breakdown.q_normal_result is not None
    torch.testing.assert_close(breakdown.policy_normal, expected_policy)
    torch.testing.assert_close(breakdown.q_normal_result, expected_q)
    torch.testing.assert_close(
        breakdown.total,
        config.policy_normal * expected_policy + config.q_normal_result * expected_q,
    )
    for field_name in ("total", "policy_normal", "q_normal_result"):
        torch.testing.assert_close(
            getattr(breakdown, field_name),
            getattr(batch_breakdown, field_name),
        )


def test_vectorized_loss_variable_sparse_entry_counts() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    batch_size = 3
    policy_logits = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    policy_logits[:, 0] = 2.0
    policy_logits[:, legal_moves[1]] = 1.0

    q_raw = torch.zeros(batch_size, MOVE_LABEL_SIZE)
    q_raw[0, 0] = 0.5
    q_raw[0, legal_moves[1]] = -0.25
    q_raw[1, 0] = 1.0
    q_raw[2, 0] = -0.5
    q_raw[2, legal_moves[1]] = 0.25

    samples = [
        _make_sample(
            sample_id="two-policy-two-q",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.6, 0.4)),
            q_normal_result_target=_q_target(legal_moves, (0.5, -0.3)),
        ),
        _make_sample(
            sample_id="one-policy-one-q",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target((0,), (1.0,)),
            q_normal_result_target=_q_target((0,), (0.25,)),
        ),
        _make_sample(
            sample_id="two-policy-two-q-again",
            legal_moves=legal_moves,
            policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
            q_normal_result_target=_q_target(legal_moves, (-0.2, 0.4)),
        ),
    ]
    output = NetworkOutput(
        policy_normal_logits=policy_logits,
        policy_style_logits=torch.zeros(batch_size, MOVE_LABEL_SIZE),
        q_normal_result_raw=q_raw,
        q_nyugyoku_raw=torch.zeros(batch_size, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(batch_size, 5),
        moves_left_pred=torch.zeros(batch_size, 1),
    )
    config = TrainingLossConfig(
        policy_style=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )

    breakdown = compute_training_loss(output, samples, config)
    batch = _training_batch_from_samples(output, samples)
    batch_breakdown = compute_training_loss(output, batch, config)

    policy_losses = []
    q_losses = []
    for index, sample in enumerate(samples):
        policy_target = sample.policy_normal_target
        q_target = sample.q_normal_result_target
        assert policy_target is not None
        assert q_target is not None
        policy_losses.append(
            _expected_policy_loss(
                policy_logits[index],
                sample.legal_moves,
                policy_target,
            )
        )
        q_losses.append(_expected_q_loss(q_raw[index], q_target))
    expected_policy = torch.stack(policy_losses).mean()
    expected_q = torch.stack(q_losses).mean()

    torch.testing.assert_close(breakdown.policy_normal, expected_policy)
    torch.testing.assert_close(breakdown.q_normal_result, expected_q)
    for field_name in ("total", "policy_normal", "q_normal_result"):
        torch.testing.assert_close(
            getattr(breakdown, field_name),
            getattr(batch_breakdown, field_name),
        )


def test_vectorized_loss_excludes_zero_per_head_sample_weights() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    target = _policy_target(legal_moves, (0.6, 0.4))
    logits = torch.zeros(3, MOVE_LABEL_SIZE)
    logits[:, 0] = 2.0
    logits[:, legal_moves[1]] = 1.0

    samples = [
        _make_sample(
            sample_id="full-weight",
            legal_moves=legal_moves,
            policy_normal_target=target,
            sample_weight=1.0,
            loss_weights=TargetLossWeights(policy_normal=1.0),
        ),
        _make_sample(
            sample_id="zero-head-weight",
            legal_moves=legal_moves,
            policy_normal_target=target,
            sample_weight=1.0,
            loss_weights=TargetLossWeights(policy_normal=0.0),
        ),
        _make_sample(
            sample_id="partial-head-weight",
            legal_moves=legal_moves,
            policy_normal_target=target,
            sample_weight=2.0,
            loss_weights=TargetLossWeights(policy_normal=0.5),
        ),
    ]
    output = NetworkOutput(
        policy_normal_logits=logits,
        policy_style_logits=torch.zeros(3, MOVE_LABEL_SIZE),
        q_normal_result_raw=torch.zeros(3, MOVE_LABEL_SIZE),
        q_nyugyoku_raw=torch.zeros(3, MOVE_LABEL_SIZE),
        outcome_cause_logits=torch.zeros(3, 5),
        moves_left_pred=torch.zeros(3, 1),
    )
    config = TrainingLossConfig(
        policy_style=0.0,
        q_normal_result=0.0,
        q_nyugyoku=0.0,
        outcome=0.0,
        moves_left=0.0,
    )

    breakdown = compute_training_loss(output, samples, config)
    batch = _training_batch_from_samples(output, samples)
    batch_breakdown = compute_training_loss(output, batch, config)

    per_sample_losses = [
        _expected_policy_loss(logits[index], legal_moves, target) for index in range(3)
    ]
    expected = _weighted_mean(per_sample_losses, [1.0, 0.0, 1.0])

    assert breakdown.policy_normal is not None
    torch.testing.assert_close(breakdown.policy_normal, expected)
    torch.testing.assert_close(breakdown.total, expected)
    torch.testing.assert_close(breakdown.policy_normal, batch_breakdown.policy_normal)


def test_compute_training_loss_backward_flows_to_inputs() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    illegal_move = 1

    policy_logits = torch.zeros(1, MOVE_LABEL_SIZE, requires_grad=True)
    with torch.no_grad():
        policy_logits[0, 0] = 2.0
        policy_logits[0, legal_moves[1]] = 1.0
        policy_logits[0, illegal_move] = 100.0

    q_raw = torch.zeros(1, MOVE_LABEL_SIZE, requires_grad=True)
    with torch.no_grad():
        q_raw[0, 0] = 0.5
        q_raw[0, legal_moves[1]] = 2.0
        q_raw[0, illegal_move] = 4.0

    outcome_logits = torch.zeros(1, 5, requires_grad=True)
    with torch.no_grad():
        outcome_logits[0, 0] = 3.0
        outcome_logits[0, 1] = 1.0

    moves_left_pred = torch.zeros(1, 1, requires_grad=True)
    with torch.no_grad():
        moves_left_pred[0, 0] = math.log1p(40)

    output = NetworkOutput(
        policy_normal_logits=policy_logits,
        policy_style_logits=torch.zeros(1, MOVE_LABEL_SIZE),
        q_normal_result_raw=q_raw,
        q_nyugyoku_raw=torch.zeros(1, MOVE_LABEL_SIZE),
        outcome_cause_logits=outcome_logits,
        moves_left_pred=moves_left_pred,
    )
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.6, 0.4)),
        q_normal_result_target=_q_target((0,), (0.5,)),
        outcome_cause_target=0,
        moves_left_target=math.log1p(50),
    )

    breakdown = compute_training_loss(output, [sample])
    breakdown.total.backward()

    assert policy_logits.grad is not None
    assert torch.isfinite(policy_logits.grad).all()
    assert policy_logits.grad[0, list(legal_moves)].abs().sum().item() > 0.0
    assert policy_logits.grad[0, illegal_move].abs().item() == 0.0

    assert q_raw.grad is not None
    assert torch.isfinite(q_raw.grad).all()
    assert q_raw.grad[0, 0].abs().item() > 0.0
    assert q_raw.grad[0, legal_moves[1]].abs().item() == 0.0
    assert q_raw.grad[0, illegal_move].abs().item() == 0.0

    assert outcome_logits.grad is not None
    assert torch.isfinite(outcome_logits.grad).all()
    assert outcome_logits.grad.abs().sum().item() > 0.0

    assert moves_left_pred.grad is not None
    assert torch.isfinite(moves_left_pred.grad).all()
    assert moves_left_pred.grad.abs().sum().item() > 0.0
