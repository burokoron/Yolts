from __future__ import annotations

import math
from typing import Any, cast

import pytest

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.versions import FEATURE_VERSION, MOVE_LABEL_SIZE, MOVE_LABEL_VERSION


def _assert_validation_raises(sample: TrainingSample, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sample.validate(MOVE_LABEL_SIZE)


def _make_sample(
    *,
    legal_moves: tuple[int, ...] = (0, MOVE_LABEL_SIZE - 1),
    policy_normal_target: SparseMoveDistribution | None = None,
    policy_style_target: SparseMoveDistribution | None = None,
    q_normal_result_target: SparseMoveValues | None = None,
    q_nyugyoku_target: SparseMoveValues | None = None,
    outcome_cause_target: int | None = None,
    moves_left_target: float | None = None,
    sample_weight: float = 1.0,
    loss_weights: TargetLossWeights | None = None,
    side_to_move: int = 0,
    feature_version: str = FEATURE_VERSION,
    move_label_version: str = MOVE_LABEL_VERSION,
) -> TrainingSample:
    return TrainingSample(
        sample_id="sample-1",
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=side_to_move,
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
        feature_version=feature_version,
        move_label_version=move_label_version,
        search_config_id="search-v0",
        mode_id="normal",
        target_policy_head="normal",
        start_position_source="initial",
        tags=("normal_mode",),
    )


def test_training_sample_accepts_full_targets() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = _make_sample(
        legal_moves=legal_moves,
        policy_normal_target=SparseMoveDistribution(
            moves=legal_moves,
            probs=(0.6, 0.4),
        ),
        q_normal_result_target=SparseMoveValues(moves=(0,), values=(1.0,)),
        q_nyugyoku_target=SparseMoveValues(moves=(0,), values=(0.0,)),
        outcome_cause_target=0,
        moves_left_target=math.log1p(50),
    )

    sample.validate(MOVE_LABEL_SIZE)


def test_training_sample_accepts_missing_targets() -> None:
    sample = _make_sample()

    sample.validate(MOVE_LABEL_SIZE)


def test_training_sample_rejects_empty_legal_moves() -> None:
    sample = _make_sample(legal_moves=())

    _assert_validation_raises(sample, "must not be empty")


def test_training_sample_rejects_out_of_range_legal_moves() -> None:
    sample = _make_sample(legal_moves=(MOVE_LABEL_SIZE,))

    _assert_validation_raises(sample, "out of range")


def test_training_sample_rejects_duplicate_legal_moves() -> None:
    sample = _make_sample(legal_moves=(0, 0))

    _assert_validation_raises(sample, "must not contain duplicates")


def test_training_sample_rejects_invalid_side_to_move() -> None:
    sample = _make_sample(side_to_move=2)

    _assert_validation_raises(sample, "side_to_move must be 0 or 1")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "policy_normal_target": SparseMoveDistribution(
                    moves=(0,),
                    probs=(0.5, 0.5),
                )
            },
            "moves and probs length mismatch",
        ),
        (
            {
                "policy_style_target": SparseMoveDistribution(
                    moves=(0,),
                    probs=(0.5, 0.5),
                )
            },
            "moves and probs length mismatch",
        ),
        (
            {
                "q_normal_result_target": SparseMoveValues(
                    moves=(0,),
                    values=(1.0, 0.0),
                )
            },
            "moves and values length mismatch",
        ),
        (
            {
                "q_nyugyoku_target": SparseMoveValues(
                    moves=(0,),
                    values=(1.0, 0.0),
                )
            },
            "moves and values length mismatch",
        ),
    ],
    ids=["policy_normal", "policy_style", "q_normal_result", "q_nyugyoku"],
)
def test_training_sample_rejects_sparse_target_length_mismatch(
    kwargs: dict[str, object],
    match: str,
) -> None:
    sample = _make_sample(**cast(Any, kwargs))
    _assert_validation_raises(sample, match)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "legal_moves": (0,),
            "policy_normal_target": SparseMoveDistribution(
                moves=(MOVE_LABEL_SIZE - 1,),
                probs=(1.0,),
            ),
        },
        {
            "legal_moves": (0,),
            "policy_style_target": SparseMoveDistribution(
                moves=(MOVE_LABEL_SIZE - 1,),
                probs=(1.0,),
            ),
        },
        {
            "legal_moves": (0,),
            "q_normal_result_target": SparseMoveValues(
                moves=(MOVE_LABEL_SIZE - 1,),
                values=(0.0,),
            ),
        },
        {
            "legal_moves": (0,),
            "q_nyugyoku_target": SparseMoveValues(
                moves=(MOVE_LABEL_SIZE - 1,),
                values=(0.0,),
            ),
        },
    ],
    ids=["policy_normal", "policy_style", "q_normal_result", "q_nyugyoku"],
)
def test_training_sample_rejects_sparse_target_illegal_move(
    kwargs: dict[str, object],
) -> None:
    sample = _make_sample(**cast(Any, kwargs))
    _assert_validation_raises(sample, "contains illegal moves")


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "policy_normal_target": SparseMoveDistribution(
                moves=(0, 0),
                probs=(0.5, 0.5),
            ),
        },
        {
            "policy_style_target": SparseMoveDistribution(
                moves=(0, 0),
                probs=(0.5, 0.5),
            ),
        },
        {
            "q_normal_result_target": SparseMoveValues(
                moves=(0, 0),
                values=(1.0, 1.0),
            ),
        },
        {
            "q_nyugyoku_target": SparseMoveValues(
                moves=(0, 0),
                values=(1.0, 1.0),
            ),
        },
    ],
    ids=["policy_normal", "policy_style", "q_normal_result", "q_nyugyoku"],
)
def test_training_sample_rejects_sparse_target_duplicate_move(
    kwargs: dict[str, object],
) -> None:
    sample = _make_sample(**cast(Any, kwargs))
    _assert_validation_raises(sample, "must not contain duplicates")


@pytest.mark.parametrize(
    "sample",
    [
        _make_sample(policy_normal_target=SparseMoveDistribution(moves=(), probs=())),
        _make_sample(policy_style_target=SparseMoveDistribution(moves=(), probs=())),
        _make_sample(q_normal_result_target=SparseMoveValues(moves=(), values=())),
        _make_sample(q_nyugyoku_target=SparseMoveValues(moves=(), values=())),
    ],
)
def test_training_sample_rejects_empty_sparse_target(sample: TrainingSample) -> None:
    _assert_validation_raises(sample, "must not both be empty")


@pytest.mark.parametrize(
    ("probs", "match"),
    [
        ((float("nan"),), "must be finite"),
        ((float("inf"),), "must be finite"),
        ((-0.1,), "must be non-negative"),
        ((1.1,), "must not exceed 1.0"),
        ((0.6, 0.5), "must sum to 1.0"),
    ],
)
def test_training_sample_rejects_invalid_policy_probs(
    probs: tuple[float, ...],
    match: str,
) -> None:
    moves = tuple(range(len(probs)))
    sample = _make_sample(
        legal_moves=moves,
        policy_normal_target=SparseMoveDistribution(moves=moves, probs=probs),
    )

    _assert_validation_raises(sample, match)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ((float("nan"),), "must be finite"),
        ((float("inf"),), "must be finite"),
        ((-1.1,), r"must be in \[-1.0, 1.0\]"),
        ((1.1,), r"must be in \[-1.0, 1.0\]"),
    ],
)
def test_training_sample_rejects_invalid_q_values(
    values: tuple[float, ...],
    match: str,
) -> None:
    sample = _make_sample(
        q_normal_result_target=SparseMoveValues(moves=(0,), values=values),
    )

    _assert_validation_raises(sample, match)


def test_training_sample_rejects_invalid_outcome_cause_target() -> None:
    sample = _make_sample(outcome_cause_target=5)

    _assert_validation_raises(sample, "outcome_cause_target must be in")


@pytest.mark.parametrize(
    ("moves_left_target", "match"),
    [
        (float("nan"), "must be finite"),
        (float("inf"), "must be finite"),
        (-0.1, "must be non-negative"),
    ],
)
def test_training_sample_rejects_invalid_moves_left_target(
    moves_left_target: float,
    match: str,
) -> None:
    sample = _make_sample(moves_left_target=moves_left_target)

    _assert_validation_raises(sample, match)


@pytest.mark.parametrize(
    ("sample_weight", "match"),
    [
        (float("nan"), "sample_weight must be finite"),
        (float("inf"), "sample_weight must be finite"),
        (-0.1, "sample_weight must be non-negative"),
    ],
)
def test_training_sample_rejects_invalid_sample_weight(
    sample_weight: float,
    match: str,
) -> None:
    sample = _make_sample(sample_weight=sample_weight)

    _assert_validation_raises(sample, match)


@pytest.mark.parametrize(
    ("feature_version", "move_label_version", "match"),
    [
        ("", MOVE_LABEL_VERSION, "feature_version must not be empty"),
        (FEATURE_VERSION, "", "move_label_version must not be empty"),
        ("feature_v0", MOVE_LABEL_VERSION, "feature_version mismatch"),
        (FEATURE_VERSION, "move_label_v0", "move_label_version mismatch"),
    ],
)
def test_training_sample_rejects_invalid_version_fields(
    feature_version: str,
    move_label_version: str,
    match: str,
) -> None:
    sample = _make_sample(
        feature_version=feature_version,
        move_label_version=move_label_version,
    )

    _assert_validation_raises(sample, match)


@pytest.mark.parametrize(
    ("loss_weights", "match"),
    [
        (
            TargetLossWeights(policy_normal=float("nan")),
            "loss_weights.policy_normal must be finite",
        ),
        (
            TargetLossWeights(policy_style=float("inf")),
            "loss_weights.policy_style must be finite",
        ),
        (
            TargetLossWeights(q_normal_result=-0.1),
            "loss_weights.q_normal_result must be non-negative",
        ),
        (
            TargetLossWeights(q_nyugyoku=-1.0),
            "loss_weights.q_nyugyoku must be non-negative",
        ),
        (
            TargetLossWeights(outcome=-0.5),
            "loss_weights.outcome must be non-negative",
        ),
        (
            TargetLossWeights(moves_left=-0.01),
            "loss_weights.moves_left must be non-negative",
        ),
    ],
)
def test_training_sample_rejects_invalid_loss_weights(
    loss_weights: TargetLossWeights,
    match: str,
) -> None:
    sample = _make_sample(loss_weights=loss_weights)

    _assert_validation_raises(sample, match)
