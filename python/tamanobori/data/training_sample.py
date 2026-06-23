from __future__ import annotations

import math
from dataclasses import dataclass, fields

from tamanobori.versions import (
    FEATURE_VERSION,
    MOVE_LABEL_VERSION,
    OUTCOME_CAUSE_ORDER,
)

_POLICY_PROB_SUM_TOLERANCE = 1e-6
_Q_VALUE_MIN = -1.0
_Q_VALUE_MAX = 1.0


@dataclass(frozen=True)
class SparseMoveDistribution:
    moves: tuple[int, ...]
    probs: tuple[float, ...]


@dataclass(frozen=True)
class SparseMoveValues:
    moves: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class TargetLossWeights:
    policy_normal: float = 1.0
    policy_style: float = 1.0
    q_normal_result: float = 1.0
    q_nyugyoku: float = 1.0
    outcome: float = 1.0
    moves_left: float = 1.0


@dataclass(frozen=True)
class TrainingSample:
    sample_id: str

    features_ref: str | None
    sfen: str
    side_to_move: int
    legal_moves: tuple[int, ...]

    policy_normal_target: SparseMoveDistribution | None
    policy_style_target: SparseMoveDistribution | None

    q_normal_result_target: SparseMoveValues | None
    q_nyugyoku_target: SparseMoveValues | None

    outcome_cause_target: int | None
    moves_left_target: float | None

    sample_weight: float
    loss_weights: TargetLossWeights

    source: str
    source_game_id: str | None
    source_step_index: int | None
    source_ply: int | None
    absolute_ply: int | None
    terminal_ply: int | None
    model_version: str | None
    feature_version: str
    move_label_version: str
    search_config_id: str | None
    mode_id: str | None
    target_policy_head: str | None
    start_position_source: str | None
    tags: tuple[str, ...]

    def validate(self, move_label_size: int) -> None:
        legal_move_set = _validate_legal_moves(
            self.legal_moves,
            move_label_size=move_label_size,
        )
        _validate_side_to_move(self.side_to_move)
        _validate_sparse_move_distribution(
            self.policy_normal_target,
            legal_moves=legal_move_set,
            field_name="policy_normal_target",
        )
        _validate_sparse_move_distribution(
            self.policy_style_target,
            legal_moves=legal_move_set,
            field_name="policy_style_target",
        )
        _validate_sparse_move_values(
            self.q_normal_result_target,
            legal_moves=legal_move_set,
            field_name="q_normal_result_target",
        )
        _validate_sparse_move_values(
            self.q_nyugyoku_target,
            legal_moves=legal_move_set,
            field_name="q_nyugyoku_target",
        )
        _validate_outcome_cause_target(self.outcome_cause_target)
        _validate_moves_left_target(self.moves_left_target)
        _validate_sample_weight(self.sample_weight)
        _validate_loss_weights(self.loss_weights)
        _validate_feature_version(self.feature_version)
        _validate_move_label_version(self.move_label_version)


def _validate_legal_moves(
    legal_moves: tuple[int, ...],
    *,
    move_label_size: int,
) -> frozenset[int]:
    if not legal_moves:
        msg = "legal_moves must not be empty"
        raise ValueError(msg)

    out_of_range = [move for move in legal_moves if move < 0 or move >= move_label_size]
    if out_of_range:
        msg = f"legal_moves out of range: {out_of_range}"
        raise ValueError(msg)

    if len(legal_moves) != len(set(legal_moves)):
        msg = "legal_moves must not contain duplicates"
        raise ValueError(msg)

    return frozenset(legal_moves)


def _validate_side_to_move(side_to_move: int) -> None:
    if side_to_move not in (0, 1):
        msg = f"side_to_move must be 0 or 1, got {side_to_move}"
        raise ValueError(msg)


def _validate_no_duplicate_moves(moves: tuple[int, ...], *, field_name: str) -> None:
    if len(moves) != len(set(moves)):
        msg = f"{field_name}.moves must not contain duplicates"
        raise ValueError(msg)


def _validate_non_empty_sparse_pair(
    moves: tuple[int, ...],
    paired_values: tuple[float, ...],
    *,
    field_name: str,
    paired_field_name: str,
) -> None:
    if not moves and not paired_values:
        msg = f"{field_name} moves and {paired_field_name} must not both be empty"
        raise ValueError(msg)


def _validate_sparse_move_distribution(
    distribution: SparseMoveDistribution | None,
    *,
    legal_moves: frozenset[int],
    field_name: str,
) -> None:
    if distribution is None:
        return

    _validate_non_empty_sparse_pair(
        distribution.moves,
        distribution.probs,
        field_name=field_name,
        paired_field_name="probs",
    )

    if len(distribution.moves) != len(distribution.probs):
        msg = (
            f"{field_name} moves and probs length mismatch: "
            f"{len(distribution.moves)} != {len(distribution.probs)}"
        )
        raise ValueError(msg)

    _validate_no_duplicate_moves(distribution.moves, field_name=field_name)

    illegal_moves = [move for move in distribution.moves if move not in legal_moves]
    if illegal_moves:
        msg = f"{field_name} contains illegal moves: {illegal_moves}"
        raise ValueError(msg)

    for index, prob in enumerate(distribution.probs):
        if not math.isfinite(prob):
            msg = f"{field_name}.probs[{index}] must be finite, got {prob}"
            raise ValueError(msg)
        if prob < 0.0:
            msg = f"{field_name}.probs[{index}] must be non-negative, got {prob}"
            raise ValueError(msg)
        if prob > 1.0 + _POLICY_PROB_SUM_TOLERANCE:
            msg = f"{field_name}.probs[{index}] must not exceed 1.0, got {prob}"
            raise ValueError(msg)

    prob_sum = sum(distribution.probs)
    if abs(prob_sum - 1.0) > _POLICY_PROB_SUM_TOLERANCE:
        msg = f"{field_name} probs must sum to 1.0, got {prob_sum}"
        raise ValueError(msg)


def _validate_sparse_move_values(
    values: SparseMoveValues | None,
    *,
    legal_moves: frozenset[int],
    field_name: str,
) -> None:
    if values is None:
        return

    _validate_non_empty_sparse_pair(
        values.moves,
        values.values,
        field_name=field_name,
        paired_field_name="values",
    )

    if len(values.moves) != len(values.values):
        msg = (
            f"{field_name} moves and values length mismatch: "
            f"{len(values.moves)} != {len(values.values)}"
        )
        raise ValueError(msg)

    _validate_no_duplicate_moves(values.moves, field_name=field_name)

    illegal_moves = [move for move in values.moves if move not in legal_moves]
    if illegal_moves:
        msg = f"{field_name} contains illegal moves: {illegal_moves}"
        raise ValueError(msg)

    for index, value in enumerate(values.values):
        if not math.isfinite(value):
            msg = f"{field_name}.values[{index}] must be finite, got {value}"
            raise ValueError(msg)
        if value < _Q_VALUE_MIN or value > _Q_VALUE_MAX:
            msg = (
                f"{field_name}.values[{index}] must be in "
                f"[{_Q_VALUE_MIN}, {_Q_VALUE_MAX}], got {value}"
            )
            raise ValueError(msg)


def _validate_outcome_cause_target(outcome_cause_target: int | None) -> None:
    if outcome_cause_target is None:
        return

    max_class = len(OUTCOME_CAUSE_ORDER) - 1
    if outcome_cause_target < 0 or outcome_cause_target > max_class:
        msg = (
            "outcome_cause_target must be in "
            f"[0, {max_class}], got {outcome_cause_target}"
        )
        raise ValueError(msg)


def _validate_moves_left_target(moves_left_target: float | None) -> None:
    if moves_left_target is None:
        return

    if not math.isfinite(moves_left_target):
        msg = f"moves_left_target must be finite, got {moves_left_target}"
        raise ValueError(msg)
    if moves_left_target < 0.0:
        msg = f"moves_left_target must be non-negative, got {moves_left_target}"
        raise ValueError(msg)


def _validate_sample_weight(sample_weight: float) -> None:
    if not math.isfinite(sample_weight):
        msg = f"sample_weight must be finite, got {sample_weight}"
        raise ValueError(msg)
    if sample_weight < 0.0:
        msg = f"sample_weight must be non-negative, got {sample_weight}"
        raise ValueError(msg)


def _validate_loss_weights(loss_weights: TargetLossWeights) -> None:
    for field in fields(loss_weights):
        value = getattr(loss_weights, field.name)
        if not math.isfinite(value):
            msg = f"loss_weights.{field.name} must be finite, got {value}"
            raise ValueError(msg)
        if value < 0.0:
            msg = f"loss_weights.{field.name} must be non-negative, got {value}"
            raise ValueError(msg)


def _validate_non_empty_version_string(field_name: str, value: str) -> None:
    if not value:
        msg = f"{field_name} must not be empty"
        raise ValueError(msg)


def _validate_feature_version(feature_version: str) -> None:
    _validate_non_empty_version_string("feature_version", feature_version)
    if feature_version != FEATURE_VERSION:
        msg = (
            "feature_version mismatch: "
            f"expected {FEATURE_VERSION!r}, got {feature_version!r}"
        )
        raise ValueError(msg)


def _validate_move_label_version(move_label_version: str) -> None:
    _validate_non_empty_version_string("move_label_version", move_label_version)
    if move_label_version != MOVE_LABEL_VERSION:
        msg = (
            "move_label_version mismatch: "
            f"expected {MOVE_LABEL_VERSION!r}, got {move_label_version!r}"
        )
        raise ValueError(msg)
