from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import TypeVar

import torch
import torch.nn.functional as F

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.network.output import NetworkOutput, NetworkOutputShape

T = TypeVar("T")

LossWeightGetter = Callable[[TargetLossWeights], float]

_POLICY_NORMAL_LOSS_WEIGHT_GETTER = operator.attrgetter("policy_normal")
_POLICY_STYLE_LOSS_WEIGHT_GETTER = operator.attrgetter("policy_style")
_Q_NORMAL_RESULT_LOSS_WEIGHT_GETTER = operator.attrgetter("q_normal_result")
_Q_NYUGYOKU_LOSS_WEIGHT_GETTER = operator.attrgetter("q_nyugyoku")
_OUTCOME_LOSS_WEIGHT_GETTER = operator.attrgetter("outcome")
_MOVES_LEFT_LOSS_WEIGHT_GETTER = operator.attrgetter("moves_left")


@dataclass(frozen=True)
class TrainingLossConfig:
    policy_normal: float = 1.0
    policy_style: float = 0.2
    q_normal_result: float = 1.0
    q_nyugyoku: float = 0.3
    outcome: float = 1.0
    moves_left: float = 0.1

    def validate(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value):
                msg = f"{field.name} must be finite, got {value}"
                raise ValueError(msg)
            if value < 0.0:
                msg = f"{field.name} must be non-negative, got {value}"
                raise ValueError(msg)


_DEFAULT_TRAINING_LOSS_CONFIG = TrainingLossConfig()


@dataclass(frozen=True)
class TrainingLossBreakdown:
    total: torch.Tensor
    policy_normal: torch.Tensor | None
    policy_style: torch.Tensor | None
    q_normal_result: torch.Tensor | None
    q_nyugyoku: torch.Tensor | None
    outcome: torch.Tensor | None
    moves_left: torch.Tensor | None


def compute_training_loss(
    output: NetworkOutput,
    samples: Sequence[TrainingSample],
    config: TrainingLossConfig | None = None,
) -> TrainingLossBreakdown:
    if config is None:
        config = _DEFAULT_TRAINING_LOSS_CONFIG

    config.validate()
    _validate_batch(output, samples)

    policy_normal = _compute_policy_head_loss(
        output.policy_normal_logits,
        samples,
        target_getter=lambda sample: sample.policy_normal_target,
        loss_weight_getter=_POLICY_NORMAL_LOSS_WEIGHT_GETTER,
        config_weight=config.policy_normal,
    )
    policy_style = _compute_policy_head_loss(
        output.policy_style_logits,
        samples,
        target_getter=lambda sample: sample.policy_style_target,
        loss_weight_getter=_POLICY_STYLE_LOSS_WEIGHT_GETTER,
        config_weight=config.policy_style,
    )
    q_normal_result = _compute_q_head_loss(
        output.q_normal_result_raw,
        samples,
        target_getter=lambda sample: sample.q_normal_result_target,
        loss_weight_getter=_Q_NORMAL_RESULT_LOSS_WEIGHT_GETTER,
        config_weight=config.q_normal_result,
    )
    q_nyugyoku = _compute_q_head_loss(
        output.q_nyugyoku_raw,
        samples,
        target_getter=lambda sample: sample.q_nyugyoku_target,
        loss_weight_getter=_Q_NYUGYOKU_LOSS_WEIGHT_GETTER,
        config_weight=config.q_nyugyoku,
    )
    outcome = _compute_outcome_head_loss(
        output.outcome_cause_logits,
        samples,
        loss_weight_getter=_OUTCOME_LOSS_WEIGHT_GETTER,
        config_weight=config.outcome,
    )
    moves_left = _compute_moves_left_head_loss(
        output.moves_left_pred,
        samples,
        loss_weight_getter=_MOVES_LEFT_LOSS_WEIGHT_GETTER,
        config_weight=config.moves_left,
    )

    total_terms: list[torch.Tensor] = []
    for head_weight, head_loss in (
        (config.policy_normal, policy_normal),
        (config.policy_style, policy_style),
        (config.q_normal_result, q_normal_result),
        (config.q_nyugyoku, q_nyugyoku),
        (config.outcome, outcome),
        (config.moves_left, moves_left),
    ):
        if head_loss is None or head_weight == 0.0:
            continue
        total_terms.append(head_weight * head_loss)

    if not total_terms:
        msg = "no training loss terms: all targets are missing or weights are zero"
        raise ValueError(msg)

    total = torch.stack(total_terms).sum()

    return TrainingLossBreakdown(
        total=total,
        policy_normal=policy_normal,
        policy_style=policy_style,
        q_normal_result=q_normal_result,
        q_nyugyoku=q_nyugyoku,
        outcome=outcome,
        moves_left=moves_left,
    )


def _validate_batch(output: NetworkOutput, samples: Sequence[TrainingSample]) -> None:
    batch_size = len(samples)
    if batch_size == 0:
        msg = "samples must not be empty"
        raise ValueError(msg)

    expected = NetworkOutputShape.for_batch(batch_size)
    shape_checks = (
        (
            output.policy_normal_logits.shape,
            expected.policy_normal,
            "policy_normal_logits",
        ),
        (
            output.policy_style_logits.shape,
            expected.policy_style,
            "policy_style_logits",
        ),
        (
            output.q_normal_result_raw.shape,
            expected.q_normal_result,
            "q_normal_result_raw",
        ),
        (output.q_nyugyoku_raw.shape, expected.q_nyugyoku, "q_nyugyoku_raw"),
        (
            output.outcome_cause_logits.shape,
            expected.outcome_cause,
            "outcome_cause_logits",
        ),
        (output.moves_left_pred.shape, expected.moves_left, "moves_left_pred"),
    )
    for actual, expected_shape, field_name in shape_checks:
        if actual != expected_shape:
            msg = (
                f"{field_name} shape mismatch: expected {expected_shape}, got {actual}"
            )
            raise ValueError(msg)


def _sample_loss_weight(
    sample: TrainingSample,
    loss_weight_getter: LossWeightGetter,
) -> float:
    return sample.sample_weight * loss_weight_getter(sample.loss_weights)


def _sample_head_term(
    sample: TrainingSample,
    target: T | None,
    loss_weight_getter: LossWeightGetter,
) -> tuple[T, float] | None:
    if target is None:
        return None

    weight = _sample_loss_weight(sample, loss_weight_getter)
    if weight <= 0.0:
        return None

    return target, weight


def _weighted_mean_loss(
    terms: list[tuple[torch.Tensor, float]],
) -> torch.Tensor | None:
    if not terms:
        return None

    total_weight = sum(weight for _, weight in terms)
    if total_weight <= 0.0:
        return None

    weighted_sum = terms[0][0] * terms[0][1]
    for loss, weight in terms[1:]:
        weighted_sum = weighted_sum + loss * weight
    return weighted_sum / total_weight


def _mask_illegal_logits(
    logits: torch.Tensor,
    legal_moves: tuple[int, ...],
) -> torch.Tensor:
    legal_mask = torch.zeros_like(logits, dtype=torch.bool)
    legal_mask[list(legal_moves)] = True
    return logits.masked_fill(~legal_mask, float("-inf"))


def _policy_ce_loss_sample(
    logits: torch.Tensor,
    legal_moves: tuple[int, ...],
    target: SparseMoveDistribution,
) -> torch.Tensor:
    masked_logits = _mask_illegal_logits(logits, legal_moves)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    moves = torch.tensor(list(target.moves), device=logits.device, dtype=torch.long)
    probs = logits.new_tensor(target.probs)
    return -(probs * log_probs[moves]).sum()


def _compute_policy_head_loss(
    logits: torch.Tensor,
    samples: Sequence[TrainingSample],
    *,
    target_getter,
    loss_weight_getter: LossWeightGetter,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0:
        return None

    terms: list[tuple[torch.Tensor, float]] = []
    for index, sample in enumerate(samples):
        term = _sample_head_term(sample, target_getter(sample), loss_weight_getter)
        if term is None:
            continue

        target, weight = term
        loss = _policy_ce_loss_sample(logits[index], sample.legal_moves, target)
        terms.append((loss, weight))

    return _weighted_mean_loss(terms)


def _q_loss_sample(
    q_raw: torch.Tensor,
    target: SparseMoveValues,
) -> torch.Tensor:
    moves = torch.tensor(list(target.moves), device=q_raw.device, dtype=torch.long)
    q_pred = torch.tanh(q_raw[moves])
    q_target = q_raw.new_tensor(target.values)
    return F.smooth_l1_loss(q_pred, q_target)


def _compute_q_head_loss(
    q_raw: torch.Tensor,
    samples: Sequence[TrainingSample],
    *,
    target_getter,
    loss_weight_getter: LossWeightGetter,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0:
        return None

    terms: list[tuple[torch.Tensor, float]] = []
    for index, sample in enumerate(samples):
        term = _sample_head_term(sample, target_getter(sample), loss_weight_getter)
        if term is None:
            continue

        target, weight = term
        loss = _q_loss_sample(q_raw[index], target)
        terms.append((loss, weight))

    return _weighted_mean_loss(terms)


def _compute_outcome_head_loss(
    logits: torch.Tensor,
    samples: Sequence[TrainingSample],
    *,
    loss_weight_getter: LossWeightGetter,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0:
        return None

    terms: list[tuple[torch.Tensor, float]] = []
    for index, sample in enumerate(samples):
        term = _sample_head_term(
            sample,
            sample.outcome_cause_target,
            loss_weight_getter,
        )
        if term is None:
            continue

        outcome_target, weight = term
        target = logits.new_tensor(outcome_target, dtype=torch.long)
        loss = F.cross_entropy(logits[index].unsqueeze(0), target.unsqueeze(0))
        terms.append((loss, weight))

    return _weighted_mean_loss(terms)


def _compute_moves_left_head_loss(
    predictions: torch.Tensor,
    samples: Sequence[TrainingSample],
    *,
    loss_weight_getter: LossWeightGetter,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0:
        return None

    terms: list[tuple[torch.Tensor, float]] = []
    for index, sample in enumerate(samples):
        term = _sample_head_term(
            sample,
            sample.moves_left_target,
            loss_weight_getter,
        )
        if term is None:
            continue

        moves_left_target, weight = term
        pred = predictions[index].squeeze(-1)
        target = pred.new_tensor(moves_left_target)
        loss = F.smooth_l1_loss(pred, target)
        terms.append((loss, weight))

    return _weighted_mean_loss(terms)
