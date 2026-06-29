from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal

import torch
import torch.nn.functional as F

from tamanobori.data import TrainingSample
from tamanobori.network.output import NetworkOutput, NetworkOutputShape
from tamanobori.training.batch import (
    BatchTargetFields,
    SparseBatchDistribution,
    SparseBatchValues,
    TrainingBatch,
    build_batch_targets_from_samples,
)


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
    batch: TrainingBatch | Sequence[TrainingSample],
    config: TrainingLossConfig | None = None,
) -> TrainingLossBreakdown:
    if config is None:
        config = _DEFAULT_TRAINING_LOSS_CONFIG

    config.validate()

    if isinstance(batch, TrainingBatch):
        samples = batch.samples
        targets = _targets_from_training_batch(batch)
    else:
        samples = tuple(batch)
        if not samples:
            msg = "samples must not be empty"
            raise ValueError(msg)
        device = output.policy_normal_logits.device
        targets = build_batch_targets_from_samples(samples, device=device)

    return _compute_training_loss_from_targets(output, samples, targets, config)


def _targets_from_training_batch(batch: TrainingBatch) -> BatchTargetFields:
    return BatchTargetFields(
        legal_move_mask=batch.legal_move_mask,
        policy_normal_target=batch.policy_normal_target,
        policy_style_target=batch.policy_style_target,
        q_normal_result_target=batch.q_normal_result_target,
        q_nyugyoku_target=batch.q_nyugyoku_target,
        outcome_cause_target=batch.outcome_cause_target,
        moves_left_target=batch.moves_left_target,
        sample_weights=batch.sample_weights,
        target_loss_weights=batch.target_loss_weights,
        target_masks=batch.target_masks,
    )


def _compute_training_loss_from_targets(
    output: NetworkOutput,
    samples: Sequence[TrainingSample],
    targets: BatchTargetFields,
    config: TrainingLossConfig,
) -> TrainingLossBreakdown:
    _validate_batch(output, samples)

    policy_normal = _compute_policy_head_loss(
        output.policy_normal_logits,
        targets.legal_move_mask,
        targets.policy_normal_target,
        targets.target_masks.policy_normal,
        targets.target_loss_weights.policy_normal,
        config_weight=config.policy_normal,
    )
    policy_style = _compute_policy_head_loss(
        output.policy_style_logits,
        targets.legal_move_mask,
        targets.policy_style_target,
        targets.target_masks.policy_style,
        targets.target_loss_weights.policy_style,
        config_weight=config.policy_style,
    )
    q_normal_result = _compute_q_head_loss(
        output.q_normal_result_raw,
        targets.q_normal_result_target,
        targets.target_masks.q_normal_result,
        targets.target_loss_weights.q_normal_result,
        config_weight=config.q_normal_result,
    )
    q_nyugyoku = _compute_q_head_loss(
        output.q_nyugyoku_raw,
        targets.q_nyugyoku_target,
        targets.target_masks.q_nyugyoku,
        targets.target_loss_weights.q_nyugyoku,
        config_weight=config.q_nyugyoku,
    )
    outcome = _compute_outcome_head_loss(
        output.outcome_cause_logits,
        targets.outcome_cause_target,
        targets.target_masks.outcome,
        targets.target_loss_weights.outcome,
        config_weight=config.outcome,
    )
    moves_left = _compute_moves_left_head_loss(
        output.moves_left_pred,
        targets.moves_left_target,
        targets.target_masks.moves_left,
        targets.target_loss_weights.moves_left,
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


def _weighted_mean_per_sample_losses(
    per_sample_losses: torch.Tensor,
    target_mask: torch.Tensor,
    per_sample_weights: torch.Tensor,
) -> torch.Tensor | None:
    valid_mask = target_mask & (per_sample_weights > 0.0)
    if not valid_mask.any():
        return None

    valid_weights = per_sample_weights * valid_mask.to(per_sample_weights.dtype)
    total_weight = valid_weights.sum()
    if total_weight <= 0.0:
        return None

    return (per_sample_losses * valid_weights).sum() / total_weight


def _aggregate_sparse_entry_losses(
    sample_indices: torch.Tensor,
    entry_losses: torch.Tensor,
    *,
    batch_size: int,
    reduce: Literal["sum", "mean"],
) -> torch.Tensor:
    if reduce == "sum":
        per_sample_losses = torch.zeros(
            batch_size,
            device=entry_losses.device,
            dtype=entry_losses.dtype,
        )
        per_sample_losses.scatter_add_(0, sample_indices, entry_losses)
        return per_sample_losses

    per_sample_sums = torch.zeros(
        batch_size,
        device=entry_losses.device,
        dtype=entry_losses.dtype,
    )
    per_sample_counts = torch.zeros(
        batch_size,
        device=entry_losses.device,
        dtype=entry_losses.dtype,
    )
    ones = torch.ones_like(entry_losses)
    per_sample_sums.scatter_add_(0, sample_indices, entry_losses)
    per_sample_counts.scatter_add_(0, sample_indices, ones)
    return per_sample_sums / per_sample_counts.clamp_min(1.0)


def _compute_policy_head_loss(
    logits: torch.Tensor,
    legal_move_mask: torch.Tensor,
    target: SparseBatchDistribution | None,
    target_mask: torch.Tensor,
    per_sample_weights: torch.Tensor,
    *,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0 or target is None:
        return None

    batch_size = logits.shape[0]
    masked_logits = logits.masked_fill(~legal_move_mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    gathered_log_probs = log_probs[target.sample_indices, target.moves]
    entry_losses = -(target.probs * gathered_log_probs)
    per_sample_losses = _aggregate_sparse_entry_losses(
        target.sample_indices,
        entry_losses,
        batch_size=batch_size,
        reduce="sum",
    )
    return _weighted_mean_per_sample_losses(
        per_sample_losses,
        target_mask,
        per_sample_weights,
    )


def _compute_q_head_loss(
    q_raw: torch.Tensor,
    target: SparseBatchValues | None,
    target_mask: torch.Tensor,
    per_sample_weights: torch.Tensor,
    *,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0 or target is None:
        return None

    batch_size = q_raw.shape[0]
    q_pred = torch.tanh(q_raw[target.sample_indices, target.moves])
    entry_losses = F.smooth_l1_loss(q_pred, target.values, reduction="none")
    per_sample_losses = _aggregate_sparse_entry_losses(
        target.sample_indices,
        entry_losses,
        batch_size=batch_size,
        reduce="mean",
    )
    return _weighted_mean_per_sample_losses(
        per_sample_losses,
        target_mask,
        per_sample_weights,
    )


def _compute_outcome_head_loss(
    logits: torch.Tensor,
    outcome_target: torch.Tensor | None,
    target_mask: torch.Tensor,
    per_sample_weights: torch.Tensor,
    *,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0 or outcome_target is None:
        return None

    per_sample_losses = F.cross_entropy(logits, outcome_target, reduction="none")
    return _weighted_mean_per_sample_losses(
        per_sample_losses,
        target_mask,
        per_sample_weights,
    )


def _compute_moves_left_head_loss(
    predictions: torch.Tensor,
    moves_left_target: torch.Tensor | None,
    target_mask: torch.Tensor,
    per_sample_weights: torch.Tensor,
    *,
    config_weight: float,
) -> torch.Tensor | None:
    if config_weight == 0.0 or moves_left_target is None:
        return None

    pred = predictions.squeeze(-1)
    per_sample_losses = F.smooth_l1_loss(
        pred,
        moves_left_target,
        reduction="none",
    )
    return _weighted_mean_per_sample_losses(
        per_sample_losses,
        target_mask,
        per_sample_weights,
    )
