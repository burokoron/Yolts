from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.optim import Optimizer

from tamanobori.data import DatasetSampler, TrainingSample, TrainingSampleBatch
from tamanobori.training.batch import TrainingBatch
from tamanobori.training.batch_builder import (
    RustFeatureProvider,
    build_training_batch,
)
from tamanobori.training.checkpoint import LoadedTrainingCheckpoint
from tamanobori.training.loss import (
    TrainingLossBreakdown,
    TrainingLossConfig,
    compute_training_loss,
)
from tamanobori.versions import OUTCOME_CAUSE_ORDER

_DEFAULT_TRAINING_LOSS_CONFIG = TrainingLossConfig()


@dataclass(frozen=True)
class TrainingStepConfig:
    loss_config: TrainingLossConfig | None = None
    grad_clip_norm: float | None = 5.0

    def validate(self) -> None:
        if self.grad_clip_norm is None:
            return
        if not math.isfinite(self.grad_clip_norm):
            msg = f"grad_clip_norm must be finite, got {self.grad_clip_norm}"
            raise ValueError(msg)
        if self.grad_clip_norm <= 0.0:
            msg = f"grad_clip_norm must be positive, got {self.grad_clip_norm}"
            raise ValueError(msg)


_DEFAULT_TRAINING_STEP_CONFIG = TrainingStepConfig()

_MISSING_BATCH_COUNT_KEY = "missing"


@dataclass(frozen=True)
class TrainingStepMetrics:
    total: float
    policy_normal: float | None
    policy_style: float | None
    q_normal_result: float | None
    q_nyugyoku: float | None
    outcome: float | None
    moves_left: float | None


@dataclass(frozen=True)
class TrainingStepResult:
    metrics: TrainingStepMetrics
    # Logged even when grad_clip_norm is None (clipping skipped, norm still computed).
    grad_norm: float


@dataclass(frozen=True)
class TrainingEpochStepResult:
    epoch: int
    batch_index: int
    global_step: int
    num_samples: int
    source_counts: dict[str, int]
    mode_counts: dict[str, int]
    outcome_counts: dict[str, int]
    start_position_source_counts: dict[str, int]
    tag_counts: dict[str, int]
    result: TrainingStepResult


@dataclass(frozen=True)
class TrainingEpochResult:
    epoch: int
    initial_global_step: int
    next_global_step: int
    num_optimizer_steps: int
    num_samples: int
    steps: tuple[TrainingEpochStepResult, ...]


def train_one_batch(
    network: nn.Module,
    optimizer: Optimizer,
    batch: TrainingBatch,
    config: TrainingStepConfig | None = None,
) -> TrainingStepResult:
    """Run a single optimizer step on one encoded-feature batch.

    Runs structural ``batch.validate()``, feature/network device checks, and
    config/loss validation before forward/backward. Also requires finite
    ``loss.total`` and ``grad_norm`` after backward. On any validation failure,
    raises ``ValueError`` without running the optimizer step.
    """
    batch.validate()
    _validate_features_network_device(batch.features1, batch.features2, network)

    if config is None:
        config = _DEFAULT_TRAINING_STEP_CONFIG

    config.validate()

    loss_config = config.loss_config
    if loss_config is None:
        loss_config = _DEFAULT_TRAINING_LOSS_CONFIG
    loss_config.validate()

    network.train()
    optimizer.zero_grad(set_to_none=True)

    output = network(batch.features1, batch.features2)
    loss_breakdown = compute_training_loss(output, batch, loss_config)

    loss_value = float(loss_breakdown.total.detach().item())
    _require_finite_scalar(loss_value, name="loss.total")

    loss_breakdown.total.backward()

    if config.grad_clip_norm is None:
        clip_max_norm = float("inf")
    else:
        clip_max_norm = config.grad_clip_norm
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(network.parameters(), clip_max_norm)
    )
    _require_finite_scalar(grad_norm, name="grad_norm")

    optimizer.step()

    return TrainingStepResult(
        metrics=_breakdown_to_metrics(loss_breakdown),
        grad_norm=grad_norm,
    )


def train_one_sample_batch(
    network: nn.Module,
    optimizer: Optimizer,
    sample_batch: TrainingSampleBatch,
    feature_provider: RustFeatureProvider,
    config: TrainingStepConfig | None = None,
) -> TrainingStepResult:
    """Run a single optimizer step from one ``TrainingSampleBatch``.

    Builds a ``TrainingBatch`` via ``build_training_batch`` and delegates to
    ``train_one_batch``. Exceptions from feature encoding or batch validation
    propagate without running the optimizer step.
    """
    batch = build_training_batch(sample_batch, feature_provider)
    return train_one_batch(network, optimizer, batch, config=config)


def train_one_epoch(
    network: nn.Module,
    optimizer: Optimizer,
    sampler: DatasetSampler,
    feature_provider: RustFeatureProvider,
    *,
    epoch: int = 0,
    initial_global_step: int = 0,
    config: TrainingStepConfig | None = None,
) -> TrainingEpochResult:
    """Run optimizer steps for every batch yielded by ``sampler.iter_epoch``.

    Each batch is delegated to ``train_one_sample_batch``. ``epoch`` validation
    (for example ``epoch < 0``) is delegated to ``sampler.iter_epoch``.
    Exceptions from the sampler or from feature encoding, batch validation, or
    loss computation propagate without rolling back optimizer steps that already
    succeeded.
    """
    if initial_global_step < 0:
        msg = f"initial_global_step must be non-negative; got {initial_global_step}"
        raise ValueError(msg)

    steps: list[TrainingEpochStepResult] = []
    global_step = initial_global_step
    num_samples = 0

    for sample_batch in sampler.iter_epoch(epoch=epoch):
        result = train_one_sample_batch(
            network,
            optimizer,
            sample_batch,
            feature_provider,
            config=config,
        )
        num_batch_samples = len(sample_batch.samples)
        batch_summary = _summarize_sample_batch(sample_batch.samples)
        steps.append(
            TrainingEpochStepResult(
                epoch=epoch,
                batch_index=sample_batch.batch_index,
                global_step=global_step,
                num_samples=num_batch_samples,
                source_counts=batch_summary["source_counts"],
                mode_counts=batch_summary["mode_counts"],
                outcome_counts=batch_summary["outcome_counts"],
                start_position_source_counts=batch_summary[
                    "start_position_source_counts"
                ],
                tag_counts=batch_summary["tag_counts"],
                result=result,
            )
        )
        num_samples += num_batch_samples
        global_step += 1

    num_optimizer_steps = len(steps)
    return TrainingEpochResult(
        epoch=epoch,
        initial_global_step=initial_global_step,
        next_global_step=initial_global_step + num_optimizer_steps,
        num_optimizer_steps=num_optimizer_steps,
        num_samples=num_samples,
        steps=tuple(steps),
    )


def resume_training_epoch(
    loaded_checkpoint: LoadedTrainingCheckpoint,
    optimizer: Optimizer,
    sampler: DatasetSampler,
    feature_provider: RustFeatureProvider,
    *,
    epoch: int = 0,
    config: TrainingStepConfig | None = None,
) -> TrainingEpochResult:
    """Resume one epoch from a loaded training checkpoint.

    Restores ``optimizer`` state from the checkpoint and continues optimizer
    steps using ``loaded_checkpoint.metadata.optimizer_step`` as
    ``initial_global_step``. Network weights come from ``loaded_checkpoint.network``.
    Optimizer class and hyperparameters must be created by the caller for
    ``loaded_checkpoint.network.parameters()``; failures from
    ``optimizer.load_state_dict`` propagate unchanged. Version, shape, and
    config validation are not re-run here; ``optimizer_step`` is defensively
    re-validated for callers that construct ``LoadedTrainingCheckpoint`` directly.
    """
    network = loaded_checkpoint.network
    metadata = loaded_checkpoint.metadata
    if metadata.optimizer_step < 0:
        msg = "metadata.optimizer_step must be >= 0"
        raise ValueError(msg)
    _validate_optimizer_network_binding(network, optimizer)
    optimizer_step = metadata.optimizer_step

    optimizer.load_state_dict(loaded_checkpoint.optimizer_state_dict)

    return train_one_epoch(
        network,
        optimizer,
        sampler,
        feature_provider,
        epoch=epoch,
        initial_global_step=optimizer_step,
        config=config,
    )


def _collect_optimizer_parameters(optimizer: Optimizer) -> tuple[nn.Parameter, ...]:
    params: list[nn.Parameter] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            params.append(param)
    return tuple(params)


def _validate_optimizer_network_binding(
    network: nn.Module,
    optimizer: Optimizer,
) -> None:
    expected = tuple(network.parameters())
    actual = _collect_optimizer_parameters(optimizer)
    if len(actual) != len(expected) or any(
        actual_param is not expected_param
        for actual_param, expected_param in zip(actual, expected, strict=True)
    ):
        msg = "optimizer must be bound to loaded_checkpoint.network parameters"
        raise ValueError(msg)


def _tensor_to_float(tensor: torch.Tensor | None) -> float | None:
    if tensor is None:
        return None
    return float(tensor.detach().item())


def _validate_features_network_device(
    features1: torch.Tensor,
    features2: torch.Tensor,
    network: nn.Module,
) -> None:
    param = next(network.parameters(), None)
    if param is None:
        return

    network_device = param.device
    for name, features in (("features1", features1), ("features2", features2)):
        if features.device != network_device:
            msg = (
                f"{name} device must match network device: "
                f"{features.device} != {network_device}"
            )
            raise ValueError(msg)


def _require_finite_scalar(value: float, *, name: str) -> None:
    if not math.isfinite(value):
        msg = f"{name} must be finite, got {value}"
        raise ValueError(msg)


def _summarize_sample_batch(
    samples: tuple[TrainingSample, ...],
) -> dict[str, dict[str, int]]:
    source_counts = Counter(sample.source for sample in samples)
    mode_counts = Counter(
        _optional_batch_count_key(sample.mode_id, field_name="mode_id")
        for sample in samples
    )
    outcome_counts = Counter(
        _outcome_batch_count_key(sample.outcome_cause_target) for sample in samples
    )
    start_position_source_counts = Counter(
        _optional_batch_count_key(
            sample.start_position_source,
            field_name="start_position_source",
        )
        for sample in samples
    )
    tag_counts: Counter[str] = Counter()
    for sample in samples:
        tag_counts.update(sample.tags)
    return {
        "source_counts": dict(source_counts),
        "mode_counts": dict(mode_counts),
        "outcome_counts": dict(outcome_counts),
        "start_position_source_counts": dict(start_position_source_counts),
        "tag_counts": dict(tag_counts),
    }


def _optional_batch_count_key(value: str | None, *, field_name: str) -> str:
    if value is None:
        return _MISSING_BATCH_COUNT_KEY
    if value == _MISSING_BATCH_COUNT_KEY:
        msg = (
            f"{field_name} must not be the reserved aggregation key "
            f"{_MISSING_BATCH_COUNT_KEY!r}"
        )
        raise ValueError(msg)
    return value


def _outcome_batch_count_key(outcome_cause_target: int | None) -> str:
    if outcome_cause_target is None:
        return _MISSING_BATCH_COUNT_KEY

    max_class = len(OUTCOME_CAUSE_ORDER) - 1
    if outcome_cause_target < 0 or outcome_cause_target > max_class:
        msg = (
            "outcome_cause_target must be in "
            f"[0, {max_class}], got {outcome_cause_target}"
        )
        raise ValueError(msg)
    return OUTCOME_CAUSE_ORDER[outcome_cause_target]


def _breakdown_to_metrics(breakdown: TrainingLossBreakdown) -> TrainingStepMetrics:
    return TrainingStepMetrics(
        total=float(breakdown.total.detach().item()),
        policy_normal=_tensor_to_float(breakdown.policy_normal),
        policy_style=_tensor_to_float(breakdown.policy_style),
        q_normal_result=_tensor_to_float(breakdown.q_normal_result),
        q_nyugyoku=_tensor_to_float(breakdown.q_nyugyoku),
        outcome=_tensor_to_float(breakdown.outcome),
        moves_left=_tensor_to_float(breakdown.moves_left),
    )
