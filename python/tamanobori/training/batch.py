from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

import torch

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
)
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
)


@dataclass(frozen=True)
class SparseBatchDistribution:
    sample_indices: torch.Tensor
    moves: torch.Tensor
    probs: torch.Tensor


@dataclass(frozen=True)
class SparseBatchValues:
    sample_indices: torch.Tensor
    moves: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True)
class TargetMasks:
    policy_normal: torch.Tensor
    policy_style: torch.Tensor
    q_normal_result: torch.Tensor
    q_nyugyoku: torch.Tensor
    outcome: torch.Tensor
    moves_left: torch.Tensor


@dataclass(frozen=True)
class TargetLossWeightsBatch:
    policy_normal: torch.Tensor
    policy_style: torch.Tensor
    q_normal_result: torch.Tensor
    q_nyugyoku: torch.Tensor
    outcome: torch.Tensor
    moves_left: torch.Tensor


@dataclass(frozen=True)
class TrainingBatch:
    features1: torch.Tensor
    features2: torch.Tensor
    samples: tuple[TrainingSample, ...]
    legal_move_mask: torch.Tensor
    policy_normal_target: SparseBatchDistribution | None
    policy_style_target: SparseBatchDistribution | None
    q_normal_result_target: SparseBatchValues | None
    q_nyugyoku_target: SparseBatchValues | None
    outcome_cause_target: torch.Tensor | None
    moves_left_target: torch.Tensor | None
    sample_weights: torch.Tensor
    target_loss_weights: TargetLossWeightsBatch
    target_masks: TargetMasks

    def validate(self) -> None:
        if not self.samples:
            msg = "samples must not be empty"
            raise ValueError(msg)

        batch_size = len(self.samples)
        _validate_encoded_features_structure(
            self.features1,
            name="features1",
            expected_channels=FEATURES1_NUM,
            batch_size=batch_size,
        )
        _validate_encoded_features_structure(
            self.features2,
            name="features2",
            expected_channels=FEATURES2_NUM,
            batch_size=batch_size,
        )

        if self.features1.device != self.features2.device:
            msg = (
                "features1 and features2 devices must match: "
                f"{self.features1.device} != {self.features2.device}"
            )
            raise ValueError(msg)

        device = self.features1.device
        _validate_batch_tensor_device(
            self.legal_move_mask, device=device, name="legal_move_mask"
        )
        _validate_legal_move_mask_structure(
            self.legal_move_mask,
            batch_size=batch_size,
        )
        _validate_batch_tensor_device(
            self.sample_weights, device=device, name="sample_weights"
        )
        _validate_sample_weights_structure(
            self.sample_weights,
            batch_size=batch_size,
        )
        _validate_target_loss_weights_batch_structure(
            self.target_loss_weights,
            batch_size=batch_size,
            device=device,
        )
        _validate_target_masks(self.target_masks, batch_size=batch_size, device=device)

        _validate_sparse_batch_distribution_structure(
            self.policy_normal_target,
            device=device,
            field_name="policy_normal_target",
        )
        _validate_sparse_batch_distribution_structure(
            self.policy_style_target,
            device=device,
            field_name="policy_style_target",
        )
        _validate_sparse_batch_values_structure(
            self.q_normal_result_target,
            device=device,
            field_name="q_normal_result_target",
        )
        _validate_sparse_batch_values_structure(
            self.q_nyugyoku_target,
            device=device,
            field_name="q_nyugyoku_target",
        )
        _validate_dense_target_structure(
            self.outcome_cause_target,
            batch_size=batch_size,
            device=device,
            field_name="outcome_cause_target",
            expected_dtype=torch.long,
        )
        _validate_dense_target_structure(
            self.moves_left_target,
            batch_size=batch_size,
            device=device,
            field_name="moves_left_target",
            expected_dtype=torch.float32,
        )


def build_training_batch_from_features(
    features1: torch.Tensor,
    features2: torch.Tensor,
    samples: Sequence[TrainingSample],
) -> TrainingBatch:
    if not samples:
        msg = "samples must not be empty"
        raise ValueError(msg)

    device = features1.device
    batch_size = len(samples)
    legal_move_mask = torch.zeros(
        batch_size,
        MOVE_LABEL_SIZE,
        dtype=torch.bool,
        device=device,
    )
    for index, sample in enumerate(samples):
        legal_move_mask[index, list(sample.legal_moves)] = True

    policy_normal_target, policy_normal_mask = _build_sparse_batch_distribution(
        samples,
        target_getter=lambda sample: sample.policy_normal_target,
        device=device,
    )
    policy_style_target, policy_style_mask = _build_sparse_batch_distribution(
        samples,
        target_getter=lambda sample: sample.policy_style_target,
        device=device,
    )
    q_normal_result_target, q_normal_result_mask = _build_sparse_batch_values(
        samples,
        target_getter=lambda sample: sample.q_normal_result_target,
        device=device,
    )
    q_nyugyoku_target, q_nyugyoku_mask = _build_sparse_batch_values(
        samples,
        target_getter=lambda sample: sample.q_nyugyoku_target,
        device=device,
    )
    outcome_cause_target, outcome_mask = _build_dense_target(
        samples,
        target_getter=lambda sample: sample.outcome_cause_target,
        device=device,
        dtype=torch.long,
    )
    moves_left_target, moves_left_mask = _build_dense_target(
        samples,
        target_getter=lambda sample: sample.moves_left_target,
        device=device,
        dtype=torch.float32,
    )

    sample_weights = torch.tensor(
        [sample.sample_weight for sample in samples],
        dtype=torch.float32,
        device=device,
    )
    target_loss_weights = _build_target_loss_weights_batch(
        samples,
        device=device,
        sample_weights=sample_weights,
    )
    target_masks = TargetMasks(
        policy_normal=policy_normal_mask,
        policy_style=policy_style_mask,
        q_normal_result=q_normal_result_mask,
        q_nyugyoku=q_nyugyoku_mask,
        outcome=outcome_mask,
        moves_left=moves_left_mask,
    )

    return TrainingBatch(
        features1=features1,
        features2=features2,
        samples=tuple(samples),
        legal_move_mask=legal_move_mask,
        policy_normal_target=policy_normal_target,
        policy_style_target=policy_style_target,
        q_normal_result_target=q_normal_result_target,
        q_nyugyoku_target=q_nyugyoku_target,
        outcome_cause_target=outcome_cause_target,
        moves_left_target=moves_left_target,
        sample_weights=sample_weights,
        target_loss_weights=target_loss_weights,
        target_masks=target_masks,
    )


def _collect_sparse_target_entries(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[
        [TrainingSample], SparseMoveDistribution | SparseMoveValues | None
    ],
    value_attr: str,
    device: torch.device,
) -> tuple[torch.Tensor, list[int], list[int], list[float]]:
    batch_size = len(samples)
    target_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    sample_indices_list: list[int] = []
    moves_list: list[int] = []
    values_list: list[float] = []

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        target_mask[index] = True
        target_values = getattr(target, value_attr)
        for move, value in zip(target.moves, target_values, strict=True):
            sample_indices_list.append(index)
            moves_list.append(move)
            values_list.append(value)

    return target_mask, sample_indices_list, moves_list, values_list


def _build_sparse_batch_distribution(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], SparseMoveDistribution | None],
    device: torch.device,
) -> tuple[SparseBatchDistribution | None, torch.Tensor]:
    target_mask, sample_indices_list, moves_list, probs_list = (
        _collect_sparse_target_entries(
            samples,
            target_getter=target_getter,
            value_attr="probs",
            device=device,
        )
    )

    if not target_mask.any().item():
        return None, target_mask

    return (
        SparseBatchDistribution(
            sample_indices=torch.tensor(
                sample_indices_list,
                dtype=torch.long,
                device=device,
            ),
            moves=torch.tensor(moves_list, dtype=torch.long, device=device),
            probs=torch.tensor(probs_list, dtype=torch.float32, device=device),
        ),
        target_mask,
    )


def _build_sparse_batch_values(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], SparseMoveValues | None],
    device: torch.device,
) -> tuple[SparseBatchValues | None, torch.Tensor]:
    target_mask, sample_indices_list, moves_list, values_list = (
        _collect_sparse_target_entries(
            samples,
            target_getter=target_getter,
            value_attr="values",
            device=device,
        )
    )

    if not target_mask.any().item():
        return None, target_mask

    return (
        SparseBatchValues(
            sample_indices=torch.tensor(
                sample_indices_list,
                dtype=torch.long,
                device=device,
            ),
            moves=torch.tensor(moves_list, dtype=torch.long, device=device),
            values=torch.tensor(values_list, dtype=torch.float32, device=device),
        ),
        target_mask,
    )


def _build_dense_target(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], int | float | None],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    batch_size = len(samples)
    target_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    values = torch.zeros(batch_size, dtype=dtype, device=device)

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        target_mask[index] = True
        values[index] = target

    if not target_mask.any().item():
        return None, target_mask

    return values, target_mask


def _build_target_loss_weights_batch(
    samples: Sequence[TrainingSample],
    *,
    device: torch.device,
    sample_weights: torch.Tensor,
) -> TargetLossWeightsBatch:
    head_weights: dict[str, list[float]] = {
        field.name: [] for field in fields(TargetLossWeights)
    }
    for sample in samples:
        for field in fields(TargetLossWeights):
            head_weights[field.name].append(getattr(sample.loss_weights, field.name))

    return TargetLossWeightsBatch(
        **{
            field.name: sample_weights
            * torch.tensor(head_weights[field.name], dtype=torch.float32, device=device)
            for field in fields(TargetLossWeightsBatch)
        }
    )


def _validate_encoded_features_structure(
    features: torch.Tensor,
    *,
    name: str,
    expected_channels: int,
    batch_size: int,
) -> None:
    if features.ndim != 4:
        msg = f"{name} must be rank 4, got rank {features.ndim}"
        raise ValueError(msg)

    if features.shape[0] != batch_size:
        msg = (
            f"{name} batch size must match len(samples): "
            f"{features.shape[0]} != {batch_size}"
        )
        raise ValueError(msg)

    if features.shape[1] != expected_channels:
        msg = (
            f"{name} channel count must be {expected_channels}, got {features.shape[1]}"
        )
        raise ValueError(msg)

    expected_spatial = (BOARD_SIZE, BOARD_SIZE)
    if features.shape[2:] != expected_spatial:
        msg = (
            f"{name} spatial size must be "
            f"{expected_spatial}, got {tuple(features.shape[2:])}"
        )
        raise ValueError(msg)

    if not features.is_floating_point():
        msg = f"{name} dtype must be floating point, got {features.dtype}"
        raise ValueError(msg)


def _validate_batch_tensor_device(
    tensor: torch.Tensor,
    *,
    device: torch.device,
    name: str,
) -> None:
    if tensor.device != device:
        msg = f"{name} device must match features device: {tensor.device} != {device}"
        raise ValueError(msg)


def _validate_target_loss_weights_batch_structure(
    target_loss_weights: TargetLossWeightsBatch,
    *,
    batch_size: int,
    device: torch.device,
) -> None:
    for field in fields(target_loss_weights):
        tensor = getattr(target_loss_weights, field.name)
        _validate_batch_tensor_device(
            tensor, device=device, name=f"target_loss_weights.{field.name}"
        )
        if tensor.shape != (batch_size,):
            msg = (
                f"target_loss_weights.{field.name} shape must be ({batch_size},), "
                f"got {tuple(tensor.shape)}"
            )
            raise ValueError(msg)
        if not tensor.is_floating_point():
            msg = (
                f"target_loss_weights.{field.name} dtype must be floating point, "
                f"got {tensor.dtype}"
            )
            raise ValueError(msg)


def _validate_target_masks(
    target_masks: TargetMasks,
    *,
    batch_size: int,
    device: torch.device,
) -> None:
    for field in fields(target_masks):
        mask = getattr(target_masks, field.name)
        _validate_batch_tensor_device(
            mask, device=device, name=f"target_masks.{field.name}"
        )
        if mask.dtype != torch.bool:
            msg = f"target_masks.{field.name} dtype must be bool, got {mask.dtype}"
            raise ValueError(msg)
        if mask.shape != (batch_size,):
            msg = (
                f"target_masks.{field.name} shape must be ({batch_size},), "
                f"got {tuple(mask.shape)}"
            )
            raise ValueError(msg)


def _validate_legal_move_mask_structure(
    legal_move_mask: torch.Tensor,
    *,
    batch_size: int,
) -> None:
    if legal_move_mask.dtype != torch.bool:
        msg = f"legal_move_mask dtype must be bool, got {legal_move_mask.dtype}"
        raise ValueError(msg)

    expected_shape = (batch_size, MOVE_LABEL_SIZE)
    if legal_move_mask.shape != expected_shape:
        msg = (
            f"legal_move_mask shape must be {expected_shape}, "
            f"got {tuple(legal_move_mask.shape)}"
        )
        raise ValueError(msg)


def _validate_sparse_batch_distribution_structure(
    target: SparseBatchDistribution | None,
    *,
    device: torch.device,
    field_name: str,
) -> None:
    if target is None:
        return

    entry_count = target.sample_indices.numel()
    if target.moves.shape != (entry_count,) or target.probs.shape != (entry_count,):
        indices_count = target.sample_indices.numel()
        moves_count = target.moves.numel()
        probs_count = target.probs.numel()
        msg = (
            f"{field_name} sample_indices, moves, and probs length mismatch: "
            f"{indices_count}, {moves_count}, {probs_count}"
        )
        raise ValueError(msg)

    if target.sample_indices.dtype != torch.long or target.moves.dtype != torch.long:
        msg = f"{field_name} sample_indices and moves dtype must be long"
        raise ValueError(msg)

    if target.probs.dtype != torch.float32:
        msg = f"{field_name} probs dtype must be float32, got {target.probs.dtype}"
        raise ValueError(msg)

    for tensor_name, tensor in (
        ("sample_indices", target.sample_indices),
        ("moves", target.moves),
        ("probs", target.probs),
    ):
        _validate_batch_tensor_device(
            tensor, device=device, name=f"{field_name}.{tensor_name}"
        )


def _validate_sparse_batch_values_structure(
    target: SparseBatchValues | None,
    *,
    device: torch.device,
    field_name: str,
) -> None:
    if target is None:
        return

    entry_count = target.sample_indices.numel()
    if target.moves.shape != (entry_count,) or target.values.shape != (entry_count,):
        indices_count = target.sample_indices.numel()
        moves_count = target.moves.numel()
        values_count = target.values.numel()
        msg = (
            f"{field_name} sample_indices, moves, and values length mismatch: "
            f"{indices_count}, {moves_count}, {values_count}"
        )
        raise ValueError(msg)

    if target.sample_indices.dtype != torch.long or target.moves.dtype != torch.long:
        msg = f"{field_name} sample_indices and moves dtype must be long"
        raise ValueError(msg)

    if target.values.dtype != torch.float32:
        msg = f"{field_name} values dtype must be float32, got {target.values.dtype}"
        raise ValueError(msg)

    for tensor_name, tensor in (
        ("sample_indices", target.sample_indices),
        ("moves", target.moves),
        ("values", target.values),
    ):
        _validate_batch_tensor_device(
            tensor, device=device, name=f"{field_name}.{tensor_name}"
        )


def _validate_dense_target_structure(
    target: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
    field_name: str,
    expected_dtype: torch.dtype,
) -> None:
    if target is None:
        return

    if target.shape != (batch_size,):
        msg = f"{field_name} shape must be ({batch_size},), got {tuple(target.shape)}"
        raise ValueError(msg)

    if target.dtype != expected_dtype:
        msg = f"{field_name} dtype must be {expected_dtype}, got {target.dtype}"
        raise ValueError(msg)

    _validate_batch_tensor_device(target, device=device, name=field_name)


def _validate_sample_weights_structure(
    sample_weights: torch.Tensor,
    *,
    batch_size: int,
) -> None:
    if sample_weights.shape != (batch_size,):
        msg = (
            f"sample_weights shape must be ({batch_size},), "
            f"got {tuple(sample_weights.shape)}"
        )
        raise ValueError(msg)

    if sample_weights.dtype != torch.float32:
        msg = f"sample_weights dtype must be float32, got {sample_weights.dtype}"
        raise ValueError(msg)
