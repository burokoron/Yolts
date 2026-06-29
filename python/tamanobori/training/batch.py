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
    OUTCOME_CAUSE_ORDER,
)

_POLICY_PROB_SUM_TOLERANCE = 1e-6
_Q_VALUE_MIN = -1.0
_Q_VALUE_MAX = 1.0


@dataclass(frozen=True)
class SparseBatchDistribution:
    sample_indices: torch.Tensor
    moves: torch.Tensor
    probs: torch.Tensor
    sample_mask: torch.Tensor


@dataclass(frozen=True)
class SparseBatchValues:
    sample_indices: torch.Tensor
    moves: torch.Tensor
    values: torch.Tensor
    sample_mask: torch.Tensor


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
class BatchTargetFields:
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
        _validate_encoded_features(
            self.features1,
            name="features1",
            expected_channels=FEATURES1_NUM,
            batch_size=batch_size,
        )
        _validate_encoded_features(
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
        _validate_batch_tensor_device(
            self.sample_weights, device=device, name="sample_weights"
        )
        _validate_sample_weights(self.sample_weights, batch_size=batch_size)
        _validate_target_loss_weights_batch(self.target_loss_weights, device=device)
        _validate_target_masks(self.target_masks, batch_size=batch_size, device=device)

        _validate_legal_move_mask(
            self.legal_move_mask,
            batch_size=batch_size,
            samples=self.samples,
        )

        for sample in self.samples:
            sample.validate(MOVE_LABEL_SIZE)

        for index, sample in enumerate(self.samples):
            _validate_legal_move_mask_matches_sample(
                self.legal_move_mask[index],
                sample.legal_moves,
                sample_index=index,
            )

        _validate_sparse_batch_distribution_target(
            self.policy_normal_target,
            legal_move_mask=self.legal_move_mask,
            target_mask=self.target_masks.policy_normal,
            field_name="policy_normal_target",
        )
        _validate_sparse_batch_distribution_target(
            self.policy_style_target,
            legal_move_mask=self.legal_move_mask,
            target_mask=self.target_masks.policy_style,
            field_name="policy_style_target",
        )
        _validate_sparse_batch_values_target(
            self.q_normal_result_target,
            legal_move_mask=self.legal_move_mask,
            target_mask=self.target_masks.q_normal_result,
            field_name="q_normal_result_target",
        )
        _validate_sparse_batch_values_target(
            self.q_nyugyoku_target,
            legal_move_mask=self.legal_move_mask,
            target_mask=self.target_masks.q_nyugyoku,
            field_name="q_nyugyoku_target",
        )
        _validate_dense_target(
            self.outcome_cause_target,
            target_mask=self.target_masks.outcome,
            field_name="outcome_cause_target",
            batch_size=batch_size,
            validator=_validate_outcome_values,
        )
        _validate_dense_target(
            self.moves_left_target,
            target_mask=self.target_masks.moves_left,
            field_name="moves_left_target",
            batch_size=batch_size,
            validator=_validate_moves_left_values,
        )

        _validate_target_mask_consistency(
            self.policy_normal_target,
            target_mask=self.target_masks.policy_normal,
            field_name="policy_normal_target",
        )
        _validate_target_mask_consistency(
            self.policy_style_target,
            target_mask=self.target_masks.policy_style,
            field_name="policy_style_target",
        )
        _validate_target_mask_consistency(
            self.q_normal_result_target,
            target_mask=self.target_masks.q_normal_result,
            field_name="q_normal_result_target",
        )
        _validate_target_mask_consistency(
            self.q_nyugyoku_target,
            target_mask=self.target_masks.q_nyugyoku,
            field_name="q_nyugyoku_target",
        )
        _validate_target_mask_consistency(
            self.outcome_cause_target,
            target_mask=self.target_masks.outcome,
            field_name="outcome_cause_target",
        )
        _validate_target_mask_consistency(
            self.moves_left_target,
            target_mask=self.target_masks.moves_left,
            field_name="moves_left_target",
        )


def build_batch_targets_from_samples(
    samples: Sequence[TrainingSample],
    *,
    device: torch.device,
) -> BatchTargetFields:
    if not samples:
        msg = "samples must not be empty"
        raise ValueError(msg)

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
    outcome_cause_target, outcome_mask = _build_dense_long_target(
        samples,
        target_getter=lambda sample: sample.outcome_cause_target,
        device=device,
    )
    moves_left_target, moves_left_mask = _build_dense_float_target(
        samples,
        target_getter=lambda sample: sample.moves_left_target,
        device=device,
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

    return BatchTargetFields(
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


def training_batch_from_samples_and_features(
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


def training_batch_from_features_and_targets(
    features1: torch.Tensor,
    features2: torch.Tensor,
    samples: tuple[TrainingSample, ...],
    targets: BatchTargetFields,
) -> TrainingBatch:
    return TrainingBatch(
        features1=features1,
        features2=features2,
        samples=samples,
        legal_move_mask=targets.legal_move_mask,
        policy_normal_target=targets.policy_normal_target,
        policy_style_target=targets.policy_style_target,
        q_normal_result_target=targets.q_normal_result_target,
        q_nyugyoku_target=targets.q_nyugyoku_target,
        outcome_cause_target=targets.outcome_cause_target,
        moves_left_target=targets.moves_left_target,
        sample_weights=targets.sample_weights,
        target_loss_weights=targets.target_loss_weights,
        target_masks=targets.target_masks,
    )


def _build_sparse_batch_distribution(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], SparseMoveDistribution | None],
    device: torch.device,
) -> tuple[SparseBatchDistribution | None, torch.Tensor]:
    batch_size = len(samples)
    sample_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    sample_indices_list: list[int] = []
    moves_list: list[int] = []
    probs_list: list[float] = []

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        sample_mask[index] = True
        for move, prob in zip(target.moves, target.probs, strict=True):
            sample_indices_list.append(index)
            moves_list.append(move)
            probs_list.append(prob)

    if not sample_mask.any().item():
        return None, sample_mask

    return (
        SparseBatchDistribution(
            sample_indices=torch.tensor(
                sample_indices_list,
                dtype=torch.long,
                device=device,
            ),
            moves=torch.tensor(moves_list, dtype=torch.long, device=device),
            probs=torch.tensor(probs_list, dtype=torch.float32, device=device),
            sample_mask=sample_mask,
        ),
        sample_mask,
    )


def _build_sparse_batch_values(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], SparseMoveValues | None],
    device: torch.device,
) -> tuple[SparseBatchValues | None, torch.Tensor]:
    batch_size = len(samples)
    sample_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    sample_indices_list: list[int] = []
    moves_list: list[int] = []
    values_list: list[float] = []

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        sample_mask[index] = True
        for move, value in zip(target.moves, target.values, strict=True):
            sample_indices_list.append(index)
            moves_list.append(move)
            values_list.append(value)

    if not sample_mask.any().item():
        return None, sample_mask

    return (
        SparseBatchValues(
            sample_indices=torch.tensor(
                sample_indices_list,
                dtype=torch.long,
                device=device,
            ),
            moves=torch.tensor(moves_list, dtype=torch.long, device=device),
            values=torch.tensor(values_list, dtype=torch.float32, device=device),
            sample_mask=sample_mask,
        ),
        sample_mask,
    )


def _build_dense_long_target(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], int | None],
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    batch_size = len(samples)
    sample_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    values = torch.zeros(batch_size, dtype=torch.long, device=device)

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        sample_mask[index] = True
        values[index] = target

    if not sample_mask.any().item():
        return None, sample_mask

    return values, sample_mask


def _build_dense_float_target(
    samples: Sequence[TrainingSample],
    *,
    target_getter: Callable[[TrainingSample], float | None],
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    batch_size = len(samples)
    sample_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    values = torch.zeros(batch_size, dtype=torch.float32, device=device)

    for index, sample in enumerate(samples):
        target = target_getter(sample)
        if target is None:
            continue
        sample_mask[index] = True
        values[index] = target

    if not sample_mask.any().item():
        return None, sample_mask

    return values, sample_mask


def _build_target_loss_weights_batch(
    samples: Sequence[TrainingSample],
    *,
    device: torch.device,
    sample_weights: torch.Tensor | None = None,
) -> TargetLossWeightsBatch:
    if sample_weights is None:
        sample_weights = torch.tensor(
            [sample.sample_weight for sample in samples],
            dtype=torch.float32,
            device=device,
        )
    elif sample_weights.shape != (len(samples),):
        msg = (
            "sample_weights shape must match len(samples): "
            f"{tuple(sample_weights.shape)} != ({len(samples)},)"
        )
        raise ValueError(msg)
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


def _validate_encoded_features(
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

    with torch.no_grad():
        if not torch.isfinite(features.detach()).all():
            msg = f"{name} must not contain NaN or inf"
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


def _validate_target_loss_weights_batch(
    target_loss_weights: TargetLossWeightsBatch,
    *,
    device: torch.device,
) -> None:
    for field in fields(target_loss_weights):
        tensor = getattr(target_loss_weights, field.name)
        _validate_batch_tensor_device(
            tensor, device=device, name=f"target_loss_weights.{field.name}"
        )
        if not tensor.is_floating_point():
            msg = (
                f"target_loss_weights.{field.name} dtype must be floating point, "
                f"got {tensor.dtype}"
            )
            raise ValueError(msg)
        with torch.no_grad():
            if not torch.isfinite(tensor.detach()).all():
                msg = f"target_loss_weights.{field.name} must not contain NaN or inf"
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


def _validate_legal_move_mask(
    legal_move_mask: torch.Tensor,
    *,
    batch_size: int,
    samples: tuple[TrainingSample, ...] | None = None,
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

    empty_rows = ~legal_move_mask.any(dim=1)
    if empty_rows.any().item():
        empty_indices = empty_rows.nonzero(as_tuple=True)[0].tolist()
        if samples is not None:
            details = ", ".join(
                f"index {index} (sample_id={samples[index].sample_id!r})"
                for index in empty_indices
            )
            msg = f"legal_moves must not be empty for sample(s): {details}"
        else:
            msg = (
                "legal_move_mask must not be empty for any sample; "
                f"empty at batch index(es) {empty_indices}"
            )
        raise ValueError(msg)


def _validate_legal_move_mask_matches_sample(
    row_mask: torch.Tensor,
    legal_moves: tuple[int, ...],
    *,
    sample_index: int,
) -> None:
    expected = torch.zeros(MOVE_LABEL_SIZE, dtype=torch.bool, device=row_mask.device)
    expected[list(legal_moves)] = True
    if not torch.equal(row_mask, expected):
        msg = f"legal_move_mask[{sample_index}] does not match sample.legal_moves"
        raise ValueError(msg)


def _validate_sparse_batch_distribution_target(
    target: SparseBatchDistribution | None,
    *,
    legal_move_mask: torch.Tensor,
    target_mask: torch.Tensor,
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

    batch_size = legal_move_mask.shape[0]
    for index in range(batch_size):
        if not target_mask[index].item():
            continue

        entries = target.sample_indices == index
        if not entries.any().item():
            msg = (
                f"{field_name} target_mask is true but no sparse entries "
                f"for sample {index}"
            )
            raise ValueError(msg)

        moves = target.moves[entries]
        probs = target.probs[entries]
        illegal_moves = moves[~legal_move_mask[index, moves]]
        if illegal_moves.numel() > 0:
            msg = (
                f"{field_name} contains illegal moves for sample {index}: "
                f"{illegal_moves.tolist()}"
            )
            raise ValueError(msg)

        if not torch.isfinite(probs).all().item():
            msg = f"{field_name} probs must be finite for sample {index}"
            raise ValueError(msg)

        if (probs < 0.0).any().item():
            msg = f"{field_name} probs must be non-negative for sample {index}"
            raise ValueError(msg)

        prob_sum = float(probs.sum().item())
        if abs(prob_sum - 1.0) > _POLICY_PROB_SUM_TOLERANCE:
            msg = (
                f"{field_name} probs must sum to 1.0 for sample {index}, got {prob_sum}"
            )
            raise ValueError(msg)


def _validate_sparse_batch_values_target(
    target: SparseBatchValues | None,
    *,
    legal_move_mask: torch.Tensor,
    target_mask: torch.Tensor,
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

    batch_size = legal_move_mask.shape[0]
    for index in range(batch_size):
        if not target_mask[index].item():
            continue

        entries = target.sample_indices == index
        if not entries.any().item():
            msg = (
                f"{field_name} target_mask is true but no sparse entries "
                f"for sample {index}"
            )
            raise ValueError(msg)

        moves = target.moves[entries]
        values = target.values[entries]
        illegal_moves = moves[~legal_move_mask[index, moves]]
        if illegal_moves.numel() > 0:
            msg = (
                f"{field_name} contains illegal moves for sample {index}: "
                f"{illegal_moves.tolist()}"
            )
            raise ValueError(msg)

        if not torch.isfinite(values).all().item():
            msg = f"{field_name} values must be finite for sample {index}"
            raise ValueError(msg)

        if (values < _Q_VALUE_MIN).any().item() or (values > _Q_VALUE_MAX).any().item():
            msg = (
                f"{field_name} values must be in [{_Q_VALUE_MIN}, {_Q_VALUE_MAX}] "
                f"for sample {index}"
            )
            raise ValueError(msg)


def _validate_dense_target(
    target: torch.Tensor | None,
    *,
    target_mask: torch.Tensor,
    field_name: str,
    batch_size: int,
    validator: Callable[[torch.Tensor, torch.Tensor], None],
) -> None:
    if target is None:
        return

    if target.shape != (batch_size,):
        msg = f"{field_name} shape must be ({batch_size},), got {tuple(target.shape)}"
        raise ValueError(msg)

    validator(target, target_mask)


def _validate_outcome_values(
    target: torch.Tensor,
    target_mask: torch.Tensor,
) -> None:
    if target.dtype != torch.long:
        msg = f"outcome_cause_target dtype must be long, got {target.dtype}"
        raise ValueError(msg)

    max_class = len(OUTCOME_CAUSE_ORDER) - 1
    masked_values = target[target_mask]
    if masked_values.numel() == 0:
        return

    if (masked_values < 0).any().item() or (masked_values > max_class).any().item():
        msg = f"outcome_cause_target must be in [0, {max_class}]"
        raise ValueError(msg)


def _validate_moves_left_values(
    target: torch.Tensor,
    target_mask: torch.Tensor,
) -> None:
    if target.dtype != torch.float32:
        msg = f"moves_left_target dtype must be float32, got {target.dtype}"
        raise ValueError(msg)

    masked_values = target[target_mask]
    if masked_values.numel() == 0:
        return

    if not torch.isfinite(masked_values).all().item():
        msg = "moves_left_target must be finite"
        raise ValueError(msg)

    if (masked_values < 0.0).any().item():
        msg = "moves_left_target must be non-negative"
        raise ValueError(msg)


def _validate_target_mask_consistency(
    target: object | None,
    *,
    target_mask: torch.Tensor,
    field_name: str,
) -> None:
    has_target = target is not None
    mask_has_any = bool(target_mask.any().item())
    if has_target != mask_has_any:
        msg = (
            f"target_masks and {field_name} are inconsistent: "
            f"target is {'present' if has_target else 'None'} but mask is "
            f"{'non-empty' if mask_has_any else 'empty'}"
        )
        raise ValueError(msg)

    is_sparse_target = isinstance(target, (SparseBatchDistribution, SparseBatchValues))
    if is_sparse_target and not torch.equal(target.sample_mask, target_mask):
        msg = f"{field_name}.sample_mask must match target_masks.{field_name}"
        raise ValueError(msg)


def _validate_sample_weights(sample_weights: torch.Tensor, *, batch_size: int) -> None:
    if sample_weights.shape != (batch_size,):
        msg = (
            f"sample_weights shape must be ({batch_size},), "
            f"got {tuple(sample_weights.shape)}"
        )
        raise ValueError(msg)

    if sample_weights.dtype != torch.float32:
        msg = f"sample_weights dtype must be float32, got {sample_weights.dtype}"
        raise ValueError(msg)

    with torch.no_grad():
        if not torch.isfinite(sample_weights.detach()).all():
            msg = "sample_weights must not contain NaN or inf"
            raise ValueError(msg)
        if (sample_weights < 0.0).any().item():
            msg = "sample_weights must be non-negative"
            raise ValueError(msg)
