from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tamanobori.data import SparseMoveDistribution, SparseMoveValues
from tamanobori.training.batch import SparseBatchTarget
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
)
from training_helpers import (
    empty_training_batch,
    make_training_batch,
    make_training_sample,
    toy_training_setup,
)


def test_training_batch_validate_accepts_valid_batch() -> None:
    _, _, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)

    batch.validate()


def test_training_batch_validate_rejects_empty_samples() -> None:
    batch = empty_training_batch()

    with pytest.raises(ValueError, match="samples must not be empty"):
        batch.validate()


@pytest.mark.parametrize(
    ("features1_shape", "features2_shape", "match"),
    [
        (
            (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "batch size must match len\\(samples\\)",
        ),
        (
            (1, FEATURES1_NUM - 1, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 channel count must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM - 1, BOARD_SIZE, BOARD_SIZE),
            "features2 channel count must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE - 1, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 spatial size must be",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE - 1, BOARD_SIZE),
            "features2 spatial size must be",
        ),
        (
            (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 must be rank 4",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features2 must be rank 4",
        ),
        (
            (1, 1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features1 must be rank 4",
        ),
        (
            (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            (1, 1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE),
            "features2 must be rank 4",
        ),
    ],
)
def test_training_batch_validate_rejects_invalid_feature_shapes(
    features1_shape: tuple[int, ...],
    features2_shape: tuple[int, ...],
    match: str,
) -> None:
    _, _, _, _, samples = toy_training_setup()
    features1 = torch.randn(*features1_shape)
    features2 = torch.randn(*features2_shape)
    batch = make_training_batch(features1, features2, samples)

    with pytest.raises(ValueError, match=match):
        batch.validate()


@pytest.mark.parametrize(
    ("feature_name", "dtype"),
    [
        ("features1", torch.int64),
        ("features2", torch.int64),
    ],
)
def test_training_batch_validate_rejects_non_floating_features(
    feature_name: str,
    dtype: torch.dtype,
) -> None:
    _, _, features1, features2, samples = toy_training_setup()
    channel_count = FEATURES1_NUM if feature_name == "features1" else FEATURES2_NUM
    bad_features = torch.ones(
        (1, channel_count, BOARD_SIZE, BOARD_SIZE),
        dtype=dtype,
    )
    if feature_name == "features1":
        features1 = bad_features
    else:
        features2 = bad_features
    batch = make_training_batch(features1, features2, samples)

    with pytest.raises(
        ValueError, match=f"{feature_name} dtype must be floating point"
    ):
        batch.validate()


@pytest.mark.cuda
def test_training_batch_validate_rejects_feature_device_mismatch() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    _, _, features1, features2, samples = toy_training_setup()
    features2 = features2.to("cuda")
    batch = make_training_batch(features1, features2, samples)

    with pytest.raises(ValueError, match="features1 and features2 devices must match"):
        batch.validate()


@pytest.mark.parametrize(
    ("field_name", "sparse_target"),
    [
        (
            "policy_normal_target",
            SparseBatchTarget(
                sample_indices=torch.tensor([0, 0], dtype=torch.long),
                moves=torch.tensor([0], dtype=torch.long),
                target_values=torch.tensor([0.7, 0.3], dtype=torch.float32),
            ),
        ),
        (
            "q_normal_result_target",
            SparseBatchTarget(
                sample_indices=torch.tensor([0], dtype=torch.long),
                moves=torch.tensor([0, 1], dtype=torch.long),
                target_values=torch.tensor([1.0], dtype=torch.float32),
            ),
        ),
    ],
)
def test_training_batch_validate_rejects_sparse_target_length_mismatch(
    field_name: str,
    sparse_target: SparseBatchTarget,
) -> None:
    _, _, features1, features2, samples = toy_training_setup()
    batch = make_training_batch(features1, features2, samples)
    batch = replace(batch, **{field_name: sparse_target})

    with pytest.raises(
        ValueError,
        match=f"{field_name} sample_indices, moves, and target_values length mismatch",
    ):
        batch.validate()


@pytest.mark.parametrize(
    ("field_name", "dtype"),
    [
        ("policy_normal_target", torch.float64),
        ("q_normal_result_target", torch.float64),
    ],
)
def test_training_batch_validate_rejects_sparse_target_values_dtype(
    field_name: str,
    dtype: torch.dtype,
) -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    if field_name == "policy_normal_target":
        sample = make_training_sample(
            legal_moves=legal_moves,
            policy_normal_target=SparseMoveDistribution(
                moves=legal_moves,
                probs=(0.7, 0.3),
            ),
        )
    else:
        sample = make_training_sample(
            legal_moves=legal_moves,
            q_normal_result_target=SparseMoveValues(moves=(0,), values=(0.5,)),
        )
    features1 = torch.randn(1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    batch = make_training_batch(features1, features2, [sample])
    current_target = getattr(batch, field_name)
    assert current_target is not None
    bad_target = replace(
        current_target,
        target_values=current_target.target_values.to(dtype=dtype),
    )
    batch = replace(batch, **{field_name: bad_target})

    with pytest.raises(
        ValueError,
        match=f"{field_name} target_values dtype must be float32",
    ):
        batch.validate()


def test_build_training_batch_from_features_produces_valid_batch() -> None:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    sample = make_training_sample(
        legal_moves=legal_moves,
        policy_normal_target=SparseMoveDistribution(
            moves=legal_moves,
            probs=(0.7, 0.3),
        ),
    )
    features1 = torch.randn(1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    features2 = torch.randn(1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    batch = make_training_batch(features1, features2, [sample])

    batch.validate()
