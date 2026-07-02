from __future__ import annotations

import numpy as np
import pytest
import torch

from tamanobori import _rust
from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    SparseMoveDistribution,
    TargetLossWeights,
    TrainingSample,
    TrainingSampleBatch,
)
from tamanobori.training import (
    RustFeatureProvider,
    TrainingBatch,
    build_training_batch,
)
from tamanobori.training.batch import SparseBatchTarget
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
)

_STARTPOS_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"


def _make_sample(
    *,
    sample_id: str,
    features_ref: str | None = None,
) -> TrainingSample:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return TrainingSample(
        sample_id=sample_id,
        features_ref=features_ref,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=legal_moves,
        policy_normal_target=SparseMoveDistribution(
            moves=legal_moves,
            probs=(0.7, 0.3),
        ),
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=None,
        moves_left_target=None,
        sample_weight=1.0,
        loss_weights=TargetLossWeights(),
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


def _assert_sparse_distribution_matches_sample(
    batch_target: SparseBatchTarget | None,
    *,
    sample_index: int,
    expected: SparseMoveDistribution,
    target_mask: torch.Tensor,
) -> None:
    assert batch_target is not None
    entries = batch_target.sample_indices == sample_index
    assert entries.any().item()
    assert batch_target.moves[entries].tolist() == list(expected.moves)
    torch.testing.assert_close(
        batch_target.target_values[entries],
        torch.tensor(expected.probs, dtype=torch.float32),
    )
    assert target_mask[sample_index].item()


def test_build_training_batch_builds_target_tensors_in_sample_order() -> None:
    samples = (
        _make_sample(sample_id="sample-a"),
        _make_sample(sample_id="sample-b"),
    )
    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    batch = build_training_batch(sample_batch, RustFeatureProvider())

    assert batch.legal_move_mask.shape == (2, MOVE_LABEL_SIZE)
    assert batch.legal_move_mask.dtype == torch.bool
    for index, sample in enumerate(samples):
        assert batch.legal_move_mask[index, list(sample.legal_moves)].all().item()
        assert batch.target_masks.policy_normal[index].item()
        assert sample.policy_normal_target is not None
        _assert_sparse_distribution_matches_sample(
            batch.policy_normal_target,
            sample_index=index,
            expected=sample.policy_normal_target,
            target_mask=batch.target_masks.policy_normal,
        )

    assert not batch.target_masks.policy_style.any().item()
    assert batch.policy_style_target is None
    assert batch.sample_weights.tolist() == [1.0, 1.0]


def test_build_training_batch_preserves_sample_order() -> None:
    samples = (
        _make_sample(sample_id="sample-a"),
        _make_sample(sample_id="sample-b"),
    )
    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    batch = build_training_batch(sample_batch, RustFeatureProvider())

    assert [sample.sample_id for sample in batch.samples] == ["sample-a", "sample-b"]
    assert batch.features1.shape == (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features2.shape == (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)


def test_build_training_batch_from_dataset_sampler_batch() -> None:
    samples = tuple(_make_sample(sample_id=f"sample-{index}") for index in range(4))
    sampler = DatasetSampler(samples, DatasetSamplerConfig(batch_size=2, shuffle=False))
    sample_batches = list(sampler.iter_epoch(epoch=0))
    provider = RustFeatureProvider()

    batches = [
        build_training_batch(sample_batch, provider) for sample_batch in sample_batches
    ]

    assert len(batches) == 2
    assert [sample.sample_id for batch in batches for sample in batch.samples] == [
        "sample-0",
        "sample-1",
        "sample-2",
        "sample-3",
    ]
    for batch in batches:
        assert isinstance(batch, TrainingBatch)


def test_rust_encode_input_features_returns_expected_shape() -> None:
    feature_version, features1, features2 = _rust.encode_input_features(_STARTPOS_SFEN)

    assert feature_version == FEATURE_VERSION
    assert isinstance(features1, bytes)
    assert isinstance(features2, bytes)
    assert len(features1) == FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE
    assert len(features2) == FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE
    features1_array = np.frombuffer(features1, dtype=np.uint8)
    features2_array = np.frombuffer(features2, dtype=np.uint8)
    assert np.all((features1_array == 0) | (features1_array == 1))
    assert np.all((features2_array == 0) | (features2_array == 1))

    features1_planes = features1_array.reshape(FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    # crates/tamanobori-core/src/tests/piece_features.rs の初期局面検査と揃える。
    own_pawn_plane = 0
    opponent_pawn_plane = 31
    assert features1_planes[own_pawn_plane, 6, 6]
    assert features1_planes[opponent_pawn_plane, 2, 2]
    assert not features1_planes[own_pawn_plane, 2, 2]


def test_rust_encode_input_features_rejects_invalid_sfen() -> None:
    with pytest.raises(ValueError, match="invalid SFEN"):
        _rust.encode_input_features("not-a-sfen")


def test_build_training_batch_with_rust_feature_provider() -> None:
    samples = (
        _make_sample(sample_id="sample-a"),
        _make_sample(sample_id="sample-b"),
    )
    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    provider = RustFeatureProvider()

    batch = build_training_batch(sample_batch, provider)

    assert [sample.sample_id for sample in batch.samples] == ["sample-a", "sample-b"]
    assert batch.features1.shape == (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features2.shape == (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features1.dtype == torch.float32
    assert batch.features2.dtype == torch.float32


@pytest.mark.cuda
def test_build_training_batch_with_rust_provider_places_targets_on_device() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    sample = _make_sample(sample_id="sample-rust-cuda")
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    provider = RustFeatureProvider(device=torch.device("cuda"))

    batch = build_training_batch(sample_batch, provider)

    assert batch.features1.device.type == "cuda"
    assert batch.legal_move_mask.device.type == "cuda"
    assert batch.policy_normal_target is not None
    assert isinstance(batch.policy_normal_target, SparseBatchTarget)
    assert batch.policy_normal_target.target_values.device.type == "cuda"


def test_rust_feature_provider_honors_dtype_and_device() -> None:
    sample = _make_sample(sample_id="sample-device")
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    provider = RustFeatureProvider(dtype=torch.float64, device=torch.device("cpu"))

    batch = build_training_batch(sample_batch, provider)

    assert batch.features1.dtype == torch.float64
    assert batch.features2.dtype == torch.float64
    assert batch.features1.device.type == "cpu"
    assert batch.features2.device.type == "cpu"


def test_rust_feature_provider_rejects_feature_version_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _make_sample(sample_id="sample-version")

    def _wrong_version(_sfen: str) -> tuple[str, bytes, bytes]:
        size1 = FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE
        size2 = FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE
        return (
            "feature_v0_other",
            bytes(size1),
            bytes(size2),
        )

    monkeypatch.setattr(_rust, "encode_input_features", _wrong_version)
    provider = RustFeatureProvider()

    with pytest.raises(ValueError, match="feature_version mismatch"):
        provider.load_for_sample(sample)


@pytest.mark.parametrize(
    ("field_name", "bad_length"),
    [
        ("features1", FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE - 1),
        ("features2", FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE + 1),
    ],
)
def test_rust_feature_provider_rejects_invalid_flat_length(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    bad_length: int,
) -> None:
    sample = _make_sample(sample_id="sample-length")
    size1 = FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE
    size2 = FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE
    good_features1 = bytes(size1)
    good_features2 = bytes(size2)
    if field_name == "features1":
        good_features1 = bytes(bad_length)
    else:
        good_features2 = bytes(bad_length)

    def _bad_lengths(_sfen: str) -> tuple[str, bytes, bytes]:
        return (FEATURE_VERSION, good_features1, good_features2)

    monkeypatch.setattr(_rust, "encode_input_features", _bad_lengths)
    provider = RustFeatureProvider()

    with pytest.raises(ValueError, match=f"{field_name}.*length"):
        provider.load_for_sample(sample)


@pytest.mark.parametrize("field_name", ["features1", "features2"])
def test_rust_feature_provider_rejects_non_binary_bytes(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
) -> None:
    sample = _make_sample(sample_id="sample-bytes")
    size1 = FEATURES1_NUM * BOARD_SIZE * BOARD_SIZE
    size2 = FEATURES2_NUM * BOARD_SIZE * BOARD_SIZE
    features1 = bytearray(size1)
    features2 = bytearray(size2)
    if field_name == "features1":
        features1[0] = 2
    else:
        features2[0] = 2

    def _bad_bytes(_sfen: str) -> tuple[str, bytes, bytes]:
        return (FEATURE_VERSION, bytes(features1), bytes(features2))

    monkeypatch.setattr(_rust, "encode_input_features", _bad_bytes)
    provider = RustFeatureProvider()

    with pytest.raises(ValueError, match=f"{field_name}.*only 0 or 1 bytes"):
        provider.load_for_sample(sample)
