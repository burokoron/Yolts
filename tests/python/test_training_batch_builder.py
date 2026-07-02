from __future__ import annotations

from pathlib import Path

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
    NpzFeatureProvider,
    RustFeatureProvider,
    TrainingBatch,
    build_training_batch,
)
from tamanobori.training.batch import SparseBatchDistribution
from tamanobori.versions import (
    BOARD_SIZE,
    FEATURE_VERSION,
    FEATURES1_NUM,
    FEATURES2_NUM,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
)

_ENCODER_CONFIG_ID = "encoder-config-v0"
_STARTPOS_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
_EXPECTED_FEATURES1_SHAPE_FOR_TEST = (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
_EXPECTED_FEATURES2_SHAPE_FOR_TEST = (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)


def _policy_target(
    moves: tuple[int, ...],
    probs: tuple[float, ...],
) -> SparseMoveDistribution:
    return SparseMoveDistribution(moves=moves, probs=probs)


def _make_sample(
    *,
    sample_id: str,
    features_ref: str | None = "features/sample.npz",
) -> TrainingSample:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return TrainingSample(
        sample_id=sample_id,
        features_ref=features_ref,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.7, 0.3)),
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


def _write_feature_npz(
    path: Path,
    *,
    features1: np.ndarray | None = None,
    features2: np.ndarray | None = None,
    feature_version: str = FEATURE_VERSION,
    encoder_config_id: str = _ENCODER_CONFIG_ID,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    features1_array = (
        features1
        if features1 is not None
        else np.random.rand(FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE).astype(np.float32)
    )
    features2_array = (
        features2
        if features2 is not None
        else np.random.rand(FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE).astype(np.float32)
    )
    np.savez(
        path,
        features1=features1_array,
        features2=features2_array,
        feature_version=np.asarray(feature_version),
        encoder_config_id=np.asarray(encoder_config_id),
    )


def _feature_root(tmp_path: Path) -> Path:
    root = tmp_path / "feature_cache"
    root.mkdir()
    return root


def _assert_sparse_distribution_matches_sample(
    batch_target: SparseBatchDistribution | None,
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
        batch_target.probs[entries],
        torch.tensor(expected.probs, dtype=torch.float32),
    )
    assert target_mask[sample_index].item()


def test_build_training_batch_builds_target_tensors_in_sample_order(
    tmp_path: Path,
) -> None:
    root = _feature_root(tmp_path)
    samples = (
        _make_sample(sample_id="sample-a", features_ref="a.npz"),
        _make_sample(sample_id="sample-b", features_ref="b.npz"),
    )
    for sample in samples:
        features_ref = sample.features_ref
        assert features_ref is not None
        _write_feature_npz(root / features_ref)

    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    batch = build_training_batch(sample_batch, NpzFeatureProvider(root))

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
    batch.validate()


def test_build_training_batch_preserves_sample_order(tmp_path: Path) -> None:
    root = _feature_root(tmp_path)
    samples = (
        _make_sample(sample_id="sample-a", features_ref="a.npz"),
        _make_sample(sample_id="sample-b", features_ref="b.npz"),
    )
    for sample in samples:
        features_ref = sample.features_ref
        assert features_ref is not None
        _write_feature_npz(root / features_ref)

    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    batch = build_training_batch(sample_batch, NpzFeatureProvider(root))

    assert [sample.sample_id for sample in batch.samples] == ["sample-a", "sample-b"]
    assert batch.features1.shape == (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features2.shape == (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    batch.validate()


def test_build_training_batch_converts_bool_features_to_floating_tensors(
    tmp_path: Path,
) -> None:
    root = _feature_root(tmp_path)
    features_ref = "bool.npz"
    _write_feature_npz(
        root / features_ref,
        features1=np.ones((FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_),
        features2=np.zeros((FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_),
    )
    sample = _make_sample(sample_id="sample-bool", features_ref=features_ref)
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)

    batch = build_training_batch(sample_batch, NpzFeatureProvider(root))

    assert batch.features1.dtype == torch.float32
    assert batch.features2.dtype == torch.float32
    assert batch.features1.shape == (1, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features2.shape == (1, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    torch.testing.assert_close(batch.features1, torch.ones_like(batch.features1))
    torch.testing.assert_close(batch.features2, torch.zeros_like(batch.features2))
    batch.validate()


def test_build_training_batch_from_dataset_sampler_batch(tmp_path: Path) -> None:
    root = _feature_root(tmp_path)
    samples = tuple(
        _make_sample(sample_id=f"sample-{index}", features_ref=f"{index}.npz")
        for index in range(4)
    )
    for sample in samples:
        features_ref = sample.features_ref
        assert features_ref is not None
        _write_feature_npz(root / features_ref)

    sampler = DatasetSampler(samples, DatasetSamplerConfig(batch_size=2, shuffle=False))
    sample_batches = list(sampler.iter_epoch(epoch=0))
    provider = NpzFeatureProvider(root)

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
        batch.validate()


@pytest.mark.parametrize(
    ("features_ref", "match"),
    [
        (None, "features_ref=None"),
        ("", "must not be empty"),
        ("/abs/features.npz", "absolute path"),
        ("../escape.npz", "parent traversal"),
    ],
)
def test_build_training_batch_rejects_invalid_features_ref(
    tmp_path: Path,
    features_ref: str | None,
    match: str,
) -> None:
    root = _feature_root(tmp_path)
    sample = _make_sample(sample_id="sample-invalid", features_ref=features_ref)
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)

    with pytest.raises(ValueError, match=match):
        build_training_batch(sample_batch, NpzFeatureProvider(root))


def test_npz_feature_provider_rejects_missing_required_key(tmp_path: Path) -> None:
    root = _feature_root(tmp_path)
    features_ref = "missing-key.npz"
    artifact_path = root / features_ref
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        artifact_path,
        features1=np.zeros((FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32),
        features2=np.zeros((FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32),
        feature_version=np.asarray(FEATURE_VERSION),
    )
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match="missing required keys"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)


def test_npz_feature_provider_rejects_feature_version_mismatch(tmp_path: Path) -> None:
    root = _feature_root(tmp_path)
    features_ref = "version-mismatch.npz"
    _write_feature_npz(
        root / features_ref,
        feature_version="feature_v0_other",
    )
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match="feature_version mismatch"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)


@pytest.mark.parametrize(
    ("field_name", "bad_shape"),
    [
        ("features1", (FEATURES1_NUM - 1, BOARD_SIZE, BOARD_SIZE)),
        ("features2", (FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE - 1)),
    ],
)
def test_npz_feature_provider_rejects_shape_mismatch(
    tmp_path: Path,
    field_name: str,
    bad_shape: tuple[int, int, int],
) -> None:
    root = _feature_root(tmp_path)
    features_ref = "shape-mismatch.npz"
    good_features1 = np.zeros((FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    good_features2 = np.zeros((FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    if field_name == "features1":
        _write_feature_npz(
            root / features_ref,
            features1=np.zeros(bad_shape, dtype=np.float32),
            features2=good_features2,
        )
    else:
        _write_feature_npz(
            root / features_ref,
            features1=good_features1,
            features2=np.zeros(bad_shape, dtype=np.float32),
        )
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match=f"{field_name}.*shape"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("features1", np.array([np.nan], dtype=np.float32)),
        ("features2", np.array([np.inf], dtype=np.float32)),
    ],
)
def test_npz_feature_provider_rejects_non_finite_features(
    tmp_path: Path,
    field_name: str,
    bad_value: np.ndarray,
) -> None:
    root = _feature_root(tmp_path)
    features_ref = "non-finite.npz"
    features1 = np.zeros((FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    features2 = np.zeros((FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    if field_name == "features1":
        features1.reshape(-1)[0] = bad_value.reshape(-1)[0]
    else:
        features2.reshape(-1)[0] = bad_value.reshape(-1)[0]
    _write_feature_npz(
        root / features_ref,
        features1=features1,
        features2=features2,
    )
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match=f"{field_name}.*NaN or inf"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)


def test_npz_feature_provider_rejects_unsupported_feature_dtype(
    tmp_path: Path,
) -> None:
    root = _feature_root(tmp_path)
    features_ref = "object-dtype.npz"
    _write_feature_npz(
        root / features_ref,
        features1=np.zeros(
            (FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE),
            dtype=np.complex64,
        ),
    )
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match="features1.*bool or numeric"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)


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
        _make_sample(sample_id="sample-a", features_ref=None),
        _make_sample(sample_id="sample-b", features_ref=None),
    )
    sample_batch = TrainingSampleBatch(samples=samples, epoch=0, batch_index=0)
    provider = RustFeatureProvider()

    batch = build_training_batch(sample_batch, provider)

    assert [sample.sample_id for sample in batch.samples] == ["sample-a", "sample-b"]
    assert batch.features1.shape == (2, FEATURES1_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features2.shape == (2, FEATURES2_NUM, BOARD_SIZE, BOARD_SIZE)
    assert batch.features1.dtype == torch.float32
    assert batch.features2.dtype == torch.float32
    batch.validate()


@pytest.mark.cuda
def test_build_training_batch_places_targets_on_provider_device(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    root = _feature_root(tmp_path)
    sample = _make_sample(sample_id="sample-cuda", features_ref="cuda.npz")
    features_ref = sample.features_ref
    assert features_ref is not None
    _write_feature_npz(root / features_ref)
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)

    batch = build_training_batch(
        sample_batch,
        NpzFeatureProvider(root, device=torch.device("cuda")),
    )

    assert batch.features1.device.type == "cuda"
    assert batch.legal_move_mask.device.type == "cuda"
    assert batch.sample_weights.device.type == "cuda"
    assert batch.target_masks.policy_normal.device.type == "cuda"
    assert batch.policy_normal_target is not None
    assert isinstance(batch.policy_normal_target, SparseBatchDistribution)
    assert batch.policy_normal_target.sample_indices.device.type == "cuda"
    batch.validate()


@pytest.mark.cuda
def test_build_training_batch_with_rust_provider_places_targets_on_device() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA-enabled PyTorch is required for this test")

    sample = _make_sample(sample_id="sample-rust-cuda", features_ref=None)
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    provider = RustFeatureProvider(device=torch.device("cuda"))

    batch = build_training_batch(sample_batch, provider)

    assert batch.features1.device.type == "cuda"
    assert batch.legal_move_mask.device.type == "cuda"
    assert batch.policy_normal_target is not None
    assert isinstance(batch.policy_normal_target, SparseBatchDistribution)
    assert batch.policy_normal_target.probs.device.type == "cuda"
    batch.validate()


def test_rust_feature_provider_honors_dtype_and_device() -> None:
    sample = _make_sample(sample_id="sample-device", features_ref=None)
    sample_batch = TrainingSampleBatch(samples=(sample,), epoch=0, batch_index=0)
    provider = RustFeatureProvider(dtype=torch.float64, device=torch.device("cpu"))

    batch = build_training_batch(sample_batch, provider)

    assert batch.features1.dtype == torch.float64
    assert batch.features2.dtype == torch.float64
    assert batch.features1.device.type == "cpu"
    assert batch.features2.device.type == "cpu"
    batch.validate()


def test_rust_feature_provider_rejects_feature_version_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _make_sample(sample_id="sample-version", features_ref=None)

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
    sample = _make_sample(sample_id="sample-length", features_ref=None)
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
    sample = _make_sample(sample_id="sample-bytes", features_ref=None)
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


def test_npz_feature_provider_load_for_sample_preserves_load_path(
    tmp_path: Path,
) -> None:
    root = _feature_root(tmp_path)
    features_ref = "via-sample.npz"
    _write_feature_npz(root / features_ref)
    sample = _make_sample(sample_id="sample-npz", features_ref=features_ref)
    provider = NpzFeatureProvider(root)

    pair = provider.load_for_sample(sample)

    assert pair.features1.shape == _EXPECTED_FEATURES1_SHAPE_FOR_TEST
    assert pair.features2.shape == _EXPECTED_FEATURES2_SHAPE_FOR_TEST


def test_npz_feature_provider_rejects_empty_encoder_config_id(tmp_path: Path) -> None:
    root = _feature_root(tmp_path)
    features_ref = "empty-encoder.npz"
    _write_feature_npz(root / features_ref, encoder_config_id="")
    provider = NpzFeatureProvider(root)

    with pytest.raises(ValueError, match="encoder_config_id.*must not be empty"):
        provider.load(features_ref, expected_feature_version=FEATURE_VERSION)
