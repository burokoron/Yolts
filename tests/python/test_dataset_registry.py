from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from tamanobori.data import (
    DatasetRegistryEntry,
    TargetLossWeights,
    TrainingSample,
    build_dataset_registry_entry,
    dataset_registry_entry_from_dict,
    dataset_registry_entry_to_dict,
    read_dataset_registry_json,
    write_dataset_registry_json,
)
from tamanobori.versions import (
    DATASET_VERSION,
    FEATURE_VERSION,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
    OUTCOME_CAUSE_ORDER,
    TARGET_VERSION,
)


def _make_sample(
    *,
    sample_id: str = "sample-1",
    source: str = "selfplay",
    mode_id: str | None = "normal",
    start_position_source: str | None = "initial",
    outcome_cause_target: int | None = None,
    tags: tuple[str, ...] = ("normal_mode",),
    feature_version: str = FEATURE_VERSION,
    move_label_version: str = MOVE_LABEL_VERSION,
) -> TrainingSample:
    return TrainingSample(
        sample_id=sample_id,
        features_ref=None,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=0,
        legal_moves=(0, MOVE_LABEL_SIZE - 1),
        policy_normal_target=None,
        policy_style_target=None,
        q_normal_result_target=None,
        q_nyugyoku_target=None,
        outcome_cause_target=outcome_cause_target,
        moves_left_target=None,
        sample_weight=1.0,
        loss_weights=TargetLossWeights(),
        source=source,
        source_game_id="game-1",
        source_step_index=0,
        source_ply=10,
        absolute_ply=10,
        terminal_ply=120,
        model_version="model-v0",
        feature_version=feature_version,
        move_label_version=move_label_version,
        search_config_id="search-v0",
        mode_id=mode_id,
        target_policy_head="normal",
        start_position_source=start_position_source,
        tags=tags,
    )


def _build_fixture_entry() -> tuple[DatasetRegistryEntry, tuple[TrainingSample, ...]]:
    samples = (
        _make_sample(
            sample_id="sample-1",
            source="selfplay",
            mode_id="normal",
            start_position_source="initial",
            outcome_cause_target=0,
            tags=("normal_mode", "reanalyse"),
        ),
        _make_sample(
            sample_id="sample-2",
            source="reanalyse",
            mode_id=None,
            start_position_source=None,
            outcome_cause_target=2,
            tags=("reanalyse",),
        ),
        _make_sample(
            sample_id="sample-3",
            source="selfplay",
            mode_id="nyugyoku",
            start_position_source="shuffled_initial",
            outcome_cause_target=None,
            tags=("nyugyoku_mode", "reanalyse"),
        ),
    )
    entry = build_dataset_registry_entry(
        dataset_id="dataset-001",
        shard_ids=("shard-a", "shard-b"),
        samples=samples,
        source_checkpoint_ids=("checkpoint-parent",),
        source_selfplay_run_ids=("selfplay-run-1", "selfplay-run-2"),
        source_reanalyse_run_ids=("reanalyse-run-1",),
    )
    return entry, samples


def test_build_dataset_registry_entry_aggregates_counts_versions_and_lineage() -> None:
    entry, samples = _build_fixture_entry()

    assert entry.dataset_id == "dataset-001"
    assert entry.dataset_version == DATASET_VERSION
    assert entry.shard_ids == ("shard-a", "shard-b")
    assert entry.sample_count == len(samples)
    assert entry.source_counts == {"selfplay": 2, "reanalyse": 1}
    assert entry.mode_counts == {"normal": 1, "unknown": 1, "nyugyoku": 1}
    assert entry.start_position_source_counts == {
        "initial": 1,
        "unknown": 1,
        "shuffled_initial": 1,
    }
    assert entry.outcome_counts == {
        OUTCOME_CAUSE_ORDER[0]: 1,
        OUTCOME_CAUSE_ORDER[2]: 1,
        "unknown": 1,
    }
    assert entry.tag_counts == {
        "normal_mode": 1,
        "reanalyse": 3,
        "nyugyoku_mode": 1,
    }
    assert entry.feature_version == FEATURE_VERSION
    assert entry.move_label_version == MOVE_LABEL_VERSION
    assert entry.target_version == TARGET_VERSION
    assert entry.outcome_class_order == OUTCOME_CAUSE_ORDER
    assert entry.source_checkpoint_ids == ("checkpoint-parent",)
    assert entry.source_selfplay_run_ids == ("selfplay-run-1", "selfplay-run-2")
    assert entry.source_reanalyse_run_ids == ("reanalyse-run-1",)


def test_dataset_registry_entry_round_trips_through_dict() -> None:
    entry, _ = _build_fixture_entry()

    restored = dataset_registry_entry_from_dict(dataset_registry_entry_to_dict(entry))

    assert restored == entry


def test_write_read_dataset_registry_json_round_trips(tmp_path: Path) -> None:
    entry, _ = _build_fixture_entry()
    path = tmp_path / "registry.json"

    write_dataset_registry_json(path, entry)
    restored = read_dataset_registry_json(path)

    assert restored == entry


def test_write_dataset_registry_json_uses_utf8_and_lf_line_endings(
    tmp_path: Path,
) -> None:
    entry, _ = _build_fixture_entry()
    path = tmp_path / "registry.json"

    write_dataset_registry_json(path, entry)

    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")


@pytest.mark.parametrize(
    ("dataset_id", "shard_ids", "samples", "match"),
    [
        (
            "dataset-001",
            ("shard-a",),
            (),
            "samples must not be empty",
        ),
        (
            "",
            ("shard-a",),
            (_make_sample(),),
            "dataset_id must not be empty",
        ),
        (
            "dataset-001",
            (),
            (_make_sample(),),
            "shard_ids must not be empty",
        ),
        (
            "dataset-001",
            ("shard-a", "shard-a"),
            (_make_sample(),),
            "shard_ids must not contain duplicates",
        ),
        (
            "dataset-001",
            ("",),
            (_make_sample(),),
            r"shard_ids\[0\] must not be empty",
        ),
    ],
)
def test_build_dataset_registry_entry_rejects_invalid_inputs(
    dataset_id: str,
    shard_ids: tuple[str, ...],
    samples: tuple[TrainingSample, ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_dataset_registry_entry(
            dataset_id=dataset_id,
            shard_ids=shard_ids,
            samples=samples,
        )


def test_build_dataset_registry_entry_rejects_invalid_outcome_cause_target() -> None:
    with pytest.raises(ValueError, match="outcome_cause_target must be in"):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=(_make_sample(outcome_cause_target=-1),),
        )


@pytest.mark.parametrize(
    ("feature_version", "move_label_version", "match"),
    [
        ("feature_v0", MOVE_LABEL_VERSION, "feature_version mismatch"),
        (FEATURE_VERSION, "move_label_v0", "move_label_version mismatch"),
    ],
)
def test_build_dataset_registry_entry_rejects_stale_uniform_sample_versions(
    feature_version: str,
    move_label_version: str,
    match: str,
) -> None:
    samples = (
        _make_sample(
            sample_id="sample-1",
            feature_version=feature_version,
            move_label_version=move_label_version,
        ),
        _make_sample(
            sample_id="sample-2",
            feature_version=feature_version,
            move_label_version=move_label_version,
        ),
    )

    with pytest.raises(ValueError, match=match):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=samples,
        )


def test_build_dataset_registry_entry_rejects_unknown_mode_id() -> None:
    with pytest.raises(
        ValueError,
        match="mode_id must not be the reserved aggregation key 'unknown'",
    ):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=(_make_sample(mode_id="unknown"),),
        )


def test_build_dataset_registry_entry_rejects_unknown_start_position_source() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "start_position_source must not be the reserved aggregation key 'unknown'"
        ),
    ):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=(_make_sample(start_position_source="unknown"),),
        )


def test_build_dataset_registry_entry_rejects_duplicate_lineage_ids() -> None:
    with pytest.raises(
        ValueError, match="source_selfplay_run_ids must not contain duplicates"
    ):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=(_make_sample(),),
            source_selfplay_run_ids=("run-1", "run-1"),
        )


@pytest.mark.parametrize(
    ("feature_versions", "move_label_versions", "match"),
    [
        (
            (FEATURE_VERSION, "feature_v0"),
            (MOVE_LABEL_VERSION, MOVE_LABEL_VERSION),
            "feature_version mismatch across samples",
        ),
        (
            (FEATURE_VERSION, FEATURE_VERSION),
            (MOVE_LABEL_VERSION, "move_label_v0"),
            "move_label_version mismatch across samples",
        ),
    ],
)
def test_build_dataset_registry_entry_rejects_inconsistent_sample_versions(
    feature_versions: tuple[str, str],
    move_label_versions: tuple[str, str],
    match: str,
) -> None:
    samples = (
        _make_sample(
            sample_id="sample-1",
            feature_version=feature_versions[0],
            move_label_version=move_label_versions[0],
        ),
        _make_sample(
            sample_id="sample-2",
            feature_version=feature_versions[1],
            move_label_version=move_label_versions[1],
        ),
    )

    with pytest.raises(ValueError, match=match):
        build_dataset_registry_entry(
            dataset_id="dataset-001",
            shard_ids=("shard-a",),
            samples=samples,
        )


def _valid_registry_payload() -> dict[str, object]:
    entry, _ = _build_fixture_entry()
    return dataset_registry_entry_to_dict(entry)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda payload: {
                key: value for key, value in payload.items() if key != "dataset_id"
            },
            "missing keys",
        ),
        (
            lambda payload: payload | {"unexpected": "value"},
            "unknown keys",
        ),
        (
            lambda payload: payload | {"dataset_version": "dataset_v1"},
            "dataset_version mismatch",
        ),
        (
            lambda payload: payload | {"feature_version": "feature_v0"},
            "feature_version mismatch",
        ),
        (
            lambda payload: payload | {"move_label_version": "move_label_v0"},
            "move_label_version mismatch",
        ),
        (
            lambda payload: payload | {"target_version": "target_v1"},
            "target_version mismatch",
        ),
        (
            lambda payload: payload | {"outcome_class_order": ["win_normal"]},
            "outcome_class_order mismatch",
        ),
        (
            lambda payload: (
                payload
                | {
                    "outcome_class_order": [
                        "win_nyugyoku",
                        "win_normal",
                        "draw",
                        "loss_nyugyoku",
                        "loss_normal",
                    ]
                }
            ),
            "outcome_class_order mismatch",
        ),
        (
            lambda payload: payload | {"shard_ids": []},
            "shard_ids must not be empty",
        ),
        (
            lambda payload: payload | {"dataset_id": ""},
            "dataset_id must not be empty",
        ),
        (
            lambda payload: payload | {"sample_count": 0},
            "sample_count must be at least 1",
        ),
        (
            lambda payload: payload | {"source_counts": "bad"},
            "source_counts must be an object",
        ),
        (
            lambda payload: (
                payload
                | {
                    "mode_counts": {
                        "normal": "bad",
                    }
                }
            ),
            r"mode_counts\['normal'\] must be an integer",
        ),
        (
            lambda payload: payload | {"shard_ids": [1]},
            r"shard_ids\[0\] must be a string",
        ),
        (
            lambda payload: payload | {"shard_ids": ["shard-a", "shard-a"]},
            "shard_ids must not contain duplicates",
        ),
        (
            lambda payload: payload | {"source_counts": {"selfplay": 999}},
            "source_counts total \\(999\\) does not match sample_count \\(3\\)",
        ),
    ],
)
def test_dataset_registry_entry_from_dict_rejects_invalid_payload(
    mutator: Callable[[dict[str, object]], Mapping[str, object]],
    match: str,
) -> None:
    payload = _valid_registry_payload()

    with pytest.raises(ValueError, match=match):
        dataset_registry_entry_from_dict(mutator(payload))


def test_read_dataset_registry_json_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="malformed JSON"):
        read_dataset_registry_json(path)


def test_read_dataset_registry_json_rejects_non_object_root(tmp_path: Path) -> None:
    path = tmp_path / "array.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object expected"):
        read_dataset_registry_json(path)
