from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from tamanobori.data import (
    TargetLossWeights,
    TrainingSample,
    build_dataset_registry_entry,
    read_training_dataset,
    write_dataset_registry_json,
    write_training_sample_jsonl,
)
from tamanobori.versions import (
    FEATURE_VERSION,
    MOVE_LABEL_SIZE,
    MOVE_LABEL_VERSION,
    OUTCOME_CAUSE_ORDER,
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


def _fixture_samples() -> tuple[TrainingSample, ...]:
    return (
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


def _write_fixture_dataset(tmp_path: Path) -> tuple[Path, Mapping[str, Path]]:
    samples = _fixture_samples()
    shard_a_path = tmp_path / "shard-a.jsonl"
    shard_b_path = tmp_path / "shard-b.jsonl"
    write_training_sample_jsonl(shard_a_path, samples[:2])
    write_training_sample_jsonl(shard_b_path, samples[2:])

    registry = build_dataset_registry_entry(
        dataset_id="dataset-001",
        shard_ids=("shard-a", "shard-b"),
        samples=samples,
        source_checkpoint_ids=("checkpoint-parent",),
        source_selfplay_run_ids=("selfplay-run-1", "selfplay-run-2"),
        source_reanalyse_run_ids=("reanalyse-run-1",),
    )
    registry_path = tmp_path / "registry.json"
    write_dataset_registry_json(registry_path, registry)

    shard_paths = {
        "shard-a": shard_a_path,
        "shard-b": shard_b_path,
    }
    return registry_path, shard_paths


def test_read_training_dataset_concatenates_shards_in_registry_order(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)

    dataset = read_training_dataset(registry_path, shard_paths)

    assert dataset.registry.dataset_id == "dataset-001"
    assert dataset.registry.shard_ids == ("shard-a", "shard-b")
    assert [sample.sample_id for sample in dataset.samples] == [
        "sample-1",
        "sample-2",
        "sample-3",
    ]
    assert dataset.registry.sample_count == 3
    assert dataset.registry.source_checkpoint_ids == ("checkpoint-parent",)
    assert dataset.registry.source_selfplay_run_ids == (
        "selfplay-run-1",
        "selfplay-run-2",
    )
    assert dataset.registry.source_reanalyse_run_ids == ("reanalyse-run-1",)


@pytest.mark.parametrize(
    ("shard_paths_builder", "match"),
    [
        (
            lambda paths: {"shard-a": paths["shard-a"]},
            r"missing shard_paths keys: \['shard-b'\]",
        ),
        (
            lambda paths: {
                "shard-a": paths["shard-a"],
                "shard-b": paths["shard-b"],
                "shard-c": paths["shard-a"],
            },
            r"unknown shard_paths keys: \['shard-c'\]",
        ),
    ],
)
def test_read_training_dataset_rejects_missing_or_unknown_shard_paths(
    tmp_path: Path,
    shard_paths_builder: Callable[[Mapping[str, Path]], Mapping[str, Path]],
    match: str,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)

    with pytest.raises(ValueError, match=match):
        read_training_dataset(registry_path, shard_paths_builder(shard_paths))


def test_read_training_dataset_rejects_empty_shard(tmp_path: Path) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    shard_b_path = Path(shard_paths["shard-b"])
    shard_b_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match=r"shard 'shard-b' must not be empty"):
        read_training_dataset(registry_path, shard_paths)


def test_read_training_dataset_rejects_registry_sample_count_mismatch(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    payload["sample_count"] = 2
    payload["source_counts"] = {"selfplay": 1, "reanalyse": 1}
    payload["mode_counts"] = {"normal": 1, "unknown": 1}
    payload["outcome_counts"] = {
        OUTCOME_CAUSE_ORDER[0]: 1,
        "unknown": 1,
    }
    payload["start_position_source_counts"] = {"initial": 1, "unknown": 1}
    payload["tag_counts"] = {"normal_mode": 1, "reanalyse": 1}
    registry_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sample_count mismatch"):
        read_training_dataset(registry_path, shard_paths)


@pytest.mark.parametrize(
    ("field_name", "mutated_value", "match"),
    [
        (
            "source_counts",
            {"selfplay": 3, "reanalyse": 0},
            "source_counts mismatch",
        ),
        (
            "mode_counts",
            {"normal": 2, "unknown": 1, "nyugyoku": 0},
            "mode_counts mismatch",
        ),
        (
            "outcome_counts",
            {
                OUTCOME_CAUSE_ORDER[0]: 2,
                OUTCOME_CAUSE_ORDER[2]: 1,
                "unknown": 0,
            },
            "outcome_counts mismatch",
        ),
        (
            "tag_counts",
            {"normal_mode": 0, "reanalyse": 3, "nyugyoku_mode": 0},
            "tag_counts mismatch",
        ),
        (
            "start_position_source_counts",
            {"initial": 2, "unknown": 1, "shuffled_initial": 0},
            "start_position_source_counts mismatch",
        ),
        (
            "feature_version",
            "feature_v0",
            "feature_version mismatch",
        ),
        (
            "move_label_version",
            "move_label_v0",
            "move_label_version mismatch",
        ),
    ],
)
def test_read_training_dataset_rejects_registry_field_mismatch_with_shards(
    tmp_path: Path,
    field_name: str,
    mutated_value: object,
    match: str,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    payload[field_name] = mutated_value
    registry_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=match):
        read_training_dataset(registry_path, shard_paths)


def test_read_training_dataset_rejects_shard_feature_version_mismatch(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    shard_b_path = Path(shard_paths["shard-b"])
    stale_sample = _make_sample(
        sample_id="sample-stale",
        feature_version="feature_v0",
    )
    write_training_sample_jsonl(shard_b_path, (stale_sample,))

    with pytest.raises(ValueError, match="feature_version mismatch"):
        read_training_dataset(registry_path, shard_paths)


def test_read_training_dataset_rejects_shard_move_label_version_mismatch(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    shard_b_path = Path(shard_paths["shard-b"])
    stale_sample = _make_sample(
        sample_id="sample-stale",
        move_label_version="move_label_v0",
    )
    write_training_sample_jsonl(shard_b_path, (stale_sample,))

    with pytest.raises(ValueError, match="move_label_version mismatch"):
        read_training_dataset(registry_path, shard_paths)


def test_read_training_dataset_preserves_registry_lineage(tmp_path: Path) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)

    dataset = read_training_dataset(registry_path, shard_paths)

    assert dataset.registry.source_checkpoint_ids == ("checkpoint-parent",)
    assert dataset.registry.source_selfplay_run_ids == (
        "selfplay-run-1",
        "selfplay-run-2",
    )
    assert dataset.registry.source_reanalyse_run_ids == ("reanalyse-run-1",)


def test_read_training_dataset_propagates_jsonl_line_number_errors(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    shard_b_path = Path(shard_paths["shard-b"])
    shard_b_path.write_text("{not-json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"line 1: malformed JSON"):
        read_training_dataset(registry_path, shard_paths)


def test_read_training_dataset_propagates_invalid_sample_errors_with_line_number(
    tmp_path: Path,
) -> None:
    registry_path, shard_paths = _write_fixture_dataset(tmp_path)
    shard_b_path = Path(shard_paths["shard-b"])
    payload = json.loads(shard_b_path.read_text(encoding="utf-8").strip())
    payload["legal_moves"] = []
    shard_b_path.write_text(
        json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"line 1: legal_moves must not be empty"):
        read_training_dataset(registry_path, shard_paths)
