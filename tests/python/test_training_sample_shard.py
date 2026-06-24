from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tamanobori.data import (
    SparseMoveDistribution,
    SparseMoveValues,
    TargetLossWeights,
    TrainingSample,
    read_training_sample_jsonl,
    training_sample_from_dict,
    training_sample_to_dict,
    write_training_sample_jsonl,
)
from tamanobori.versions import FEATURE_VERSION, MOVE_LABEL_SIZE, MOVE_LABEL_VERSION


def _make_sample(
    *,
    sample_id: str = "sample-1",
    features_ref: str | None = None,
    legal_moves: tuple[int, ...] = (0, MOVE_LABEL_SIZE - 1),
    policy_normal_target: SparseMoveDistribution | None = None,
    policy_style_target: SparseMoveDistribution | None = None,
    q_normal_result_target: SparseMoveValues | None = None,
    q_nyugyoku_target: SparseMoveValues | None = None,
    outcome_cause_target: int | None = None,
    moves_left_target: float | None = None,
    sample_weight: float = 1.0,
    loss_weights: TargetLossWeights | None = None,
    side_to_move: int = 0,
    feature_version: str = FEATURE_VERSION,
    move_label_version: str = MOVE_LABEL_VERSION,
    tags: tuple[str, ...] = ("normal_mode",),
) -> TrainingSample:
    return TrainingSample(
        sample_id=sample_id,
        features_ref=features_ref,
        sfen="lnsgkgsnl/1r5b1/p1pppp1pp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
        side_to_move=side_to_move,
        legal_moves=legal_moves,
        policy_normal_target=policy_normal_target,
        policy_style_target=policy_style_target,
        q_normal_result_target=q_normal_result_target,
        q_nyugyoku_target=q_nyugyoku_target,
        outcome_cause_target=outcome_cause_target,
        moves_left_target=moves_left_target,
        sample_weight=sample_weight,
        loss_weights=loss_weights or TargetLossWeights(),
        source="selfplay",
        source_game_id="game-1",
        source_step_index=0,
        source_ply=10,
        absolute_ply=10,
        terminal_ply=120,
        model_version="model-v0",
        feature_version=feature_version,
        move_label_version=move_label_version,
        search_config_id="search-v0",
        mode_id="normal",
        target_policy_head="normal",
        start_position_source="initial",
        tags=tags,
    )


def _policy_target(
    moves: tuple[int, ...],
    probs: tuple[float, ...],
) -> SparseMoveDistribution:
    return SparseMoveDistribution(moves=moves, probs=probs)


def _q_target(
    moves: tuple[int, ...],
    values: tuple[float, ...],
) -> SparseMoveValues:
    return SparseMoveValues(moves=moves, values=values)


def _full_target_sample() -> TrainingSample:
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return _make_sample(
        sample_id="full-target",
        features_ref="features/full-target.npz",
        legal_moves=legal_moves,
        policy_normal_target=_policy_target(legal_moves, (0.6, 0.4)),
        policy_style_target=_policy_target((0,), (1.0,)),
        q_normal_result_target=_q_target((0,), (1.0,)),
        q_nyugyoku_target=_q_target((MOVE_LABEL_SIZE - 1,), (0.0,)),
        outcome_cause_target=0,
        moves_left_target=math.log1p(50),
        loss_weights=TargetLossWeights(
            policy_normal=0.8,
            policy_style=0.2,
            q_normal_result=1.5,
            q_nyugyoku=0.5,
            outcome=1.0,
            moves_left=0.25,
        ),
        tags=("normal_mode", "reanalyse"),
    )


def _missing_target_sample() -> TrainingSample:
    return _make_sample(sample_id="missing-target")


def test_training_sample_to_dict_from_dict_round_trips_full_targets() -> None:
    sample = _full_target_sample()

    restored = training_sample_from_dict(training_sample_to_dict(sample))

    assert restored == sample


def test_training_sample_to_dict_from_dict_round_trips_missing_targets() -> None:
    sample = _missing_target_sample()

    restored = training_sample_from_dict(training_sample_to_dict(sample))

    assert restored == sample


def test_write_read_training_sample_jsonl_preserves_order_and_content(
    tmp_path: Path,
) -> None:
    samples = (
        _full_target_sample(),
        _missing_target_sample(),
        _make_sample(sample_id="sample-3", features_ref="features/sample-3.npz"),
    )
    path = tmp_path / "samples.jsonl"

    written = write_training_sample_jsonl(path, samples)
    restored = read_training_sample_jsonl(path)

    assert written == 3
    assert restored == samples


def test_write_training_sample_jsonl_uses_lf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    write_training_sample_jsonl(path, (_missing_target_sample(),))

    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")


def test_read_training_sample_jsonl_returns_empty_tuple_for_empty_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    assert read_training_sample_jsonl(path) == ()


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda payload: payload | {"feature_version": "feature_v0"},
            "feature_version mismatch",
        ),
        (
            lambda payload: (
                payload
                | {
                    "policy_normal_target": {
                        "moves": [1],
                        "probs": [1.0],
                    }
                }
            ),
            "contains illegal moves",
        ),
        (
            lambda payload: payload | {"legal_moves": []},
            "must not be empty",
        ),
    ],
)
def test_training_sample_from_dict_rejects_invalid_samples(
    mutator,
    match: str,
) -> None:
    payload = training_sample_to_dict(_full_target_sample())

    with pytest.raises(ValueError, match=match):
        training_sample_from_dict(mutator(payload))


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda payload: {
                key: value for key, value in payload.items() if key != "sample_id"
            },
            "missing keys",
        ),
        (
            lambda payload: payload | {"unexpected": "value"},
            "unknown keys",
        ),
        (
            lambda payload: payload | {"policy_normal_target": "bad"},
            "policy_normal_target must be an object or null",
        ),
        (
            lambda payload: (
                payload
                | {
                    "policy_normal_target": {
                        "moves": [0],
                    }
                }
            ),
            "policy_normal_target missing keys",
        ),
        (
            lambda payload: (
                payload
                | {
                    "policy_normal_target": {
                        "moves": [0],
                        "probs": [1.0],
                        "extra": 1,
                    }
                }
            ),
            "policy_normal_target unknown keys",
        ),
        (
            lambda payload: (
                payload
                | {
                    "q_normal_result_target": {
                        "moves": "bad",
                        "values": [0.0],
                    }
                }
            ),
            "q_normal_result_target.moves must be an array",
        ),
        (
            lambda payload: (
                payload
                | {
                    "loss_weights": {
                        "policy_normal": 1.0,
                        "policy_style": 1.0,
                        "q_normal_result": 1.0,
                        "q_nyugyoku": 1.0,
                        "outcome": 1.0,
                    }
                }
            ),
            "loss_weights missing keys",
        ),
        (
            lambda payload: (
                payload
                | {
                    "loss_weights": {
                        "policy_normal": 1.0,
                        "policy_style": 1.0,
                        "q_normal_result": 1.0,
                        "q_nyugyoku": 1.0,
                        "outcome": 1.0,
                        "moves_left": 1.0,
                        "extra": 1.0,
                    }
                }
            ),
            "loss_weights unknown keys",
        ),
    ],
)
def test_training_sample_from_dict_rejects_malformed_payload(
    mutator, match: str
) -> None:
    payload = training_sample_to_dict(_full_target_sample())

    with pytest.raises(ValueError, match=match):
        training_sample_from_dict(mutator(payload))


def test_read_training_sample_jsonl_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text("{not-json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"line 1: malformed JSON"):
        read_training_sample_jsonl(path)


def test_read_training_sample_jsonl_includes_line_number_for_invalid_sample(
    tmp_path: Path,
) -> None:
    valid = training_sample_to_dict(_missing_target_sample())
    invalid = training_sample_to_dict(_full_target_sample())
    invalid["legal_moves"] = []
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        json.dumps(valid, separators=(",", ":"))
        + "\n"
        + json.dumps(invalid, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"line 2: legal_moves must not be empty"):
        read_training_sample_jsonl(path)
