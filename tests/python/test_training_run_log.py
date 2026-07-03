from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from tamanobori.training import (
    TrainingEpochResult,
    TrainingEpochStepResult,
    TrainingRunLog,
    TrainingStepMetrics,
    TrainingStepResult,
    build_training_run_log,
    read_training_run_log_json,
    training_run_log_from_dict,
    training_run_log_to_dict,
    write_training_run_log_json,
)


def _step_metrics(
    *,
    total: float = 1.0,
    policy_normal: float | None = 0.5,
    policy_style: float | None = None,
    q_normal_result: float | None = None,
    q_nyugyoku: float | None = None,
    outcome: float | None = None,
    moves_left: float | None = None,
) -> TrainingStepResult:
    return TrainingStepResult(
        metrics=TrainingStepMetrics(
            total=total,
            policy_normal=policy_normal,
            policy_style=policy_style,
            q_normal_result=q_normal_result,
            q_nyugyoku=q_nyugyoku,
            outcome=outcome,
            moves_left=moves_left,
        ),
        grad_norm=0.1,
    )


def _epoch_step(
    *,
    global_step: int,
    num_samples: int,
    source_counts: dict[str, int],
    mode_counts: dict[str, int] | None = None,
    outcome_counts: dict[str, int] | None = None,
    start_position_source_counts: dict[str, int] | None = None,
    tag_counts: dict[str, int] | None = None,
    result: TrainingStepResult | None = None,
) -> TrainingEpochStepResult:
    return TrainingEpochStepResult(
        epoch=0,
        batch_index=global_step,
        global_step=global_step,
        num_samples=num_samples,
        source_counts=source_counts,
        mode_counts=mode_counts or {"normal": num_samples},
        outcome_counts=outcome_counts or {"missing": num_samples},
        start_position_source_counts=start_position_source_counts
        or {"initial": num_samples},
        tag_counts=tag_counts or {},
        result=result or _step_metrics(total=1.0 + global_step),
    )


def _epoch_result(*steps: TrainingEpochStepResult) -> TrainingEpochResult:
    num_optimizer_steps = len(steps)
    num_samples = sum(step.num_samples for step in steps)
    next_global_step = steps[-1].global_step + 1 if steps else 0
    return TrainingEpochResult(
        epoch=0,
        initial_global_step=steps[0].global_step if steps else 0,
        next_global_step=next_global_step,
        num_optimizer_steps=num_optimizer_steps,
        num_samples=num_samples,
        steps=steps,
    )


def test_build_training_run_log_creates_loss_and_batch_ratio_metrics() -> None:
    epoch_result = _epoch_result(
        _epoch_step(
            global_step=0,
            num_samples=2,
            source_counts={"selfplay": 1, "reanalyse": 1},
            mode_counts={"normal": 1, "missing": 1},
            outcome_counts={"win_normal": 1, "missing": 1},
            start_position_source_counts={"initial": 1, "missing": 1},
            result=_step_metrics(total=1.0, policy_normal=0.4),
        ),
        _epoch_step(
            global_step=1,
            num_samples=1,
            source_counts={"selfplay": 1},
            mode_counts={"nyugyoku": 1},
            outcome_counts={"loss_normal": 1},
            start_position_source_counts={"tsume": 1},
            result=_step_metrics(total=2.0, policy_normal=0.6),
        ),
    )

    log = build_training_run_log(
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        epoch_results=(epoch_result,),
    )

    assert log.total_optimizer_steps == 2
    assert log.total_seen_samples == 3
    assert log.total_seen_positions == 3

    assert log.metrics["train/loss_total"] == ((0, 1.0), (1, 2.0))
    assert log.metrics["train/loss_policy_normal"] == ((0, 0.4), (1, 0.6))
    assert "train/loss_policy_style" not in log.metrics

    ratio_step = 1
    assert math.isclose(
        log.metrics["batch/source_ratio/selfplay"][0][1],
        2 / 3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert log.metrics["batch/source_ratio/selfplay"][0][0] == ratio_step
    assert math.isclose(
        log.metrics["batch/source_ratio/reanalyse"][0][1],
        1 / 3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        log.metrics["batch/mode_ratio/missing"][0][1],
        1 / 3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        log.metrics["batch/outcome_ratio/missing"][0][1],
        1 / 3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        log.metrics["batch/start_position_source_ratio/missing"][0][1],
        1 / 3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


def test_build_training_run_log_emits_tag_ratio_metrics() -> None:
    epoch_result = _epoch_result(
        _epoch_step(
            global_step=0,
            num_samples=2,
            source_counts={"selfplay": 2},
            tag_counts={"boost": 1, "opening": 1},
        ),
        _epoch_step(
            global_step=1,
            num_samples=1,
            source_counts={"selfplay": 1},
            tag_counts={"boost": 2},
        ),
    )

    log = build_training_run_log(
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        epoch_results=(epoch_result,),
    )

    total_seen_samples = 3
    merged_boost_count = 3
    merged_opening_count = 1
    ratio_step = 1

    assert log.total_seen_samples == total_seen_samples
    assert log.metrics["batch/tag_ratio/boost"][0][0] == ratio_step
    assert math.isclose(
        log.metrics["batch/tag_ratio/boost"][0][1],
        merged_boost_count / total_seen_samples,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert log.metrics["batch/tag_ratio/opening"][0][0] == ratio_step
    assert math.isclose(
        log.metrics["batch/tag_ratio/opening"][0][1],
        merged_opening_count / total_seen_samples,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


def test_build_training_run_log_omits_none_head_loss_metrics() -> None:
    epoch_result = _epoch_result(
        _epoch_step(
            global_step=0,
            num_samples=1,
            source_counts={"selfplay": 1},
            result=_step_metrics(
                total=1.0,
                policy_normal=None,
                policy_style=None,
            ),
        ),
    )

    log = build_training_run_log(
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        epoch_results=(epoch_result,),
    )

    assert log.metrics["train/loss_total"] == ((0, 1.0),)
    assert "train/loss_policy_normal" not in log.metrics
    assert "train/loss_policy_style" not in log.metrics


def test_training_run_log_json_round_trip(tmp_path: Path) -> None:
    epoch_result = _epoch_result(
        _epoch_step(
            global_step=3,
            num_samples=2,
            source_counts={"selfplay": 2},
        ),
    )
    original = build_training_run_log(
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        end_time="2026-07-03T01:00:00Z",
        input_checkpoint_id="ckpt-0",
        output_checkpoint_ids=("ckpt-1",),
        dataset_ids=("dataset-a",),
        epoch_results=(epoch_result,),
        warnings=("warn-1",),
        errors=(),
    )

    payload = training_run_log_to_dict(original)
    restored = training_run_log_from_dict(payload)
    assert restored == original

    path = tmp_path / "run_log.json"
    write_training_run_log_json(path, original)
    loaded = read_training_run_log_json(path)
    assert loaded == original


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda log: replace(log, training_run_id=""),
            "training_run_id must not be empty",
        ),
        (
            lambda log: replace(log, total_optimizer_steps=-1),
            "total_optimizer_steps must be non-negative",
        ),
        (
            lambda log: replace(
                log,
                metrics={"train/loss_total": ((-1, 1.0),)},
            ),
            "metric 'train/loss_total' step must be non-negative",
        ),
        (
            lambda log: replace(
                log,
                metrics={"train/loss_total": ((0, float("nan")),)},
            ),
            "metric 'train/loss_total' value must be finite",
        ),
    ],
)
def test_training_run_log_validate_rejects_invalid_values(
    mutator,
    match: str,
) -> None:
    log = TrainingRunLog(
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        end_time=None,
        input_checkpoint_id=None,
        output_checkpoint_ids=(),
        dataset_ids=(),
        total_optimizer_steps=1,
        total_seen_samples=1,
        total_seen_positions=1,
        metrics={"train/loss_total": ((0, 1.0),)},
        warnings=(),
        errors=(),
    )
    invalid = mutator(log)

    with pytest.raises(ValueError, match=match):
        invalid.validate()


def test_training_run_log_from_dict_rejects_invalid_metric_payload() -> None:
    empty_epoch = TrainingEpochResult(
        epoch=0,
        initial_global_step=0,
        next_global_step=0,
        num_optimizer_steps=0,
        num_samples=0,
        steps=(),
    )
    payload = training_run_log_to_dict(
        build_training_run_log(
            training_run_id="run-1",
            config_id="config-1",
            phase_id="phase-1",
            start_time="2026-07-03T00:00:00Z",
            epoch_results=(empty_epoch,),
        )
    )
    payload["metrics"] = {"train/loss_total": [[0, "bad"]]}

    with pytest.raises(ValueError, match="must be a number"):
        training_run_log_from_dict(payload)
