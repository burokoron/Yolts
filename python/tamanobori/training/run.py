from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch.nn as nn
from torch.optim import Optimizer

from tamanobori.data import DatasetSampler
from tamanobori.training.batch_builder import RustFeatureProvider
from tamanobori.training.run_log import (
    PathLike,
    TrainingRunLog,
    build_training_run_log,
    write_training_run_log_json,
)
from tamanobori.training.trainer import (
    TrainingEpochResult,
    TrainingStepConfig,
    train_one_epoch,
)


@dataclass(frozen=True)
class TrainingRunResult:
    epoch_result: TrainingEpochResult
    run_log: TrainingRunLog
    run_log_path: Path


def train_one_epoch_with_run_log(
    network: nn.Module,
    optimizer: Optimizer,
    sampler: DatasetSampler,
    feature_provider: RustFeatureProvider,
    *,
    training_run_id: str,
    config_id: str,
    phase_id: str,
    start_time: str,
    run_log_path: PathLike,
    epoch: int = 0,
    initial_global_step: int = 0,
    config: TrainingStepConfig | None = None,
    end_time: str | None = None,
    input_checkpoint_id: str | None = None,
    output_checkpoint_ids: Iterable[str] = (),
    dataset_ids: Iterable[str] = (),
    warnings: Iterable[str] = (),
    errors: Iterable[str] = (),
) -> TrainingRunResult:
    """Run one training epoch and persist a v0 ``TrainingRunLog`` on success.

    Delegates training to ``train_one_epoch``. If training raises, no run log is
    written and optimizer steps that already succeeded are not rolled back. After
    a successful epoch, builds the log via ``build_training_run_log`` and writes
    JSON to ``run_log_path``; parent directories are created as needed. Failures
    while writing the log propagate without rolling back optimizer steps.
    """
    epoch_result = train_one_epoch(
        network,
        optimizer,
        sampler,
        feature_provider,
        epoch=epoch,
        initial_global_step=initial_global_step,
        config=config,
    )

    run_log = build_training_run_log(
        training_run_id=training_run_id,
        config_id=config_id,
        phase_id=phase_id,
        start_time=start_time,
        epoch_results=(epoch_result,),
        end_time=end_time,
        input_checkpoint_id=input_checkpoint_id,
        output_checkpoint_ids=output_checkpoint_ids,
        dataset_ids=dataset_ids,
        warnings=warnings,
        errors=errors,
    )

    resolved_path = Path(run_log_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    write_training_run_log_json(resolved_path, run_log)

    return TrainingRunResult(
        epoch_result=epoch_result,
        run_log=run_log,
        run_log_path=resolved_path,
    )
