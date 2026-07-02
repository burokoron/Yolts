from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tamanobori.data import (
    DatasetSampler,
    DatasetSamplerConfig,
    SparseMoveDistribution,
)
from tamanobori.network import BakuretsuTamanoboriNetwork
from tamanobori.training import (
    RustFeatureProvider,
    TrainingStepConfig,
    read_training_run_log_json,
    train_one_epoch,
    train_one_epoch_with_run_log,
)
from tamanobori.versions import MOVE_LABEL_SIZE
from training_helpers import make_training_sample, small_network_config


def _policy_samples(count: int):
    legal_moves = (0, MOVE_LABEL_SIZE - 1)
    return tuple(
        make_training_sample(
            sample_id=f"sample-{index}",
            legal_moves=legal_moves,
            policy_normal_target=SparseMoveDistribution(
                moves=legal_moves,
                probs=(0.7, 0.3),
            ),
        )
        for index in range(count)
    )


def _epoch_training_setup(
    *,
    sample_count: int = 4,
    batch_size: int = 2,
):
    samples = _policy_samples(sample_count)
    sampler = DatasetSampler(
        samples,
        DatasetSamplerConfig(batch_size=batch_size, shuffle=False),
    )
    network = BakuretsuTamanoboriNetwork(small_network_config())
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    provider = RustFeatureProvider()
    return network, optimizer, sampler, provider


def test_train_one_epoch_with_run_log_writes_json_and_returns_matching_log(
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup()
    run_log_path = tmp_path / "nested" / "runs" / "run_log.json"

    result = train_one_epoch_with_run_log(
        network,
        optimizer,
        sampler,
        provider,
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        run_log_path=run_log_path,
        end_time="2026-07-03T01:00:00Z",
        input_checkpoint_id="ckpt-input",
        output_checkpoint_ids=("ckpt-output",),
        dataset_ids=("dataset-a",),
        warnings=("warn-1",),
        errors=("err-1",),
    )

    assert result.run_log_path == run_log_path
    assert run_log_path.is_file()

    loaded = read_training_run_log_json(run_log_path)
    assert loaded == result.run_log

    assert result.run_log.training_run_id == "run-1"
    assert result.run_log.config_id == "config-1"
    assert result.run_log.phase_id == "phase-1"
    assert result.run_log.start_time == "2026-07-03T00:00:00Z"
    assert result.run_log.end_time == "2026-07-03T01:00:00Z"
    assert result.run_log.input_checkpoint_id == "ckpt-input"
    assert result.run_log.output_checkpoint_ids == ("ckpt-output",)
    assert result.run_log.dataset_ids == ("dataset-a",)
    assert result.run_log.warnings == ("warn-1",)
    assert result.run_log.errors == ("err-1",)

    assert (
        result.epoch_result.num_optimizer_steps == result.run_log.total_optimizer_steps
    )
    assert result.epoch_result.num_samples == result.run_log.total_seen_samples
    assert result.run_log.total_seen_positions == result.run_log.total_seen_samples
    assert "train/loss_total" in result.run_log.metrics


def test_train_one_epoch_with_run_log_forwards_epoch_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup()
    epoch = 2
    initial_global_step = 7
    config = TrainingStepConfig(grad_clip_norm=0.5)
    captured: list[dict[str, object]] = []

    def spy_train_one_epoch(*args, **kwargs):
        captured.append(
            {
                "epoch": kwargs["epoch"],
                "initial_global_step": kwargs["initial_global_step"],
                "config": kwargs["config"],
            }
        )
        return train_one_epoch(*args, **kwargs)

    monkeypatch.setattr(
        "tamanobori.training.run.train_one_epoch",
        spy_train_one_epoch,
    )

    result = train_one_epoch_with_run_log(
        network,
        optimizer,
        sampler,
        provider,
        training_run_id="run-1",
        config_id="config-1",
        phase_id="phase-1",
        start_time="2026-07-03T00:00:00Z",
        run_log_path=tmp_path / "run_log.json",
        epoch=epoch,
        initial_global_step=initial_global_step,
        config=config,
    )

    assert len(captured) == 1
    assert captured[0]["epoch"] == epoch
    assert captured[0]["initial_global_step"] == initial_global_step
    assert captured[0]["config"] is config
    assert result.epoch_result.epoch == epoch
    assert result.epoch_result.initial_global_step == initial_global_step


def test_train_one_epoch_with_run_log_does_not_write_log_on_training_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup()
    run_log_path = tmp_path / "nested" / "run_log.json"

    def failing_train_one_epoch(*_args, **_kwargs):
        msg = "synthetic training failure"
        raise ValueError(msg)

    monkeypatch.setattr(
        "tamanobori.training.run.train_one_epoch",
        failing_train_one_epoch,
    )

    with pytest.raises(ValueError, match="synthetic training failure"):
        train_one_epoch_with_run_log(
            network,
            optimizer,
            sampler,
            provider,
            training_run_id="run-1",
            config_id="config-1",
            phase_id="phase-1",
            start_time="2026-07-03T00:00:00Z",
            run_log_path=run_log_path,
        )

    assert not run_log_path.exists()
    assert not run_log_path.parent.exists()


def test_train_one_epoch_with_run_log_propagates_log_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    network, optimizer, sampler, provider = _epoch_training_setup()
    run_log_path = tmp_path / "run_log.json"
    before = {
        name: param.detach().clone() for name, param in network.named_parameters()
    }

    def failing_write_training_run_log_json(_path, _log):
        msg = "synthetic log write failure"
        raise OSError(msg)

    monkeypatch.setattr(
        "tamanobori.training.run.write_training_run_log_json",
        failing_write_training_run_log_json,
    )

    with pytest.raises(OSError, match="synthetic log write failure"):
        train_one_epoch_with_run_log(
            network,
            optimizer,
            sampler,
            provider,
            training_run_id="run-1",
            config_id="config-1",
            phase_id="phase-1",
            start_time="2026-07-03T00:00:00Z",
            run_log_path=run_log_path,
        )

    after = {name: param.detach().clone() for name, param in network.named_parameters()}
    changed = any(not torch.equal(before[name], after[name]) for name in before)
    assert changed
    assert not run_log_path.exists()
