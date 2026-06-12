from __future__ import annotations

import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import Subset

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.dataset import EvaluatorDataset
from grasp6d_real.workspace.train_cvae_evaluator_workspace import TrainCVAEEvaluatorWorkspace


def _small_evaluator_overrides(tmp_path: Path) -> list[str]:
    return [
        f"workspace.output_dir={tmp_path.as_posix()}",
        "workspace.device=cpu",
        "train.batch_size=2",
        "train.num_workers=0",
        "train.max_epochs=1",
        "train.log_interval=1",
        "train.val_interval=1",
        "train.save_interval=1",
        "train.overfit=true",
        "train.overfit_num_samples=4",
        "model.encoder.hidden_dims=[16,16,32,32]",
        "model.encoder.global_feature_dim=64",
        "model.encoder.use_batch_norm=false",
        "model.encoder.enable_input_transform=false",
        "model.encoder.enable_feature_transform=false",
        "model.hidden_dims=[32,16]",
        "model.dropout=0.0",
        "scheduler.warmup_steps=2",
    ]


def test_train_cvae_evaluator_workspace_runs_and_writes_artifacts(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=_small_evaluator_overrides(tmp_path),
        )
    workspace = instantiate_workspace(cfg)
    summary = workspace.run()

    assert summary["workspace"] == "TrainCVAEEvaluatorWorkspace"
    assert summary["train"]["epochs"] == 1
    assert summary["train"]["global_step"] > 0
    assert (tmp_path / "resolved_config.yaml").is_file()
    assert (tmp_path / "metrics.jsonl").is_file()
    assert (tmp_path / "checkpoints" / "latest.pt").is_file()
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    latest = torch.load(tmp_path / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    best = torch.load(tmp_path / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert latest["best_metric"] == summary["train"]["best_metric"]
    assert latest["best_epoch"] == summary["train"]["best_epoch"]
    assert best["best_metric"] == summary["train"]["best_metric"]
    assert best["best_epoch"] == summary["train"]["best_epoch"]

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    metrics = metrics_rows[0]
    assert "train/loss" in metrics
    assert "val/loss" in metrics
    assert "train/bce_loss" in metrics
    assert "val/bce_loss" in metrics
    assert "train/accuracy" in metrics
    assert "val/accuracy" in metrics
    assert "train/auc" in metrics
    assert "val/auc" in metrics
    assert "train/lr" in metrics


def test_train_cvae_evaluator_workspace_overfit_uses_train_subset_for_validation(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=_small_evaluator_overrides(tmp_path),
        )
    workspace = instantiate_workspace(cfg)
    workspace.setup()

    assert workspace.train_loader is not None
    assert workspace.val_loader is not None

    train_dataset = workspace.train_loader.dataset
    val_dataset = workspace.val_loader.dataset
    assert isinstance(train_dataset, Subset)
    assert isinstance(val_dataset, Subset)
    assert len(train_dataset.indices) == 4
    assert train_dataset.indices == val_dataset.indices

    train_base = train_dataset.dataset
    val_base = val_dataset.dataset
    assert isinstance(train_base, EvaluatorDataset)
    assert isinstance(val_base, EvaluatorDataset)
    assert train_base.split == "train"
    assert val_base.split == "train"


def test_evaluator_binary_auc_handles_ties() -> None:
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    scores = torch.tensor([0.8, 0.8, 0.3, 0.1], dtype=torch.float32)

    auc = TrainCVAEEvaluatorWorkspace._binary_auc(labels, scores)

    assert auc == 0.625
