from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir

from grasp6d_real.common.config import config_root, instantiate_workspace


def test_train_cvae_sampler_workspace_runs_and_writes_artifacts(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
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
                "model.latent_dim=8",
                "model.posterior_hidden_dims=[32,16]",
                "model.decoder_hidden_dims=[32,16]",
            ],
        )
    workspace = instantiate_workspace(cfg)
    summary = workspace.run()

    assert summary["workspace"] == "TrainCVAESamplerWorkspace"
    assert summary["train"]["epochs"] == 1
    assert summary["train"]["global_step"] > 0
    assert (tmp_path / "resolved_config.yaml").is_file()
    assert (tmp_path / "metrics.jsonl").is_file()
    assert (tmp_path / "checkpoints" / "latest.pt").is_file()
    assert (tmp_path / "checkpoints" / "best.pt").is_file()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    assert "train/loss" in metrics_rows[0]
    assert "val/loss" in metrics_rows[0]
    assert "train/lr" in metrics_rows[0]


def test_train_cvae_sampler_workspace_applies_warmup_steps(tmp_path: Path) -> None:
    base_lr = 1.0e-3
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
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
                f"optimizer.lr={base_lr}",
                "scheduler.name=cosine",
                "scheduler.warmup_steps=10",
                "model.encoder.hidden_dims=[16,16,32,32]",
                "model.encoder.global_feature_dim=64",
                "model.encoder.use_batch_norm=false",
                "model.encoder.enable_input_transform=false",
                "model.encoder.enable_feature_transform=false",
                "model.latent_dim=2",
                "model.posterior_hidden_dims=[32,16]",
                "model.decoder_hidden_dims=[32,16]",
            ],
        )
    workspace = instantiate_workspace(cfg)
    workspace.run()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    lr_value = float(metrics_rows[0]["train/lr"])
    assert lr_value > 0.0
    assert lr_value < base_lr
