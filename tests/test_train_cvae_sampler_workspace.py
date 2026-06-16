from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from hydra import compose, initialize_config_dir
from torch.utils.data import Subset

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.dataset import CVAESamplerDataset


def test_train_cvae_sampler_workspace_runs_and_writes_artifacts(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path.as_posix()}",
                "workspace.device=cpu",
                "dataset.processed_root=data/graspnet_pointcloud",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.log_interval=1",
                "train.val_interval=1",
                "train.save_interval=1",
                "train.overfit=true",
                "train.overfit_num_samples=4",
                "logging.wandb.enabled=false",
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
    assert "train/control_point_distance" in metrics_rows[0]
    assert "val/control_point_distance" in metrics_rows[0]
    assert "train/translation_l1" in metrics_rows[0]
    assert "val/translation_l1" in metrics_rows[0]


def test_train_cvae_sampler_workspace_applies_warmup_steps(tmp_path: Path) -> None:
    base_lr = 1.0e-3
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path.as_posix()}",
                "workspace.device=cpu",
                "dataset.processed_root=data/graspnet_pointcloud",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.log_interval=1",
                "train.val_interval=1",
                "train.save_interval=1",
                "train.overfit=true",
                "train.overfit_num_samples=4",
                "logging.wandb.enabled=false",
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


def test_train_cvae_sampler_workspace_overfit_uses_train_subset_for_validation(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path.as_posix()}",
                "workspace.device=cpu",
                "dataset.processed_root=data/graspnet_pointcloud",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.log_interval=1",
                "train.val_interval=1",
                "train.save_interval=1",
                "train.overfit=true",
                "train.overfit_num_samples=4",
                "logging.wandb.enabled=false",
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
    workspace.setup()

    assert workspace.train_loader is not None
    assert workspace.val_loader is not None
    assert workspace.train_loader.persistent_workers is False
    assert workspace.val_loader.persistent_workers is False

    train_dataset = workspace.train_loader.dataset
    val_dataset = workspace.val_loader.dataset
    assert isinstance(train_dataset, Subset)
    assert isinstance(val_dataset, Subset)
    assert len(train_dataset.indices) == 4
    assert train_dataset.indices == val_dataset.indices

    train_base = train_dataset.dataset
    val_base = val_dataset.dataset
    assert isinstance(train_base, CVAESamplerDataset)
    assert isinstance(val_base, CVAESamplerDataset)
    assert train_base.split == "train"
    assert val_base.split == "train"


def test_train_cvae_sampler_workspace_logs_to_wandb_when_enabled(tmp_path: Path, monkeypatch) -> None:
    calls: dict[str, object] = {"init": None, "logs": [], "finished": False}

    class FakeRun:
        def define_metric(self, *args, **kwargs) -> None:
            pass

        def log(self, metrics, step=None) -> None:
            calls["logs"].append((dict(metrics), step))

        def finish(self) -> None:
            calls["finished"] = True

    def fake_init(**kwargs):
        calls["init"] = kwargs
        return FakeRun()

    class FakeSettings:
        def __init__(self, *, console: str) -> None:
            self.console = console

    fake_wandb = types.SimpleNamespace(init=fake_init, Settings=FakeSettings)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path.as_posix()}",
                "workspace.device=cpu",
                "dataset.processed_root=data/graspnet_pointcloud",
                "train.batch_size=2",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.log_interval=1",
                "train.val_interval=1",
                "train.save_interval=1",
                "train.overfit=true",
                "train.overfit_num_samples=4",
                "logging.progress_bar=false",
                "logging.wandb.enabled=true",
                "logging.wandb.project=test-project",
                "logging.wandb.mode=disabled",
                "logging.wandb.console=false",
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
    workspace.run()

    assert calls["init"] is not None
    assert calls["init"]["project"] == "test-project"
    assert calls["init"]["mode"] == "disabled"
    assert calls["init"]["settings"].console == "off"
    assert calls["finished"] is True
    logged_metrics = [metrics for metrics, _step in calls["logs"]]
    assert any("train/loss" in metrics and "global_step" in metrics for metrics in logged_metrics)
    assert any("val/loss" in metrics and "monitor/value" in metrics for metrics in logged_metrics)


def test_train_cvae_sampler_workspace_auto_resumes_existing_output_dir(tmp_path: Path) -> None:
    common_overrides = [
        f"workspace.output_dir={tmp_path.as_posix()}",
        "workspace.device=cpu",
        "dataset.processed_root=data/graspnet_pointcloud",
        "train.batch_size=2",
        "train.num_workers=0",
        "train.log_interval=1",
        "train.val_interval=1",
        "train.save_interval=1",
        "train.overfit=true",
        "train.overfit_num_samples=4",
        "logging.progress_bar=false",
        "logging.wandb.enabled=false",
        "model.encoder.hidden_dims=[16,16,32,32]",
        "model.encoder.global_feature_dim=64",
        "model.encoder.use_batch_norm=false",
        "model.encoder.enable_input_transform=false",
        "model.encoder.enable_feature_transform=false",
        "model.latent_dim=8",
        "model.posterior_hidden_dims=[32,16]",
        "model.decoder_hidden_dims=[32,16]",
    ]

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        first_cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[*common_overrides, "train.max_epochs=1"],
        )
    first_summary = instantiate_workspace(first_cfg).run()

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        second_cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[*common_overrides, "train.max_epochs=2"],
        )
    second_summary = instantiate_workspace(second_cfg).run()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["epoch"] for row in metrics_rows] == [1.0, 2.0]
    assert second_summary["train"]["global_step"] > first_summary["train"]["global_step"]


def test_train_cvae_sampler_workspace_overwrite_restarts_existing_output_dir(tmp_path: Path) -> None:
    common_overrides = [
        f"workspace.output_dir={tmp_path.as_posix()}",
        "workspace.device=cpu",
        "dataset.processed_root=data/graspnet_pointcloud",
        "train.batch_size=2",
        "train.num_workers=0",
        "train.max_epochs=1",
        "train.log_interval=1",
        "train.val_interval=1",
        "train.save_interval=1",
        "train.overfit=true",
        "train.overfit_num_samples=4",
        "logging.progress_bar=false",
        "logging.wandb.enabled=false",
        "model.encoder.hidden_dims=[16,16,32,32]",
        "model.encoder.global_feature_dim=64",
        "model.encoder.use_batch_norm=false",
        "model.encoder.enable_input_transform=false",
        "model.encoder.enable_feature_transform=false",
        "model.latent_dim=8",
        "model.posterior_hidden_dims=[32,16]",
        "model.decoder_hidden_dims=[32,16]",
    ]

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        first_cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=common_overrides,
        )
    instantiate_workspace(first_cfg).run()
    (tmp_path / "stale.txt").write_text("stale", encoding="utf-8")

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        overwrite_cfg = compose(
            config_name="workspace/train_cvae_sampler_workspace",
            overrides=[*common_overrides, "checkpoint.overwrite=true"],
        )
    overwrite_summary = instantiate_workspace(overwrite_cfg).run()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    assert metrics_rows[0]["epoch"] == 1.0
    assert overwrite_summary["train"]["epochs"] == 1
    assert not (tmp_path / "stale.txt").exists()
