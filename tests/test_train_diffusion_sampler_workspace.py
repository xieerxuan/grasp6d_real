from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from torch.utils.data import Subset

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.dataset import CVAESamplerDataset


def _tiny_diffusion_overfit_overrides(tmp_path: Path) -> list[str]:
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
        "logging.progress_bar=false",
        "logging.wandb.enabled=false",
        "scheduler.name=none",
        "algorithm.diffusion.num_train_timesteps=4",
        "model.encoder.hidden_dims=[8,8,16,16]",
        "model.encoder.global_feature_dim=32",
        "model.encoder.use_batch_norm=false",
        "model.encoder.enable_input_transform=false",
        "model.encoder.enable_feature_transform=false",
        "model.time_embedding_dim=16",
        "model.grasp_embedding_dim=16",
        "model.denoiser_hidden_dims=[32,16]",
    ]


def test_train_diffusion_sampler_overfit_config_instantiates_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/train_diffusion_sampler_overfit_workspace")

    workspace = instantiate_workspace(cfg)

    assert workspace.__class__.__name__ == "TrainDiffusionSamplerWorkspace"
    assert cfg.train.overfit is True
    assert cfg.train.overfit_num_samples == 16
    assert cfg.train.max_epochs <= 20
    assert cfg.logging.wandb.enabled is False
    assert cfg.algorithm.diffusion.num_train_timesteps == 100


def test_train_diffusion_sampler_workspace_runs_and_writes_artifacts(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_diffusion_sampler_overfit_workspace",
            overrides=_tiny_diffusion_overfit_overrides(tmp_path),
        )

    workspace = instantiate_workspace(cfg)
    summary = workspace.run()

    assert summary["workspace"] == "TrainDiffusionSamplerWorkspace"
    assert summary["train"]["epochs"] == 1
    assert summary["train"]["global_step"] > 0
    assert (tmp_path / "resolved_config.yaml").is_file()
    assert (tmp_path / "normalization.json").is_file()
    assert (tmp_path / "metrics.jsonl").is_file()
    assert (tmp_path / "checkpoints" / "latest.pt").is_file()
    assert (tmp_path / "checkpoints" / "best.pt").is_file()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    assert "train/loss" in metrics_rows[0]
    assert "val/loss" in metrics_rows[0]
    assert "train/lr" in metrics_rows[0]
    assert "train/eps_mse" in metrics_rows[0]
    assert "val/eps_mse" in metrics_rows[0]
    assert "train/x0_l1" in metrics_rows[0]
    assert "val/x0_l1" in metrics_rows[0]
    assert "train/control_point_distance_x0" in metrics_rows[0]
    assert "val/control_point_distance_x0" in metrics_rows[0]
    assert "train/translation_l1_x0" in metrics_rows[0]
    assert "val/translation_l1_x0" in metrics_rows[0]
    assert "train/width_l1_x0" in metrics_rows[0]
    assert "val/width_l1_x0" in metrics_rows[0]


def test_train_diffusion_sampler_workspace_overfit_uses_train_subset_for_validation(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_diffusion_sampler_overfit_workspace",
            overrides=_tiny_diffusion_overfit_overrides(tmp_path),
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
    assert (tmp_path / "normalization.json").is_file()
