from __future__ import annotations

import json
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import BatchSampler
from torch.utils.data import Subset

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.dataset import BalancedEvaluatorDataset, EvaluatorDataset
from grasp6d_real.dataset.generated_evaluator_dataset import (
    GENERATED_EVALUATOR_FORMAT_VERSION,
    GeneratedEvaluatorRecord,
)
from grasp6d_real.workspace.train_cvae_evaluator_workspace import (
    BalancedEvaluatorBatchSampler,
    ShardBatchSampler,
    TrainCVAEEvaluatorWorkspace,
)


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
        "logging.progress_bar=false",
        "logging.wandb.enabled=false",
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
    assert isinstance(train_base, EvaluatorDataset)
    assert isinstance(val_base, EvaluatorDataset)
    assert train_base.split == "train"
    assert val_base.split == "train"


def test_train_cvae_evaluator_workspace_uses_shard_batch_sampler_when_enabled(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path.as_posix()}",
                "workspace.device=cpu",
                "train.batch_size=8",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.shard_batch_sampler=true",
                "train.max_cached_shards=4",
                "logging.progress_bar=false",
                "logging.wandb.enabled=false",
                "model.encoder.hidden_dims=[16,16,32,32]",
                "model.encoder.global_feature_dim=64",
                "model.encoder.use_batch_norm=false",
                "model.encoder.enable_input_transform=false",
                "model.encoder.enable_feature_transform=false",
                "model.hidden_dims=[32,16]",
                "model.dropout=0.0",
            ],
        )
    workspace = instantiate_workspace(cfg)
    workspace.setup()

    assert workspace.train_loader is not None
    assert isinstance(workspace.train_loader.batch_sampler, ShardBatchSampler)
    assert isinstance(workspace.train_loader.dataset, EvaluatorDataset)
    assert workspace.train_loader.dataset.reader.max_cached_shards == 4


def test_train_cvae_evaluator_workspace_disables_shard_batch_sampler_in_overfit(tmp_path: Path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=_small_evaluator_overrides(tmp_path),
        )
    workspace = instantiate_workspace(cfg)
    workspace.setup()

    assert workspace.train_loader is not None
    assert not isinstance(workspace.train_loader.batch_sampler, ShardBatchSampler)
    assert isinstance(workspace.train_loader.batch_sampler, BatchSampler)


def _write_generated_fixture(root: Path, *, num_points: int = 1024) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir()
    points = np.zeros((2, num_points, 3), dtype=np.float32)
    grasp = np.zeros((2, 10), dtype=np.float32)
    grasp[:, 3] = 1.0
    grasp[:, 7] = 1.0
    grasp[:, 9] = 0.04
    np.savez_compressed(
        root / "shards" / "shard_000000.npz",
        sample_id=np.asarray(["scene_0000_0000_object_001_gen_0000", "scene_0000_0000_object_001_gen_0001"]),
        source_sample_id=np.asarray(["scene_0000_0000_object_001", "scene_0000_0000_object_001"]),
        scene_id=np.asarray(["scene_0000", "scene_0000"]),
        frame_id=np.asarray(["0000", "0000"]),
        camera=np.asarray(["realsense", "realsense"]),
        object_id=np.asarray([1, 1], dtype=np.int32),
        points_local=points,
        grasp=grasp,
        label=np.asarray([0.0, 0.0], dtype=np.float32),
        label_reason=np.asarray(["collision", "far_from_gt"]),
        sampler_score=np.asarray([1.0, 1.0], dtype=np.float32),
        collision=np.asarray([True, False], dtype=bool),
        empty=np.asarray([False, False], dtype=bool),
        inner_count=np.asarray([3, 5], dtype=np.int32),
        nearest_gt_distance=np.asarray([0.1, 0.09], dtype=np.float32),
        nearest_gt_rotation_error=np.asarray([1.0, 1.2], dtype=np.float32),
        nearest_gt_width_error=np.asarray([0.05, 0.05], dtype=np.float32),
        nearest_gt_score=np.asarray([0.2, 0.2], dtype=np.float32),
    )
    records = [
        GeneratedEvaluatorRecord(
            sample_id=f"scene_0000_0000_object_001_gen_{index:04d}",
            source_sample_id="scene_0000_0000_object_001",
            shard_id=0,
            shard_path="shards/shard_000000.npz",
            sample_offset=index,
            scene_id="scene_0000",
            split="train",
            frame_id="0000",
            camera="realsense",
            object_id=1,
            label=0.0,
            label_reason="collision" if index == 0 else "far_from_gt",
        )
        for index in range(2)
    ]
    (root / "index.jsonl").write_text(
        "\n".join(json.dumps(asdict(record), ensure_ascii=True, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
    (root / "meta.json").write_text(
        json.dumps(
            {
                "dataset_format_version": GENERATED_EVALUATOR_FORMAT_VERSION,
                "camera": "realsense",
                "num_points": num_points,
                "num_samples": 2,
                "gripper_depth": 0.02,
                "gripper_height": 0.02,
            },
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )


def test_train_cvae_evaluator_workspace_uses_balanced_dataset_when_generated_enabled(tmp_path: Path) -> None:
    generated_root = tmp_path / "generated"
    _write_generated_fixture(generated_root)

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[
                f"workspace.output_dir={(tmp_path / 'out').as_posix()}",
                "workspace.device=cpu",
                "train.batch_size=8",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.shard_batch_sampler=true",
                "logging.progress_bar=false",
                "logging.wandb.enabled=false",
                "dataset.generated.enabled=true",
                f"dataset.generated.root={generated_root.as_posix()}",
                "dataset.generated.max_samples=2",
                "dataset.generated.balanced.epoch_size=64",
                "model.encoder.hidden_dims=[16,16,32,32]",
                "model.encoder.global_feature_dim=64",
                "model.encoder.use_batch_norm=false",
                "model.encoder.enable_input_transform=false",
                "model.encoder.enable_feature_transform=false",
                "model.hidden_dims=[32,16]",
                "model.dropout=0.0",
            ],
        )
    workspace = instantiate_workspace(cfg)
    workspace.setup()

    assert workspace.train_loader is not None
    assert isinstance(workspace.train_loader.dataset, BalancedEvaluatorDataset)
    assert len(workspace.train_loader.dataset) == 64
    assert isinstance(workspace.train_loader.batch_sampler, BalancedEvaluatorBatchSampler)
    batch = next(iter(workspace.train_loader))
    positive_count = int((batch["label"] > 0.5).sum().item())
    negative_count = int((batch["label"] < 0.5).sum().item())
    assert positive_count == negative_count == 4
    assert batch["balanced_source"].count("positive") == 4
    assert batch["balanced_source"].count("generated_negative") == 2
    assert batch["balanced_source"].count("synthetic_negative") == 2


def test_balanced_evaluator_batch_sampler_keeps_expected_source_mix(tmp_path: Path) -> None:
    generated_root = tmp_path / "generated"
    _write_generated_fixture(generated_root)

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[
                f"workspace.output_dir={(tmp_path / 'out').as_posix()}",
                "workspace.device=cpu",
                "train.batch_size=8",
                "train.num_workers=0",
                "train.max_epochs=1",
                "train.shard_batch_sampler=true",
                "logging.progress_bar=false",
                "logging.wandb.enabled=false",
                "dataset.generated.enabled=true",
                f"dataset.generated.root={generated_root.as_posix()}",
                "dataset.generated.max_samples=2",
                "dataset.generated.balanced.epoch_size=16",
                "dataset.generated.balanced.positive_fraction=0.5",
                "dataset.generated.balanced.synthetic_negative_fraction=0.5",
                "dataset.generated.balanced.generated_negative_fraction=0.5",
                "model.encoder.hidden_dims=[16,16,32,32]",
                "model.encoder.global_feature_dim=64",
                "model.encoder.use_batch_norm=false",
                "model.encoder.enable_input_transform=false",
                "model.encoder.enable_feature_transform=false",
                "model.hidden_dims=[32,16]",
                "model.dropout=0.0",
            ],
        )
    workspace = instantiate_workspace(cfg)
    workspace.setup()

    assert workspace.train_loader is not None
    sampler = workspace.train_loader.batch_sampler
    assert isinstance(sampler, BalancedEvaluatorBatchSampler)
    sampler.set_epoch(3)
    batches = list(iter(sampler))
    assert len(batches) == 2

    dataset = workspace.train_loader.dataset
    assert isinstance(dataset, BalancedEvaluatorDataset)
    first_batch = [dataset[index]["balanced_source"] for index in batches[0]]
    assert first_batch.count("positive") == 4
    assert first_batch.count("synthetic_negative") == 2
    assert first_batch.count("generated_negative") == 2


def test_evaluator_binary_auc_handles_ties() -> None:
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    scores = torch.tensor([0.8, 0.8, 0.3, 0.1], dtype=torch.float32)

    auc = TrainCVAEEvaluatorWorkspace._binary_auc(labels, scores)

    assert auc == 0.625


def test_train_cvae_evaluator_workspace_logs_to_wandb_when_enabled(tmp_path: Path, monkeypatch) -> None:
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
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[
                *_small_evaluator_overrides(tmp_path),
                "logging.wandb.enabled=true",
                "logging.wandb.project=test-project",
                "logging.wandb.mode=disabled",
                "logging.wandb.console=false",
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


def test_train_cvae_evaluator_workspace_auto_resumes_existing_output_dir(tmp_path: Path) -> None:
    common_overrides = _small_evaluator_overrides(tmp_path)

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        first_cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[*common_overrides, "train.max_epochs=1"],
        )
    first_summary = instantiate_workspace(first_cfg).run()

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        second_cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[*common_overrides, "train.max_epochs=2"],
        )
    second_summary = instantiate_workspace(second_cfg).run()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["epoch"] for row in metrics_rows] == [1.0, 2.0]
    assert second_summary["train"]["global_step"] > first_summary["train"]["global_step"]


def test_train_cvae_evaluator_workspace_overwrite_restarts_existing_output_dir(tmp_path: Path) -> None:
    common_overrides = _small_evaluator_overrides(tmp_path)

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        first_cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=common_overrides,
        )
    instantiate_workspace(first_cfg).run()
    (tmp_path / "stale.txt").write_text("stale", encoding="utf-8")

    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        overwrite_cfg = compose(
            config_name="workspace/train_cvae_evaluator_workspace",
            overrides=[*common_overrides, "checkpoint.overwrite=true"],
        )
    overwrite_summary = instantiate_workspace(overwrite_cfg).run()

    metrics_rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics_rows) == 1
    assert metrics_rows[0]["epoch"] == 1.0
    assert overwrite_summary["train"]["epochs"] == 1
    assert not (tmp_path / "stale.txt").exists()
