from __future__ import annotations

import json

from hydra import compose, initialize_config_dir

from grasp6d_real.common.config import config_root, instantiate_workspace


def test_eval_graspnet_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/eval_graspnet_workspace")
    workspace = instantiate_workspace(cfg)

    assert workspace.__class__.__name__ == "EvalGraspNetWorkspace"
    assert cfg.dataset.sample_level == "scene"
    assert cfg.dataset.split == "test"
    assert cfg.evaluation.splits == ["train", "test"]
    assert cfg.evaluation.dump_dirs.train.endswith("_train/dump")
    assert cfg.evaluation.dump_dirs.test.endswith("_test/dump")
    assert cfg.evaluation.scene_ids is None
    assert cfg.evaluation.scene_ids_by_split.test == [25, 26, 27, 28, 29]
    assert cfg.evaluation.run_scene_eval is True
    assert cfg.evaluation.export_diagnostics is True
    assert cfg.evaluation.top_k == 50
    assert cfg.evaluation.diagnostics.empty_thresh == 0


def test_eval_graspnet_workspace_single_split_smoke_writes_legacy_summary(tmp_path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/eval_graspnet_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path / 'eval'}",
                "evaluation.splits=[test]",
                "evaluation.dump_dir=outputs/infer_cvae_rs",
                "evaluation.run_scene_eval=false",
                "evaluation.export_diagnostics=true",
                "evaluation.scene_ids=[25]",
                "evaluation.max_frames=0",
                "evaluation.diagnostics.allow_missing=true",
            ],
        )
    workspace = instantiate_workspace(cfg)
    result = workspace.run()

    summary_path = tmp_path / "eval" / "summary.json"
    split_summary_path = tmp_path / "eval" / "splits" / "test" / "summary.json"
    diagnostics_path = tmp_path / "eval" / "splits" / "test" / "diagnostics" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert result["summary_path"] == str(summary_path)
    assert payload["summary_path"] == str(summary_path)
    assert payload["splits"]["test"]["summary_path"] == str(split_summary_path)
    assert payload["diagnostics"]["num_grasps"] == 0
    assert payload["splits"]["test"]["diagnostics"]["num_grasps"] == 0
    assert diagnostics["num_grasps"] == 0


def test_eval_graspnet_workspace_batch_split_smoke_writes_train_metrics(tmp_path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/eval_graspnet_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path / 'eval'}",
                "evaluation.run_scene_eval=false",
                "evaluation.export_diagnostics=true",
                "evaluation.scene_ids_by_split.train=[0]",
                "evaluation.scene_ids_by_split.test=[25]",
                "evaluation.max_frames_by_split.train=0",
                "evaluation.max_frames_by_split.test=0",
                "evaluation.diagnostics.allow_missing=true",
            ],
        )
    workspace = instantiate_workspace(cfg)
    result = workspace.run()

    summary_path = tmp_path / "eval" / "summary.json"
    train_summary_path = tmp_path / "eval" / "splits" / "train" / "summary.json"
    train_diagnostics_path = tmp_path / "eval" / "splits" / "train" / "diagnostics" / "summary.json"
    test_diagnostics_path = tmp_path / "eval" / "splits" / "test" / "diagnostics" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    train_diagnostics = json.loads(train_diagnostics_path.read_text(encoding="utf-8"))

    assert set(result["splits"]) == {"train", "test"}
    assert payload["splits"]["train"]["summary_path"] == str(train_summary_path)
    assert payload["splits"]["train"]["diagnostics"]["summary_path"] == str(train_diagnostics_path)
    assert payload["splits"]["test"]["diagnostics"]["summary_path"] == str(test_diagnostics_path)
    assert train_diagnostics["num_grasps"] == 0
    assert train_diagnostics["collision_grasp_ratio"] == 0.0
    assert train_diagnostics["non_empty_closing_region_ratio"] == 0.0
    assert train_diagnostics["collision_free_and_valid_contact_ratio"] == 0.0
    assert train_diagnostics["frames"] == []


def test_eval_graspnet_workspace_global_split_filters_override_null_split_defaults(tmp_path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/eval_graspnet_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path / 'eval'}",
                "evaluation.splits=[train]",
                "evaluation.scene_ids=[0]",
                "evaluation.max_frames=0",
                "evaluation.run_scene_eval=false",
                "evaluation.export_diagnostics=false",
            ],
        )
    workspace = instantiate_workspace(cfg)
    jobs = workspace._split_jobs()

    assert len(jobs) == 1
    assert jobs[0]["split"] == "train"
    assert jobs[0]["scene_ids"] == [0]
    assert jobs[0]["max_frames"] == 0
