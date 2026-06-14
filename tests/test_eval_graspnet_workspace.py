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
    assert cfg.evaluation.scene_ids == [25, 26, 27, 28, 29]
    assert cfg.evaluation.run_scene_eval is True
    assert cfg.evaluation.export_diagnostics is True
    assert cfg.evaluation.top_k == 50
    assert cfg.evaluation.diagnostics.empty_thresh == 0


def test_eval_graspnet_workspace_smoke_writes_summary(tmp_path) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(
            config_name="workspace/eval_graspnet_workspace",
            overrides=[
                f"workspace.output_dir={tmp_path / 'eval'}",
                "evaluation.dump_dir=outputs/infer_cvae_rs",
                "evaluation.run_scene_eval=false",
                "evaluation.export_diagnostics=true",
                "evaluation.max_frames=0",
                "evaluation.diagnostics.allow_missing=true",
            ],
        )
    workspace = instantiate_workspace(cfg)
    result = workspace.run()

    summary_path = tmp_path / "eval" / "summary.json"
    diagnostics_path = tmp_path / "eval" / "diagnostics" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert result["summary_path"] == str(summary_path)
    assert payload["summary_path"] == str(summary_path)
    assert payload["diagnostics"]["num_grasps"] == 0
    assert diagnostics["num_grasps"] == 0
