from __future__ import annotations

import json
from typing import Any

from omegaconf import OmegaConf

from grasp6d_real.common.config import resolve_path
from grasp6d_real.dataset import GraspNetSceneDataset
from grasp6d_real.graspnet.eval_adapter import (
    diagnose_frame_grasps,
    run_graspnet_scene_evaluation,
    summarize_grasp_diagnostics,
    write_evaluation_summary,
    write_grasp_diagnostics_jsonl,
)
from grasp6d_real.workspace.base_workspace import BaseWorkspace


class EvalGraspNetWorkspace(BaseWorkspace):
    mode = "eval"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.dump_dir = resolve_path(cfg.evaluation.dump_dir)
        if self.dump_dir is None:
            raise ValueError("evaluation.dump_dir must not be None")
        self.scene_eval_dir = self.output_dir / "scene_eval"
        self.diagnostics_dir = self.output_dir / "diagnostics"

    def setup(self) -> None:
        super().setup()
        self.scene_eval_dir.mkdir(parents=True, exist_ok=True)
        self.diagnostics_dir.mkdir(parents=True, exist_ok=True)

    def _run(self) -> dict:
        evaluation_cfg = self.cfg.evaluation
        run_scene_eval = bool(evaluation_cfg.get("run_scene_eval", True))
        export_diagnostics = bool(evaluation_cfg.get("export_diagnostics", True))

        result: dict[str, Any] = self.summary()
        result["dump_dir"] = str(self.dump_dir)

        if run_scene_eval:
            scene_summary = run_graspnet_scene_evaluation(
                dataset_root=self.cfg.dataset.dataset_root,
                dump_dir=self.dump_dir,
                camera=str(self.cfg.dataset.get("camera", "realsense")),
                scene_ids=evaluation_cfg.get("scene_ids"),
                split=str(self.cfg.dataset.get("split", "test")),
                top_k=int(evaluation_cfg.get("top_k", 50)),
                max_width=float(evaluation_cfg.get("max_width", 0.1)),
                output_dir=self.scene_eval_dir,
            )
            scene_summary_path = write_evaluation_summary(self.output_dir / "scene_summary.json", scene_summary)
            result["scene_evaluation"] = scene_summary.to_dict()
            result["scene_summary_path"] = str(scene_summary_path)
            self.logger.info("scene evaluation mean_ap=%.6f scenes=%s", scene_summary.mean_ap, scene_summary.scene_ids)

        if export_diagnostics:
            diagnostic_summary = self._export_diagnostics()
            result["diagnostics"] = diagnostic_summary.to_dict()
            self.logger.info(
                "diagnostics grasps=%d collision_ratio=%.6f valid_contact_ratio=%.6f both_ratio=%.6f",
                diagnostic_summary.num_grasps,
                diagnostic_summary.collision_grasp_ratio,
                diagnostic_summary.non_empty_closing_region_ratio,
                diagnostic_summary.collision_free_and_valid_contact_ratio,
            )

        summary_path = self.output_dir / "summary.json"
        result["summary_path"] = str(summary_path)
        summary_path.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result

    def _export_diagnostics(self):
        evaluation_cfg = self.cfg.evaluation
        diagnostic_cfg = evaluation_cfg.get("diagnostics", {})
        dataset = GraspNetSceneDataset(
            dataset_root=self.cfg.dataset.dataset_root,
            index_path=self.cfg.dataset.index_path,
            split=self.cfg.dataset.get("split", "test"),
            camera=self.cfg.dataset.get("camera", "realsense"),
            scene_ids=evaluation_cfg.get("scene_ids"),
            frame_ids=evaluation_cfg.get("frame_ids"),
            max_frames=evaluation_cfg.get("max_frames"),
        )

        all_diagnostics = []
        frame_summaries = []
        for sample in dataset:
            frame_summary, diagnostics = diagnose_frame_grasps(
                dump_dir=self.dump_dir,
                frame=sample.frame,
                empty_thresh=int(diagnostic_cfg.get("empty_thresh", 0)),
                finger_width=float(diagnostic_cfg.get("finger_width", 0.004)),
                depth_base=float(diagnostic_cfg.get("depth_base", 0.02)),
                height=float(diagnostic_cfg.get("height", 0.02)),
                workspace_margin=float(diagnostic_cfg.get("workspace_margin", 0.08)),
                batch_size=int(diagnostic_cfg.get("batch_size", 256)),
                allow_missing=bool(diagnostic_cfg.get("allow_missing", False)),
            )
            frame_summaries.append(frame_summary)
            all_diagnostics.extend(diagnostics)

        jsonl_path = write_grasp_diagnostics_jsonl(self.diagnostics_dir / "grasps.jsonl", all_diagnostics)
        diagnostic_summary_path = self.diagnostics_dir / "summary.json"
        summary = summarize_grasp_diagnostics(
            frame_summaries,
            dump_dir=self.dump_dir,
            jsonl_path=jsonl_path,
            summary_path=diagnostic_summary_path,
        )
        write_evaluation_summary(diagnostic_summary_path, summary)
        dataset_summary_path = self.diagnostics_dir / "dataset_summary.json"
        dataset_summary_path.write_text(
            json.dumps(
                OmegaConf.to_container(OmegaConf.create(dataset.summary()), resolve=True),
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return summary
