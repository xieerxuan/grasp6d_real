from __future__ import annotations

import json
from pathlib import Path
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
        self.default_dump_dir = resolve_path(cfg.evaluation.get("dump_dir"))

    def setup(self) -> None:
        super().setup()

    def _run(self) -> dict:
        evaluation_cfg = self.cfg.evaluation
        run_scene_eval = bool(evaluation_cfg.get("run_scene_eval", True))
        export_diagnostics = bool(evaluation_cfg.get("export_diagnostics", True))

        result: dict[str, Any] = self.summary()
        result["splits"] = {}

        split_jobs = self._split_jobs()
        for job in split_jobs:
            split_result = self._run_split(
                split=job["split"],
                dump_dir=job["dump_dir"],
                split_dir=job["split_dir"],
                scene_ids=job["scene_ids"],
                frame_ids=job["frame_ids"],
                max_frames=job["max_frames"],
                run_scene_eval=run_scene_eval,
                export_diagnostics=export_diagnostics,
            )
            result["splits"][job["split"]] = split_result

        if len(split_jobs) == 1:
            only_split = split_jobs[0]["split"]
            result.update(self._legacy_single_split_summary(result["splits"][only_split]))

        summary_path = self.output_dir / "summary.json"
        result["summary_path"] = str(summary_path)
        summary_path.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result

    def _run_split(
        self,
        *,
        split: str,
        dump_dir: Path,
        split_dir: Path,
        scene_ids: Any,
        frame_ids: Any,
        max_frames: Any,
        run_scene_eval: bool,
        export_diagnostics: bool,
    ) -> dict[str, Any]:
        evaluation_cfg = self.cfg.evaluation
        split_dir.mkdir(parents=True, exist_ok=True)
        scene_eval_dir = split_dir / "scene_eval"
        diagnostics_dir = split_dir / "diagnostics"

        split_result: dict[str, Any] = {
            "split": split,
            "dump_dir": str(dump_dir),
            "output_dir": str(split_dir),
            "scene_ids": OmegaConf.to_container(OmegaConf.create(scene_ids), resolve=True) if scene_ids is not None else None,
            "frame_ids": OmegaConf.to_container(OmegaConf.create(frame_ids), resolve=True) if frame_ids is not None else None,
            "max_frames": int(max_frames) if max_frames is not None else None,
        }

        if run_scene_eval:
            scene_eval_dir.mkdir(parents=True, exist_ok=True)
            scene_eval_ids = scene_ids if scene_ids is not None else self._scene_ids_for_split(split)
            scene_summary = run_graspnet_scene_evaluation(
                dataset_root=self.cfg.dataset.dataset_root,
                dump_dir=dump_dir,
                camera=str(self.cfg.dataset.get("camera", "realsense")),
                scene_ids=scene_eval_ids,
                split=split,
                top_k=int(evaluation_cfg.get("top_k", 50)),
                max_width=float(evaluation_cfg.get("max_width", 0.1)),
                output_dir=scene_eval_dir,
            )
            scene_summary_path = write_evaluation_summary(split_dir / "scene_summary.json", scene_summary)
            split_result["scene_evaluation"] = scene_summary.to_dict()
            split_result["scene_summary_path"] = str(scene_summary_path)
            self.logger.info(
                "split=%s scene evaluation mean_ap=%.6f scenes=%s",
                split,
                scene_summary.mean_ap,
                scene_summary.scene_ids,
            )

        if export_diagnostics:
            diagnostic_summary = self._export_diagnostics(
                split=split,
                dump_dir=dump_dir,
                diagnostics_dir=diagnostics_dir,
                scene_ids=scene_ids,
                frame_ids=frame_ids,
                max_frames=max_frames,
            )
            split_result["diagnostics"] = diagnostic_summary.to_dict()
            self.logger.info(
                "split=%s diagnostics grasps=%d collision_ratio=%.6f valid_contact_ratio=%.6f both_ratio=%.6f",
                split,
                diagnostic_summary.num_grasps,
                diagnostic_summary.collision_grasp_ratio,
                diagnostic_summary.non_empty_closing_region_ratio,
                diagnostic_summary.collision_free_and_valid_contact_ratio,
            )

        split_summary_path = split_dir / "summary.json"
        split_result["summary_path"] = str(split_summary_path)
        split_summary_path.write_text(
            json.dumps(split_result, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return split_result

    def _export_diagnostics(
        self,
        *,
        split: str,
        dump_dir: Path,
        diagnostics_dir: Path,
        scene_ids: Any,
        frame_ids: Any,
        max_frames: Any,
    ):
        evaluation_cfg = self.cfg.evaluation
        diagnostic_cfg = evaluation_cfg.get("diagnostics", {})
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        dataset = GraspNetSceneDataset(
            dataset_root=self.cfg.dataset.dataset_root,
            index_path=self.cfg.dataset.index_path,
            split=split,
            camera=self.cfg.dataset.get("camera", "realsense"),
            scene_ids=scene_ids,
            frame_ids=frame_ids,
            max_frames=max_frames,
        )

        all_diagnostics = []
        frame_summaries = []
        for sample in dataset:
            frame_summary, diagnostics = diagnose_frame_grasps(
                dump_dir=dump_dir,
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

        jsonl_path = write_grasp_diagnostics_jsonl(diagnostics_dir / "grasps.jsonl", all_diagnostics)
        diagnostic_summary_path = diagnostics_dir / "summary.json"
        summary = summarize_grasp_diagnostics(
            frame_summaries,
            dump_dir=dump_dir,
            jsonl_path=jsonl_path,
            summary_path=diagnostic_summary_path,
        )
        write_evaluation_summary(diagnostic_summary_path, summary)
        dataset_summary_path = diagnostics_dir / "dataset_summary.json"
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

    def _split_jobs(self) -> list[dict[str, Any]]:
        evaluation_cfg = self.cfg.evaluation
        split_values = evaluation_cfg.get("splits")
        if split_values is None:
            split_values = [str(self.cfg.dataset.get("split", "test"))]
        elif isinstance(split_values, str):
            split_values = [split_values]
        else:
            split_values = list(split_values)

        jobs = []
        for split_value in split_values:
            split = str(split_value)
            dump_dir = self._dump_dir_for_split(split)
            if dump_dir is None:
                raise ValueError(
                    f"evaluation.dump_dirs.{split} or evaluation.dump_dir must be set for split={split!r}"
                )
            jobs.append(
                {
                    "split": split,
                    "dump_dir": dump_dir,
                    "split_dir": self.output_dir / "splits" / split,
                    "scene_ids": self._split_value("scene_ids", split, default=None),
                    "frame_ids": self._split_value("frame_ids", split, default=None),
                    "max_frames": self._split_value("max_frames", split, default=None),
                }
            )
        return jobs

    def _dump_dir_for_split(self, split: str) -> Path | None:
        if self.default_dump_dir is not None:
            return self.default_dump_dir
        dump_dirs = self.cfg.evaluation.get("dump_dirs")
        if dump_dirs is not None and split in dump_dirs:
            return resolve_path(dump_dirs[split])
        return None

    def _split_value(self, key: str, split: str, *, default: Any) -> Any:
        split_key = f"{key}_by_split"
        split_values = self.cfg.evaluation.get(split_key)
        global_value = self.cfg.evaluation.get(key, default)
        if split_values is not None and split in split_values and split_values[split] is not None:
            return split_values[split]
        return global_value

    def _scene_ids_for_split(self, split: str) -> list[str]:
        dataset = GraspNetSceneDataset(
            dataset_root=self.cfg.dataset.dataset_root,
            index_path=self.cfg.dataset.index_path,
            split=split,
            camera=self.cfg.dataset.get("camera", "realsense"),
        )
        return list(dataset.summary()["scene_ids"])

    @staticmethod
    def _legacy_single_split_summary(split_result: dict[str, Any]) -> dict[str, Any]:
        legacy: dict[str, Any] = {
            "dump_dir": split_result["dump_dir"],
        }
        if "scene_evaluation" in split_result:
            legacy["scene_evaluation"] = split_result["scene_evaluation"]
            legacy["scene_summary_path"] = split_result["scene_summary_path"]
        if "diagnostics" in split_result:
            legacy["diagnostics"] = split_result["diagnostics"]
        return legacy
