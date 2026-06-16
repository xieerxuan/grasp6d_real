from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from graspnetAPI import GraspGroup
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from grasp6d_real.common.config import config_root, resolve_path
from grasp6d_real.common.pointcloud import PointCloudSamplingResult, clean_and_sample_points
from grasp6d_real.dataset import GraspNetSceneDataset, SceneFrameSample
from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.dump_adapter import save_graspnet_dump
from grasp6d_real.graspnet.label_adapter import load_object_grasps_for_frame, localize_object_grasps
from grasp6d_real.graspnet.object_crop import ObjectCrop, crop_object_from_arrays
from grasp6d_real.model.cvae import CVAESampler
from grasp6d_real.model.evaluator import CVAEGraspEvaluator
from grasp6d_real.model.refiner import GradientGraspRefiner
from grasp6d_real.model.representation import DEFAULT_GRIPPER_HEIGHT
from grasp6d_real.policy import CVAE6DGraspPolicy, CVAE6DGraspPolicyOutput
from grasp6d_real.workspace.base_workspace import BaseWorkspace

DEFAULT_GRIPPER_DEPTH = 0.02
GRASPNET_ORACLE_MODES = {"graspnet_oracle", "oracle"}


def _load_train_config(config_name: str):
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        return compose(config_name=config_name)


def _load_checkpoint_bundle(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    path = resolve_path(checkpoint_path)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    return torch.load(path, map_location=device)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(cfg, key, default)


def _model_cfg_from_checkpoint(checkpoint: dict[str, Any], fallback_config_name: str):
    cfg = checkpoint.get("config")
    if cfg is None:
        cfg = _load_train_config(fallback_config_name)
    return cfg["model"] if isinstance(cfg, dict) else cfg.model


def instantiate_sampler_from_checkpoint(checkpoint_path: str | Path, *, device: torch.device) -> CVAESampler:
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    model_cfg = _model_cfg_from_checkpoint(checkpoint, "workspace/train_cvae_sampler_workspace")
    encoder = instantiate(_cfg_get(model_cfg, "encoder"))
    model = CVAESampler(
        encoder=encoder,
        latent_dim=int(_cfg_get(model_cfg, "latent_dim")),
        grasp_dim=int(_cfg_get(model_cfg, "grasp_dim")),
        posterior_hidden_dims=_cfg_get(model_cfg, "posterior_hidden_dims", [512, 256]),
        decoder_hidden_dims=_cfg_get(model_cfg, "decoder_hidden_dims", [512, 256]),
        width_min=float(_cfg_get(model_cfg, "width_min", REAL_GRIPPER_WIDTH_MIN)),
        width_max=float(_cfg_get(model_cfg, "width_max", REAL_GRIPPER_WIDTH_MAX)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def instantiate_evaluator_from_checkpoint(
    checkpoint_path: str | Path | None,
    *,
    device: torch.device,
) -> CVAEGraspEvaluator | None:
    if checkpoint_path is None:
        return None
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    model_cfg = _model_cfg_from_checkpoint(checkpoint, "workspace/train_cvae_evaluator_workspace")
    encoder = instantiate(_cfg_get(model_cfg, "encoder"))
    model = CVAEGraspEvaluator(
        encoder=encoder,
        hidden_dims=_cfg_get(model_cfg, "hidden_dims", [256, 256, 128]),
        dropout=float(_cfg_get(model_cfg, "dropout", 0.1)),
        grasp_dim=int(_cfg_get(model_cfg, "grasp_dim", 10)),
        gripper_depth=float(_cfg_get(model_cfg, "gripper_depth", DEFAULT_GRIPPER_DEPTH)),
        gripper_height=float(_cfg_get(model_cfg, "gripper_height", DEFAULT_GRIPPER_HEIGHT)),
        gripper_num_points=int(_cfg_get(model_cfg, "gripper_num_points", 11)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def merge_grasp_groups(grasp_groups: list[GraspGroup]) -> GraspGroup:
    arrays = [
        np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
        for grasp_group in grasp_groups
        if len(grasp_group) > 0
    ]
    if not arrays:
        return GraspGroup(np.zeros((0, 17), dtype=np.float32))
    merged = GraspGroup(np.concatenate(arrays, axis=0).astype(np.float32, copy=False))
    merged.sort_by_score()
    return merged


@dataclass(frozen=True)
class ObjectInferenceResult:
    object_id: int
    num_raw_points: int
    num_sampled_points: int
    num_grasps: int
    best_score: float | None
    refined: bool
    selection_mode: str
    num_sampled_grasps: int
    num_collision_free_grasps: int
    num_pre_collision_free_grasps: int
    num_pre_refine_candidate_grasps: int
    num_final_collision_free_grasps: int
    prediction: CVAE6DGraspPolicyOutput
    sampling: PointCloudSamplingResult

    def to_report(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "num_raw_points": self.num_raw_points,
            "num_sampled_points": self.num_sampled_points,
            "num_grasps": self.num_grasps,
            "best_score": self.best_score,
            "refined": self.refined,
            "selection_mode": self.selection_mode,
            "num_sampled_grasps": self.num_sampled_grasps,
            "num_collision_free_grasps": self.num_collision_free_grasps,
            "num_pre_collision_free_grasps": self.num_pre_collision_free_grasps,
            "num_pre_refine_candidate_grasps": self.num_pre_refine_candidate_grasps,
            "num_final_collision_free_grasps": self.num_final_collision_free_grasps,
            "sampling": {
                "num_input_points": self.sampling.num_input_points,
                "num_points_after_workspace": self.sampling.num_points_after_workspace,
                "num_points_after_outlier": self.sampling.num_points_after_outlier,
                "num_output_points": self.sampling.num_output_points,
            },
        }


class InferCVAEWorkspace(BaseWorkspace):
    mode = "infer"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = torch.device(str(cfg.workspace.get("device", "cpu")))
        self.dataset: GraspNetSceneDataset | None = None
        self.policy: CVAE6DGraspPolicy | None = None
        self.frames_dir = self.output_dir / "frames"
        self.dump_dir = self.output_dir / "dump"

    def setup(self) -> None:
        super().setup()
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        if bool(self.cfg.inference.get("save_dump", True)):
            dump_dir = self.cfg.inference.get("dump_dir")
            self.dump_dir = resolve_path(dump_dir) if dump_dir is not None else self.output_dir / "dump"
            assert self.dump_dir is not None
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.dataset = self._build_dataset()
        self.policy = self._build_policy()

    def _build_dataset(self) -> GraspNetSceneDataset:
        inference_cfg = self.cfg.get("inference", {})
        return GraspNetSceneDataset(
            dataset_root=self.cfg.dataset.dataset_root,
            index_path=self.cfg.dataset.index_path,
            split=self.cfg.dataset.get("split", "test"),
            camera=self.cfg.dataset.get("camera", "realsense"),
            scene_ids=inference_cfg.get("scene_ids"),
            frame_ids=inference_cfg.get("frame_ids"),
            max_frames=inference_cfg.get("max_frames"),
        )

    def _build_policy(self) -> CVAE6DGraspPolicy:
        inference_cfg = self.cfg.inference
        sampler = instantiate_sampler_from_checkpoint(inference_cfg.sampler_checkpoint, device=self.device)
        selection_mode = str(
            inference_cfg.get(
                "selection_mode",
                "evaluator" if inference_cfg.get("evaluator_checkpoint") is not None else "uniform",
            )
        )
        use_refiner = bool(inference_cfg.get("use_gradient_refine", False))
        needs_evaluator = use_refiner or selection_mode.lower() == "evaluator"
        evaluator = instantiate_evaluator_from_checkpoint(
            inference_cfg.get("evaluator_checkpoint") if needs_evaluator else None,
            device=self.device,
        )
        refiner = None
        if use_refiner:
            if evaluator is None:
                raise ValueError("inference.use_gradient_refine=true requires inference.evaluator_checkpoint")
            refiner_cfg = inference_cfg.get("refiner", {})
            refiner = GradientGraspRefiner(
                evaluator,
                num_steps=int(refiner_cfg.get("num_steps", 10)),
                step_size=float(refiner_cfg.get("step_size", 0.005)),
                translation_radius=float(refiner_cfg.get("translation_radius", 0.2)),
                width_range=list(refiner_cfg.get("width_range", [REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX])),
            )

        width_range = list(inference_cfg.get("width_range", [REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX]))
        nms_cfg = inference_cfg.get("nms", {})
        collision_cfg = inference_cfg.get("collision", {})
        gripper_depth = float(
            getattr(evaluator, "gripper_depth", inference_cfg.get("gripper_depth", DEFAULT_GRIPPER_DEPTH))
        )
        gripper_height = float(
            getattr(evaluator, "gripper_height", inference_cfg.get("gripper_height", DEFAULT_GRIPPER_HEIGHT))
        )
        return CVAE6DGraspPolicy(
            sampler=sampler,
            evaluator=evaluator,
            refiner=refiner,
            cfg={
                "sampler": {"num_grasps_per_object": int(inference_cfg.get("num_grasp_samples", 64))},
                "inference": {
                    "top_k": int(inference_cfg.get("top_k", 50)),
                    "selection_mode": selection_mode,
                    "oracle": {
                        "distance_weight": float(inference_cfg.get("oracle_distance_weight", 20.0)),
                        "score_weight": float(inference_cfg.get("oracle_score_weight", 1.0)),
                    },
                    "nms": {
                        "enabled": bool(nms_cfg.get("enabled", True)),
                        "translation_thresh": float(nms_cfg.get("translation_thresh", 0.03)),
                        "rotation_thresh": float(nms_cfg.get("rotation_thresh", 0.5235987756)),
                    },
                    "collision": {
                        "enabled": bool(collision_cfg.get("enabled", True)),
                        "empty_thresh": int(collision_cfg.get("empty_thresh", 0)),
                        "finger_width": float(collision_cfg.get("finger_width", 0.004)),
                        "depth_base": float(collision_cfg.get("depth_base", 0.02)),
                        "workspace_margin": float(collision_cfg.get("workspace_margin", 0.08)),
                        "batch_size": int(collision_cfg.get("batch_size", 256)),
                        "post_refine_check": bool(collision_cfg.get("post_refine_check", True)),
                        "pre_filter": dict(collision_cfg.get("pre_filter", {})),
                        "final_filter": dict(collision_cfg.get("final_filter", {})),
                    },
                    "pre_refine_top_k": int(inference_cfg.get("pre_refine_top_k", 30)),
                    "final_top_k": int(inference_cfg.get("final_top_k", inference_cfg.get("top_k", 50))),
                },
                "refiner": {"enabled": use_refiner, "width_range": width_range},
                "model": {
                    "gripper_depth": gripper_depth,
                    "gripper_height": gripper_height,
                },
            },
        )

    def _object_ids_for_frame(self, sample: SceneFrameSample) -> list[int]:
        requested = self.cfg.inference.get("object_ids")
        available = list(sample.frame.object_ids)
        if requested is None:
            return available
        requested_ids = {int(object_id) for object_id in requested}
        return [object_id for object_id in available if int(object_id) in requested_ids]

    def _predict_object(
        self,
        *,
        sample: SceneFrameSample,
        crop: ObjectCrop,
        rng: np.random.Generator,
        collision_points_camera: np.ndarray | None = None,
    ) -> ObjectInferenceResult:
        assert self.policy is not None
        inference_cfg = self.cfg.inference
        sampling = clean_and_sample_points(
            crop.points_local,
            num_points=int(inference_cfg.get("num_points", 1024)),
            colors=crop.colors,
            workspace=inference_cfg.get("point_workspace"),
            outlier_method=str(inference_cfg.get("outlier_method", "statistical")),
            outlier_nb_neighbors=int(inference_cfg.get("outlier_nb_neighbors", 20)),
            outlier_std_ratio=float(inference_cfg.get("outlier_std_ratio", 2.0)),
            repeat_if_less=True,
            rng=rng,
        )

        selection_mode = str(self.policy.selection_mode).lower()
        needs_graspnet_labels = selection_mode in GRASPNET_ORACLE_MODES or bool(
            inference_cfg.get("use_graspnet_attribute_completion", False)
        )
        oracle_grasps_17d_local = None
        candidate_grasps_17d_camera = None
        if needs_graspnet_labels:
            camera_gt_grasps = load_object_grasps_for_frame(
                frame=sample.frame,
                object_id=int(crop.object_id),
                graspnet_root=self.cfg.dataset.dataset_root,
                fric_coef_thresh=float(inference_cfg.get("oracle_fric_coef_thresh", 0.4)),
            )
            local_gt_grasps = localize_object_grasps(camera_gt_grasps, crop)
            oracle_grasps_17d_local = np.asarray(local_gt_grasps.grasp_group_array, dtype=np.float32)
            candidate_grasps_17d_camera = np.asarray(camera_gt_grasps.grasp_group_array, dtype=np.float32)

        points_tensor = torch.from_numpy(np.asarray(sampling.points, dtype=np.float32)).to(self.device)
        prediction = self.policy.predict_object_grasps_full(
            points_local=points_tensor,
            T_local_to_cam=crop.T_local_to_cam,
            object_id=int(crop.object_id),
            candidate_grasps_17d=candidate_grasps_17d_camera,
            oracle_grasps_17d_local=oracle_grasps_17d_local,
            collision_points=collision_points_camera,
        )
        best_score = None if prediction.scores.shape[0] == 0 else float(prediction.scores[0])
        return ObjectInferenceResult(
            object_id=int(crop.object_id),
            num_raw_points=int(crop.num_points),
            num_sampled_points=int(sampling.num_output_points),
            num_grasps=int(len(prediction.grasp_group)),
            best_score=best_score,
            refined=bool(prediction.refined),
            selection_mode=str(prediction.selection_mode),
            num_sampled_grasps=int(prediction.sampled_grasps_local.shape[0]),
            num_collision_free_grasps=int(prediction.num_collision_free),
            num_pre_collision_free_grasps=int(prediction.num_pre_collision_free),
            num_pre_refine_candidate_grasps=int(prediction.pre_refine_grasps_local.shape[0]),
            num_final_collision_free_grasps=int(prediction.num_final_collision_free),
            prediction=prediction,
            sampling=sampling,
        )

    def _run_frame(self, sample: SceneFrameSample, *, frame_index: int) -> dict[str, Any]:
        object_ids = self._object_ids_for_frame(sample)
        scene_points, valid_mask = depth_to_cloud(
            depth=sample.frame.depth,
            camK=sample.frame.camK,
            depth_scale=sample.frame.factor_depth,
            organized=True,
        )
        crops = []
        skipped_object_ids = []
        for object_id in object_ids:
            try:
                crops.append(
                    crop_object_from_arrays(
                        scene_id=sample.frame.scene_id,
                        frame_id=sample.frame.frame_id,
                        camera=sample.frame.camera,
                        object_id=int(object_id),
                        points=scene_points,
                        label=sample.frame.label,
                        rgb=sample.frame.rgb,
                        valid_mask=valid_mask,
                    )
                )
            except ValueError as exc:
                skipped_object_ids.append(int(object_id))
                self.logger.warning(
                    "skipping object_id=%d for %s/%s: %s",
                    int(object_id),
                    sample.scene_id,
                    sample.frame_id,
                    exc,
                )

        rng = np.random.default_rng(int(self.cfg.workspace.get("seed", 0)) + int(frame_index))
        collision_points_camera = np.asarray(scene_points[valid_mask], dtype=np.float32)
        object_results = [
            self._predict_object(
                sample=sample,
                crop=crop,
                rng=rng,
                collision_points_camera=collision_points_camera,
            )
            for crop in crops
        ]
        merged = merge_grasp_groups([result.prediction.grasp_group for result in object_results])

        stem = f"{sample.scene_id}_{sample.camera}_{sample.frame_id}"
        frame_report_path = self.frames_dir / f"{stem}_report.json"
        frame_grasp_path = self.frames_dir / f"{stem}_grasps.npy"
        if bool(self.cfg.inference.get("save_grasp_npy", True)):
            merged.save_npy(str(frame_grasp_path))
        dump_record = None
        if bool(self.cfg.inference.get("save_dump", True)):
            dump_record = save_graspnet_dump(
                merged,
                self.dump_dir,
                scene_id=sample.scene_id,
                camera=sample.camera,
                frame_id=sample.frame_id,
            )

        report = {
            "scene_id": sample.scene_id,
            "frame_id": sample.frame_id,
            "camera": sample.camera,
            "object_ids": object_ids,
            "skipped_object_ids": skipped_object_ids,
            "num_objects": len(object_ids),
            "num_predicted_objects": len(crops),
            "num_scene_points": int(valid_mask.sum()),
            "num_grasps": int(len(merged)),
            "grasp_npy_path": str(frame_grasp_path) if bool(self.cfg.inference.get("save_grasp_npy", True)) else None,
            "dump_path": None if dump_record is None else dump_record.path,
            "objects": [result.to_report() for result in object_results],
        }
        frame_report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
        report["report_path"] = str(frame_report_path)
        self.logger.info(
            "inferred %s/%s objects=%d grasps=%d",
            sample.scene_id,
            sample.frame_id,
            len(object_ids),
            len(merged),
        )
        return report

    def _run(self) -> dict[str, Any]:
        assert self.dataset is not None
        if len(self.dataset) == 0:
            raise ValueError("inference dataset is empty; check split/scene_ids/frame_ids filters")

        frame_reports = [self._run_frame(self.dataset[index], frame_index=index) for index in range(len(self.dataset))]
        total_grasps = sum(int(report["num_grasps"]) for report in frame_reports)

        summary = self.summary()
        summary.update(
            {
                "dataset": self.dataset.summary(),
                "num_frames": len(frame_reports),
                "num_objects": sum(int(report["num_objects"]) for report in frame_reports),
                "num_grasps": int(total_grasps),
                "frames_dir": str(self.frames_dir),
                "dump_dir": str(self.dump_dir) if bool(self.cfg.inference.get("save_dump", True)) else None,
                "frames": frame_reports,
            }
        )
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
        summary["summary_path"] = str(summary_path)
        return summary


__all__ = [
    "InferCVAEWorkspace",
    "ObjectInferenceResult",
    "instantiate_sampler_from_checkpoint",
    "instantiate_evaluator_from_checkpoint",
    "merge_grasp_groups",
]
