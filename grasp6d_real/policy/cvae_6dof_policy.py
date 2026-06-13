from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from graspnetAPI import GraspGroup

from grasp6d_real.common.rotation import matrix_to_rotation_6d_np, project_rotation_6d, rotation_6d_to_matrix
from grasp6d_real.common.se3 import as_transform_matrix, invert_transform
from grasp6d_real.model.cvae import CVAESampler
from grasp6d_real.model.evaluator import CVAEGraspEvaluator
from grasp6d_real.model.refiner import GradientGraspRefiner
from grasp6d_real.model.representation import (
    DEFAULT_GRIPPER_HEIGHT,
    complete_grasp17d_attributes_by_control_points,
    grasp_17d_to_grasp_repr_np,
    match_grasp_attributes_by_control_points,
    grasp_repr_to_grasp17d_np,
)

DEFAULT_GRIPPER_DEPTH = 0.02
DEFAULT_WIDTH_RANGE = (0.0, 0.08)
DEFAULT_NMS_TRANSLATION_THRESH = 0.03
DEFAULT_NMS_ROTATION_THRESH_RAD = float(np.deg2rad(30.0))
DEFAULT_ORACLE_DISTANCE_WEIGHT = 20.0
DEFAULT_ORACLE_SCORE_WEIGHT = 1.0


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(cfg, key, default)


def _as_numpy_batch(array: torch.Tensor | np.ndarray, *, name: str, last_dim: int) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        result = array.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        result = np.asarray(array, dtype=np.float32)
    if result.ndim != 2 or result.shape[-1] != last_dim:
        raise ValueError(f"{name} must have shape [N, {last_dim}], got {result.shape}")
    return result


def _ensure_points_tensor(points_local: torch.Tensor) -> torch.Tensor:
    if not isinstance(points_local, torch.Tensor):
        raise TypeError(f"points_local must be a torch.Tensor, got {type(points_local)!r}")
    if points_local.ndim == 2 and points_local.shape[-1] == 3:
        return points_local
    if points_local.ndim == 3 and points_local.shape[0] == 1 and points_local.shape[-1] == 3:
        return points_local.squeeze(0)
    raise ValueError(f"points_local must have shape [N, 3] or [1, N, 3], got {tuple(points_local.shape)}")


def _transform_grasps_local_to_camera(grasps_local: np.ndarray, T_local_to_cam: np.ndarray) -> np.ndarray:
    transform = as_transform_matrix(T_local_to_cam)
    frame_rotation = transform[:3, :3]
    frame_translation = transform[:3, 3]

    translation_local = grasps_local[:, 0:3]
    rotation_local = rotation_6d_to_matrix(torch.from_numpy(grasps_local[:, 3:9])).cpu().numpy().astype(np.float32)

    translation_camera = translation_local @ frame_rotation.T + frame_translation[None, :]
    rotation_camera = np.matmul(frame_rotation[None, :, :], rotation_local)
    rotation_6d_camera = matrix_to_rotation_6d_np(rotation_camera)
    return np.concatenate([translation_camera, rotation_6d_camera, grasps_local[:, 9:10]], axis=-1).astype(
        np.float32,
        copy=False,
    )


@dataclass(frozen=True)
class CVAE6DGraspPolicyOutput:
    grasps_local: np.ndarray
    scores: np.ndarray
    grasps_camera: np.ndarray
    grasp_group: GraspGroup
    sampled_grasps_local: np.ndarray
    sampled_scores: np.ndarray
    top_grasps_local: np.ndarray
    top_scores: np.ndarray
    refined: bool
    selection_mode: str


class CVAE6DGraspPolicy:
    def __init__(
        self,
        sampler: CVAESampler,
        evaluator: CVAEGraspEvaluator | None = None,
        refiner: GradientGraspRefiner | None = None,
        cfg: Any = None,
    ) -> None:
        self.sampler = sampler
        self.evaluator = evaluator
        self.refiner = refiner
        self.cfg = cfg

        self.num_grasp_samples = int(_cfg_get(_cfg_get(cfg, "sampler", {}), "num_grasps_per_object", 64))
        self.top_k = int(_cfg_get(_cfg_get(cfg, "inference", {}), "top_k", self.num_grasp_samples))
        self.use_refiner = bool(_cfg_get(_cfg_get(cfg, "refiner", {}), "enabled", refiner is not None))
        self.gripper_depth = float(
            _cfg_get(cfg, "gripper_depth", _cfg_get(_cfg_get(cfg, "model", {}), "gripper_depth", DEFAULT_GRIPPER_DEPTH))
        )
        self.gripper_height = float(
            _cfg_get(
                cfg,
                "gripper_height",
                _cfg_get(_cfg_get(cfg, "model", {}), "gripper_height", DEFAULT_GRIPPER_HEIGHT),
            )
        )
        width_range = _cfg_get(_cfg_get(cfg, "refiner", {}), "width_range", DEFAULT_WIDTH_RANGE)
        self.width_min = float(width_range[0])
        self.width_max = float(width_range[1])

        nms_cfg = _cfg_get(_cfg_get(cfg, "inference", {}), "nms", {})
        self.nms_enabled = bool(_cfg_get(nms_cfg, "enabled", True))
        self.nms_translation_thresh = float(_cfg_get(nms_cfg, "translation_thresh", DEFAULT_NMS_TRANSLATION_THRESH))
        rotation_thresh = float(_cfg_get(nms_cfg, "rotation_thresh", DEFAULT_NMS_ROTATION_THRESH_RAD))
        self.nms_rotation_thresh = rotation_thresh if rotation_thresh <= np.pi else float(np.deg2rad(rotation_thresh))

        inference_cfg = _cfg_get(cfg, "inference", {})
        default_selection_mode = "evaluator" if evaluator is not None else "uniform"
        self.selection_mode = str(_cfg_get(inference_cfg, "selection_mode", default_selection_mode))
        oracle_cfg = _cfg_get(inference_cfg, "oracle", {})
        self.oracle_distance_weight = float(_cfg_get(oracle_cfg, "distance_weight", DEFAULT_ORACLE_DISTANCE_WEIGHT))
        self.oracle_score_weight = float(_cfg_get(oracle_cfg, "score_weight", DEFAULT_ORACLE_SCORE_WEIGHT))

    def _project_grasps(self, grasps: torch.Tensor) -> torch.Tensor:
        if grasps.ndim != 2 or grasps.shape[-1] != 10:
            raise ValueError(f"grasps must have shape [N, 10], got {tuple(grasps.shape)}")
        projected = grasps.clone()
        projected[:, 3:9] = project_rotation_6d(projected[:, 3:9])
        projected[:, 9] = torch.clamp(projected[:, 9], min=self.width_min, max=self.width_max)
        return torch.nan_to_num(projected)

    @torch.no_grad()
    def sample_grasps(self, points_local: torch.Tensor, *, num_samples: int | None = None) -> torch.Tensor:
        points = _ensure_points_tensor(points_local)
        sample_count = self.num_grasp_samples if num_samples is None else int(num_samples)
        if sample_count <= 0:
            raise ValueError(f"num_samples must be positive, got {sample_count}")
        sampled = self.sampler.sample(points, num_samples=sample_count)
        if sampled.ndim == 3:
            sampled = sampled.squeeze(0)
        return self._project_grasps(sampled)

    @torch.no_grad()
    def _score_grasps_with_graspnet_oracle(
        self,
        grasps_local: torch.Tensor,
        oracle_grasps_17d_local: np.ndarray | None,
    ) -> torch.Tensor:
        if oracle_grasps_17d_local is None:
            raise ValueError("selection_mode='graspnet_oracle' requires oracle_grasps_17d_local")
        candidate_array = np.asarray(oracle_grasps_17d_local, dtype=np.float32)
        if candidate_array.ndim != 2 or candidate_array.shape[1] != 17:
            raise ValueError(f"oracle_grasps_17d_local must have shape [N, 17], got {candidate_array.shape}")
        if candidate_array.shape[0] == 0:
            raise ValueError("oracle_grasps_17d_local must be non-empty")

        grasps_np = _as_numpy_batch(grasps_local, name="grasps_local", last_dim=10)
        matches = match_grasp_attributes_by_control_points(
            grasps_np[:, :9],
            query_width=grasps_np[:, 9],
            candidate_widths=candidate_array[:, 1],
            candidate_depths=candidate_array[:, 3],
            candidate_heights=candidate_array[:, 2],
            candidate_scores=candidate_array[:, 0],
            candidate_grasps_17d=candidate_array,
        )
        oracle_scores = (
            self.oracle_score_weight * np.asarray(matches["score"], dtype=np.float32)
            - self.oracle_distance_weight * np.asarray(matches["distance"], dtype=np.float32)
        )
        return torch.as_tensor(oracle_scores, dtype=grasps_local.dtype, device=grasps_local.device)

    @torch.no_grad()
    def score_grasps(
        self,
        points_local: torch.Tensor,
        grasps_local: torch.Tensor,
        *,
        oracle_grasps_17d_local: np.ndarray | None = None,
    ) -> torch.Tensor:
        points = _ensure_points_tensor(points_local)
        grasps = self._project_grasps(grasps_local)
        selection_mode = self.selection_mode.lower()
        if selection_mode in {"uniform", "none"}:
            return torch.ones(grasps.shape[0], dtype=grasps.dtype, device=grasps.device)
        if selection_mode in {"graspnet_oracle", "oracle"}:
            return self._score_grasps_with_graspnet_oracle(grasps, oracle_grasps_17d_local)
        if selection_mode != "evaluator":
            raise ValueError(
                "unsupported selection_mode="
                f"{self.selection_mode!r}; expected evaluator, uniform, or graspnet_oracle"
            )
        if self.evaluator is None:
            return torch.ones(grasps.shape[0], dtype=grasps.dtype, device=grasps.device)
        repeated_points = points.unsqueeze(0).expand(grasps.shape[0], points.shape[0], points.shape[1])
        return self.evaluator(repeated_points, grasps).scores.reshape(-1)

    @staticmethod
    def select_top_k(grasps_local: torch.Tensor, scores: torch.Tensor, *, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        if grasps_local.ndim != 2 or grasps_local.shape[-1] != 10:
            raise ValueError(f"grasps_local must have shape [N, 10], got {tuple(grasps_local.shape)}")
        if scores.ndim != 1 or scores.shape[0] != grasps_local.shape[0]:
            raise ValueError(f"scores must have shape [N], got {tuple(scores.shape)} for {tuple(grasps_local.shape)} grasps")
        limit = min(int(top_k), grasps_local.shape[0])
        if limit <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        values, indices = torch.topk(scores, k=limit, largest=True, sorted=True)
        return grasps_local.index_select(0, indices), values

    def refine_grasps(self, points_local: torch.Tensor, grasps_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        points = _ensure_points_tensor(points_local)
        if self.refiner is None or not self.use_refiner:
            scores = self.score_grasps(points, grasps_local)
            return grasps_local, scores, False
        repeated_points = points.unsqueeze(0).expand(grasps_local.shape[0], points.shape[0], points.shape[1])
        refined = self.refiner(repeated_points, grasps_local)
        return self._project_grasps(refined.grasps), refined.refined_scores.reshape(-1), True

    @staticmethod
    def _sort_by_score(grasps_local: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.argsort(scores, descending=True)
        return grasps_local.index_select(0, order), scores.index_select(0, order)

    def grasps_to_grasp_group(
        self,
        grasps_camera: torch.Tensor | np.ndarray,
        *,
        scores: torch.Tensor | np.ndarray,
        object_id: int,
        candidate_grasps_17d: np.ndarray | None = None,
    ) -> GraspGroup:
        grasp_array = _as_numpy_batch(grasps_camera, name="grasps_camera", last_dim=10)
        score_array = np.asarray(scores, dtype=np.float32).reshape(-1)
        if score_array.shape[0] != grasp_array.shape[0]:
            raise ValueError("scores must match the number of grasps")
        grasp_17d = grasp_repr_to_grasp17d_np(
            grasp_array[:, :9],
            width=grasp_array[:, 9],
            depth=self.gripper_depth,
            height=self.gripper_height,
            score=score_array,
            object_id=int(object_id),
        )
        if candidate_grasps_17d is not None:
            grasp_17d = complete_grasp17d_attributes_by_control_points(
                grasp_17d,
                candidate_grasps_17d=np.asarray(candidate_grasps_17d, dtype=np.float32),
            )
        grasp_group = GraspGroup(grasp_17d.astype(np.float32, copy=False))
        if self.nms_enabled and len(grasp_group) > 0:
            grasp_group = grasp_group.nms(
                translation_thresh=self.nms_translation_thresh,
                rotation_thresh=self.nms_rotation_thresh,
            )
            grasp_group.sort_by_score()
        return grasp_group

    def predict_object_grasps(
        self,
        points_local: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        candidate_grasps_17d: np.ndarray | None = None,
        oracle_grasps_17d_local: np.ndarray | None = None,
    ) -> GraspGroup:
        return self.predict_object_grasps_full(
            points_local=points_local,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            candidate_grasps_17d=candidate_grasps_17d,
            oracle_grasps_17d_local=oracle_grasps_17d_local,
        ).grasp_group

    def predict_object_grasps_full(
        self,
        points_local: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        candidate_grasps_17d: np.ndarray | None = None,
        oracle_grasps_17d_local: np.ndarray | None = None,
    ) -> CVAE6DGraspPolicyOutput:
        points = _ensure_points_tensor(points_local)
        sampled = self.sample_grasps(points)
        sampled_scores = self.score_grasps(points, sampled, oracle_grasps_17d_local=oracle_grasps_17d_local)
        top_grasps, top_scores = self.select_top_k(sampled, sampled_scores, top_k=self.top_k)
        if self.refiner is None or not self.use_refiner:
            refined_grasps, refined_scores, refined = top_grasps, top_scores, False
        else:
            refined_grasps, refined_scores, refined = self.refine_grasps(points, top_grasps)
            refined_grasps, refined_scores = self._sort_by_score(refined_grasps, refined_scores)

        grasps_local_np = _as_numpy_batch(refined_grasps, name="refined_grasps", last_dim=10)
        scores_np = np.asarray(refined_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        grasps_camera_np = _transform_grasps_local_to_camera(grasps_local_np, T_local_to_cam)
        grasp_group = self.grasps_to_grasp_group(
            grasps_camera_np,
            scores=scores_np,
            object_id=object_id,
            candidate_grasps_17d=candidate_grasps_17d,
        )
        if len(grasp_group) > 0:
            grasp_group_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32)
            grasps_camera_np = np.concatenate(
                [
                    grasp_17d_to_grasp_repr_np(grasp_group_array),
                    grasp_group_array[:, 1:2],
                ],
                axis=-1,
            ).astype(np.float32, copy=False)
            grasps_local_np = _transform_grasps_local_to_camera(
                grasps_camera_np,
                invert_transform(as_transform_matrix(T_local_to_cam)),
            )
            scores_np = grasp_group_array[:, 0].astype(np.float32, copy=False)
        else:
            grasps_local_np = np.zeros((0, 10), dtype=np.float32)
            grasps_camera_np = np.zeros((0, 10), dtype=np.float32)
            scores_np = np.zeros((0,), dtype=np.float32)

        return CVAE6DGraspPolicyOutput(
            grasps_local=grasps_local_np,
            scores=scores_np,
            grasps_camera=grasps_camera_np,
            grasp_group=grasp_group,
            sampled_grasps_local=_as_numpy_batch(sampled, name="sampled", last_dim=10),
            sampled_scores=np.asarray(sampled_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            top_grasps_local=_as_numpy_batch(top_grasps, name="top_grasps", last_dim=10),
            top_scores=np.asarray(top_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            refined=refined,
            selection_mode=self.selection_mode,
        )


__all__ = ["CVAE6DGraspPolicy", "CVAE6DGraspPolicyOutput"]
