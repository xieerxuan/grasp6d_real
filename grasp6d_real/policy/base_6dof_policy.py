from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from graspnetAPI import GraspGroup

from grasp6d_real.common.rotation import matrix_to_rotation_6d_np, project_rotation_6d, rotation_6d_to_matrix
from grasp6d_real.common.se3 import as_transform_matrix, invert_transform, transform_points
from grasp6d_real.graspnet.collision_adapter import CollisionFilterResult, filter_collision_free_grasps
from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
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
DEFAULT_WIDTH_RANGE = (REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX)
DEFAULT_NMS_TRANSLATION_THRESH = 0.03
DEFAULT_NMS_ROTATION_THRESH_RAD = float(np.deg2rad(30.0))
DEFAULT_ORACLE_DISTANCE_WEIGHT = 20.0
DEFAULT_ORACLE_SCORE_WEIGHT = 1.0
DEFAULT_COLLISION_EMPTY_THRESH = 0
DEFAULT_COLLISION_FINGER_WIDTH = 0.004
DEFAULT_COLLISION_DEPTH_BASE = 0.02
DEFAULT_COLLISION_WORKSPACE_MARGIN = 0.08
DEFAULT_COLLISION_BATCH_SIZE = 256
DEFAULT_TRANSLATION_FILTER_MARGIN = 0.08
DEFAULT_PRE_COLLISION_FINGER_WIDTH = 0.002
DEFAULT_PRE_COLLISION_DEPTH_BASE = 0.01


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
class CollisionFilterConfig:
    enabled: bool
    empty_thresh: int
    finger_width: float
    depth_base: float
    height: float
    workspace_margin: float
    batch_size: int


@dataclass(frozen=True)
class SixDoFGraspPolicyOutput:
    grasps_local: np.ndarray
    scores: np.ndarray
    grasps_camera: np.ndarray
    grasp_group: GraspGroup
    sampled_grasps_local: np.ndarray
    sampled_scores: np.ndarray
    pre_collision_grasps_local: np.ndarray
    pre_collision_scores: np.ndarray
    pre_collision_keep_mask: np.ndarray
    pre_collision_mask: np.ndarray
    pre_empty_mask: np.ndarray
    pre_inner_counts: np.ndarray
    num_pre_collision_free: int
    collision_free_grasps_local: np.ndarray
    collision_free_scores: np.ndarray
    collision_keep_mask: np.ndarray
    collision_mask: np.ndarray
    empty_mask: np.ndarray
    inner_counts: np.ndarray
    num_collision_free: int
    pre_refine_grasps_local: np.ndarray
    pre_refine_scores: np.ndarray
    top_grasps_local: np.ndarray
    top_scores: np.ndarray
    refinement_candidate_grasps_local: np.ndarray
    refinement_candidate_scores: np.ndarray
    final_collision_grasps_local: np.ndarray
    final_collision_scores: np.ndarray
    final_collision_keep_mask: np.ndarray
    final_collision_mask: np.ndarray
    final_empty_mask: np.ndarray
    final_inner_counts: np.ndarray
    num_final_collision_free: int
    refined: bool
    selection_mode: str


class Base6DGraspPolicy:
    def __init__(
        self,
        sampler: Any,
        evaluator: CVAEGraspEvaluator | None = None,
        refiner: GradientGraspRefiner | None = None,
        cfg: Any = None,
    ) -> None:
        self.sampler = sampler
        self.evaluator = evaluator
        self.refiner = refiner
        self.cfg = cfg

        self.num_grasp_samples = int(_cfg_get(_cfg_get(cfg, "sampler", {}), "num_grasps_per_object", 64))
        inference_cfg = _cfg_get(cfg, "inference", {})
        legacy_top_k = int(_cfg_get(inference_cfg, "top_k", self.num_grasp_samples))
        self.pre_refine_top_k = int(_cfg_get(inference_cfg, "pre_refine_top_k", max(legacy_top_k, 30)))
        self.final_top_k = int(_cfg_get(inference_cfg, "final_top_k", legacy_top_k))
        self.top_k = self.final_top_k
        if self.pre_refine_top_k <= 0:
            raise ValueError(f"pre_refine_top_k must be positive, got {self.pre_refine_top_k}")
        if self.final_top_k <= 0:
            raise ValueError(f"final_top_k must be positive, got {self.final_top_k}")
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

        translation_filter_cfg = _cfg_get(inference_cfg, "translation_filter", {})
        self.translation_filter_enabled = bool(_cfg_get(translation_filter_cfg, "enabled", False))
        self.translation_filter_margin = float(
            _cfg_get(translation_filter_cfg, "margin", DEFAULT_TRANSLATION_FILTER_MARGIN)
        )
        if self.translation_filter_margin < 0.0:
            raise ValueError(f"translation_filter.margin must be non-negative, got {self.translation_filter_margin}")

        collision_cfg = _cfg_get(inference_cfg, "collision", {})
        self.collision_enabled = bool(_cfg_get(collision_cfg, "enabled", False))
        self.collision_batch_size = int(_cfg_get(collision_cfg, "batch_size", DEFAULT_COLLISION_BATCH_SIZE))
        pre_collision_cfg = _cfg_get(collision_cfg, "pre_filter", {})
        final_collision_cfg = _cfg_get(collision_cfg, "final_filter", {})
        legacy_empty_thresh = int(_cfg_get(collision_cfg, "empty_thresh", DEFAULT_COLLISION_EMPTY_THRESH))
        legacy_finger_width = float(_cfg_get(collision_cfg, "finger_width", DEFAULT_COLLISION_FINGER_WIDTH))
        legacy_depth_base = float(_cfg_get(collision_cfg, "depth_base", DEFAULT_COLLISION_DEPTH_BASE))
        legacy_workspace_margin = float(_cfg_get(collision_cfg, "workspace_margin", DEFAULT_COLLISION_WORKSPACE_MARGIN))
        self.pre_collision_filter = CollisionFilterConfig(
            enabled=bool(_cfg_get(pre_collision_cfg, "enabled", True)),
            empty_thresh=int(_cfg_get(pre_collision_cfg, "empty_thresh", legacy_empty_thresh)),
            finger_width=float(
                _cfg_get(
                    pre_collision_cfg,
                    "finger_width",
                    min(legacy_finger_width, DEFAULT_PRE_COLLISION_FINGER_WIDTH),
                )
            ),
            depth_base=float(
                _cfg_get(
                    pre_collision_cfg,
                    "depth_base",
                    min(legacy_depth_base, DEFAULT_PRE_COLLISION_DEPTH_BASE),
                )
            ),
            height=float(_cfg_get(pre_collision_cfg, "height", self.gripper_height)),
            workspace_margin=float(_cfg_get(pre_collision_cfg, "workspace_margin", legacy_workspace_margin)),
            batch_size=int(_cfg_get(pre_collision_cfg, "batch_size", self.collision_batch_size)),
        )
        self.final_collision_filter = CollisionFilterConfig(
            enabled=bool(_cfg_get(final_collision_cfg, "enabled", _cfg_get(collision_cfg, "post_refine_check", True))),
            empty_thresh=int(_cfg_get(final_collision_cfg, "empty_thresh", legacy_empty_thresh)),
            finger_width=float(_cfg_get(final_collision_cfg, "finger_width", legacy_finger_width)),
            depth_base=float(_cfg_get(final_collision_cfg, "depth_base", legacy_depth_base)),
            height=float(_cfg_get(final_collision_cfg, "height", self.gripper_height)),
            workspace_margin=float(_cfg_get(final_collision_cfg, "workspace_margin", legacy_workspace_margin)),
            batch_size=int(_cfg_get(final_collision_cfg, "batch_size", self.collision_batch_size)),
        )
        self.collision_empty_thresh = self.final_collision_filter.empty_thresh
        self.collision_finger_width = self.final_collision_filter.finger_width
        self.collision_depth_base = self.final_collision_filter.depth_base
        self.collision_workspace_margin = self.final_collision_filter.workspace_margin
        self.collision_post_refine_check = self.final_collision_filter.enabled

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

    def _sample_kwargs(self) -> dict[str, Any]:
        return {}

    def _filter_grasps_to_point_workspace(
        self,
        points_local: torch.Tensor,
        grasps_local: torch.Tensor,
    ) -> torch.Tensor:
        if not self.translation_filter_enabled or grasps_local.shape[0] == 0:
            return grasps_local
        lower = torch.amin(points_local[:, :3], dim=0) - float(self.translation_filter_margin)
        upper = torch.amax(points_local[:, :3], dim=0) + float(self.translation_filter_margin)
        keep_mask = torch.all((grasps_local[:, :3] >= lower[None, :]) & (grasps_local[:, :3] <= upper[None, :]), dim=1)
        keep_indices = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
        return grasps_local.index_select(0, keep_indices)

    @torch.no_grad()
    def sample_grasps(self, points_local: torch.Tensor, *, num_samples: int | None = None) -> torch.Tensor:
        points = _ensure_points_tensor(points_local)
        sample_count = self.num_grasp_samples if num_samples is None else int(num_samples)
        if sample_count <= 0:
            raise ValueError(f"num_samples must be positive, got {sample_count}")
        sampled = self.sampler.sample(points, num_samples=sample_count, **self._sample_kwargs())
        if sampled.ndim == 3:
            sampled = sampled.squeeze(0)
        sampled = self._project_grasps(sampled)
        return self._filter_grasps_to_point_workspace(points, sampled)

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
        if grasps.shape[0] == 0:
            return torch.zeros(0, dtype=grasps.dtype, device=grasps.device)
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
        apply_nms: bool = True,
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
        if apply_nms and self.nms_enabled and len(grasp_group) > 0:
            grasp_group = grasp_group.nms(
                translation_thresh=self.nms_translation_thresh,
                rotation_thresh=self.nms_rotation_thresh,
            )
            grasp_group.sort_by_score()
        return grasp_group

    def _candidate_grasp_group_from_local(
        self,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
        *,
        T_local_to_cam: np.ndarray,
        object_id: int,
    ) -> tuple[GraspGroup, np.ndarray]:
        grasps_local_np = _as_numpy_batch(grasps_local, name="candidate_grasps", last_dim=10)
        scores_np = np.asarray(scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        grasps_camera_np = _transform_grasps_local_to_camera(grasps_local_np, T_local_to_cam)
        grasp_group = self.grasps_to_grasp_group(
            grasps_camera_np,
            scores=scores_np,
            object_id=object_id,
            candidate_grasps_17d=None,
            apply_nms=False,
        )
        return grasp_group, grasps_camera_np

    def _filter_collision_free(
        self,
        *,
        points_local: torch.Tensor,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        collision_points: np.ndarray | None,
        filter_cfg: CollisionFilterConfig,
    ) -> tuple[torch.Tensor, torch.Tensor, CollisionFilterResult | None]:
        if not self.collision_enabled or not filter_cfg.enabled:
            return grasps_local, scores, None

        candidate_group, _ = self._candidate_grasp_group_from_local(
            grasps_local,
            scores,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
        )
        if collision_points is None:
            points_np = points_local.detach().cpu().numpy().astype(np.float32, copy=False)
            collision_points_np = transform_points(points_np, T_local_to_cam)
        else:
            collision_points_np = np.asarray(collision_points, dtype=np.float32)

        result = filter_collision_free_grasps(
            candidate_group,
            collision_points_np,
            empty_thresh=filter_cfg.empty_thresh,
            finger_width=filter_cfg.finger_width,
            depth_base=filter_cfg.depth_base,
            height=filter_cfg.height,
            workspace_margin=filter_cfg.workspace_margin,
            batch_size=filter_cfg.batch_size,
        )
        keep_indices = np.flatnonzero(result.keep_mask).astype(np.int64, copy=False)
        if keep_indices.size == 0:
            return grasps_local[:0], scores[:0], result
        indices_tensor = torch.as_tensor(keep_indices, dtype=torch.long, device=grasps_local.device)
        return grasps_local.index_select(0, indices_tensor), scores.index_select(0, indices_tensor), result

    def run_pre_collision_filter(
        self,
        *,
        points_local: torch.Tensor,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        collision_points: np.ndarray | None,
    ) -> tuple[torch.Tensor, torch.Tensor, CollisionFilterResult | None]:
        return self._filter_collision_free(
            points_local=points_local,
            grasps_local=grasps_local,
            scores=scores,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            collision_points=collision_points,
            filter_cfg=self.pre_collision_filter,
        )

    def run_final_collision_filter(
        self,
        *,
        points_local: torch.Tensor,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        collision_points: np.ndarray | None,
    ) -> tuple[torch.Tensor, torch.Tensor, CollisionFilterResult | None]:
        return self._filter_collision_free(
            points_local=points_local,
            grasps_local=grasps_local,
            scores=scores,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            collision_points=collision_points,
            filter_cfg=self.final_collision_filter,
        )

    def select_pre_refine_candidates(
        self,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if grasps_local.shape[0] == 0:
            return grasps_local, scores
        return self.select_top_k(grasps_local, scores, top_k=self.pre_refine_top_k)

    def select_final_grasps(
        self,
        grasps_local: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if grasps_local.shape[0] == 0:
            return grasps_local, scores
        return self.select_top_k(grasps_local, scores, top_k=self.final_top_k)

    def predict_object_grasps(
        self,
        points_local: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        candidate_grasps_17d: np.ndarray | None = None,
        oracle_grasps_17d_local: np.ndarray | None = None,
        collision_points: np.ndarray | None = None,
    ) -> GraspGroup:
        return self.predict_object_grasps_full(
            points_local=points_local,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            candidate_grasps_17d=candidate_grasps_17d,
            oracle_grasps_17d_local=oracle_grasps_17d_local,
            collision_points=collision_points,
        ).grasp_group

    def predict_object_grasps_full(
        self,
        points_local: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
        candidate_grasps_17d: np.ndarray | None = None,
        oracle_grasps_17d_local: np.ndarray | None = None,
        collision_points: np.ndarray | None = None,
    ) -> SixDoFGraspPolicyOutput:
        points = _ensure_points_tensor(points_local)
        sampled = self.sample_grasps(points)
        sampled_scores = self.score_grasps(points, sampled, oracle_grasps_17d_local=oracle_grasps_17d_local)
        pre_collision_grasps, pre_collision_scores, pre_collision_result = self.run_pre_collision_filter(
            points_local=points,
            grasps_local=sampled,
            scores=sampled_scores,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            collision_points=collision_points,
        )
        pre_refine_grasps, pre_refine_scores = self.select_pre_refine_candidates(
            pre_collision_grasps,
            pre_collision_scores,
        )
        if self.refiner is None or not self.use_refiner or pre_refine_grasps.shape[0] == 0:
            refinement_candidate_grasps, refinement_candidate_scores, refined = pre_refine_grasps, pre_refine_scores, False
        else:
            refinement_candidate_grasps, refinement_candidate_scores, refined = self.refine_grasps(points, pre_refine_grasps)
            refinement_candidate_grasps, refinement_candidate_scores = self._sort_by_score(
                refinement_candidate_grasps,
                refinement_candidate_scores,
            )

        final_collision_grasps, final_collision_scores, final_collision_result = self.run_final_collision_filter(
            points_local=points,
            grasps_local=refinement_candidate_grasps,
            scores=refinement_candidate_scores,
            T_local_to_cam=T_local_to_cam,
            object_id=object_id,
            collision_points=collision_points,
        )
        final_grasps, final_scores = self.select_final_grasps(final_collision_grasps, final_collision_scores)

        grasps_local_np = _as_numpy_batch(final_grasps, name="final_grasps", last_dim=10)
        scores_np = np.asarray(final_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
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

        def _collision_arrays(
            result: CollisionFilterResult | None,
            *,
            num_input: int,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
            if result is None:
                return (
                    np.ones(num_input, dtype=bool),
                    np.zeros(num_input, dtype=bool),
                    np.zeros(num_input, dtype=bool),
                    np.zeros(num_input, dtype=np.int32),
                    int(num_input),
                )
            return (
                result.keep_mask.astype(bool, copy=True),
                result.collision_mask.astype(bool, copy=True),
                result.empty_mask.astype(bool, copy=True),
                result.inner_counts.astype(np.int32, copy=True),
                int(result.num_collision_free),
            )

        pre_keep_mask, pre_collision_mask, pre_empty_mask, pre_inner_counts, num_pre_collision_free = _collision_arrays(
            pre_collision_result,
            num_input=sampled.shape[0],
        )
        final_keep_mask, final_collision_mask, final_empty_mask, final_inner_counts, num_final_collision_free = (
            _collision_arrays(final_collision_result, num_input=refinement_candidate_grasps.shape[0])
        )

        return SixDoFGraspPolicyOutput(
            grasps_local=grasps_local_np,
            scores=scores_np,
            grasps_camera=grasps_camera_np,
            grasp_group=grasp_group,
            sampled_grasps_local=_as_numpy_batch(sampled, name="sampled", last_dim=10),
            sampled_scores=np.asarray(sampled_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            pre_collision_grasps_local=_as_numpy_batch(
                pre_collision_grasps,
                name="pre_collision_grasps",
                last_dim=10,
            ),
            pre_collision_scores=np.asarray(pre_collision_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            pre_collision_keep_mask=pre_keep_mask,
            pre_collision_mask=pre_collision_mask,
            pre_empty_mask=pre_empty_mask,
            pre_inner_counts=pre_inner_counts,
            num_pre_collision_free=num_pre_collision_free,
            collision_free_grasps_local=_as_numpy_batch(
                pre_collision_grasps,
                name="collision_free_grasps",
                last_dim=10,
            ),
            collision_free_scores=np.asarray(pre_collision_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            collision_keep_mask=pre_keep_mask,
            collision_mask=pre_collision_mask,
            empty_mask=pre_empty_mask,
            inner_counts=pre_inner_counts,
            num_collision_free=num_pre_collision_free,
            pre_refine_grasps_local=_as_numpy_batch(pre_refine_grasps, name="pre_refine_grasps", last_dim=10),
            pre_refine_scores=np.asarray(pre_refine_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            top_grasps_local=_as_numpy_batch(pre_refine_grasps, name="top_grasps", last_dim=10),
            top_scores=np.asarray(pre_refine_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            refinement_candidate_grasps_local=_as_numpy_batch(
                refinement_candidate_grasps,
                name="refinement_candidate_grasps",
                last_dim=10,
            ),
            refinement_candidate_scores=np.asarray(
                refinement_candidate_scores.detach().cpu().numpy(),
                dtype=np.float32,
            ).reshape(-1),
            final_collision_grasps_local=_as_numpy_batch(
                final_collision_grasps,
                name="final_collision_grasps",
                last_dim=10,
            ),
            final_collision_scores=np.asarray(final_collision_scores.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
            final_collision_keep_mask=final_keep_mask,
            final_collision_mask=final_collision_mask,
            final_empty_mask=final_empty_mask,
            final_inner_counts=final_inner_counts,
            num_final_collision_free=num_final_collision_free,
            refined=refined,
            selection_mode=self.selection_mode,
        )


__all__ = [
    "Base6DGraspPolicy",
    "SixDoFGraspPolicyOutput",
]
