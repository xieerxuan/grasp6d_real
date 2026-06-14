from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from graspnetAPI import GraspGroup

DEFAULT_COLLISION_HEIGHT = 0.02
DEFAULT_FINGER_WIDTH = 0.004
DEFAULT_DEPTH_BASE = 0.02
DEFAULT_WORKSPACE_MARGIN = 0.08


@dataclass(frozen=True)
class CollisionFilterResult:
    grasp_group: GraspGroup
    keep_mask: np.ndarray
    collision_mask: np.ndarray
    empty_mask: np.ndarray
    inner_counts: np.ndarray
    num_input: int
    num_collision_free: int


def _empty_result(num_grasps: int) -> CollisionFilterResult:
    keep_mask = np.zeros(num_grasps, dtype=bool)
    collision_mask = np.zeros(num_grasps, dtype=bool)
    empty_mask = np.zeros(num_grasps, dtype=bool)
    inner_counts = np.zeros(num_grasps, dtype=np.int32)
    return CollisionFilterResult(
        grasp_group=GraspGroup(np.zeros((0, 17), dtype=np.float32)),
        keep_mask=keep_mask,
        collision_mask=collision_mask,
        empty_mask=empty_mask,
        inner_counts=inner_counts,
        num_input=int(num_grasps),
        num_collision_free=0,
    )


def _as_grasp_array(grasp_group: GraspGroup) -> np.ndarray:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
    if not np.isfinite(grasp_array).all():
        raise ValueError("grasp_group must contain only finite values")
    return grasp_array


def _as_scene_points(points: np.ndarray) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points_array.shape}")
    if points_array.shape[0] == 0:
        return points_array
    return points_array[np.isfinite(points_array).all(axis=1)]


def _workspace_points_for_batch(
    points: np.ndarray,
    centers: np.ndarray,
    *,
    margin: float,
) -> np.ndarray:
    if points.shape[0] == 0 or centers.shape[0] == 0:
        return points[:0]
    lower = centers.min(axis=0) - float(margin)
    upper = centers.max(axis=0) + float(margin)
    mask = np.all((points >= lower[None, :]) & (points <= upper[None, :]), axis=1)
    return points[mask]


def detect_grasp_collisions(
    grasp_group: GraspGroup,
    points: np.ndarray,
    *,
    empty_thresh: int = 0,
    finger_width: float = DEFAULT_FINGER_WIDTH,
    depth_base: float = DEFAULT_DEPTH_BASE,
    height: float = DEFAULT_COLLISION_HEIGHT,
    workspace_margin: float = DEFAULT_WORKSPACE_MARGIN,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect parallel-jaw gripper collisions against a scene point cloud.

    The test follows the GraspNet gripper-frame box checks: points are
    transformed into each grasp frame, then tested against the left finger,
    right finger, and palm-bottom solid volumes. `empty_thresh <= 0` disables
    empty-grasp rejection and only reports geometric collisions.
    """

    grasp_array = _as_grasp_array(grasp_group)
    num_grasps = int(grasp_array.shape[0])
    scene_points = _as_scene_points(points)
    if num_grasps == 0:
        return (
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=np.int32),
        )
    if scene_points.shape[0] == 0:
        empty_mask = np.full(num_grasps, bool(int(empty_thresh) > 0), dtype=bool)
        return np.zeros(num_grasps, dtype=bool), empty_mask, np.zeros(num_grasps, dtype=np.int32)
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if float(finger_width) <= 0.0:
        raise ValueError(f"finger_width must be positive, got {finger_width}")
    if float(depth_base) < 0.0:
        raise ValueError(f"depth_base must be non-negative, got {depth_base}")
    if float(height) <= 0.0:
        raise ValueError(f"height must be positive, got {height}")
    if float(workspace_margin) < 0.0:
        raise ValueError(f"workspace_margin must be non-negative, got {workspace_margin}")

    collision_mask = np.zeros(num_grasps, dtype=bool)
    empty_mask = np.zeros(num_grasps, dtype=bool)
    inner_counts = np.zeros(num_grasps, dtype=np.int32)

    translations = grasp_array[:, 13:16]
    rotations = grasp_array[:, 4:13].reshape(-1, 3, 3)
    depths = grasp_array[:, 3]
    widths = grasp_array[:, 1]
    heights = np.maximum(grasp_array[:, 2], float(height))
    threshold = int(empty_thresh)

    for start in range(0, num_grasps, int(batch_size)):
        end = min(start + int(batch_size), num_grasps)
        batch_centers = translations[start:end]
        batch_points = _workspace_points_for_batch(
            scene_points,
            batch_centers,
            margin=float(workspace_margin) + float(np.max(depths[start:end])) + float(np.max(widths[start:end])),
        )
        if batch_points.shape[0] == 0:
            if threshold > 0:
                empty_mask[start:end] = True
            continue

        target = batch_points[None, :, :] - batch_centers[:, None, :]
        target = np.matmul(target, rotations[start:end])

        grasp_depths = depths[start:end, None]
        grasp_widths = widths[start:end, None]
        grasp_heights = heights[start:end, None]

        z_mask = (target[:, :, 2] > -(grasp_heights / 2.0)) & (target[:, :, 2] < (grasp_heights / 2.0))
        x_finger_mask = (target[:, :, 0] > -float(depth_base)) & (target[:, :, 0] < grasp_depths)
        y_left_outer = target[:, :, 1] > -(grasp_widths / 2.0 + float(finger_width))
        y_left_inner = target[:, :, 1] < -(grasp_widths / 2.0)
        y_right_inner = target[:, :, 1] > grasp_widths / 2.0
        y_right_outer = target[:, :, 1] < (grasp_widths / 2.0 + float(finger_width))
        x_palm_mask = (target[:, :, 0] > -(float(depth_base) + float(finger_width))) & (
            target[:, :, 0] < -float(depth_base)
        )

        left_mask = z_mask & x_finger_mask & y_left_outer & y_left_inner
        right_mask = z_mask & x_finger_mask & y_right_outer & y_right_inner
        palm_mask = z_mask & y_left_outer & y_right_outer & x_palm_mask
        inner_mask = z_mask & x_finger_mask & (~y_left_inner) & (~y_right_inner)

        collision_mask[start:end] = np.any(left_mask | right_mask | palm_mask, axis=1)
        counts = np.sum(inner_mask, axis=1).astype(np.int32, copy=False)
        inner_counts[start:end] = counts
        if threshold > 0:
            empty_mask[start:end] = counts < threshold

    return collision_mask, empty_mask, inner_counts


def filter_collision_free_grasps(
    grasp_group: GraspGroup,
    points: np.ndarray,
    *,
    empty_thresh: int = 0,
    finger_width: float = DEFAULT_FINGER_WIDTH,
    depth_base: float = DEFAULT_DEPTH_BASE,
    height: float = DEFAULT_COLLISION_HEIGHT,
    workspace_margin: float = DEFAULT_WORKSPACE_MARGIN,
    batch_size: int = 256,
) -> CollisionFilterResult:
    grasp_array = _as_grasp_array(grasp_group)
    num_grasps = int(grasp_array.shape[0])
    if num_grasps == 0:
        return _empty_result(0)

    collision_mask, empty_mask, inner_counts = detect_grasp_collisions(
        grasp_group,
        points,
        empty_thresh=int(empty_thresh),
        finger_width=float(finger_width),
        depth_base=float(depth_base),
        height=float(height),
        workspace_margin=float(workspace_margin),
        batch_size=int(batch_size),
    )
    keep_mask = ~(collision_mask | empty_mask)
    filtered = GraspGroup(grasp_array[keep_mask].astype(np.float32, copy=True))
    filtered.sort_by_score()
    return CollisionFilterResult(
        grasp_group=filtered,
        keep_mask=keep_mask,
        collision_mask=collision_mask,
        empty_mask=empty_mask,
        inner_counts=inner_counts,
        num_input=num_grasps,
        num_collision_free=int(np.count_nonzero(keep_mask)),
    )


__all__ = [
    "CollisionFilterResult",
    "detect_grasp_collisions",
    "filter_collision_free_grasps",
]
