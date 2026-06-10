from __future__ import annotations

import numpy as np


def depth_to_cloud(
    depth: np.ndarray,
    camK: np.ndarray,
    depth_scale: float = 1000.0,
    organized: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project a depth image into a point cloud in camera frame.

    Args:
        depth: Depth image with shape [H, W]. Raw depth values are divided by
            ``depth_scale`` to get meters.
        camK: Camera intrinsics matrix with shape [3, 3].
        depth_scale: Raw depth unit to meter scale.
        organized: If ``True``, return an organized cloud of shape [H, W, 3].
            Otherwise return only valid points with shape [N, 3].

    Returns:
        points: Point cloud in camera frame, meters.
        valid_mask: Boolean mask of valid depth pixels with shape [H, W].
    """
    depth_array = np.asarray(depth)
    intrinsics = np.asarray(camK, dtype=np.float32)

    if depth_array.ndim != 2:
        raise ValueError(f"depth must have shape [H, W], got {depth_array.shape}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"camK must have shape [3, 3], got {intrinsics.shape}")
    if depth_scale <= 0:
        raise ValueError(f"depth_scale must be positive, got {depth_scale}")

    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("camK focal lengths must be non-zero")

    depth_m = depth_array.astype(np.float32) / float(depth_scale)
    valid_mask = np.isfinite(depth_m) & (depth_m > 0.0)

    height, width = depth_m.shape
    v_coords, u_coords = np.indices((height, width), dtype=np.float32)
    z = np.where(valid_mask, depth_m, 0.0)
    x = (u_coords - cx) * z / fx
    y = (v_coords - cy) * z / fy

    points = np.stack((x, y, z), axis=-1).astype(np.float32)
    if organized:
        return points, valid_mask
    return points[valid_mask], valid_mask
