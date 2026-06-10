from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("open3d is required for point cloud visualization") from exc
    return o3d


def depth_to_colormap(depth: np.ndarray, valid_mask: np.ndarray, depth_scale: float) -> np.ndarray:
    depth_m = depth.astype(np.float32) / float(depth_scale)
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid_mask):
        valid_depth = depth_m[valid_mask]
        min_depth = float(valid_depth.min())
        max_depth = float(valid_depth.max())
        if max_depth > min_depth:
            normalized_values = (valid_depth - min_depth) / (max_depth - min_depth)
            normalized[valid_mask] = np.clip(normalized_values * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            normalized[valid_mask] = 255
    depth_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    depth_bgr[~valid_mask] = 0
    return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)


def save_rgb_depth_artifacts(
    output_dir: str | Path,
    scene_id: str,
    frame_id: str,
    rgb: np.ndarray,
    depth: np.ndarray,
    valid_mask: np.ndarray,
    depth_scale: float,
    show_rgb: bool = True,
    show_depth: bool = True,
) -> dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stem = f"{scene_id}_{frame_id}"
    artifacts: dict[str, str] = {}
    panels: list[np.ndarray] = []

    if show_rgb:
        rgb_path = output_path / f"{stem}_rgb.png"
        cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        artifacts["rgb_path"] = str(rgb_path)
        panels.append(rgb)

    if show_depth:
        depth_rgb = depth_to_colormap(depth, valid_mask, depth_scale)
        depth_path = output_path / f"{stem}_depth.png"
        cv2.imwrite(str(depth_path), cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR))
        artifacts["depth_path"] = str(depth_path)
        panels.append(depth_rgb)

    if panels:
        panel = np.concatenate(panels, axis=1)
        preview_path = output_path / f"{stem}_preview.png"
        cv2.imwrite(str(preview_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        artifacts["preview_path"] = str(preview_path)

    return artifacts


def make_open3d_point_cloud(
    points: np.ndarray,
    rgb: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
):
    o3d = _import_open3d()

    if points.ndim == 3:
        if valid_mask is None:
            valid_mask = np.any(points != 0.0, axis=-1)
        cloud_points = points[valid_mask]
    elif points.ndim == 2 and points.shape[1] == 3:
        cloud_points = points
    else:
        raise ValueError(f"points must have shape [H, W, 3] or [N, 3], got {points.shape}")

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(cloud_points.astype(np.float64))

    if rgb is not None:
        if valid_mask is not None and rgb.ndim == 3:
            colors = rgb[valid_mask]
        else:
            colors = rgb.reshape(-1, 3)
        point_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return point_cloud


def save_and_show_scene_cloud(
    output_dir: str | Path,
    scene_id: str,
    frame_id: str,
    points: np.ndarray,
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    open_window: bool = True,
    point_size: float = 2.0,
) -> dict[str, Any]:
    o3d = _import_open3d()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    point_cloud = make_open3d_point_cloud(points=points, rgb=rgb, valid_mask=valid_mask)
    cloud_path = output_path / f"{scene_id}_{frame_id}_scene_cloud.ply"
    o3d.io.write_point_cloud(str(cloud_path), point_cloud, write_ascii=False, compressed=False)

    window_opened = False
    if open_window:
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            viewer = o3d.visualization.Visualizer()
            viewer.create_window(window_name=f"{scene_id}/{frame_id} Scene Cloud")
            viewer.add_geometry(point_cloud)
            render_option = viewer.get_render_option()
            render_option.point_size = point_size
            render_option.background_color = np.asarray([0.05, 0.05, 0.05], dtype=np.float64)
            viewer.run()
            viewer.destroy_window()
            window_opened = True
        else:
            open_window = False

    return {
        "cloud_path": str(cloud_path),
        "cloud_point_count": int(np.count_nonzero(valid_mask)),
        "window_opened": window_opened,
        "open_window_requested": open_window,
    }
