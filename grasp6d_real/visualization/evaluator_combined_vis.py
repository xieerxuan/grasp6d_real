from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grasp6d_real.dataset.evaluator_dataset import EvaluatorDataset
from grasp6d_real.model.representation.grasp_repr import (
    DEFAULT_GRIPPER_HEIGHT,
    DEFAULT_GRIPPER_NUM_POINTS,
    grasp_repr_to_grasp17d_np,
    grasp_repr_with_width_to_control_points_np,
    grasp_repr_with_width_to_gripper_points_np,
)
from grasp6d_real.visualization.open3d_vis import _import_open3d


OBJECT_COLOR = np.asarray([0.25, 0.62, 0.92], dtype=np.float64)
GRIPPER_COLOR = np.asarray([1.0, 0.45, 0.08], dtype=np.float64)
AXIS_SIZE = 0.05


def _as_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def build_evaluator_combined_points(
    *,
    points: np.ndarray,
    grasp: np.ndarray,
    gripper_depth: float,
    gripper_height: float = DEFAULT_GRIPPER_HEIGHT,
    gripper_num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the same [x, y, z, is_gripper] cloud used by the evaluator."""

    object_points = np.asarray(points, dtype=np.float32)
    grasp_array = np.asarray(grasp, dtype=np.float32)
    if object_points.ndim != 2 or object_points.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {object_points.shape}")
    if grasp_array.shape != (10,):
        raise ValueError(f"grasp must have shape [10], got {grasp_array.shape}")

    if int(gripper_num_points) == 11:
        gripper_points = grasp_repr_with_width_to_control_points_np(
            grasp_array,
            depth=float(gripper_depth),
            height=float(gripper_height),
        )
    else:
        gripper_points = grasp_repr_with_width_to_gripper_points_np(
            grasp_array,
            depth=float(gripper_depth),
            height=float(gripper_height),
            num_points=int(gripper_num_points),
        )

    object_indicator = np.zeros((object_points.shape[0], 1), dtype=np.float32)
    gripper_indicator = np.ones((gripper_points.shape[0], 1), dtype=np.float32)
    combined_points = np.concatenate(
        [
            np.concatenate([object_points, object_indicator], axis=1),
            np.concatenate([gripper_points.astype(np.float32, copy=False), gripper_indicator], axis=1),
        ],
        axis=0,
    )
    return combined_points.astype(np.float32, copy=False), gripper_points.astype(np.float32, copy=False)


def _make_colored_cloud(points: np.ndarray, color: np.ndarray):
    o3d = _import_open3d()
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    colors = np.broadcast_to(np.asarray(color, dtype=np.float64), (points.shape[0], 3))
    point_cloud.colors = o3d.utility.Vector3dVector(colors.copy())
    return point_cloud


def _create_mesh_box(width: float, height: float, depth: float):
    o3d = _import_open3d()
    box = o3d.geometry.TriangleMesh()
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [width, 0.0, 0.0],
            [0.0, 0.0, depth],
            [width, 0.0, depth],
            [0.0, height, 0.0],
            [width, height, 0.0],
            [0.0, height, depth],
            [width, height, depth],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ],
        dtype=np.int32,
    )
    box.vertices = o3d.utility.Vector3dVector(vertices)
    box.triangles = o3d.utility.Vector3iVector(triangles)
    return box


def _make_thin_gripper_mesh(grasp_row: np.ndarray, *, thickness: float):
    o3d = _import_open3d()
    grasp = np.asarray(grasp_row, dtype=np.float32).reshape(17)
    width = float(grasp[1])
    depth = float(grasp[3])
    rotation = grasp[4:13].reshape(3, 3)
    center = grasp[13:16]

    finger_width = max(float(thickness), 1.0e-4)
    height = finger_width
    tail_length = 0.04
    depth_base = 0.02

    left = _create_mesh_box(depth + depth_base + finger_width, finger_width, height)
    right = _create_mesh_box(depth + depth_base + finger_width, finger_width, height)
    bottom = _create_mesh_box(finger_width, width, height)
    tail = _create_mesh_box(tail_length, finger_width, height)

    left_points = np.asarray(left.vertices)
    right_points = np.asarray(right.vertices)
    bottom_points = np.asarray(bottom.vertices)
    tail_points = np.asarray(tail.vertices)

    left_points[:, 0] -= depth_base + finger_width
    left_points[:, 1] -= width / 2.0 + finger_width
    left_points[:, 2] -= height / 2.0

    right_points[:, 0] -= depth_base + finger_width
    right_points[:, 1] += width / 2.0
    right_points[:, 2] -= height / 2.0

    bottom_points[:, 0] -= finger_width + depth_base
    bottom_points[:, 1] -= width / 2.0
    bottom_points[:, 2] -= height / 2.0

    tail_points[:, 0] -= tail_length + finger_width + depth_base
    tail_points[:, 1] -= finger_width / 2.0
    tail_points[:, 2] -= height / 2.0

    vertices = np.concatenate([left_points, right_points, bottom_points, tail_points], axis=0)
    vertices = vertices @ rotation.T + center[None, :]
    triangles = np.concatenate(
        [
            np.asarray(left.triangles, dtype=np.int32),
            np.asarray(right.triangles, dtype=np.int32) + 8,
            np.asarray(bottom.triangles, dtype=np.int32) + 16,
            np.asarray(tail.triangles, dtype=np.int32) + 24,
        ],
        axis=0,
    )
    colors = np.tile(GRIPPER_COLOR.reshape(1, 3), (vertices.shape[0], 1))

    gripper = o3d.geometry.TriangleMesh()
    gripper.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    gripper.triangles = o3d.utility.Vector3iVector(triangles)
    gripper.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    gripper.compute_vertex_normals()
    return gripper


def _make_combined_cloud(combined_points: np.ndarray):
    o3d = _import_open3d()
    xyz = np.asarray(combined_points[:, :3], dtype=np.float64)
    indicator = np.asarray(combined_points[:, 3], dtype=np.float64)
    colors = np.empty((combined_points.shape[0], 3), dtype=np.float64)
    colors[indicator < 0.5] = OBJECT_COLOR
    colors[indicator >= 0.5] = GRIPPER_COLOR

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(xyz)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    return point_cloud


def _make_gripper_lines(grasp: np.ndarray, *, depth: float, height: float):
    o3d = _import_open3d()
    control_points = grasp_repr_with_width_to_control_points_np(
        np.asarray(grasp, dtype=np.float32),
        depth=float(depth),
        height=float(height),
    )
    lines = np.asarray(
        [
            [0, 1],
            [0, 2],
            [1, 3],
            [2, 4],
            [3, 5],
            [4, 5],
            [0, 6],
            [3, 7],
            [3, 8],
            [4, 9],
            [4, 10],
            [7, 9],
            [8, 10],
        ],
        dtype=np.int32,
    )
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(control_points.astype(np.float64))
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(
        np.broadcast_to(GRIPPER_COLOR, (lines.shape[0], 3)).astype(np.float64).copy()
    )
    return line_set


def _make_fork_gripper_mesh(
    grasp: np.ndarray,
    *,
    depth: float,
    height: float,
    score: float,
    object_id: int,
    line_width: float,
):
    grasp_array = np.asarray(grasp, dtype=np.float32).reshape(10)
    grasp_17d = grasp_repr_to_grasp17d_np(
        grasp_array[:9],
        width=grasp_array[9],
        depth=float(depth),
        height=float(height),
        score=float(score),
        object_id=int(object_id),
    ).reshape(17)
    return _make_thin_gripper_mesh(grasp_17d, thickness=float(line_width))


def _write_labeled_xyz(path: Path, combined_points: np.ndarray) -> None:
    header = "x y z is_gripper"
    np.savetxt(path, combined_points, fmt="%.8f %.8f %.8f %.0f", header=header, comments="")


def _set_equal_axes(ax, points: np.ndarray) -> None:
    xyz = np.asarray(points, dtype=np.float64)
    center = xyz.mean(axis=0)
    span = xyz.max(axis=0) - xyz.min(axis=0)
    radius = max(float(span.max()) * 0.55, 0.02)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def _save_matplotlib_render(
    *,
    path: Path,
    object_points: np.ndarray,
    gripper_points: np.ndarray,
    gripper_mesh: Any | None,
    point_size: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9.0, 7.0), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        object_points[:, 0],
        object_points[:, 1],
        object_points[:, 2],
        s=max(float(point_size), 1.0),
        c=[OBJECT_COLOR],
        alpha=0.72,
        depthshade=False,
        label="object",
    )
    ax.scatter(
        gripper_points[:, 0],
        gripper_points[:, 1],
        gripper_points[:, 2],
        s=max(float(point_size) * 4.0, 8.0),
        c=[GRIPPER_COLOR],
        alpha=0.96,
        depthshade=False,
        label="gripper",
    )
    view_points = [object_points, gripper_points]
    if gripper_mesh is not None:
        vertices = np.asarray(gripper_mesh.vertices, dtype=np.float64)
        triangles = np.asarray(gripper_mesh.triangles, dtype=np.int32)
        if vertices.size > 0 and triangles.size > 0:
            ax.plot_trisurf(
                vertices[:, 0],
                vertices[:, 1],
                vertices[:, 2],
                triangles=triangles,
                color=GRIPPER_COLOR,
                alpha=0.24,
                linewidth=0.25,
                edgecolor=GRIPPER_COLOR * 0.75,
                shade=False,
            )
            view_points.append(vertices)
    _set_equal_axes(ax, np.concatenate(view_points, axis=0))
    ax.view_init(elev=24.0, azim=-45.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(loc="upper right")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _frame_view(viewer, geometries: list[Any]) -> None:
    o3d = _import_open3d()
    bounds = []
    for geometry in geometries:
        if hasattr(geometry, "get_axis_aligned_bounding_box"):
            bbox = geometry.get_axis_aligned_bounding_box()
            if not bbox.is_empty():
                bounds.append(bbox)
    if not bounds:
        return
    bbox = bounds[0]
    for other in bounds[1:]:
        bbox += other
    center = bbox.get_center()
    extent = float(np.linalg.norm(bbox.get_extent()))
    ctr = viewer.get_view_control()
    ctr.set_lookat(center)
    ctr.set_front([0.7, -0.7, 0.45])
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_zoom(0.65 if extent > 0.0 else 0.8)


def _render_open3d_scene(
    *,
    window_name: str,
    geometries: list[Any],
    point_size: float,
    open_window: bool,
    screenshot_path: Path | None,
    width: int,
    height: int,
) -> bool:
    if not open_window and screenshot_path is None:
        return False
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False

    o3d = _import_open3d()
    viewer = o3d.visualization.Visualizer()
    visible = bool(open_window)
    viewer.create_window(window_name=window_name, width=int(width), height=int(height), visible=visible)
    for geometry in geometries:
        viewer.add_geometry(geometry)
    render_option = viewer.get_render_option()
    render_option.point_size = float(point_size)
    render_option.background_color = np.asarray([0.05, 0.05, 0.05], dtype=np.float64)
    _frame_view(viewer, geometries)
    viewer.poll_events()
    viewer.update_renderer()
    if screenshot_path is not None:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        viewer.capture_screen_image(str(screenshot_path), do_render=True)
    if open_window:
        viewer.run()
    viewer.destroy_window()
    return bool(open_window)


def inspect_evaluator_combined_sample(
    *,
    processed_root: str | Path,
    output_dir: str | Path,
    split: str = "train",
    camera: str | None = None,
    sample_index: int = 0,
    seed: int = 0,
    max_samples: int | None = None,
    negative_ratio: float = 0.0,
    hard_negative_ratio: float = 0.5,
    translation_noise_scale: float = 0.015,
    rotation_noise_scale: float = 0.35,
    min_negative_translation: float = 0.01,
    gripper_depth: float = 0.02,
    gripper_height: float = DEFAULT_GRIPPER_HEIGHT,
    gripper_num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
    show_fork_gripper: bool = True,
    gripper_line_width: float = 0.002,
    open_window: bool = True,
    save_screenshot: bool = True,
    point_size: float = 6.0,
    window_width: int = 1280,
    window_height: int = 900,
) -> dict[str, Any]:
    o3d = _import_open3d()

    dataset = EvaluatorDataset(
        processed_root=processed_root,
        split=split,
        camera=camera,
        seed=seed,
        max_samples=max_samples,
        negative_ratio=negative_ratio,
        hard_negative_ratio=hard_negative_ratio,
        translation_noise_scale=translation_noise_scale,
        rotation_noise_scale=rotation_noise_scale,
        min_negative_translation=min_negative_translation,
    )
    if len(dataset) == 0:
        raise RuntimeError("evaluator dataset is empty")
    index = int(sample_index)
    if index < 0 or index >= len(dataset):
        raise IndexError(f"sample_index={index} out of range for evaluator dataset length {len(dataset)}")

    sample = dataset[index]
    record = dataset.records[index]
    points = _as_numpy(sample["points"]).astype(np.float32, copy=False)
    grasp = _as_numpy(sample["grasp"]).astype(np.float32, copy=False)
    combined_points, gripper_points = build_evaluator_combined_points(
        points=points,
        grasp=grasp,
        gripper_depth=gripper_depth,
        gripper_height=gripper_height,
        gripper_num_points=gripper_num_points,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stem = f"{sample['sample_id']}_evaluator_{sample['negative_kind']}"

    object_cloud = _make_colored_cloud(points, OBJECT_COLOR)
    gripper_cloud = _make_colored_cloud(gripper_points, GRIPPER_COLOR)
    combined_cloud = _make_combined_cloud(combined_points)
    gripper_lines = _make_gripper_lines(grasp, depth=gripper_depth, height=gripper_height)
    fork_gripper_mesh = (
        _make_fork_gripper_mesh(
            grasp,
            depth=gripper_depth,
            height=gripper_height,
            score=float(_as_numpy(sample["quality"])),
            object_id=int(sample["object_id"]),
            line_width=float(gripper_line_width),
        )
        if bool(show_fork_gripper)
        else None
    )
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=AXIS_SIZE, origin=[0.0, 0.0, 0.0])

    object_cloud_path = output_path / f"{stem}_object_points.ply"
    gripper_cloud_path = output_path / f"{stem}_gripper_points.ply"
    combined_cloud_path = output_path / f"{stem}_combined_points.ply"
    combined_xyz_path = output_path / f"{stem}_combined_points_xyz_label.txt"
    report_path = output_path / f"{stem}_report.json"
    screenshot_path = output_path / f"{stem}_open3d_render.png" if bool(save_screenshot) else None
    static_render_path = output_path / f"{stem}_static_render.png" if bool(save_screenshot) else None

    o3d.io.write_point_cloud(str(object_cloud_path), object_cloud, write_ascii=False, compressed=False)
    o3d.io.write_point_cloud(str(gripper_cloud_path), gripper_cloud, write_ascii=False, compressed=False)
    o3d.io.write_point_cloud(str(combined_cloud_path), combined_cloud, write_ascii=False, compressed=False)
    _write_labeled_xyz(combined_xyz_path, combined_points)
    if static_render_path is not None:
        _save_matplotlib_render(
            path=static_render_path,
            object_points=points,
            gripper_points=gripper_points,
            gripper_mesh=fork_gripper_mesh,
            point_size=point_size,
        )
    render_geometries = [combined_cloud]
    if fork_gripper_mesh is not None:
        render_geometries.append(fork_gripper_mesh)
    render_geometries.extend([gripper_lines, axes])

    window_opened = _render_open3d_scene(
        window_name=f"{sample['sample_id']} Evaluator Combined Cloud",
        geometries=render_geometries,
        point_size=point_size,
        open_window=bool(open_window),
        screenshot_path=screenshot_path,
        width=window_width,
        height=window_height,
    )

    report = {
        "selection": {
            "sample_index": index,
            "sample_id": str(sample["sample_id"]),
            "scene_id": str(sample["scene_id"]),
            "frame_id": str(sample["frame_id"]),
            "object_id": int(sample["object_id"]),
            "camera": str(record.camera),
            "split": str(record.split),
            "record": asdict(record),
        },
        "evaluator_sample": {
            "label": float(_as_numpy(sample["label"])),
            "negative_kind": str(sample["negative_kind"]),
            "is_negative": bool(sample["is_negative"]),
            "quality": float(_as_numpy(sample["quality"])),
            "grasp": grasp.astype(float).tolist(),
            "positive_grasp": _as_numpy(sample["positive_grasp"]).astype(float).tolist(),
            "positive_index": int(sample["positive_index"]),
        },
        "geometry": {
            "object_point_count": int(points.shape[0]),
            "gripper_point_count": int(gripper_points.shape[0]),
            "combined_point_count": int(combined_points.shape[0]),
            "combined_point_dim": int(combined_points.shape[1]),
            "indicator_semantics": {"0": "object point", "1": "gripper point"},
            "gripper_depth": float(gripper_depth),
            "gripper_height": float(gripper_height),
            "gripper_num_points": int(gripper_num_points),
            "show_fork_gripper": bool(show_fork_gripper),
            "gripper_line_width": float(gripper_line_width),
        },
        "artifacts": {
            "object_cloud_path": str(object_cloud_path),
            "gripper_cloud_path": str(gripper_cloud_path),
            "combined_cloud_path": str(combined_cloud_path),
            "combined_xyz_label_path": str(combined_xyz_path),
            "open3d_screenshot_path": None if screenshot_path is None else str(screenshot_path),
            "static_render_path": None if static_render_path is None else str(static_render_path),
            "window_opened": window_opened,
            "open_window_requested": bool(open_window),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "report": report,
        "report_path": str(report_path),
        "artifacts": report["artifacts"],
    }
