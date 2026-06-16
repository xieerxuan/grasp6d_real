from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from graspnetAPI import GraspGroup

from grasp6d_real.common.pointcloud import clean_and_sample_points
from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.graspnet.label_adapter import load_object_local_grasps_for_frame
from grasp6d_real.graspnet.object_crop import crop_object_from_frame
from grasp6d_real.model.representation import DEFAULT_GRIPPER_HEIGHT, grasp_repr_to_grasp17d_np
from grasp6d_real.visualization.grasp_vis import score_to_rgb, select_top_grasps
from grasp6d_real.visualization.open3d_vis import _import_open3d, make_open3d_point_cloud
from grasp6d_real.visualization.prediction_panels import (
    DEFAULT_GRIPPER_DEPTH,
    _default_diffusion_sampling_cfg,
    _instantiate_sampler_from_checkpoint,
)


def _import_open3d_gui():
    try:
        import open3d as o3d
        from open3d.visualization import gui, rendering
    except ImportError as exc:
        raise RuntimeError("open3d is required for raw sampler grasp visualization") from exc
    return o3d, gui, rendering


def _sample_id(scene_id: str, frame_id: str, object_id: int) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}"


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


def _make_gripper_mesh(grasp_row: np.ndarray, *, thickness: float):
    o3d = _import_open3d()
    grasp = np.asarray(grasp_row, dtype=np.float32).reshape(17)
    score = float(grasp[0])
    width = float(grasp[1])
    depth = float(grasp[3])
    rotation = grasp[4:13].reshape(3, 3)
    center = grasp[13:16]
    color = score_to_rgb(score)

    finger_width = max(float(thickness), 1e-4)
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
    colors = np.tile(np.asarray(color, dtype=np.float64).reshape(1, 3), (vertices.shape[0], 1))

    gripper = o3d.geometry.TriangleMesh()
    gripper.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    gripper.triangles = o3d.utility.Vector3iVector(triangles)
    gripper.vertex_colors = o3d.utility.Vector3dVector(colors)
    gripper.compute_vertex_normals()
    return gripper


def _grasp_group_to_thin_geometries(grasp_group: GraspGroup, *, gripper_line_width: float) -> list:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32)
    if grasp_array.size == 0:
        return []
    return [_make_gripper_mesh(grasp_row, thickness=gripper_line_width) for grasp_row in grasp_array]


def _make_bounds(points: np.ndarray):
    o3d = _import_open3d()
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.size == 0:
        points_array = np.array([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]], dtype=np.float32)
    return o3d.geometry.AxisAlignedBoundingBox(
        points_array.min(axis=0).astype(np.float64),
        points_array.max(axis=0).astype(np.float64),
    )


class _RawSamplerGraspWindow:
    def __init__(
        self,
        *,
        output_dir: Path,
        sample_id: str,
        point_cloud,
        grasp_geometries: list,
        view_points: np.ndarray,
        point_size: float,
        width: int = 1280,
        height: int = 900,
    ) -> None:
        o3d, gui, rendering = _import_open3d_gui()
        self._o3d = o3d
        self._gui = gui
        self._rendering = rendering
        self.output_dir = output_dir
        self.sample_id = sample_id
        self.message = f"{sample_id}  grasps={len(grasp_geometries)}"

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(f"{sample_id} Raw Sampler Grasps", int(width), int(height))
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)

        self.controls = gui.Horiz(6)
        self.info_label = gui.Label(self.message)
        self.capture_button = gui.Button("Capture")
        self.capture_button.set_on_clicked(self._capture)
        self.controls.add_child(self.info_label)
        self.controls.add_stretch()
        self.controls.add_child(self.capture_button)
        self.window.add_child(self.controls)

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([1.0, 1.0, 1.0, 1.0])
        self.scene_widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        self.window.add_child(self.scene_widget)

        point_material = rendering.MaterialRecord()
        point_material.shader = "defaultUnlit"
        point_material.point_size = float(point_size)
        point_material.base_color = [1.0, 1.0, 1.0, 1.0]

        mesh_material = rendering.MaterialRecord()
        mesh_material.shader = "defaultLit"

        self.scene_widget.scene.add_geometry("raw_object_cloud", point_cloud, point_material)
        for index, geometry in enumerate(grasp_geometries):
            self.scene_widget.scene.add_geometry(f"grasp_{index:04d}", geometry, mesh_material)

        bounds = _make_bounds(view_points)
        self.scene_widget.setup_camera(60.0, bounds, np.asarray(bounds.get_center(), dtype=np.float32))

    def _on_layout(self, ctx) -> None:
        gui = self._gui
        rect = self.window.content_rect
        em = ctx.theme.font_size
        controls_height = int(np.ceil(2.6 * em))
        self.controls.frame = gui.Rect(rect.x, rect.y, rect.width, min(controls_height, rect.height))
        self.scene_widget.frame = gui.Rect(
            rect.x,
            self.controls.frame.get_bottom(),
            rect.width,
            max(0, rect.get_bottom() - self.controls.frame.get_bottom()),
        )

    def _on_close(self) -> bool:
        self._gui.Application.instance.quit()
        return True

    def _capture(self) -> None:
        output_path = self.output_dir / f"{self.sample_id}_raw_sampler_grasp.png"

        def _save(image) -> None:
            self._o3d.io.write_image(str(output_path), image, 9)
            self._gui.Application.instance.post_to_main_thread(
                self.window,
                lambda: setattr(self.info_label, "text", f"{self.message}  saved {output_path.name}"),
            )

        self.scene_widget.scene.scene.render_to_image(_save)

    def run(self) -> None:
        self._gui.Application.instance.run()


def save_raw_sampler_grasp_report(report: dict[str, Any], output_dir: str | Path) -> Path:
    output_path = resolve_path(output_dir)
    assert output_path is not None
    output_path.mkdir(parents=True, exist_ok=True)

    selection = report["selection"]
    sample_id = _sample_id(selection["scene_id"], selection["frame_id"], int(selection["object_id"]))
    report_path = output_path / f"{sample_id}_raw_sampler_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    return report_path


def _build_report(
    *,
    dataset_root: str | Path,
    scene_id: str,
    frame_id: str,
    camera: str,
    object_id: int,
    fric_coef_thresh: float,
    object_points_local: np.ndarray,
    center_cam: np.ndarray,
    radius: float,
    local_grasps: GraspGroup,
    shown_grasps: GraspGroup,
) -> dict[str, Any]:
    grasp_array = np.asarray(local_grasps.grasp_group_array, dtype=np.float32)
    shown_array = np.asarray(shown_grasps.grasp_group_array, dtype=np.float32)
    return {
        "selection": {
            "dataset_root": str(resolve_path(dataset_root)),
            "scene_id": str(scene_id),
            "frame_id": str(frame_id),
            "camera": str(camera),
            "object_id": int(object_id),
        },
        "object_cloud": {
            "source": "raw_rgbd_label_crop",
            "num_points": int(object_points_local.shape[0]),
            "downsampled": False,
            "center_cam": np.asarray(center_cam, dtype=np.float32).tolist(),
            "radius": float(radius),
        },
        "sampler_grasps": {
            "source": "graspnet_positive_labels_localized_to_raw_object_centroid",
            "format": "graspnet_17d_local",
            "fric_coef_thresh": float(fric_coef_thresh),
            "num_total": int(grasp_array.shape[0]),
            "num_shown": int(shown_array.shape[0]),
        },
    }


def _build_sampled_report(
    *,
    dataset_root: str | Path,
    scene_id: str,
    frame_id: str,
    camera: str,
    object_id: int,
    object_points_local: np.ndarray,
    center_cam: np.ndarray,
    radius: float,
    sampler_checkpoint: str | Path,
    sampler_type: str,
    num_points: int,
    sampled_input_points: int,
    outlier_method: str,
    num_grasp_samples: int,
    sampled_grasps_17d: np.ndarray,
    sampling_method: str | None,
    num_inference_steps: int | None,
    eta: float | None,
) -> dict[str, Any]:
    grasp_array = np.asarray(sampled_grasps_17d, dtype=np.float32).reshape(-1, 17)
    return {
        "selection": {
            "dataset_root": str(resolve_path(dataset_root)),
            "scene_id": str(scene_id),
            "frame_id": str(frame_id),
            "camera": str(camera),
            "object_id": int(object_id),
        },
        "object_cloud": {
            "source": "raw_rgbd_label_crop",
            "num_points": int(object_points_local.shape[0]),
            "downsampled": False,
            "center_cam": np.asarray(center_cam, dtype=np.float32).tolist(),
            "radius": float(radius),
        },
        "sampler_grasps": {
            "source": "sampler_checkpoint_random_samples",
            "format": "graspnet_17d_local",
            "sampler_checkpoint": str(resolve_path(sampler_checkpoint)),
            "sampler_type": str(sampler_type),
            "num_points": int(num_points),
            "sampled_input_points": int(sampled_input_points),
            "outlier_method": str(outlier_method),
            "num_total": int(grasp_array.shape[0]),
            "num_shown": int(grasp_array.shape[0]),
            "sampling_method": None if sampling_method is None else str(sampling_method),
            "num_inference_steps": None if num_inference_steps is None else int(num_inference_steps),
            "eta": None if eta is None else float(eta),
        },
    }


def save_and_show_raw_sampler_grasps(
    *,
    output_dir: str | Path,
    scene_id: str,
    frame_id: str,
    object_id: int,
    points_local: np.ndarray,
    colors: np.ndarray | None,
    grasps_raw_17d: np.ndarray,
    open_window: bool = True,
    point_size: float = 2.0,
    max_grasps_to_show: int | None = None,
    gripper_line_width: float = 0.002,
    window_name: str | None = None,
) -> dict[str, Any]:
    o3d = _import_open3d()

    output_path = resolve_path(output_dir)
    assert output_path is not None
    output_path.mkdir(parents=True, exist_ok=True)

    sample_id = _sample_id(scene_id, frame_id, object_id)
    point_cloud = make_open3d_point_cloud(points=np.asarray(points_local, dtype=np.float32), rgb=colors)
    cloud_path = output_path / f"{sample_id}_raw_object_cloud.ply"
    o3d.io.write_point_cloud(str(cloud_path), point_cloud, write_ascii=False, compressed=False)

    grasp_array = np.asarray(grasps_raw_17d, dtype=np.float32)
    grasp_group = GraspGroup(grasp_array.copy().reshape(-1, 17))
    shown_group = select_top_grasps(grasp_group, max_grasps=max_grasps_to_show)
    shown_grasp_geometries = _grasp_group_to_thin_geometries(
        shown_group,
        gripper_line_width=float(gripper_line_width),
    )

    window_opened = False
    open_window_requested = bool(open_window)
    if open_window_requested:
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            grasp_points = [np.asarray(points_local, dtype=np.float32)]
            for geometry in shown_grasp_geometries:
                grasp_points.append(np.asarray(geometry.vertices, dtype=np.float32))
            view_points = np.concatenate(grasp_points, axis=0)
            window = _RawSamplerGraspWindow(
                output_dir=output_path,
                sample_id=sample_id,
                point_cloud=point_cloud,
                grasp_geometries=shown_grasp_geometries,
                view_points=view_points,
                point_size=float(point_size),
            )
            if window_name is not None:
                window.window.title = str(window_name)
            window.run()
            window_opened = True
        else:
            open_window_requested = False

    return {
        "cloud_path": str(cloud_path),
        "cloud_point_count": int(points_local.shape[0]),
        "grasp_count": int(grasp_array.shape[0]),
        "shown_grasp_count": int(np.asarray(shown_group.grasp_group_array).shape[0]),
        "window_opened": window_opened,
        "open_window_requested": open_window_requested,
    }


def inspect_sampler_sampled_grasps(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    sampler_checkpoint: str | Path,
    sampler_type: str = "cvae",
    device: str = "cpu",
    camera: str = "realsense",
    num_points: int = 1024,
    num_grasp_samples: int = 20,
    sampling_method: str | None = None,
    num_inference_steps: int | None = None,
    eta: float | None = None,
    outlier_method: str = "statistical",
    outlier_nb_neighbors: int = 20,
    outlier_std_ratio: float = 2.0,
    open_window: bool = True,
    point_size: float = 2.0,
    gripper_line_width: float = 0.002,
) -> dict[str, Any]:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    if int(object_id) not in frame.object_ids:
        raise ValueError(
            f"object_id {int(object_id)} not present in frame {frame.scene_id}/{frame.frame_id}; "
            f"available={frame.object_ids}"
        )

    points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    object_crop = crop_object_from_frame(
        frame,
        object_id=int(object_id),
        points=points_organized,
        valid_mask=valid_mask,
    )
    sampling = clean_and_sample_points(
        object_crop.points_local,
        num_points=int(num_points),
        colors=object_crop.colors,
        outlier_method=str(outlier_method),
        outlier_nb_neighbors=int(outlier_nb_neighbors),
        outlier_std_ratio=float(outlier_std_ratio),
        repeat_if_less=True,
    )

    torch_device = torch.device(str(device))
    sampler_type_value = str(sampler_type).lower()
    sampler = _instantiate_sampler_from_checkpoint(
        sampler_checkpoint,
        sampler_type=sampler_type_value,
        device=torch_device,
    )
    sample_kwargs: dict[str, Any] = {}
    resolved_sampling_method = sampling_method
    resolved_num_inference_steps = num_inference_steps
    resolved_eta = eta
    if sampler_type_value == "diffusion":
        diffusion_sampling_cfg = _default_diffusion_sampling_cfg(sampler_checkpoint, torch_device)
        resolved_sampling_method = str(
            sampling_method if sampling_method is not None else diffusion_sampling_cfg["sampling_method"]
        )
        resolved_num_inference_steps = (
            num_inference_steps if num_inference_steps is not None else diffusion_sampling_cfg["num_inference_steps"]
        )
        resolved_eta = float(eta if eta is not None else diffusion_sampling_cfg["eta"])
        sample_kwargs["method"] = resolved_sampling_method
        sample_kwargs["eta"] = float(resolved_eta)
        if resolved_num_inference_steps is not None:
            sample_kwargs["num_inference_steps"] = int(resolved_num_inference_steps)

    points_tensor = torch.from_numpy(np.asarray(sampling.points, dtype=np.float32)).to(
        device=torch_device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        sampled = sampler.sample(points_tensor, num_samples=int(num_grasp_samples), **sample_kwargs)
    sampled_np = sampled.detach().cpu().numpy().astype(np.float32, copy=False)
    if sampled_np.ndim == 3:
        sampled_np = np.squeeze(sampled_np, axis=0)
    if sampled_np.ndim != 2 or sampled_np.shape[1] != 10:
        raise ValueError(f"sampler.sample must return shape [N, 10], got {sampled_np.shape}")

    gripper_depth = float(getattr(getattr(sampler, "criterion", None), "gripper_depth", DEFAULT_GRIPPER_DEPTH))
    gripper_height = float(getattr(getattr(sampler, "criterion", None), "gripper_height", DEFAULT_GRIPPER_HEIGHT))
    sampled_grasps_17d = grasp_repr_to_grasp17d_np(
        sampled_np[:, :9],
        width=sampled_np[:, 9],
        depth=gripper_depth,
        height=gripper_height,
        score=np.ones(sampled_np.shape[0], dtype=np.float32),
        object_id=int(object_id),
    )

    report = _build_sampled_report(
        dataset_root=dataset_root,
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        camera=frame.camera,
        object_id=int(object_id),
        object_points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        center_cam=np.asarray(object_crop.center_cam, dtype=np.float32),
        radius=float(object_crop.radius),
        sampler_checkpoint=sampler_checkpoint,
        sampler_type=sampler_type_value,
        num_points=int(num_points),
        sampled_input_points=int(sampling.num_output_points),
        outlier_method=str(outlier_method),
        num_grasp_samples=int(num_grasp_samples),
        sampled_grasps_17d=sampled_grasps_17d,
        sampling_method=resolved_sampling_method,
        num_inference_steps=resolved_num_inference_steps,
        eta=resolved_eta,
    )
    report_path = save_raw_sampler_grasp_report(report, output_dir)
    artifacts = save_and_show_raw_sampler_grasps(
        output_dir=output_dir,
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        object_id=int(object_id),
        points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        colors=None if object_crop.colors is None else np.asarray(object_crop.colors, dtype=np.uint8),
        grasps_raw_17d=sampled_grasps_17d,
        open_window=bool(open_window),
        point_size=float(point_size),
        max_grasps_to_show=None,
        gripper_line_width=float(gripper_line_width),
    )
    return {
        "report": report,
        "report_path": str(report_path),
        "artifacts": artifacts,
    }


def inspect_raw_sampler_grasps(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str = "realsense",
    fric_coef_thresh: float = 0.4,
    open_window: bool = True,
    point_size: float = 2.0,
    max_grasps_to_show: int | None = None,
    gripper_line_width: float = 0.002,
) -> dict[str, Any]:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    if int(object_id) not in frame.object_ids:
        raise ValueError(
            f"object_id {int(object_id)} not present in frame {frame.scene_id}/{frame.frame_id}; "
            f"available={frame.object_ids}"
        )

    points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    object_crop = crop_object_from_frame(
        frame,
        object_id=int(object_id),
        points=points_organized,
        valid_mask=valid_mask,
    )
    local_grasps = load_object_local_grasps_for_frame(
        frame=frame,
        object_id=int(object_id),
        graspnet_root=dataset_root,
        fric_coef_thresh=float(fric_coef_thresh),
    )
    shown_grasps = select_top_grasps(local_grasps, max_grasps=max_grasps_to_show)
    report = _build_report(
        dataset_root=dataset_root,
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        camera=frame.camera,
        object_id=int(object_id),
        fric_coef_thresh=float(fric_coef_thresh),
        object_points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        center_cam=np.asarray(object_crop.center_cam, dtype=np.float32),
        radius=float(object_crop.radius),
        local_grasps=local_grasps,
        shown_grasps=shown_grasps,
    )
    report_path = save_raw_sampler_grasp_report(report, output_dir)
    artifacts = save_and_show_raw_sampler_grasps(
        output_dir=output_dir,
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        object_id=int(object_id),
        points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        colors=None if object_crop.colors is None else np.asarray(object_crop.colors, dtype=np.uint8),
        grasps_raw_17d=np.asarray(local_grasps.grasp_group_array, dtype=np.float32),
        open_window=bool(open_window),
        point_size=float(point_size),
        max_grasps_to_show=max_grasps_to_show,
        gripper_line_width=float(gripper_line_width),
    )
    return {
        "report": report,
        "report_path": str(report_path),
        "artifacts": artifacts,
    }
