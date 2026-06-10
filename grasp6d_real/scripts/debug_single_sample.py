from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.logger import configure_logging
from grasp6d_real.common.pointcloud import PointCloudSamplingResult, clean_and_sample_points
from grasp6d_real.graspnet.constants import DEFAULT_CAMERA, DEFAULT_DATASET_ROOT
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.graspnet.label_adapter import (
    load_object_grasps_for_frame,
    load_object_local_grasps_for_frame,
    transform_grasp_group,
)
from grasp6d_real.graspnet.object_crop import crop_object_from_frame
from grasp6d_real.visualization.open3d_vis import make_open3d_point_cloud


def _import_open3d():
    try:
        import open3d as o3d
        from open3d.visualization import gui, rendering
    except ImportError as exc:
        raise RuntimeError("open3d is required for the point cloud compare window") from exc
    return o3d, gui, rendering


@dataclass(frozen=True)
class DebugSampleBundle:
    report: dict[str, Any]
    raw_points_local: np.ndarray
    raw_colors: np.ndarray | None
    processed_points_local: np.ndarray
    processed_colors: np.ndarray | None
    sampled: PointCloudSamplingResult


def _estimate_axes_scale(points_local: np.ndarray) -> float:
    if points_local.size == 0:
        return 0.05
    radius = float(np.linalg.norm(points_local, axis=1).max(initial=0.0))
    return max(radius * 0.6, 0.03)


def _make_axes_geometry(scale: float):
    o3d, _, _ = _import_open3d()
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=float(scale), origin=[0.0, 0.0, 0.0])


def _make_bounds_from_points(points: np.ndarray):
    o3d, _, _ = _import_open3d()
    if points.size == 0:
        points = np.array([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]], dtype=np.float32)
    return o3d.geometry.AxisAlignedBoundingBox(
        points.min(axis=0).astype(np.float64),
        points.max(axis=0).astype(np.float64),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug one GraspNet object sample end-to-end.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--scene-id", default="scene_0000")
    parser.add_argument("--frame-id", default="0000")
    parser.add_argument("--object-id", type=int, required=True)
    parser.add_argument("--fric-coef-thresh", type=float, default=0.4)
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--outlier-method", choices=("none", "statistical"), default="statistical")
    parser.add_argument("--outlier-nb-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.0)
    parser.add_argument("--output-dir", default="outputs/debug_single_sample")
    parser.add_argument("--dump-json", action="store_true", help="Write a JSON report into output_dir.")
    parser.add_argument("--open-window", action="store_true", help="Open the existing four-panel Open3D debugger.")
    parser.add_argument("--max-grasps-to-show", type=int, default=20)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--window-width", type=int, default=1680)
    parser.add_argument("--window-height", type=int, default=980)
    return parser.parse_args()


def _translation_errors(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.shape != b.shape:
        raise ValueError(f"translation arrays must have identical shapes, got {a.shape} vs {b.shape}")
    if a.size == 0:
        return {"max": 0.0, "mean": 0.0, "median": 0.0}
    distances = np.linalg.norm(a - b, axis=1)
    return {
        "max": float(distances.max()),
        "mean": float(distances.mean()),
        "median": float(np.median(distances)),
    }


def prepare_debug_sample_bundle(args: argparse.Namespace) -> DebugSampleBundle:
    frame = load_rgbd_frame(
        dataset_root=args.dataset_root,
        scene_id=args.scene_id,
        frame_id=args.frame_id,
        camera=args.camera,
    )
    points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    object_crop = crop_object_from_frame(
        frame=frame,
        object_id=int(args.object_id),
        points=points_organized,
        valid_mask=valid_mask,
    )

    sampled = clean_and_sample_points(
        object_crop.points_local,
        num_points=int(args.num_points),
        colors=object_crop.colors,
        outlier_method=str(args.outlier_method),
        outlier_nb_neighbors=int(args.outlier_nb_neighbors),
        outlier_std_ratio=float(args.outlier_std_ratio),
        repeat_if_less=True,
    )

    camera_grasps = load_object_grasps_for_frame(
        frame=frame,
        object_id=int(args.object_id),
        graspnet_root=args.dataset_root,
        fric_coef_thresh=float(args.fric_coef_thresh),
    )
    local_grasps = load_object_local_grasps_for_frame(
        frame=frame,
        object_id=int(args.object_id),
        graspnet_root=args.dataset_root,
        fric_coef_thresh=float(args.fric_coef_thresh),
    )
    reconstructed_camera_grasps = transform_grasp_group(local_grasps, object_crop.T_local_to_cam)

    camera_grasp_array = np.asarray(camera_grasps.grasp_group_array, dtype=np.float32)
    local_grasp_array = np.asarray(local_grasps.grasp_group_array, dtype=np.float32)
    reconstructed_grasp_array = np.asarray(reconstructed_camera_grasps.grasp_group_array, dtype=np.float32)

    translation_error = _translation_errors(
        reconstructed_grasp_array[:, 13:16],
        camera_grasp_array[:, 13:16],
    )
    rotation_error = float(
        np.max(np.abs(reconstructed_grasp_array[:, 4:13] - camera_grasp_array[:, 4:13])) if len(camera_grasp_array) else 0.0
    )

    sampled_points_cam = object_crop.points_cam[sampled.kept_indices]

    report = {
        "selection": {
            "dataset_root": str(resolve_path(args.dataset_root)),
            "scene_id": frame.scene_id,
            "frame_id": frame.frame_id,
            "camera": frame.camera,
            "object_id": int(args.object_id),
        },
        "frame": {
            "image_height": int(frame.depth.shape[0]),
            "image_width": int(frame.depth.shape[1]),
            "factor_depth": float(frame.factor_depth),
            "available_object_ids": list(frame.object_ids),
        },
        "crop": {
            "num_scene_points": int(valid_mask.sum()),
            "num_object_points_raw": int(object_crop.num_points),
            "center_cam": object_crop.center_cam.astype(np.float32).tolist(),
            "radius": float(object_crop.radius),
        },
        "pointcloud_cleaning": {
            "outlier_method": str(args.outlier_method),
            "num_points_after_workspace": int(sampled.num_points_after_workspace),
            "num_points_after_outlier": int(sampled.num_points_after_outlier),
            "num_points_output": int(sampled.num_output_points),
            "sampled_points_local_mean": sampled.points.mean(axis=0).astype(np.float32).tolist(),
            "sampled_points_cam_mean": sampled_points_cam.mean(axis=0).astype(np.float32).tolist(),
        },
        "grasp_debug": {
            "num_camera_grasps": int(len(camera_grasp_array)),
            "num_local_grasps": int(len(local_grasp_array)),
            "camera_local_round_trip_translation_error_m": translation_error,
            "camera_local_round_trip_rotation_abs_max": rotation_error,
        },
        "transforms": {
            "T_local_to_cam": object_crop.T_local_to_cam.astype(np.float32).tolist(),
            "T_cam_to_local": object_crop.T_cam_to_local.astype(np.float32).tolist(),
        },
    }
    return DebugSampleBundle(
        report=report,
        raw_points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        raw_colors=None if object_crop.colors is None else np.asarray(object_crop.colors),
        processed_points_local=np.asarray(sampled.points, dtype=np.float32),
        processed_colors=None if sampled.colors is None else np.asarray(sampled.colors),
        sampled=sampled,
    )


def build_debug_report(args: argparse.Namespace) -> dict[str, Any]:
    return prepare_debug_sample_bundle(args).report


def print_debug_report(report: dict[str, Any]) -> None:
    selection = report["selection"]
    crop = report["crop"]
    pc = report["pointcloud_cleaning"]
    grasp = report["grasp_debug"]
    print(
        f"{selection['scene_id']}/{selection['frame_id']} object={selection['object_id']} "
        f"raw_crop={crop['num_object_points_raw']} cleaned={pc['num_points_after_outlier']} sampled={pc['num_points_output']}"
    )
    print(
        "round_trip_error_m "
        f"mean={grasp['camera_local_round_trip_translation_error_m']['mean']:.8f} "
        f"max={grasp['camera_local_round_trip_translation_error_m']['max']:.8f} "
        f"rot_abs_max={grasp['camera_local_round_trip_rotation_abs_max']:.8f}"
    )


def save_debug_report(report: dict[str, Any], output_dir: str | Path) -> Path:
    resolved_output_dir = resolve_path(output_dir)
    assert resolved_output_dir is not None
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    selection = report["selection"]
    report_path = resolved_output_dir / (
        f"{selection['scene_id']}_{selection['frame_id']}_object_{int(selection['object_id']):03d}_report.json"
    )
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    return report_path


class _ComparePanel:
    def __init__(self, window, title: str):
        o3d, gui, rendering = _import_open3d()
        self._o3d = o3d
        self._gui = gui
        self.window = window
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(window.renderer)
        self.widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        self.header = gui.Horiz(6)
        self.title_label = gui.Label(title)
        self.capture_button = gui.Button("Capture")
        self.header.add_child(self.title_label)
        self.header.add_stretch()
        self.header.add_child(self.capture_button)

    def set_frame(self, rect) -> None:
        margin = 8
        header_height = int(np.ceil(2.2 * self.window.theme.font_size))
        inner_x = rect.x + margin
        inner_y = rect.y + margin
        inner_width = max(0, rect.width - 2 * margin)
        inner_height = max(0, rect.height - 2 * margin)
        self.header.frame = self._gui.Rect(inner_x, inner_y, inner_width, min(header_height, inner_height))
        top = self.header.frame.get_bottom() + 4
        self.widget.frame = self._gui.Rect(inner_x, top, inner_width, max(0, rect.get_bottom() - margin - top))

    def set_title(self, text: str) -> None:
        self.title_label.text = text

    def capture(self, path: Path, on_done) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        def _save(image) -> None:
            self._o3d.io.write_image(str(path), image, 9)
            self._gui.Application.instance.post_to_main_thread(self.window, lambda: on_done(str(path)))

        self.widget.scene.scene.render_to_image(_save)


class PointCloudCompareVisualizer:
    def __init__(
        self,
        *,
        bundle: DebugSampleBundle,
        output_dir: str | Path,
        scene_width: int,
        scene_height: int,
        point_size: float,
    ) -> None:
        _, gui, rendering = _import_open3d()
        self._gui = gui
        self._rendering = rendering
        self.bundle = bundle
        self.output_dir = resolve_path(output_dir)
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.point_size = float(point_size)
        self._last_interacted_panel = "left"
        self._last_left_view: np.ndarray | None = None
        self._last_left_proj: np.ndarray | None = None
        self._last_right_view: np.ndarray | None = None
        self._last_right_proj: np.ndarray | None = None
        self.current_message = ""

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            "Grasp6D Real Point Cloud Compare",
            int(scene_width),
            int(scene_height),
        )
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)
        self.window.set_on_tick_event(self._on_tick)

        self.current_message = self._build_info_text()
        self.info_label = gui.Label(self.current_message)
        self.window.add_child(self.info_label)

        self.left_panel = _ComparePanel(
            self.window,
            f"Raw Local Crop  points={self.bundle.report['crop']['num_object_points_raw']}",
        )
        self.right_panel = _ComparePanel(
            self.window,
            (
                "Processed Local Crop  "
                f"cleaned={self.bundle.report['pointcloud_cleaning']['num_points_after_outlier']}  "
                f"sampled={self.bundle.report['pointcloud_cleaning']['num_points_output']}"
            ),
        )
        self.window.add_child(self.left_panel.header)
        self.window.add_child(self.left_panel.widget)
        self.window.add_child(self.right_panel.header)
        self.window.add_child(self.right_panel.widget)

        self.left_panel.widget.set_on_mouse(self._make_mouse_callback("left"))
        self.right_panel.widget.set_on_mouse(self._make_mouse_callback("right"))
        self.left_panel.capture_button.set_on_clicked(lambda: self._capture_panel(self.left_panel, "raw_local_crop"))
        self.right_panel.capture_button.set_on_clicked(lambda: self._capture_panel(self.right_panel, "processed_local_crop"))

        self._raw_material = self._make_point_material(self.point_size)
        self._processed_material = self._make_point_material(max(self.point_size + 3, 6))
        self._axes_material = self._make_mesh_material()
        self._setup_scenes()

    def _build_info_text(self) -> str:
        selection = self.bundle.report["selection"]
        crop = self.bundle.report["crop"]
        pointcloud = self.bundle.report["pointcloud_cleaning"]
        return (
            f"{selection['scene_id']}/{selection['frame_id']} object={selection['object_id']}  "
            f"raw={crop['num_object_points_raw']}  "
            f"cleaned={pointcloud['num_points_after_outlier']}  "
            f"sampled={pointcloud['num_points_output']}"
        )

    def _make_point_material(self, point_size: float):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = float(point_size)
        material.base_color = [1.0, 1.0, 1.0, 1.0]
        return material

    def _make_mesh_material(self):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultLit"
        return material

    def _make_mouse_callback(self, panel_name: str):
        def _callback(event):
            if event.type in {
                self._gui.MouseEvent.Type.BUTTON_DOWN,
                self._gui.MouseEvent.Type.DRAG,
                self._gui.MouseEvent.Type.WHEEL,
            }:
                self._last_interacted_panel = panel_name
            return self._gui.Widget.EventCallbackResult.IGNORED

        return _callback

    def _setup_scenes(self) -> None:
        raw_cloud = make_open3d_point_cloud(points=self.bundle.raw_points_local, rgb=self.bundle.raw_colors)
        processed_cloud = make_open3d_point_cloud(points=self.bundle.processed_points_local, rgb=self.bundle.processed_colors)
        axes_scale = _estimate_axes_scale(
            np.concatenate([self.bundle.raw_points_local, self.bundle.processed_points_local], axis=0)
            if self.bundle.processed_points_local.size
            else self.bundle.raw_points_local
        )
        left_axes = _make_axes_geometry(axes_scale)
        right_axes = _make_axes_geometry(axes_scale)

        self.left_panel.widget.scene.add_geometry("raw_cloud", raw_cloud, self._raw_material)
        self.left_panel.widget.scene.add_geometry("raw_axes", left_axes, self._axes_material)
        self.right_panel.widget.scene.add_geometry("processed_cloud", processed_cloud, self._processed_material)
        self.right_panel.widget.scene.add_geometry("processed_axes", right_axes, self._axes_material)
        self.left_panel.set_title(f"Raw Local Crop  points={self.bundle.report['crop']['num_object_points_raw']}")
        self.right_panel.set_title(
            "Processed Local Crop  "
            f"cleaned={self.bundle.report['pointcloud_cleaning']['num_points_after_outlier']}  "
            f"sampled={self.bundle.report['pointcloud_cleaning']['num_points_output']}"
        )

        combined_points = np.concatenate(
            [self.bundle.raw_points_local, self.bundle.processed_points_local],
            axis=0,
        )
        bounds = _make_bounds_from_points(combined_points)
        center = np.zeros(3, dtype=np.float32)
        self.left_panel.widget.setup_camera(60.0, bounds, center)
        self.right_panel.widget.setup_camera(60.0, bounds, center)
        self.right_panel.widget.scene.camera.copy_from(self.left_panel.widget.scene.camera)
        self._update_cached_camera_state()

    def _on_layout(self, ctx) -> None:
        rect = self.window.content_rect
        em = ctx.theme.font_size
        margin = int(0.5 * em)
        info_height = int(np.ceil(2.4 * em))
        self.info_label.frame = self._gui.Rect(
            rect.x + margin,
            rect.y + margin,
            max(0, rect.width - 2 * margin),
            min(info_height, rect.height),
        )

        content_top = self.info_label.frame.get_bottom() + margin
        content_height = max(0, rect.get_bottom() - content_top - margin)
        gap = int(0.35 * em)
        left_width = max(0, (rect.width - gap) // 2)
        left_rect = self._gui.Rect(rect.x, content_top, left_width, content_height)
        right_rect = self._gui.Rect(
            rect.x + left_width + gap,
            content_top,
            rect.get_right() - (rect.x + left_width + gap),
            content_height,
        )
        self.left_panel.set_frame(left_rect)
        self.right_panel.set_frame(right_rect)

    def _on_close(self) -> bool:
        self._gui.Application.instance.quit()
        return True

    def _set_info(self, text: str) -> None:
        self.current_message = text
        self.info_label.text = text

    def _selection_stem(self, suffix: str) -> str:
        selection = self.bundle.report["selection"]
        return f"{selection['scene_id']}_{selection['frame_id']}_object_{int(selection['object_id']):03d}_{suffix}"

    def _capture_panel(self, panel: _ComparePanel, suffix: str) -> None:
        output_path = self.output_dir / f"{self._selection_stem(suffix)}.png"
        panel.capture(output_path, self._on_capture_done)

    def _on_capture_done(self, saved_path: str) -> None:
        self._set_info(f"{self._build_info_text()}  |  saved {Path(saved_path).name}")

    def _camera_state(self, panel: _ComparePanel) -> tuple[np.ndarray, np.ndarray]:
        camera = panel.widget.scene.camera
        view = np.asarray(camera.get_view_matrix(), dtype=np.float64).copy()
        projection = np.asarray(camera.get_projection_matrix(), dtype=np.float64).copy()
        return view, projection

    def _state_changed(self, current: np.ndarray, cached: np.ndarray | None) -> bool:
        if cached is None:
            return True
        return not np.allclose(current, cached, atol=1e-7, rtol=1e-6)

    def _update_cached_camera_state(self) -> None:
        self._last_left_view, self._last_left_proj = self._camera_state(self.left_panel)
        self._last_right_view, self._last_right_proj = self._camera_state(self.right_panel)

    def _copy_camera(self, source: _ComparePanel, target: _ComparePanel) -> None:
        target.widget.scene.camera.copy_from(source.widget.scene.camera)

    def _on_tick(self) -> bool:
        left_view, left_proj = self._camera_state(self.left_panel)
        right_view, right_proj = self._camera_state(self.right_panel)

        left_changed = self._state_changed(left_view, self._last_left_view) or self._state_changed(left_proj, self._last_left_proj)
        right_changed = self._state_changed(right_view, self._last_right_view) or self._state_changed(right_proj, self._last_right_proj)
        redraw_needed = False

        if left_changed or right_changed:
            if left_changed and right_changed:
                source_name = self._last_interacted_panel
            elif left_changed:
                source_name = "left"
            else:
                source_name = "right"

            if source_name == "left":
                self._copy_camera(self.left_panel, self.right_panel)
            else:
                self._copy_camera(self.right_panel, self.left_panel)
            redraw_needed = True
            self._update_cached_camera_state()

        return redraw_needed

    def run(self) -> None:
        self._gui.Application.instance.run()


def maybe_open_visualizer(args: argparse.Namespace, bundle: DebugSampleBundle) -> None:
    if not args.open_window:
        return
    visualizer = PointCloudCompareVisualizer(
        bundle=bundle,
        output_dir=args.output_dir,
        scene_width=int(args.window_width),
        scene_height=int(args.window_height),
        point_size=float(args.point_size),
    )
    visualizer.run()


def main() -> None:
    configure_logging()
    args = parse_args()
    bundle = prepare_debug_sample_bundle(args)
    report = bundle.report
    print_debug_report(report)
    if args.dump_json:
        report_path = save_debug_report(report, args.output_dir)
        print(f"saved_report={report_path}")
    maybe_open_visualizer(args, bundle)


if __name__ == "__main__":
    main()
