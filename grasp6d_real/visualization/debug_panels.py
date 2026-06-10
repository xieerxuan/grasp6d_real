from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import (
    load_jsonl,
    load_rgbd_frame,
    normalize_frame_id,
    normalize_scene_id,
)
from grasp6d_real.graspnet.label_adapter import load_object_local_grasps_for_frame
from grasp6d_real.graspnet.object_crop import crop_object_from_frame
from grasp6d_real.visualization.grasp_vis import grasp_group_to_open3d_geometries, select_top_grasps
from grasp6d_real.visualization.open3d_vis import make_open3d_point_cloud


def _import_open3d():
    try:
        import open3d as o3d
        from open3d.visualization import gui, rendering
    except ImportError as exc:
        raise RuntimeError("open3d is required for the multi-panel visualization") from exc
    return o3d, gui, rendering


PANEL_BACKGROUND_COLOR = [1.0, 1.0, 1.0, 1.0]


@dataclass(frozen=True)
class FrameObjectSelection:
    scene_id: str
    frame_id: str
    camera: str
    object_id: int


@dataclass
class FrameVisualizationData:
    selection: FrameObjectSelection
    available_object_ids: list[int]
    rgb: np.ndarray
    scene_points: np.ndarray
    object_points_local: np.ndarray
    num_scene_points: int
    num_object_points: int
    num_object_grasps_total: int
    num_object_grasps_shown: int
    scene_cloud_geometry: Any
    object_cloud_geometry: Any
    object_grasp_geometries: list[Any]
    local_axes_geometry: Any


def _to_o3d_image(rgb: np.ndarray):
    o3d, _, _ = _import_open3d()
    return o3d.geometry.Image(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)))


def _list_frame_records(dataset_root: str | Path, camera: str) -> list[dict[str, Any]]:
    index_path = Path("data/index/graspnet_realsense_frames.jsonl")
    rows = load_jsonl(index_path)
    if rows:
        return [row for row in rows if row.get("camera") == camera]

    root = resolve_path(dataset_root)
    assert root is not None
    rows: list[dict[str, Any]] = []
    for scene_dir in sorted(path for path in (root / "scenes").iterdir() if path.is_dir() and path.name.startswith("scene_")):
        rgb_dir = scene_dir / camera / "rgb"
        if not rgb_dir.exists():
            continue
        for rgb_path in sorted(rgb_dir.glob("*.png")):
            rows.append({"scene_id": scene_dir.name, "frame_id": rgb_path.stem, "camera": camera})
    return rows


def list_scene_to_frames(dataset_root: str | Path, camera: str) -> dict[str, list[str]]:
    rows = _list_frame_records(dataset_root, camera)
    mapping: dict[str, list[str]] = {}
    for row in rows:
        scene_id = normalize_scene_id(row["scene_id"])
        frame_id = normalize_frame_id(row["frame_id"])
        mapping.setdefault(scene_id, []).append(frame_id)
    for frame_ids in mapping.values():
        frame_ids.sort()
    return dict(sorted(mapping.items()))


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
    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    return o3d.geometry.AxisAlignedBoundingBox(bounds_min.astype(np.float64), bounds_max.astype(np.float64))


def prepare_frame_visualization_data(
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str,
    *,
    fric_coef_thresh: float = 0.4,
    max_grasps_to_show: int = 10,
) -> FrameVisualizationData:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    if int(object_id) not in frame.object_ids:
        raise ValueError(
            f"object_id {int(object_id)} not present in frame {frame.scene_id}/{frame.frame_id}; available={frame.object_ids}"
        )

    scene_points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    object_crop = crop_object_from_frame(
        frame,
        object_id=int(object_id),
        points=scene_points_organized,
        valid_mask=valid_mask,
    )
    local_grasps = load_object_local_grasps_for_frame(
        frame=frame,
        object_id=int(object_id),
        graspnet_root=dataset_root,
        fric_coef_thresh=float(fric_coef_thresh),
    )
    shown_grasps = select_top_grasps(local_grasps, max_grasps=max_grasps_to_show)

    object_points_local = np.asarray(object_crop.points_local, dtype=np.float32)
    axes_scale = _estimate_axes_scale(object_points_local)

    return FrameVisualizationData(
        selection=FrameObjectSelection(
            scene_id=frame.scene_id,
            frame_id=frame.frame_id,
            camera=frame.camera,
            object_id=int(object_id),
        ),
        available_object_ids=list(frame.object_ids),
        rgb=np.asarray(frame.rgb, dtype=np.uint8),
        scene_points=np.asarray(scene_points_organized[valid_mask], dtype=np.float32),
        object_points_local=object_points_local,
        num_scene_points=int(valid_mask.sum()),
        num_object_points=int(object_crop.num_points),
        num_object_grasps_total=int(len(local_grasps)),
        num_object_grasps_shown=int(len(np.asarray(shown_grasps.grasp_group_array))),
        scene_cloud_geometry=make_open3d_point_cloud(points=scene_points_organized, rgb=frame.rgb, valid_mask=valid_mask),
        object_cloud_geometry=make_open3d_point_cloud(points=object_crop.points_local, rgb=object_crop.colors),
        object_grasp_geometries=grasp_group_to_open3d_geometries(local_grasps, max_grasps=max_grasps_to_show),
        local_axes_geometry=_make_axes_geometry(axes_scale),
    )


class _ViewPanel:
    def __init__(self, window, title: str, *, is_3d: bool):
        o3d, gui, rendering = _import_open3d()
        self._o3d = o3d
        self._gui = gui
        self.window = window
        self.title = title

        self.header = gui.Horiz(6)
        self.title_label = gui.Label(title)
        self.capture_button = gui.Button("Capture")
        self.header.add_child(self.title_label)
        self.header.add_stretch()
        self.header.add_child(self.capture_button)

        if is_3d:
            self.content = gui.SceneWidget()
            self.content.scene = rendering.Open3DScene(window.renderer)
            self.content.scene.set_background(PANEL_BACKGROUND_COLOR)
            self.content.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        else:
            self.content = gui.ImageWidget()
        self.is_3d = is_3d

    def set_frame(self, rect) -> None:
        gui = self._gui
        margin = 6
        header_height = int(np.ceil(2.2 * self.window.theme.font_size))
        inner_x = rect.x + margin
        inner_y = rect.y + margin
        inner_width = max(0, rect.width - 2 * margin)
        inner_height = max(0, rect.height - 2 * margin)
        self.header.frame = gui.Rect(inner_x, inner_y, inner_width, min(header_height, inner_height))
        top = self.header.frame.get_bottom() + 4
        self.content.frame = gui.Rect(inner_x, top, inner_width, max(0, rect.get_bottom() - margin - top))

    def set_title(self, text: str) -> None:
        self.title_label.text = text

    def clear_scene(self) -> None:
        if self.is_3d:
            self.content.scene.clear_geometry()

    def add_geometry(self, name: str, geometry: Any, material: Any) -> None:
        self.content.scene.add_geometry(name, geometry, material)

    def setup_camera(self, points: np.ndarray, center: np.ndarray | None = None, fov: float = 60.0) -> None:
        bounds = _make_bounds_from_points(points)
        eye_center = np.asarray(bounds.get_center() if center is None else center, dtype=np.float32)
        self.content.setup_camera(float(fov), bounds, eye_center)

    def set_show_axes(self, visible: bool) -> None:
        self.content.scene.show_axes(bool(visible))

    def set_image(self, rgb: np.ndarray) -> None:
        self.content.update_image(_to_o3d_image(rgb))

    def capture(self, path: Path, on_done) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.is_3d:
            raise RuntimeError("capture() on image panel should be handled separately")

        def _save(image) -> None:
            self._o3d.io.write_image(str(path), image, 9)
            self._gui.Application.instance.post_to_main_thread(self.window, lambda: on_done(str(path)))

        self.content.scene.scene.render_to_image(_save)


class MultiPanelGraspVisualizer:
    def __init__(
        self,
        *,
        dataset_root: str | Path,
        camera: str,
        scene_id: str | int,
        frame_id: str | int,
        object_id: int | None,
        output_dir: str | Path,
        fric_coef_thresh: float = 0.4,
        point_size: float = 2.0,
        max_grasps_to_show: int = 10,
        scene_width: int = 1680,
        scene_height: int = 980,
    ) -> None:
        _, gui, rendering = _import_open3d()
        self._gui = gui
        self._rendering = rendering
        self.dataset_root = str(resolve_path(dataset_root))
        self.camera = str(camera)
        self.output_dir = resolve_path(output_dir)
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fric_coef_thresh = float(fric_coef_thresh)
        self.point_size = float(point_size)
        self.max_grasps_to_show = max(0, int(max_grasps_to_show))
        self.scene_to_frames = list_scene_to_frames(self.dataset_root, self.camera)
        if not self.scene_to_frames:
            raise FileNotFoundError(f"no frames found for camera={self.camera} under dataset_root={self.dataset_root}")

        requested_scene_id = normalize_scene_id(scene_id)
        if requested_scene_id not in self.scene_to_frames:
            requested_scene_id = next(iter(self.scene_to_frames))
        requested_frame_id = normalize_frame_id(frame_id)
        if requested_frame_id not in self.scene_to_frames[requested_scene_id]:
            requested_frame_id = self.scene_to_frames[requested_scene_id][0]

        self._suspend_callbacks = False
        self.current_data: FrameVisualizationData | None = None
        self.current_message = ""

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window("Grasp6D Real Visualizer", int(scene_width), int(scene_height))
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)

        self._scene_material = self._make_point_material(point_size=self.point_size)
        self._object_material = self._make_point_material(point_size=max(self.point_size + 0.5, 2.5))
        self._mesh_material = self._make_mesh_material()

        self._build_ui()
        self._populate_scene_selector(requested_scene_id)
        self._populate_frame_selector(requested_scene_id, requested_frame_id)
        initial_object_id = self._resolve_initial_object_id(requested_scene_id, requested_frame_id, object_id)
        self._load_current_selection(requested_scene_id, requested_frame_id, initial_object_id)

    def _make_point_material(self, *, point_size: float):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = float(point_size)
        material.base_color = [1.0, 1.0, 1.0, 1.0]
        return material

    def _make_mesh_material(self):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultLit"
        return material

    def _build_ui(self) -> None:
        gui = self._gui
        em = self.window.theme.font_size

        self.controls = gui.Vert(6, gui.Margins(int(0.5 * em), int(0.4 * em), int(0.5 * em), int(0.4 * em)))
        row = gui.Horiz(6)
        row.add_child(gui.Label("Scene"))
        self.scene_combo = gui.Combobox()
        self.scene_combo.set_on_selection_changed(self._on_scene_changed)
        row.add_child(self.scene_combo)
        row.add_child(gui.Label("Frame"))
        self.frame_combo = gui.Combobox()
        self.frame_combo.set_on_selection_changed(self._on_frame_changed)
        row.add_child(self.frame_combo)
        row.add_child(gui.Label("Object"))
        self.object_combo = gui.Combobox()
        self.object_combo.set_on_selection_changed(self._on_object_changed)
        row.add_child(self.object_combo)
        self.reload_button = gui.Button("Reload")
        self.reload_button.set_on_clicked(self._on_reload_clicked)
        row.add_child(self.reload_button)
        row.add_stretch()
        self.controls.add_child(row)

        self.info_label = gui.Label("")
        self.controls.add_child(self.info_label)
        self.window.add_child(self.controls)

        self.rgb_panel = _ViewPanel(self.window, "RGB", is_3d=False)
        self.scene_panel = _ViewPanel(self.window, "Scene Cloud", is_3d=True)
        self.object_panel = _ViewPanel(self.window, "Local Object Cloud", is_3d=True)
        self.grasp_panel = _ViewPanel(self.window, "Local Cloud + GT Grasps", is_3d=True)

        self.window.add_child(self.rgb_panel.header)
        self.window.add_child(self.rgb_panel.content)
        self.window.add_child(self.scene_panel.header)
        self.window.add_child(self.scene_panel.content)
        self.window.add_child(self.object_panel.header)
        self.window.add_child(self.object_panel.content)
        self.window.add_child(self.grasp_panel.header)
        self.window.add_child(self.grasp_panel.content)

        self.rgb_panel.capture_button.set_on_clicked(self._capture_rgb_panel)
        self.scene_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.scene_panel, "scene_cloud"))
        self.object_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.object_panel, "object_cloud"))
        self.grasp_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.grasp_panel, "object_grasps"))

    def _on_layout(self, ctx) -> None:
        gui = self._gui
        rect = self.window.content_rect
        em = ctx.theme.font_size
        controls_height = int(np.ceil(4.6 * em))
        self.controls.frame = gui.Rect(rect.x, rect.y, rect.width, min(controls_height, rect.height))

        content_top = self.controls.frame.get_bottom()
        content_height = max(0, rect.get_bottom() - content_top)
        gap = int(0.35 * em)
        left_width = max(0, (rect.width - gap) // 2)
        top_height = max(0, (content_height - gap) // 2)

        top_left = gui.Rect(rect.x, content_top, left_width, top_height)
        top_right = gui.Rect(rect.x + left_width + gap, content_top, rect.get_right() - (rect.x + left_width + gap), top_height)
        bottom_left = gui.Rect(rect.x, content_top + top_height + gap, left_width, rect.get_bottom() - (content_top + top_height + gap))
        bottom_right = gui.Rect(
            rect.x + left_width + gap,
            content_top + top_height + gap,
            rect.get_right() - (rect.x + left_width + gap),
            rect.get_bottom() - (content_top + top_height + gap),
        )

        self.rgb_panel.set_frame(top_left)
        self.scene_panel.set_frame(top_right)
        self.object_panel.set_frame(bottom_left)
        self.grasp_panel.set_frame(bottom_right)

    def _on_close(self) -> bool:
        self._gui.Application.instance.quit()
        return True

    def _populate_scene_selector(self, selected_scene_id: str) -> None:
        self._suspend_callbacks = True
        try:
            self.scene_combo.clear_items()
            for scene_name in self.scene_to_frames.keys():
                self.scene_combo.add_item(scene_name)
            self.scene_combo.selected_text = selected_scene_id
        finally:
            self._suspend_callbacks = False

    def _populate_frame_selector(self, scene_id: str, selected_frame_id: str) -> None:
        self._suspend_callbacks = True
        try:
            self.frame_combo.clear_items()
            for frame_name in self.scene_to_frames[scene_id]:
                self.frame_combo.add_item(frame_name)
            self.frame_combo.selected_text = selected_frame_id
        finally:
            self._suspend_callbacks = False

    def _populate_object_selector(self, object_ids: list[int], selected_object_id: int) -> None:
        self._suspend_callbacks = True
        try:
            self.object_combo.clear_items()
            for current_object_id in object_ids:
                self.object_combo.add_item(str(int(current_object_id)))
            self.object_combo.selected_text = str(int(selected_object_id))
        finally:
            self._suspend_callbacks = False

    def _resolve_initial_object_id(self, scene_id: str, frame_id: str, requested_object_id: int | None) -> int:
        frame = load_rgbd_frame(self.dataset_root, scene_id, frame_id, self.camera)
        if requested_object_id is not None and int(requested_object_id) in frame.object_ids:
            return int(requested_object_id)
        return int(frame.object_ids[0])

    def _load_current_selection(self, scene_id: str, frame_id: str, object_id: int) -> None:
        data = prepare_frame_visualization_data(
            dataset_root=self.dataset_root,
            scene_id=scene_id,
            frame_id=frame_id,
            object_id=object_id,
            camera=self.camera,
            fric_coef_thresh=self.fric_coef_thresh,
            max_grasps_to_show=self.max_grasps_to_show,
        )
        self.current_data = data
        self._populate_object_selector(data.available_object_ids, data.selection.object_id)
        self._update_panels(data)
        self._set_info(
            f"{data.selection.scene_id}/{data.selection.frame_id}  "
            f"object={data.selection.object_id}  scene_pts={data.num_scene_points}  "
            f"crop_pts={data.num_object_points}  grasps={data.num_object_grasps_shown}/{data.num_object_grasps_total}"
        )

    def _set_info(self, text: str) -> None:
        self.current_message = text
        self.info_label.text = text

    def _get_selected_scene_id(self) -> str:
        return normalize_scene_id(self.scene_combo.selected_text)

    def _get_selected_frame_id(self) -> str:
        return normalize_frame_id(self.frame_combo.selected_text)

    def _get_selected_object_id(self) -> int:
        return int(self.object_combo.selected_text)

    def _on_scene_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks:
            return
        scene_id = normalize_scene_id(value)
        frame_id = self.scene_to_frames[scene_id][0]
        self._populate_frame_selector(scene_id, frame_id)
        self._load_current_selection(scene_id, frame_id, self._resolve_initial_object_id(scene_id, frame_id, None))

    def _on_frame_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks:
            return
        scene_id = self._get_selected_scene_id()
        frame_id = normalize_frame_id(value)
        self._load_current_selection(scene_id, frame_id, self._resolve_initial_object_id(scene_id, frame_id, None))

    def _on_object_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks or self.current_data is None:
            return
        self._load_current_selection(self._get_selected_scene_id(), self._get_selected_frame_id(), int(value))

    def _on_reload_clicked(self) -> None:
        self._load_current_selection(self._get_selected_scene_id(), self._get_selected_frame_id(), self._get_selected_object_id())

    def _update_panels(self, data: FrameVisualizationData) -> None:
        self.rgb_panel.set_image(data.rgb)
        self.rgb_panel.set_title(f"RGB  {data.selection.scene_id}/{data.selection.frame_id}")

        self.scene_panel.clear_scene()
        self.scene_panel.add_geometry("scene_cloud", data.scene_cloud_geometry, self._scene_material)
        self.scene_panel.setup_camera(data.scene_points)
        self.scene_panel.set_show_axes(False)
        self.scene_panel.set_title(f"Scene Cloud  points={data.num_scene_points}")

        self.object_panel.clear_scene()
        self.object_panel.add_geometry("object_cloud", data.object_cloud_geometry, self._object_material)
        self.object_panel.add_geometry("object_axes", data.local_axes_geometry, self._mesh_material)
        self.object_panel.setup_camera(data.object_points_local, center=np.zeros(3, dtype=np.float32))
        self.object_panel.set_show_axes(False)
        self.object_panel.set_title(f"Local Object Cloud  object={data.selection.object_id}  points={data.num_object_points}")

        self.grasp_panel.clear_scene()
        self.grasp_panel.add_geometry("grasp_object_cloud", data.object_cloud_geometry, self._object_material)
        self.grasp_panel.add_geometry("grasp_axes", data.local_axes_geometry, self._mesh_material)
        grasp_points = [data.object_points_local]
        for idx, geometry in enumerate(data.object_grasp_geometries):
            self.grasp_panel.add_geometry(f"grasp_{idx:03d}", geometry, self._mesh_material)
            grasp_points.append(np.asarray(geometry.vertices, dtype=np.float32))
        self.grasp_panel.setup_camera(np.concatenate(grasp_points, axis=0), center=np.zeros(3, dtype=np.float32))
        self.grasp_panel.set_show_axes(False)
        self.grasp_panel.set_title(f"Local Cloud + GT Grasps  shown={data.num_object_grasps_shown}/{data.num_object_grasps_total}")

    def _selection_stem(self, suffix: str) -> str:
        assert self.current_data is not None
        sel = self.current_data.selection
        return f"{sel.scene_id}_{sel.frame_id}_object_{sel.object_id:03d}_{suffix}"

    def _capture_rgb_panel(self) -> None:
        if self.current_data is None:
            return
        output_path = self.output_dir / f"{self._selection_stem('rgb')}.png"
        cv2.imwrite(str(output_path), cv2.cvtColor(self.current_data.rgb, cv2.COLOR_RGB2BGR))
        self._set_info(f"{self.current_message}  |  saved {output_path.name}")

    def _capture_3d_panel(self, panel: _ViewPanel, suffix: str) -> None:
        if self.current_data is None:
            return
        output_path = self.output_dir / f"{self._selection_stem(suffix)}.png"
        panel.capture(output_path, self._on_capture_done)

    def _on_capture_done(self, saved_path: str) -> None:
        self._set_info(f"{self.current_message}  |  saved {Path(saved_path).name}")

    def run(self) -> None:
        self._gui.Application.instance.run()
