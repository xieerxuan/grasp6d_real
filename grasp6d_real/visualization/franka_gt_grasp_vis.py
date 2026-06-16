from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.common.config import project_root, resolve_path
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.graspnet.label_adapter import load_object_local_grasps_for_frame
from grasp6d_real.graspnet.object_crop import crop_object_from_frame
from grasp6d_real.visualization.evaluator_combined_vis import _save_matplotlib_render
from grasp6d_real.visualization.open3d_vis import _import_open3d, make_open3d_point_cloud


FRANKA_HAND_TO_GRASP_R = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
FRANKA_TCP_OFFSET_M = 0.1034
FRANKA_FINGER_JOINT_MAX_M = 0.04
WHITE_BG = [1.0, 1.0, 1.0, 1.0]


def _sample_id(scene_id: str, frame_id: str, object_id: int) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}"


def _parse_xyz(value: str | None) -> np.ndarray:
    if value is None:
        return np.zeros(3, dtype=np.float64)
    return np.asarray([float(item) for item in value.split()], dtype=np.float64)


def _rpy_to_rotation(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(x) for x in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _make_transform(xyz: np.ndarray | None = None, rpy: np.ndarray | None = None) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.eye(3, dtype=np.float64) if rpy is None else _rpy_to_rotation(rpy)
    transform[:3, 3] = np.zeros(3, dtype=np.float64) if xyz is None else np.asarray(xyz, dtype=np.float64)
    return transform


def _origin_transform(element: ElementTree.Element | None) -> np.ndarray:
    if element is None:
        return np.eye(4, dtype=np.float64)
    return _make_transform(
        xyz=_parse_xyz(element.attrib.get("xyz")),
        rpy=_parse_xyz(element.attrib.get("rpy")),
    )


def _resolve_mesh_path(urdf_path: Path, filename: str) -> Path:
    mesh_path = Path(filename)
    if mesh_path.is_absolute():
        return mesh_path
    return (urdf_path.parent / mesh_path).resolve()


def _read_visual_meshes(urdf_path: Path) -> dict[str, list[tuple[Path, np.ndarray]]]:
    tree = ElementTree.parse(urdf_path)
    root = tree.getroot()
    meshes_by_link: dict[str, list[tuple[Path, np.ndarray]]] = {}
    for link in root.findall("link"):
        link_name = link.attrib.get("name")
        if not link_name:
            continue
        meshes: list[tuple[Path, np.ndarray]] = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None or "filename" not in mesh.attrib:
                continue
            meshes.append((_resolve_mesh_path(urdf_path, mesh.attrib["filename"]), _origin_transform(visual.find("origin"))))
        meshes_by_link[link_name] = meshes
    return meshes_by_link


def _load_mesh(mesh_path: Path):
    o3d = _import_open3d()
    if mesh_path.suffix.lower() == ".dae":
        mesh = _load_collada_mesh(mesh_path)
    else:
        mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
    if mesh.is_empty():
        raise ValueError(f"failed to load non-empty mesh from {mesh_path}")
    return mesh


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element: ElementTree.Element, name: str) -> list[ElementTree.Element]:
    return [child for child in element if _local_name(child.tag) == name]


def _first_child(element: ElementTree.Element, name: str) -> ElementTree.Element | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child
    return None


def _descendants(element: ElementTree.Element, name: str) -> list[ElementTree.Element]:
    return [child for child in element.iter() if _local_name(child.tag) == name]


def _source_ref(value: str) -> str:
    return value[1:] if value.startswith("#") else value


def _parse_collada_source(source: ElementTree.Element) -> np.ndarray | None:
    float_array = _first_child(source, "float_array")
    if float_array is None or float_array.text is None:
        return None
    values = np.fromstring(float_array.text, sep=" ", dtype=np.float64)
    accessor = None
    technique = _first_child(source, "technique_common")
    if technique is not None:
        accessor = _first_child(technique, "accessor")
    stride = int(accessor.attrib.get("stride", "3")) if accessor is not None else 3
    if stride <= 0 or values.size < stride:
        return None
    return values.reshape(-1, stride)[:, :3].copy()


def _load_collada_mesh(mesh_path: Path):
    o3d = _import_open3d()
    root = ElementTree.parse(mesh_path).getroot()
    all_vertices: list[np.ndarray] = []
    all_triangles: list[np.ndarray] = []

    for geometry in _descendants(root, "geometry"):
        mesh_element = _first_child(geometry, "mesh")
        if mesh_element is None:
            continue

        sources: dict[str, np.ndarray] = {}
        for source in _children(mesh_element, "source"):
            source_id = source.attrib.get("id")
            parsed = _parse_collada_source(source)
            if source_id is not None and parsed is not None:
                sources[source_id] = parsed

        vertices_to_position_source: dict[str, str] = {}
        for vertices in _children(mesh_element, "vertices"):
            vertices_id = vertices.attrib.get("id")
            if vertices_id is None:
                continue
            for input_element in _children(vertices, "input"):
                if input_element.attrib.get("semantic") == "POSITION" and "source" in input_element.attrib:
                    vertices_to_position_source[vertices_id] = _source_ref(input_element.attrib["source"])

        for primitive_name in ("triangles", "polylist"):
            for primitive in _children(mesh_element, primitive_name):
                inputs = _children(primitive, "input")
                if not inputs:
                    continue
                stride = max(int(item.attrib.get("offset", "0")) for item in inputs) + 1
                vertex_offset = None
                position_source_id = None
                for input_element in inputs:
                    semantic = input_element.attrib.get("semantic")
                    source = _source_ref(input_element.attrib.get("source", ""))
                    if semantic == "VERTEX":
                        vertex_offset = int(input_element.attrib.get("offset", "0"))
                        position_source_id = vertices_to_position_source.get(source)
                    elif semantic == "POSITION":
                        vertex_offset = int(input_element.attrib.get("offset", "0"))
                        position_source_id = source
                if vertex_offset is None or position_source_id not in sources:
                    continue

                p_element = _first_child(primitive, "p")
                if p_element is None or p_element.text is None:
                    continue
                packed_indices = np.fromstring(p_element.text, sep=" ", dtype=np.int64)
                if packed_indices.size == 0:
                    continue
                vertex_indices = packed_indices.reshape(-1, stride)[:, int(vertex_offset)]
                positions = sources[position_source_id]
                base = sum(vertices.shape[0] for vertices in all_vertices)
                all_vertices.append(positions)

                if primitive_name == "triangles":
                    triangles = vertex_indices.reshape(-1, 3) + base
                    all_triangles.append(triangles.astype(np.int32, copy=False))
                else:
                    vcount_element = _first_child(primitive, "vcount")
                    if vcount_element is None or vcount_element.text is None:
                        continue
                    counts = np.fromstring(vcount_element.text, sep=" ", dtype=np.int64)
                    cursor = 0
                    triangles = []
                    for count in counts:
                        polygon = vertex_indices[cursor : cursor + int(count)]
                        cursor += int(count)
                        for index in range(1, int(count) - 1):
                            triangles.append([polygon[0] + base, polygon[index] + base, polygon[index + 1] + base])
                    if triangles:
                        all_triangles.append(np.asarray(triangles, dtype=np.int32))

    mesh = o3d.geometry.TriangleMesh()
    if all_vertices and all_triangles:
        mesh.vertices = o3d.utility.Vector3dVector(np.concatenate(all_vertices, axis=0).astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(np.concatenate(all_triangles, axis=0).astype(np.int32))
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.compute_vertex_normals()
    return mesh


def _copy_and_transform_mesh(mesh, transform: np.ndarray):
    o3d = _import_open3d()
    copied = o3d.geometry.TriangleMesh(mesh)
    copied.transform(np.asarray(transform, dtype=np.float64))
    return copied


def _merge_meshes(meshes: list[Any]):
    o3d = _import_open3d()
    merged = o3d.geometry.TriangleMesh()
    for mesh in meshes:
        merged += mesh
    if not merged.is_empty():
        merged.compute_vertex_normals()
    return merged


def create_franka_hand_mesh(
    grasp_row_17d: np.ndarray,
    *,
    urdf_path: str | Path = "assets/franka_hand_only/franka_hand.urdf",
    mesh_color: tuple[float, float, float] = (0.92, 0.45, 0.08),
    opacity: float = 1.0,
    hand_to_grasp_rotation: np.ndarray = FRANKA_HAND_TO_GRASP_R,
    tcp_offset: float = FRANKA_TCP_OFFSET_M,
):
    """Create a Franka hand mesh aligned to a GraspNet 17D grasp in the current frame.

    The URDF hand frame uses +Z along the fingers and +/-Y for jaw opening. GraspNet's
    local gripper convention in this repository uses +X along approach/depth and +/-Y
    for jaw opening, so the fixed rotation maps hand +Z to grasp +X.
    """

    grasp = np.asarray(grasp_row_17d, dtype=np.float32).reshape(17)
    width = float(grasp[1])
    rotation = grasp[4:13].reshape(3, 3).astype(np.float64)
    center = grasp[13:16].astype(np.float64)

    resolved_urdf = resolve_path(urdf_path)
    if resolved_urdf is None:
        raise ValueError(f"failed to resolve urdf_path={urdf_path!r}")
    meshes_by_link = _read_visual_meshes(resolved_urdf)
    mesh_cache: dict[Path, Any] = {}

    def _visuals(link_name: str, link_transform: np.ndarray) -> list[Any]:
        visuals = []
        for mesh_path, visual_origin in meshes_by_link.get(link_name, []):
            if mesh_path not in mesh_cache:
                mesh_cache[mesh_path] = _load_mesh(mesh_path)
            visuals.append(_copy_and_transform_mesh(mesh_cache[mesh_path], link_transform @ visual_origin))
        return visuals

    half_width = float(np.clip(width * 0.5, 0.0, FRANKA_FINGER_JOINT_MAX_M))
    left_in_hand = _make_transform(xyz=np.asarray([0.0, half_width, 0.0584], dtype=np.float64))
    right_in_hand = _make_transform(
        xyz=np.asarray([0.0, -half_width, 0.0584], dtype=np.float64),
        rpy=np.asarray([0.0, 0.0, math.pi], dtype=np.float64),
    )

    hand_to_grasp = np.eye(4, dtype=np.float64)
    hand_to_grasp[:3, :3] = np.asarray(hand_to_grasp_rotation, dtype=np.float64)
    hand_to_grasp[:3, 3] = -np.asarray(hand_to_grasp_rotation, dtype=np.float64) @ np.asarray(
        [0.0, 0.0, float(tcp_offset)], dtype=np.float64
    )

    grasp_to_world = np.eye(4, dtype=np.float64)
    grasp_to_world[:3, :3] = rotation
    grasp_to_world[:3, 3] = center
    hand_to_world = grasp_to_world @ hand_to_grasp

    meshes = []
    meshes.extend(_visuals("robot_hand", hand_to_world))
    meshes.extend(_visuals("robot_leftfinger", hand_to_world @ left_in_hand))
    meshes.extend(_visuals("robot_rightfinger", hand_to_world @ right_in_hand))

    merged = _merge_meshes(meshes)
    color = np.asarray(mesh_color, dtype=np.float64).reshape(3)
    if float(opacity) >= 1.0:
        merged.paint_uniform_color(color)
    else:
        colors = np.broadcast_to(color, (np.asarray(merged.vertices).shape[0], 3)).copy()
        merged.vertex_colors = _import_open3d().utility.Vector3dVector(colors)
    return merged


def select_width_filtered_gt_grasp(
    grasps_raw_17d: np.ndarray,
    *,
    width_min: float | None = None,
    width_max: float | None = None,
    grasp_index: int = 0,
    sort_by_score: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    grasp_array = np.asarray(grasps_raw_17d, dtype=np.float32).reshape(-1, 17)
    if grasp_array.shape[0] == 0:
        raise ValueError("no GT grasps available for this object")
    mask = np.ones(grasp_array.shape[0], dtype=bool)
    if width_min is not None:
        mask &= grasp_array[:, 1] >= float(width_min)
    if width_max is not None:
        mask &= grasp_array[:, 1] <= float(width_max)
    filtered = grasp_array[mask].copy()
    if filtered.shape[0] == 0:
        raise ValueError(
            "no GT grasps match width range "
            f"[{width_min if width_min is not None else '-inf'}, {width_max if width_max is not None else 'inf'}]"
        )
    if sort_by_score:
        order = np.argsort(-filtered[:, 0], kind="stable")
        filtered = filtered[order]
    index = int(grasp_index)
    if index < 0 or index >= filtered.shape[0]:
        raise IndexError(f"grasp_index={index} out of range for {filtered.shape[0]} width-filtered grasps")
    return filtered[index].copy(), filtered


def _write_report(report: dict[str, Any], output_dir: Path) -> Path:
    selection = report["selection"]
    sample_id = _sample_id(selection["scene_id"], selection["frame_id"], int(selection["object_id"]))
    report_path = output_dir / f"{sample_id}_franka_gt_grasp_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    return report_path


def _make_bounds(points: np.ndarray):
    o3d = _import_open3d()
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.size == 0:
        points_array = np.array([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]], dtype=np.float32)
    return o3d.geometry.AxisAlignedBoundingBox(
        points_array.min(axis=0).astype(np.float64),
        points_array.max(axis=0).astype(np.float64),
    )


def _import_open3d_gui():
    try:
        import open3d as o3d
        from open3d.visualization import gui, rendering
    except ImportError as exc:
        raise RuntimeError("open3d is required for Franka GT grasp visualization") from exc
    return o3d, gui, rendering


class _FrankaGtGraspWindow:
    def __init__(
        self,
        *,
        output_dir: Path,
        sample_id: str,
        point_cloud,
        franka_mesh,
        axes,
        view_points: np.ndarray,
        point_size: float,
        screenshot_path: Path,
        width: int,
        height: int,
    ) -> None:
        o3d, gui, rendering = _import_open3d_gui()
        self._o3d = o3d
        self._gui = gui
        self._rendering = rendering
        self.output_dir = output_dir
        self.sample_id = sample_id
        self.screenshot_path = screenshot_path
        self.message = f"{sample_id}  Franka GT grasp"

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            f"{sample_id} Franka GT Grasp",
            int(width),
            int(height),
        )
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
        self.scene_widget.scene.set_background(WHITE_BG)
        self.scene_widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        self.window.add_child(self.scene_widget)

        point_material = rendering.MaterialRecord()
        point_material.shader = "defaultUnlit"
        point_material.point_size = float(point_size)
        point_material.base_color = [1.0, 1.0, 1.0, 1.0]

        mesh_material = rendering.MaterialRecord()
        mesh_material.shader = "defaultLit"

        self.scene_widget.scene.add_geometry("local_object_cloud", point_cloud, point_material)
        self.scene_widget.scene.add_geometry("franka_gt_grasp", franka_mesh, mesh_material)
        self.scene_widget.scene.add_geometry("axes", axes, mesh_material)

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
        self.screenshot_path.parent.mkdir(parents=True, exist_ok=True)

        def _save(image) -> None:
            self._o3d.io.write_image(str(self.screenshot_path), image, 9)
            self._gui.Application.instance.post_to_main_thread(
                self.window,
                lambda: setattr(self.info_label, "text", f"{self.message}  saved {self.screenshot_path.name}"),
            )

        self.scene_widget.scene.scene.render_to_image(_save)

    def run(self) -> None:
        self._gui.Application.instance.run()


def _render_white_legacy_scene(
    *,
    window_name: str,
    geometries: list[Any],
    point_size: float,
    screenshot_path: Path | None,
    width: int,
    height: int,
) -> bool:
    if screenshot_path is None:
        return False
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False

    o3d = _import_open3d()
    viewer = o3d.visualization.Visualizer()
    viewer.create_window(window_name=window_name, width=int(width), height=int(height), visible=False)
    for geometry in geometries:
        viewer.add_geometry(geometry)
    render_option = viewer.get_render_option()
    render_option.point_size = float(point_size)
    render_option.background_color = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
    ctr = viewer.get_view_control()
    bounds = []
    for geometry in geometries:
        if hasattr(geometry, "get_axis_aligned_bounding_box"):
            bbox = geometry.get_axis_aligned_bounding_box()
            if not bbox.is_empty():
                bounds.append(bbox)
    if bounds:
        bbox = bounds[0]
        for other in bounds[1:]:
            bbox += other
        ctr.set_lookat(bbox.get_center())
        ctr.set_front([0.7, -0.7, 0.45])
        ctr.set_up([0.0, 0.0, 1.0])
        ctr.set_zoom(0.65)
    viewer.poll_events()
    viewer.update_renderer()
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    viewer.capture_screen_image(str(screenshot_path), do_render=True)
    viewer.destroy_window()
    return False


def save_and_show_franka_gt_grasp(
    *,
    output_dir: str | Path,
    scene_id: str,
    frame_id: str,
    object_id: int,
    points_local: np.ndarray,
    colors: np.ndarray | None,
    selected_grasp_17d: np.ndarray,
    filtered_grasps_17d: np.ndarray,
    franka_urdf_path: str | Path,
    open_window: bool = True,
    save_screenshot: bool = True,
    save_matplotlib: bool = True,
    point_size: float = 2.0,
    window_width: int = 1280,
    window_height: int = 900,
) -> dict[str, Any]:
    o3d = _import_open3d()

    output_path = resolve_path(output_dir)
    assert output_path is not None
    output_path.mkdir(parents=True, exist_ok=True)

    sample_id = _sample_id(scene_id, frame_id, object_id)
    points = np.asarray(points_local, dtype=np.float32)
    point_cloud = make_open3d_point_cloud(points=points, rgb=colors)
    cloud_path = output_path / f"{sample_id}_local_object_cloud.ply"
    o3d.io.write_point_cloud(str(cloud_path), point_cloud, write_ascii=False, compressed=False)

    franka_mesh = create_franka_hand_mesh(selected_grasp_17d, urdf_path=franka_urdf_path)
    mesh_path = output_path / f"{sample_id}_franka_gt_grasp.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), franka_mesh, write_ascii=False, compressed=False)

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0.0, 0.0, 0.0])
    geometries = [point_cloud, franka_mesh, axes]
    screenshot_path = output_path / f"{sample_id}_franka_gt_grasp.png" if save_screenshot else None
    window_opened = False
    display_available = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if bool(open_window) and display_available:
        view_points = np.concatenate(
            [
                points,
                np.asarray(franka_mesh.vertices, dtype=np.float32),
                np.asarray(axes.vertices, dtype=np.float32),
            ],
            axis=0,
        )
        window = _FrankaGtGraspWindow(
            output_dir=output_path,
            sample_id=sample_id,
            point_cloud=point_cloud,
            franka_mesh=franka_mesh,
            axes=axes,
            view_points=view_points,
            point_size=float(point_size),
            screenshot_path=output_path / f"{sample_id}_franka_gt_grasp.png",
            width=int(window_width),
            height=int(window_height),
        )
        window.run()
        window_opened = True
    elif screenshot_path is not None:
        _render_white_legacy_scene(
            window_name=f"{sample_id} Franka GT Grasp",
            geometries=geometries,
            point_size=float(point_size),
            screenshot_path=screenshot_path,
            width=int(window_width),
            height=int(window_height),
        )

    matplotlib_path = None
    if save_matplotlib:
        matplotlib_path = output_path / f"{sample_id}_franka_gt_grasp_matplotlib.png"
        _save_matplotlib_render(
            path=matplotlib_path,
            object_points=points,
            gripper_points=np.asarray(franka_mesh.vertices, dtype=np.float64),
            gripper_mesh=franka_mesh,
            point_size=float(point_size),
        )

    return {
        "cloud_path": str(cloud_path),
        "franka_mesh_path": str(mesh_path),
        "screenshot_path": None if screenshot_path is None else str(screenshot_path),
        "matplotlib_path": None if matplotlib_path is None else str(matplotlib_path),
        "cloud_point_count": int(points.shape[0]),
        "filtered_grasp_count": int(np.asarray(filtered_grasps_17d).shape[0]),
        "window_opened": bool(window_opened),
        "open_window_requested": bool(open_window),
        "display_available": display_available,
    }


def inspect_franka_gt_grasp(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str = "realsense",
    fric_coef_thresh: float = 0.4,
    width_min: float | None = None,
    width_max: float | None = None,
    grasp_index: int = 0,
    sort_by_score: bool = True,
    franka_urdf_path: str | Path = "assets/franka_hand_only/franka_hand.urdf",
    open_window: bool = True,
    save_screenshot: bool = True,
    save_matplotlib: bool = True,
    point_size: float = 2.0,
    window_width: int = 1280,
    window_height: int = 900,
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
    local_grasp_array = np.asarray(local_grasps.grasp_group_array, dtype=np.float32).reshape(-1, 17)
    selected_grasp, filtered_grasps = select_width_filtered_gt_grasp(
        local_grasp_array,
        width_min=width_min,
        width_max=width_max,
        grasp_index=int(grasp_index),
        sort_by_score=bool(sort_by_score),
    )

    resolved_urdf = resolve_path(franka_urdf_path, base=project_root())
    if resolved_urdf is None:
        raise ValueError(f"failed to resolve franka_urdf_path={franka_urdf_path!r}")
    report = {
        "selection": {
            "dataset_root": str(resolve_path(dataset_root)),
            "scene_id": str(frame.scene_id),
            "frame_id": str(frame.frame_id),
            "camera": str(frame.camera),
            "object_id": int(object_id),
        },
        "object_cloud": {
            "source": "raw_rgbd_label_crop",
            "num_points": int(object_crop.points_local.shape[0]),
            "center_cam": np.asarray(object_crop.center_cam, dtype=np.float32).tolist(),
            "radius": float(object_crop.radius),
        },
        "gt_grasp": {
            "source": "graspnet_positive_labels_localized_to_raw_object_centroid",
            "format": "graspnet_17d_local",
            "fric_coef_thresh": float(fric_coef_thresh),
            "width_min": None if width_min is None else float(width_min),
            "width_max": None if width_max is None else float(width_max),
            "num_total": int(local_grasp_array.shape[0]),
            "num_width_filtered": int(filtered_grasps.shape[0]),
            "selected_index_after_filter": int(grasp_index),
            "sort_by_score": bool(sort_by_score),
            "selected_score": float(selected_grasp[0]),
            "selected_width": float(selected_grasp[1]),
            "selected_height": float(selected_grasp[2]),
            "selected_depth": float(selected_grasp[3]),
            "selected_grasp_17d": selected_grasp.astype(float).tolist(),
        },
        "franka": {
            "urdf_path": str(resolved_urdf),
            "finger_joint_position": float(np.clip(selected_grasp[1] * 0.5, 0.0, FRANKA_FINGER_JOINT_MAX_M)),
            "finger_joint_max": float(FRANKA_FINGER_JOINT_MAX_M),
            "tcp_offset": float(FRANKA_TCP_OFFSET_M),
        },
    }

    output_path = resolve_path(output_dir)
    assert output_path is not None
    output_path.mkdir(parents=True, exist_ok=True)
    report_path = _write_report(report, output_path)
    artifacts = save_and_show_franka_gt_grasp(
        output_dir=output_path,
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        object_id=int(object_id),
        points_local=np.asarray(object_crop.points_local, dtype=np.float32),
        colors=None if object_crop.colors is None else np.asarray(object_crop.colors, dtype=np.uint8),
        selected_grasp_17d=selected_grasp,
        filtered_grasps_17d=filtered_grasps,
        franka_urdf_path=resolved_urdf,
        open_window=bool(open_window),
        save_screenshot=bool(save_screenshot),
        save_matplotlib=bool(save_matplotlib),
        point_size=float(point_size),
        window_width=int(window_width),
        window_height=int(window_height),
    )
    return {
        "report": report,
        "report_path": str(report_path),
        "artifacts": artifacts,
        "filtered_grasps": GraspGroup(filtered_grasps.copy()),
    }
