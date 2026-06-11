from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.dataset_writer import (
    ProcessedSampleRecord,
    ProcessedShardReader,
    load_processed_index,
    load_processed_meta,
)
from grasp6d_real.visualization.grasp_vis import grasp_group_to_open3d_geometries
from grasp6d_real.visualization.open3d_vis import _import_open3d, make_open3d_point_cloud


def select_processed_sample_record(
    output_root: str | Path,
    *,
    sample_id: str | None = None,
    sample_index: int | None = None,
    scene_id: str | None = None,
    frame_id: str | None = None,
    object_id: int | None = None,
) -> ProcessedSampleRecord:
    index_path = resolve_path(output_root)
    assert index_path is not None
    records = load_processed_index(index_path / "index.jsonl")
    if not records:
        raise RuntimeError(f"no processed samples found under {index_path}")

    if sample_id is not None:
        for record in records:
            if record.sample_id == str(sample_id):
                return record
        raise ValueError(f"sample_id={sample_id!r} not found in {index_path / 'index.jsonl'}")

    filtered = records
    if scene_id is not None:
        filtered = [record for record in filtered if record.scene_id == str(scene_id)]
    if frame_id is not None:
        filtered = [record for record in filtered if record.frame_id == str(frame_id)]
    if object_id is not None:
        filtered = [record for record in filtered if int(record.object_id) == int(object_id)]

    if not filtered:
        raise ValueError(
            "no processed sample matches "
            f"scene_id={scene_id!r} frame_id={frame_id!r} object_id={object_id!r}"
        )

    if sample_index is None:
        return filtered[0]

    index = int(sample_index)
    if index < 0 or index >= len(filtered):
        raise IndexError(f"sample_index={index} out of range for {len(filtered)} filtered processed samples")
    return filtered[index]


def build_processed_sample_report(
    record: ProcessedSampleRecord,
    sample: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    points_local = np.asarray(sample["points_local"], dtype=np.float32)
    colors = sample.get("colors")
    colors_shape = None if colors is None else list(np.asarray(colors).shape)
    grasps_raw_17d = np.asarray(sample["grasps_raw_17d"], dtype=np.float32)
    center_cam = np.asarray(sample["center_cam"], dtype=np.float32)

    report = {
        "selection": {
            "sample_id": str(record.sample_id),
            "scene_id": str(record.scene_id),
            "frame_id": str(record.frame_id),
            "object_id": int(record.object_id),
            "camera": str(record.camera),
            "sample_offset": int(record.sample_offset),
            "shard_id": int(record.shard_id),
            "shard_path": str(record.shard_path),
        },
        "sample": {
            "num_points": int(points_local.shape[0]),
            "num_grasps": int(grasps_raw_17d.shape[0]),
            "points_local_shape": list(points_local.shape),
            "colors_shape": colors_shape,
            "valid_point_count": int(record.valid_point_count),
            "num_points_after_workspace": int(record.num_points_after_workspace),
            "num_points_after_outlier": int(record.num_points_after_outlier),
            "center_cam": center_cam.tolist(),
            "radius": float(record.radius),
        },
        "meta": {
            "dataset_format_version": meta.get("dataset_format_version"),
            "dataset_root": str(meta.get("dataset_root", "")),
            "num_points": int(meta.get("num_points", points_local.shape[0])),
            "include_colors": bool(meta.get("include_colors", colors is not None)),
            "include_points_cam": bool(meta.get("include_points_cam", sample.get("points_cam") is not None)),
            "grasp_repr": str(meta.get("grasp_repr", "")),
            "local_frame": str(meta.get("local_frame", "")),
            "metadata_complete": bool(meta.get("metadata_complete", True)),
        },
    }
    return report


def load_processed_meta_or_default(output_root: str | Path, sample: dict[str, Any]) -> dict[str, Any]:
    root = resolve_path(output_root)
    assert root is not None
    meta_path = root / "meta.json"
    if meta_path.exists():
        return load_processed_meta(meta_path)
    return {
        "dataset_format_version": None,
        "dataset_root": "",
        "num_points": int(np.asarray(sample["points_local"]).shape[0]),
        "include_colors": sample.get("colors") is not None,
        "include_points_cam": sample.get("points_cam") is not None,
        "grasp_repr": "",
        "local_frame": "",
        "metadata_complete": False,
    }


def save_processed_sample_report(report: dict[str, Any], output_dir: str | Path) -> Path:
    resolved_output_dir = resolve_path(output_dir)
    assert resolved_output_dir is not None
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    selection = report["selection"]
    report_path = resolved_output_dir / f"{selection['sample_id']}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    return report_path


def save_and_show_processed_sample(
    *,
    output_dir: str | Path,
    sample_id: str,
    points_local: np.ndarray,
    colors: np.ndarray | None,
    grasps_raw_17d: np.ndarray,
    open_window: bool = True,
    point_size: float = 2.0,
    max_grasps_to_show: int | None = None,
) -> dict[str, Any]:
    o3d = _import_open3d()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    point_cloud = make_open3d_point_cloud(points=points_local, rgb=colors)
    cloud_path = output_path / f"{sample_id}_point_cloud.ply"
    o3d.io.write_point_cloud(str(cloud_path), point_cloud, write_ascii=False, compressed=False)

    grasp_count = int(np.asarray(grasps_raw_17d).shape[0])
    window_opened = False
    open_window_requested = bool(open_window)
    if open_window_requested:
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            viewer = o3d.visualization.Visualizer()
            viewer.create_window(window_name=f"{sample_id} Processed Sample")
            viewer.add_geometry(point_cloud)
            if grasp_count > 0:
                grasp_group = GraspGroup(np.asarray(grasps_raw_17d, dtype=np.float32).copy())
                for geometry in grasp_group_to_open3d_geometries(grasp_group, max_grasps=max_grasps_to_show):
                    viewer.add_geometry(geometry)
            axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0.0, 0.0, 0.0])
            viewer.add_geometry(axes)
            render_option = viewer.get_render_option()
            render_option.point_size = float(point_size)
            render_option.background_color = np.asarray([0.05, 0.05, 0.05], dtype=np.float64)
            viewer.run()
            viewer.destroy_window()
            window_opened = True
        else:
            open_window_requested = False

    return {
        "cloud_path": str(cloud_path),
        "cloud_point_count": int(points_local.shape[0]),
        "grasp_count": grasp_count,
        "window_opened": window_opened,
        "open_window_requested": open_window_requested,
    }


def inspect_processed_sample(
    output_root: str | Path,
    *,
    output_dir: str | Path,
    sample_id: str | None = None,
    sample_index: int | None = None,
    scene_id: str | None = None,
    frame_id: str | None = None,
    object_id: int | None = None,
    open_window: bool = True,
    point_size: float = 2.0,
    max_grasps_to_show: int | None = None,
) -> dict[str, Any]:
    root = resolve_path(output_root)
    assert root is not None
    record = select_processed_sample_record(
        root,
        sample_id=sample_id,
        sample_index=sample_index,
        scene_id=scene_id,
        frame_id=frame_id,
        object_id=object_id,
    )
    reader = ProcessedShardReader(root)
    sample = reader.load_sample(record)
    meta = load_processed_meta_or_default(root, sample)
    report = build_processed_sample_report(record, sample, meta)
    report_path = save_processed_sample_report(report, output_dir)
    artifacts = save_and_show_processed_sample(
        output_dir=output_dir,
        sample_id=record.sample_id,
        points_local=np.asarray(sample["points_local"], dtype=np.float32),
        colors=None if sample.get("colors") is None else np.asarray(sample["colors"], dtype=np.uint8),
        grasps_raw_17d=np.asarray(sample["grasps_raw_17d"], dtype=np.float32),
        open_window=bool(open_window),
        point_size=float(point_size),
        max_grasps_to_show=max_grasps_to_show,
    )
    result = {
        "report": report,
        "report_path": str(report_path),
        "artifacts": artifacts,
        "record": asdict(record),
    }
    return result
