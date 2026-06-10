from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from grasp6d_real.scripts.debug_single_sample import PointCloudCompareVisualizer, build_debug_report, save_debug_report


def test_build_debug_report_contains_crop_sampling_and_transform_metrics() -> None:
    report = build_debug_report(
        Namespace(
            dataset_root="data/graspnet_raw",
            camera="realsense",
            scene_id="scene_0000",
            frame_id="0000",
            object_id=15,
            fric_coef_thresh=0.4,
            num_points=1024,
            outlier_method="statistical",
            outlier_nb_neighbors=20,
            outlier_std_ratio=2.0,
            output_dir="outputs/debug_single_sample",
            dump_json=False,
            open_window=False,
            max_grasps_to_show=20,
            point_size=2.0,
            window_width=1680,
            window_height=980,
        )
    )

    assert report["selection"]["scene_id"] == "scene_0000"
    assert report["selection"]["frame_id"] == "0000"
    assert report["selection"]["object_id"] == 15
    assert report["crop"]["num_object_points_raw"] > 0
    assert report["pointcloud_cleaning"]["num_points_output"] == 1024
    assert report["pointcloud_cleaning"]["num_points_after_outlier"] > 0
    assert report["grasp_debug"]["num_camera_grasps"] > 0
    assert report["grasp_debug"]["num_local_grasps"] == report["grasp_debug"]["num_camera_grasps"]
    assert report["grasp_debug"]["camera_local_round_trip_translation_error_m"]["max"] < 1e-4
    assert report["grasp_debug"]["camera_local_round_trip_rotation_abs_max"] < 1e-4


def test_save_debug_report_writes_json_file(tmp_path) -> None:
    report = {
        "selection": {
            "scene_id": "scene_0000",
            "frame_id": "0000",
            "object_id": 15,
        }
    }

    output_path = save_debug_report(report, tmp_path)

    assert output_path.exists()
    assert output_path.name == "scene_0000_0000_object_015_report.json"


def test_pointcloud_compare_visualizer_selection_stem_uses_scene_frame_object(tmp_path: Path) -> None:
    visualizer = PointCloudCompareVisualizer.__new__(PointCloudCompareVisualizer)
    visualizer.bundle = type(
        "Bundle",
        (),
        {"report": {"selection": {"scene_id": "scene_0000", "frame_id": "0000", "object_id": 15}}},
    )()
    visualizer.output_dir = tmp_path

    stem = visualizer._selection_stem("raw_local_crop")

    assert stem == "scene_0000_0000_object_015_raw_local_crop"
