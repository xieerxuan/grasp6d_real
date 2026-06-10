from __future__ import annotations

import numpy as np

from grasp6d_real.visualization.debug_panels import list_scene_to_frames, prepare_frame_visualization_data


def test_list_scene_to_frames_reads_index() -> None:
    scene_to_frames = list_scene_to_frames(dataset_root="data/graspnet_raw", camera="realsense")

    assert "scene_0000" in scene_to_frames
    assert "0000" in scene_to_frames["scene_0000"]


def test_prepare_frame_visualization_data_builds_expected_views() -> None:
    data = prepare_frame_visualization_data(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        object_id=15,
        camera="realsense",
        max_grasps_to_show=10,
    )

    assert data.selection.scene_id == "scene_0000"
    assert data.selection.frame_id == "0000"
    assert data.selection.object_id == 15
    assert data.rgb.ndim == 3 and data.rgb.shape[2] == 3
    assert data.num_scene_points > 0
    assert data.num_object_points > 0
    assert data.object_points_local.shape == (data.num_object_points, 3)
    np.testing.assert_allclose(data.object_points_local.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-4)
    assert data.num_object_grasps_total > 0
    assert data.num_object_grasps_shown == 10
    assert len(data.object_grasp_geometries) == data.num_object_grasps_shown
