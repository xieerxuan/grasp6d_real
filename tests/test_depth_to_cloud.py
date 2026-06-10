from __future__ import annotations

import numpy as np

from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame


def test_depth_to_cloud_projects_camera_frame_without_mirroring() -> None:
    depth = np.array(
        [
            [1000, 1000],
            [1000, 0],
        ],
        dtype=np.uint16,
    )
    camK = np.array(
        [
            [1000.0, 0.0, 0.0],
            [0.0, 1000.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    points, valid_mask = depth_to_cloud(depth=depth, camK=camK, depth_scale=1000.0, organized=True)

    assert points.shape == (2, 2, 3)
    assert valid_mask.tolist() == [[True, True], [True, False]]
    np.testing.assert_allclose(points[0, 0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(points[0, 1], [0.001, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(points[1, 0], [0.0, 0.001, 1.0], atol=1e-6)
    np.testing.assert_allclose(points[1, 1], [0.0, 0.0, 0.0], atol=1e-6)


def test_depth_to_cloud_unorganized_filters_invalid_points() -> None:
    depth = np.array([[1000, 0, 2000]], dtype=np.uint16)
    camK = np.array(
        [
            [1000.0, 0.0, 0.0],
            [0.0, 1000.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    points, valid_mask = depth_to_cloud(depth=depth, camK=camK, depth_scale=1000.0, organized=False)

    assert valid_mask.tolist() == [[True, False, True]]
    assert points.shape == (2, 3)
    np.testing.assert_allclose(points[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(points[1], [0.004, 0.0, 2.0], atol=1e-6)


def test_depth_to_cloud_matches_local_subset_shapes() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )

    organized_points, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    flat_points, flat_valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=False,
    )

    assert organized_points.shape == frame.depth.shape + (3,)
    assert valid_mask.shape == frame.depth.shape
    assert flat_valid_mask.shape == frame.depth.shape
    assert flat_points.shape[0] == int(valid_mask.sum())
    assert flat_points.shape[1] == 3
    assert valid_mask.sum() > 0
    assert np.all(flat_points[:, 2] > 0.0)
