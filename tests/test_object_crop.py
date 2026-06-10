from __future__ import annotations

import numpy as np

from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.graspnet.object_crop import (
    build_object_crop,
    crop_object_from_arrays,
    crop_object_from_frame,
    crop_objects_from_frame,
    make_local_frame,
    make_object_mask,
)


def test_make_object_mask_applies_label_and_depth_validity() -> None:
    label = np.array(
        [
            [0, 1, 1],
            [2, 1, 0],
        ],
        dtype=np.uint8,
    )
    valid_mask = np.array(
        [
            [False, True, False],
            [True, True, True],
        ],
        dtype=bool,
    )

    object_mask = make_object_mask(label, object_id=1, valid_mask=valid_mask)

    assert object_mask.tolist() == [
        [False, True, False],
        [False, True, False],
    ]


def test_build_object_crop_centers_points_in_local_frame() -> None:
    points_cam = np.array(
        [
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 3.0],
            [1.0, 4.0, 5.0],
            [3.0, 4.0, 5.0],
        ],
        dtype=np.float32,
    )
    colors = np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )

    crop = build_object_crop(
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
        object_id=5,
        points_cam=points_cam,
        colors=colors,
    )

    np.testing.assert_allclose(crop.center_cam, [2.0, 3.0, 4.0], atol=1e-6)
    np.testing.assert_allclose(crop.points_local.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(crop.points_local + crop.center_cam[None, :], crop.points_cam, atol=1e-6)
    np.testing.assert_allclose(crop.T_local_to_cam[:3, 3], crop.center_cam, atol=1e-6)
    np.testing.assert_allclose(crop.T_cam_to_local[:3, 3], -crop.center_cam, atol=1e-6)
    np.testing.assert_allclose(crop.colors, colors)
    assert crop.ann_id == 0
    assert crop.num_points == 4
    assert crop.radius > 0.0


def test_make_local_frame_is_translation_only() -> None:
    center_cam = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    T_local_to_cam, T_cam_to_local = make_local_frame(center_cam)

    np.testing.assert_allclose(T_local_to_cam[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(T_cam_to_local[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(T_cam_to_local @ T_local_to_cam, np.eye(4), atol=1e-6)


def test_crop_object_from_arrays_extracts_single_object_points() -> None:
    points = np.array(
        [
            [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]],
            [[0.0, 0.1, 1.0], [0.1, 0.1, 1.0], [0.2, 0.1, 0.0]],
        ],
        dtype=np.float32,
    )
    label = np.array(
        [
            [0, 1, 2],
            [1, 1, 2],
        ],
        dtype=np.uint8,
    )
    rgb = np.array(
        [
            [[0, 0, 0], [10, 20, 30], [40, 50, 60]],
            [[70, 80, 90], [100, 110, 120], [130, 140, 150]],
        ],
        dtype=np.uint8,
    )
    valid_mask = points[..., 2] > 0.0

    crop = crop_object_from_arrays(
        scene_id="scene_0000",
        frame_id="0001",
        camera="realsense",
        object_id=1,
        points=points,
        label=label,
        rgb=rgb,
        valid_mask=valid_mask,
    )

    expected_points = np.array(
        [
            [0.1, 0.0, 1.0],
            [0.0, 0.1, 1.0],
            [0.1, 0.1, 1.0],
        ],
        dtype=np.float32,
    )
    expected_colors = np.array(
        [
            [10, 20, 30],
            [70, 80, 90],
            [100, 110, 120],
        ],
        dtype=np.uint8,
    )

    np.testing.assert_allclose(crop.points_cam, expected_points, atol=1e-6)
    np.testing.assert_allclose(crop.colors, expected_colors)
    np.testing.assert_allclose(crop.points_local.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-6)


def test_crop_object_from_frame_matches_mask_count_on_local_subset() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )
    points, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    object_id = frame.object_ids[0]
    expected_mask = make_object_mask(frame.label, object_id=object_id, valid_mask=valid_mask)

    crop = crop_object_from_frame(frame, object_id=object_id, points=points, valid_mask=valid_mask)

    assert crop.object_id == object_id
    assert crop.num_points == int(expected_mask.sum())
    assert crop.num_points > 0
    np.testing.assert_allclose(crop.points_local.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(crop.points_local + crop.center_cam[None, :], crop.points_cam, atol=1e-5)
    assert crop.colors is not None
    assert crop.colors.shape == (crop.num_points, 3)


def test_crop_objects_from_frame_returns_all_objects_on_local_subset() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )

    crops = crop_objects_from_frame(frame)

    assert len(crops) == frame.num_objects
    assert sorted(crop.object_id for crop in crops) == sorted(frame.object_ids)
    assert all(crop.num_points > 0 for crop in crops)
