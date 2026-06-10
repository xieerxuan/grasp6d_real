from __future__ import annotations

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.graspnet.label_adapter import (
    LocalGraspLabel,
    dataset_object_id_to_grasp_api_object_id,
    filter_grasps_by_object,
    grasp_group_to_local_grasp_labels,
    grasp_api_object_id_to_dataset_object_id,
    load_object_local_grasp_labels_for_frame,
    load_object_local_grasps_for_frame,
    load_frame_grasp_labels,
    load_object_grasps,
    load_object_grasps_for_frame,
    local_grasp_labels_to_camera_grasp_group,
    transform_grasp_group,
    load_scene_grasps,
)
from grasp6d_real.graspnet.object_crop import crop_object_from_frame


def test_object_id_mapping_round_trip() -> None:
    for dataset_object_id in [1, 6, 15, 49, 71]:
        api_object_id = dataset_object_id_to_grasp_api_object_id(dataset_object_id)
        assert grasp_api_object_id_to_dataset_object_id(api_object_id) == dataset_object_id


def test_filter_grasps_by_object_returns_only_requested_id() -> None:
    grasp_array = np.array(
        [
            [0.9, 0.03, 0.02, 0.04, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.2, 0.3, 15.0],
            [0.8, 0.03, 0.02, 0.04, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.3, 0.4, 6.0],
            [0.7, 0.03, 0.02, 0.04, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.4, 0.5, 15.0],
        ],
        dtype=np.float32,
    )

    filtered = filter_grasps_by_object(GraspGroup(grasp_array), object_id=15)

    assert len(filtered) == 2
    np.testing.assert_array_equal(np.round(filtered.object_ids).astype(np.int32), np.array([15, 15], dtype=np.int32))


def test_load_scene_grasps_aligns_object_ids_with_frame_metadata() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )

    grasp_group = load_scene_grasps(
        graspnet_root="data/graspnet_raw",
        scene_id=frame.scene_id,
        ann_id=frame.frame_id,
        camera=frame.camera,
        fric_coef_thresh=0.4,
    )

    object_ids = sorted(np.unique(np.round(grasp_group.object_ids).astype(np.int32)).tolist())
    assert object_ids == sorted(set(frame.object_ids) - {1})


def test_load_frame_grasp_labels_matches_direct_scene_loading() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0001",
        camera="realsense",
    )

    labels = load_frame_grasp_labels(frame, graspnet_root="data/graspnet_raw", fric_coef_thresh=0.4)
    direct = load_scene_grasps(
        graspnet_root="data/graspnet_raw",
        scene_id=frame.scene_id,
        ann_id=frame.frame_id,
        camera=frame.camera,
        fric_coef_thresh=0.4,
    )

    assert labels.scene_id == frame.scene_id
    assert labels.ann_id == int(frame.frame_id)
    np.testing.assert_allclose(labels.grasp_group.grasp_group_array, direct.grasp_group_array, atol=1e-6)


def test_load_object_grasps_filters_single_object_on_local_subset() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )
    object_id = 15

    grasp_group = load_object_grasps(
        graspnet_root="data/graspnet_raw",
        scene_id=frame.scene_id,
        ann_id=frame.frame_id,
        object_id=object_id,
        camera=frame.camera,
        fric_coef_thresh=0.4,
    )

    assert len(grasp_group) > 0
    np.testing.assert_array_equal(
        np.unique(np.round(grasp_group.object_ids).astype(np.int32)),
        np.array([object_id], dtype=np.int32),
    )


def test_object_grasp_translations_stay_near_corresponding_crop() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )
    object_id = 15
    crop = crop_object_from_frame(frame, object_id=object_id)
    grasp_group = load_object_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root="data/graspnet_raw",
        fric_coef_thresh=0.4,
    )

    sample_count = min(len(grasp_group), 256)
    grasp_translations = grasp_group.translations[:sample_count].astype(np.float32)
    object_points = crop.points_cam.astype(np.float32)
    nearest_distances = np.sqrt(((grasp_translations[:, None, :] - object_points[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)

    assert float(np.median(nearest_distances)) < 0.01
    assert float(nearest_distances.max()) < 0.02


def test_grasp_group_local_round_trip_preserves_pose_and_attributes() -> None:
    grasp_array = np.array(
        [
            [
                0.95,
                0.08,
                0.02,
                0.03,
                0.0,
                -1.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.42,
                -0.15,
                0.83,
                7.0,
            ]
        ],
        dtype=np.float32,
    )
    T_cam_to_local = np.eye(4, dtype=np.float32)
    T_cam_to_local[:3, 3] = np.array([-0.2, 0.1, -0.3], dtype=np.float32)
    T_local_to_cam = np.eye(4, dtype=np.float32)
    T_local_to_cam[:3, 3] = -T_cam_to_local[:3, 3]

    camera_grasp_group = GraspGroup(grasp_array)
    local_labels = grasp_group_to_local_grasp_labels(camera_grasp_group, T_cam_to_local)
    reconstructed = local_grasp_labels_to_camera_grasp_group(local_labels, T_local_to_cam)

    assert len(local_labels) == 1
    assert isinstance(local_labels[0], LocalGraspLabel)
    np.testing.assert_allclose(reconstructed.grasp_group_array, grasp_array, atol=1e-6)


def test_transform_grasp_group_matches_graspnetapi_transform_semantics() -> None:
    grasp_array = np.array(
        [
            [0.9, 0.03, 0.02, 0.04, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.3, 0.4, 0.5, 2.0],
            [0.8, 0.05, 0.02, 0.02, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -0.2, 0.1, 0.6, 2.0],
        ],
        dtype=np.float32,
    )
    rotation_z_90 = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rotation_z_90
    T[:3, 3] = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    ours = transform_grasp_group(GraspGroup(grasp_array.copy()), T)
    expected = GraspGroup(grasp_array.copy()).transform(T)

    np.testing.assert_allclose(ours.grasp_group_array, expected.grasp_group_array, atol=1e-6)


def test_load_object_local_grasps_round_trip_matches_camera_frame_on_local_subset() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )
    object_id = 15
    crop = crop_object_from_frame(frame, object_id=object_id)
    camera_grasp_group = load_object_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root="data/graspnet_raw",
        fric_coef_thresh=0.4,
    )
    local_grasp_group = load_object_local_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root="data/graspnet_raw",
        fric_coef_thresh=0.4,
    )
    reconstructed = transform_grasp_group(local_grasp_group, crop.T_local_to_cam)

    assert len(local_grasp_group) == len(camera_grasp_group)
    np.testing.assert_allclose(reconstructed.grasp_group_array, camera_grasp_group.grasp_group_array, atol=1e-5)


def test_load_object_local_grasp_labels_round_trip_matches_camera_frame_on_local_subset() -> None:
    frame = load_rgbd_frame(
        dataset_root="data/graspnet_raw",
        scene_id="scene_0000",
        frame_id="0000",
        camera="realsense",
    )
    object_id = 15
    crop = crop_object_from_frame(frame, object_id=object_id)
    camera_grasp_group = load_object_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root="data/graspnet_raw",
        fric_coef_thresh=0.4,
    )
    local_labels = load_object_local_grasp_labels_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root="data/graspnet_raw",
        fric_coef_thresh=0.4,
    )
    reconstructed = local_grasp_labels_to_camera_grasp_group(local_labels, crop.T_local_to_cam)

    assert len(local_labels) == len(camera_grasp_group)
    assert all(label.object_id == object_id for label in local_labels)
    np.testing.assert_allclose(reconstructed.grasp_group_array, camera_grasp_group.grasp_group_array, atol=1e-5)
