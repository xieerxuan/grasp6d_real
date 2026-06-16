from __future__ import annotations

import numpy as np
import torch

from grasp6d_real.model.representation import (
    DEFAULT_GRIPPER_HEIGHT,
    DEFAULT_GRIPPER_NUM_POINTS,
    DEFAULT_GRIPPER_PALM_WIDTH,
    complete_grasp17d_attributes_by_control_points,
    control_point_distance,
    grasp_17d_to_control_points,
    grasp_17d_to_control_points_np,
    grasp_17d_to_grasp_repr_np,
    grasp_repr_to_control_points,
    grasp_repr_to_control_points_np,
    grasp_repr_with_width_to_gripper_points,
    grasp_repr_with_width_to_gripper_points_np,
    grasp_repr_with_width_to_control_points,
    grasp_repr_with_width_to_control_points_np,
    grasp_repr_to_grasp17d_np,
    match_grasp_attributes_by_control_points,
    rotation_translation_to_grasp_repr_np,
)


def _rotation_z_90() -> np.ndarray:
    return np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def test_grasp_repr_and_grasp17d_round_trip_preserves_pose() -> None:
    rotation = _rotation_z_90()
    translation = np.array([0.05, -0.02, 0.1], dtype=np.float32)
    grasp_repr = rotation_translation_to_grasp_repr_np(rotation, translation)

    grasp_17d = grasp_repr_to_grasp17d_np(
        grasp_repr,
        width=0.08,
        depth=0.03,
        height=0.02,
        score=0.9,
        object_id=7,
    )
    recovered_repr = grasp_17d_to_grasp_repr_np(grasp_17d)

    np.testing.assert_allclose(recovered_repr, grasp_repr, atol=1.0e-6)
    np.testing.assert_allclose(grasp_17d[0], 0.9, atol=1.0e-6)
    np.testing.assert_allclose(grasp_17d[1], 0.08, atol=1.0e-6)
    np.testing.assert_allclose(grasp_17d[2], 0.02, atol=1.0e-6)
    np.testing.assert_allclose(grasp_17d[3], 0.03, atol=1.0e-6)
    np.testing.assert_allclose(grasp_17d[-1], 7.0, atol=1.0e-6)


def test_grasp_repr_and_grasp17d_produce_same_control_points() -> None:
    rotation = _rotation_z_90()
    translation = np.array([0.01, 0.02, -0.03], dtype=np.float32)
    grasp_repr = rotation_translation_to_grasp_repr_np(rotation, translation)
    grasp_17d = grasp_repr_to_grasp17d_np(
        grasp_repr,
        width=0.06,
        depth=0.025,
        height=0.018,
        score=1.0,
        object_id=3,
    )

    cp_from_repr = grasp_repr_to_control_points_np(grasp_repr, width=0.06, depth=0.025, height=0.018)
    cp_from_17d = grasp_17d_to_control_points_np(grasp_17d)

    np.testing.assert_allclose(cp_from_repr, cp_from_17d, atol=1.0e-6)

    grasp_repr_torch = torch.from_numpy(grasp_repr)
    grasp_17d_torch = torch.from_numpy(grasp_17d)
    cp_repr_torch = grasp_repr_to_control_points(grasp_repr_torch, width=0.06, depth=0.025, height=0.018)
    cp_17d_torch = grasp_17d_to_control_points(grasp_17d_torch)
    assert torch.allclose(cp_repr_torch, cp_17d_torch, atol=1.0e-6)


def test_grasp_repr_with_width_control_points_use_width_from_representation() -> None:
    rotation = np.eye(3, dtype=np.float32)
    translation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    pose_only = rotation_translation_to_grasp_repr_np(rotation, translation)
    narrow = np.concatenate([pose_only, np.array([0.04], dtype=np.float32)], axis=0)
    wide = np.concatenate([pose_only, np.array([0.08], dtype=np.float32)], axis=0)

    narrow_cp = grasp_repr_with_width_to_control_points_np(narrow, depth=0.03, height=DEFAULT_GRIPPER_HEIGHT)
    wide_cp = grasp_repr_with_width_to_control_points_np(wide, depth=0.03, height=DEFAULT_GRIPPER_HEIGHT)

    np.testing.assert_allclose(narrow_cp[3] - narrow_cp[4], np.array([0.0, -0.04, 0.0], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(wide_cp[3] - wide_cp[4], np.array([0.0, -0.08, 0.0], dtype=np.float32), atol=1.0e-6)

    narrow_torch = torch.from_numpy(narrow)
    wide_torch = torch.from_numpy(wide)
    narrow_cp_torch = grasp_repr_with_width_to_control_points(narrow_torch, depth=0.03, height=DEFAULT_GRIPPER_HEIGHT)
    wide_cp_torch = grasp_repr_with_width_to_control_points(wide_torch, depth=0.03, height=DEFAULT_GRIPPER_HEIGHT)
    assert torch.allclose(narrow_cp_torch[3] - narrow_cp_torch[4], torch.tensor([0.0, -0.04, 0.0]), atol=1.0e-6)
    assert torch.allclose(wide_cp_torch[3] - wide_cp_torch[4], torch.tensor([0.0, -0.08, 0.0]), atol=1.0e-6)


def test_batched_torch_control_points_broadcast_scalar_depth_and_height() -> None:
    rotation = np.eye(3, dtype=np.float32)
    first = rotation_translation_to_grasp_repr_np(rotation, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    second = rotation_translation_to_grasp_repr_np(rotation, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    grasp = torch.from_numpy(
        np.stack(
            [
                np.concatenate([first, np.array([0.04], dtype=np.float32)]),
                np.concatenate([second, np.array([0.08], dtype=np.float32)]),
            ],
            axis=0,
        )
    )

    control_points = grasp_repr_with_width_to_control_points(
        grasp,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
    )

    assert tuple(control_points.shape) == (2, 11, 3)
    assert torch.allclose(
        control_points[0, 3] - control_points[0, 4],
        torch.tensor([0.0, -0.04, 0.0]),
        atol=1.0e-6,
    )
    assert torch.allclose(
        control_points[1, 3] - control_points[1, 4],
        torch.tensor([0.0, -0.08, 0.0]),
        atol=1.0e-6,
    )


def test_batched_torch_gripper_points_broadcast_scalar_depth_and_height() -> None:
    rotation = np.eye(3, dtype=np.float32)
    pose_only = rotation_translation_to_grasp_repr_np(rotation, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    grasp = torch.from_numpy(
        np.concatenate(
            [
                np.repeat(pose_only[None, :], 64, axis=0),
                np.linspace(0.04, 0.08, num=64, dtype=np.float32)[:, None],
            ],
            axis=1,
        )
    )

    gripper_points = grasp_repr_with_width_to_gripper_points(
        grasp,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
        num_points=32,
    )

    assert tuple(gripper_points.shape) == (64, 32, 3)
    assert torch.isfinite(gripper_points).all()
    assert torch.allclose(
        gripper_points[0, :, 1].amax() - gripper_points[0, :, 1].amin(),
        torch.tensor(DEFAULT_GRIPPER_PALM_WIDTH),
        atol=1.0e-6,
    )
    assert torch.allclose(
        gripper_points[-1, :, 1].amax() - gripper_points[-1, :, 1].amin(),
        torch.tensor(0.084),
        atol=1.0e-6,
    )


def test_grasp_repr_with_width_gripper_points_are_dense_and_width_aware() -> None:
    rotation = np.eye(3, dtype=np.float32)
    translation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    pose_only = rotation_translation_to_grasp_repr_np(rotation, translation)
    narrow = np.concatenate([pose_only, np.array([0.04], dtype=np.float32)], axis=0)
    wide = np.concatenate([pose_only, np.array([0.08], dtype=np.float32)], axis=0)

    narrow_points = grasp_repr_with_width_to_gripper_points_np(
        narrow,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
    )
    wide_points = grasp_repr_with_width_to_gripper_points_np(
        wide,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
    )

    assert tuple(narrow_points.shape) == (DEFAULT_GRIPPER_NUM_POINTS, 3)
    assert tuple(wide_points.shape) == (DEFAULT_GRIPPER_NUM_POINTS, 3)
    assert narrow_points.shape[0] > 11
    np.testing.assert_allclose(narrow_points[:, 1].max() - narrow_points[:, 1].min(), DEFAULT_GRIPPER_PALM_WIDTH, atol=1.0e-6)
    np.testing.assert_allclose(wide_points[:, 1].max() - wide_points[:, 1].min(), 0.084, atol=1.0e-6)
    palm_like = (narrow_points[:, 0] <= -0.02 + 1.0e-6) & (narrow_points[:, 0] >= -0.024 - 1.0e-6)
    palm_x = narrow_points[palm_like, 0]
    assert palm_x.size > 0
    assert float(palm_x.max()) <= -0.02 + 1.0e-6
    np.testing.assert_allclose(narrow_points[palm_like, 1].max() - narrow_points[palm_like, 1].min(), DEFAULT_GRIPPER_PALM_WIDTH, atol=1.0e-6)
    wide_palm_like = (wide_points[:, 0] <= -0.02 + 1.0e-6) & (wide_points[:, 0] >= -0.024 - 1.0e-6)
    np.testing.assert_allclose(wide_points[wide_palm_like, 1].max() - wide_points[wide_palm_like, 1].min(), DEFAULT_GRIPPER_PALM_WIDTH, atol=1.0e-6)

    narrow_torch = torch.from_numpy(narrow)
    narrow_points_torch = grasp_repr_with_width_to_gripper_points(
        narrow_torch,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
        num_points=32,
    )
    assert tuple(narrow_points_torch.shape) == (32, 3)
    assert torch.allclose(
        narrow_points_torch[:, 1].amax() - narrow_points_torch[:, 1].amin(),
        torch.tensor(DEFAULT_GRIPPER_PALM_WIDTH),
        atol=1.0e-6,
    )
    palm_like_torch = (narrow_points_torch[:, 0] <= -0.02 + 1.0e-6) & (narrow_points_torch[:, 0] >= -0.024 - 1.0e-6)
    assert int(palm_like_torch.sum().item()) > 0
    assert float(narrow_points_torch[palm_like_torch, 0].amax().item()) <= -0.02 + 1.0e-6
    assert torch.allclose(
        narrow_points_torch[palm_like_torch, 1].amax() - narrow_points_torch[palm_like_torch, 1].amin(),
        torch.tensor(DEFAULT_GRIPPER_PALM_WIDTH),
        atol=1.0e-6,
    )


def test_control_points_follow_pose_transform_and_distance() -> None:
    rotation = _rotation_z_90()
    translation = np.array([0.10, 0.20, 0.30], dtype=np.float32)
    grasp_repr = rotation_translation_to_grasp_repr_np(rotation, translation)

    control_points = grasp_repr_to_control_points_np(
        grasp_repr,
        width=0.08,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
    )

    center = control_points[0]
    left_tip = control_points[3]
    right_tip = control_points[4]
    front_center = control_points[5]

    np.testing.assert_allclose(center, translation, atol=1.0e-6)
    np.testing.assert_allclose(front_center, translation + rotation @ np.array([0.03, 0.0, 0.0], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(left_tip - right_tip, rotation @ np.array([0.0, -0.08, 0.0], dtype=np.float32), atol=1.0e-6)

    shifted_repr = grasp_repr.copy()
    shifted_repr[:3] += np.array([0.01, 0.0, 0.0], dtype=np.float32)
    shifted_points = grasp_repr_to_control_points_np(
        shifted_repr,
        width=0.08,
        depth=0.03,
        height=DEFAULT_GRIPPER_HEIGHT,
    )
    mean_distance = control_point_distance(control_points, shifted_points, reduction="mean")
    np.testing.assert_allclose(mean_distance, 0.01, atol=1.0e-6)


def test_match_grasp_attributes_by_control_points_selects_nearest_candidate() -> None:
    base_rotation = np.eye(3, dtype=np.float32)
    query_repr = rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    candidates = np.stack(
        [
            rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.03, 0.0, 0.0], dtype=np.float32)),
            rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.002, 0.0, 0.0], dtype=np.float32)),
            rotation_translation_to_grasp_repr_np(_rotation_z_90(), np.array([0.0, 0.0, 0.0], dtype=np.float32)),
        ],
        axis=0,
    )
    widths = np.array([0.05, 0.07, 0.09], dtype=np.float32)
    depths = np.array([0.02, 0.03, 0.04], dtype=np.float32)
    heights = np.array([0.02, 0.02, 0.025], dtype=np.float32)
    scores = np.array([0.2, 0.8, 0.1], dtype=np.float32)

    matched = match_grasp_attributes_by_control_points(
        query_repr,
        candidate_grasps_repr=candidates,
        candidate_widths=widths,
        candidate_depths=depths,
        candidate_heights=heights,
        candidate_scores=scores,
    )

    assert int(matched["index"]) == 1
    np.testing.assert_allclose(matched["width"], 0.07, atol=1.0e-6)
    np.testing.assert_allclose(matched["depth"], 0.03, atol=1.0e-6)
    np.testing.assert_allclose(matched["height"], 0.02, atol=1.0e-6)
    np.testing.assert_allclose(matched["score"], 0.8, atol=1.0e-6)
    assert float(matched["distance"]) > 0.0


def test_complete_grasp17d_attributes_by_control_points_keeps_predicted_width() -> None:
    base_rotation = np.eye(3, dtype=np.float32)
    predicted_repr = rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.001, 0.0, 0.0], dtype=np.float32))
    predicted = grasp_repr_to_grasp17d_np(
        predicted_repr,
        width=0.055,
        depth=0.01,
        height=0.01,
        score=0.7,
        object_id=4,
    )
    candidates = np.stack(
        [
            grasp_repr_to_grasp17d_np(
                rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.03, 0.0, 0.0], dtype=np.float32)),
                width=0.08,
                depth=0.04,
                height=0.021,
                score=0.2,
                object_id=4,
            ),
            grasp_repr_to_grasp17d_np(
                rotation_translation_to_grasp_repr_np(base_rotation, np.array([0.0, 0.0, 0.0], dtype=np.float32)),
                width=0.02,
                depth=0.03,
                height=0.019,
                score=0.9,
                object_id=4,
            ),
        ],
        axis=0,
    )

    completed = complete_grasp17d_attributes_by_control_points(
        predicted,
        candidate_grasps_17d=candidates,
    )

    np.testing.assert_allclose(completed[1], 0.055, atol=1.0e-6)
    np.testing.assert_allclose(completed[2], 0.019, atol=1.0e-6)
    np.testing.assert_allclose(completed[3], 0.03, atol=1.0e-6)
    np.testing.assert_allclose(completed[13:16], predicted[13:16], atol=1.0e-6)
