from __future__ import annotations

import numpy as np

from grasp6d_real.common.se3 import (
    compose_transforms,
    invert_transform,
    make_transform,
    transform_points,
    transform_pose,
)


def test_make_transform_and_inverse_round_trip() -> None:
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    translation = np.array([0.4, -0.2, 0.7], dtype=np.float32)

    transform = make_transform(rotation=rotation, translation=translation)
    inverse = invert_transform(transform)

    np.testing.assert_allclose(compose_transforms(transform, inverse), np.eye(4), atol=1e-6)
    np.testing.assert_allclose(compose_transforms(inverse, transform), np.eye(4), atol=1e-6)


def test_transform_points_applies_rotation_and_translation() -> None:
    transform = make_transform(
        rotation=np.array(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        translation=np.array([0.1, 0.2, 0.3], dtype=np.float32),
    )
    points = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float32,
    )

    transformed = transform_points(points, transform)

    expected = np.array(
        [
            [0.1, 1.2, 0.3],
            [-0.9, 0.2, 2.3],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(transformed, expected, atol=1e-6)


def test_transform_pose_matches_transform_points_on_translation_and_rotation() -> None:
    pose_rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    pose_translation = np.array([0.3, -0.4, 0.5], dtype=np.float32)
    frame_transform = make_transform(
        rotation=np.array(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        translation=np.array([0.1, 0.2, -0.3], dtype=np.float32),
    )

    rotation_out, translation_out = transform_pose(
        rotation=pose_rotation,
        translation=pose_translation,
        T=frame_transform,
    )

    np.testing.assert_allclose(rotation_out, frame_transform[:3, :3] @ pose_rotation, atol=1e-6)
    np.testing.assert_allclose(
        translation_out,
        transform_points(pose_translation[None, :], frame_transform)[0],
        atol=1e-6,
    )
