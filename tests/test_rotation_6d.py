from __future__ import annotations

import numpy as np
import torch

from grasp6d_real.model.representation.rotation_6d import (
    matrix_to_rotation_6d,
    matrix_to_rotation_6d_np,
    project_rotation_6d,
    project_rotation_6d_np,
    rotation_6d_apply,
    rotation_6d_to_matrix,
    rotation_6d_to_matrix_np,
)


def test_rotation_6d_to_matrix_np_is_stable_for_degenerate_inputs() -> None:
    rot6d = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )

    rotation = rotation_6d_to_matrix_np(rot6d)

    assert rotation.shape == (3, 3, 3)
    assert np.isfinite(rotation).all()
    np.testing.assert_allclose(
        np.swapaxes(rotation, -1, -2) @ rotation,
        np.broadcast_to(np.eye(3, dtype=np.float32), rotation.shape),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(np.linalg.det(rotation), np.ones((3,), dtype=np.float32), atol=1.0e-5)


def test_rotation_6d_round_trip_matches_matrix_columns_for_numpy_and_torch() -> None:
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    rot6d_np = matrix_to_rotation_6d_np(rotation)
    recovered_np = rotation_6d_to_matrix_np(rot6d_np)
    np.testing.assert_allclose(recovered_np, rotation, atol=1.0e-6)

    rotation_torch = torch.from_numpy(rotation)
    rot6d_torch = matrix_to_rotation_6d(rotation_torch)
    recovered_torch = rotation_6d_to_matrix(rot6d_torch)
    assert torch.allclose(recovered_torch, rotation_torch, atol=1.0e-6)


def test_project_rotation_6d_removes_nan_risk_and_preserves_valid_rotations() -> None:
    invalid_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    projected_np = project_rotation_6d_np(invalid_np)
    assert np.isfinite(projected_np).all()
    np.testing.assert_allclose(
        rotation_6d_to_matrix_np(projected_np).T @ rotation_6d_to_matrix_np(projected_np),
        np.eye(3),
        atol=1.0e-5,
    )

    valid_torch = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0], dtype=torch.float32)
    projected_torch = project_rotation_6d(valid_torch)
    assert torch.isfinite(projected_torch).all()
    assert torch.allclose(projected_torch, valid_torch, atol=1.0e-6)


def test_rotation_6d_apply_rotates_points_consistently() -> None:
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rot6d_np = matrix_to_rotation_6d_np(rotation)
    points_np = np.array([[1.0, 0.0, 0.0], [0.5, -2.0, 1.0]], dtype=np.float32)
    rotated_np = rotation_6d_apply(rot6d_np, points_np)
    np.testing.assert_allclose(rotated_np, points_np @ rotation.T, atol=1.0e-6)

    rot6d_torch = torch.from_numpy(rot6d_np)
    points_torch = torch.from_numpy(points_np)
    rotated_torch = rotation_6d_apply(rot6d_torch, points_torch)
    assert torch.allclose(rotated_torch, points_torch @ torch.from_numpy(rotation.T), atol=1.0e-6)
