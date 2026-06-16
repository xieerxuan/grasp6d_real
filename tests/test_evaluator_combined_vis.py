from __future__ import annotations

import numpy as np

from grasp6d_real.model.representation.grasp_repr import rotation_translation_to_grasp_repr_np
from grasp6d_real.visualization.evaluator_combined_vis import (
    _make_fork_gripper_mesh,
    build_evaluator_combined_points,
)


def test_build_evaluator_combined_points_matches_indicator_contract() -> None:
    points = np.zeros((8, 3), dtype=np.float32)
    pose = rotation_translation_to_grasp_repr_np(
        np.eye(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    grasp = np.concatenate([pose, np.asarray([0.06], dtype=np.float32)], axis=0)

    combined_points, gripper_points = build_evaluator_combined_points(
        points=points,
        grasp=grasp,
        gripper_depth=0.02,
        gripper_height=0.02,
        gripper_num_points=32,
    )

    assert combined_points.shape == (40, 4)
    assert gripper_points.shape == (32, 3)
    assert np.allclose(combined_points[:8, :3], points)
    assert np.allclose(combined_points[:8, 3], 0.0)
    assert np.allclose(combined_points[8:, :3], gripper_points)
    assert np.allclose(combined_points[8:, 3], 1.0)


def test_make_fork_gripper_mesh_from_evaluator_grasp() -> None:
    pose = rotation_translation_to_grasp_repr_np(
        np.eye(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    grasp = np.concatenate([pose, np.asarray([0.06], dtype=np.float32)], axis=0)

    mesh = _make_fork_gripper_mesh(
        grasp,
        depth=0.02,
        height=0.02,
        score=0.8,
        object_id=1,
        line_width=0.002,
    )

    assert np.asarray(mesh.vertices).shape == (32, 3)
    assert np.asarray(mesh.triangles).shape == (48, 3)
