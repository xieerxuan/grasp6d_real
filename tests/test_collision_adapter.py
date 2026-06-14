from __future__ import annotations

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.graspnet.collision_adapter import filter_collision_free_grasps


def _make_grasp(score: float = 1.0) -> np.ndarray:
    grasp = np.zeros(17, dtype=np.float32)
    grasp[0] = float(score)
    grasp[1] = 0.04
    grasp[2] = 0.02
    grasp[3] = 0.03
    grasp[4:13] = np.eye(3, dtype=np.float32).reshape(9)
    return grasp


def test_collision_filter_rejects_points_inside_finger_volume() -> None:
    grasp = _make_grasp()
    points = np.array(
        [
            [0.01, -0.022, 0.0],
            [0.01, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    result = filter_collision_free_grasps(
        GraspGroup(grasp.reshape(1, 17)),
        points,
        finger_width=0.004,
        depth_base=0.02,
        height=0.02,
        empty_thresh=0,
    )

    assert result.num_input == 1
    assert result.num_collision_free == 0
    assert result.keep_mask.tolist() == [False]
    assert result.collision_mask.tolist() == [True]
    assert result.empty_mask.tolist() == [False]
    assert int(result.inner_counts[0]) == 1


def test_collision_filter_keeps_clear_grasp_and_can_mark_empty_grasp() -> None:
    grasp = _make_grasp()
    points = np.array([[0.01, 0.0, 0.0]], dtype=np.float32)

    clear = filter_collision_free_grasps(
        GraspGroup(grasp.reshape(1, 17)),
        points,
        empty_thresh=0,
    )
    assert clear.num_collision_free == 1
    assert clear.keep_mask.tolist() == [True]
    assert clear.collision_mask.tolist() == [False]

    empty = filter_collision_free_grasps(
        GraspGroup(grasp.reshape(1, 17)),
        np.array([[0.2, 0.2, 0.2]], dtype=np.float32),
        empty_thresh=1,
    )
    assert empty.num_collision_free == 0
    assert empty.keep_mask.tolist() == [False]
    assert empty.collision_mask.tolist() == [False]
    assert empty.empty_mask.tolist() == [True]
