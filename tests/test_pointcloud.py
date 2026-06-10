from __future__ import annotations

import numpy as np

from grasp6d_real.common.pointcloud import (
    clean_and_sample_points,
    random_sample_indices,
    statistical_outlier_mask,
    workspace_mask,
)


def test_workspace_mask_filters_points_by_axis_bounds() -> None:
    points = np.array(
        [
            [-1.5, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 1.5],
            [0.0, 2.0, 0.5],
        ],
        dtype=np.float32,
    )

    mask = workspace_mask(points, x=(-1.0, 1.0), y=(-1.0, 1.0), z=(0.1, 1.0))

    assert mask.tolist() == [False, True, False, False]


def test_statistical_outlier_mask_drops_far_outlier() -> None:
    inliers = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.01, 0.00, 0.00],
            [0.00, 0.01, 0.00],
            [0.00, 0.00, 0.01],
            [0.01, 0.01, 0.00],
        ],
        dtype=np.float32,
    )
    outlier = np.array([[2.0, 2.0, 2.0]], dtype=np.float32)
    points = np.concatenate([inliers, outlier], axis=0)

    mask = statistical_outlier_mask(points, nb_neighbors=2, std_ratio=1.0)

    assert mask.tolist() == [True, True, True, True, True, False]


def test_random_sample_indices_repeats_when_point_count_is_insufficient() -> None:
    indices = random_sample_indices(3, 8, replace_if_less=True, rng=0)

    assert indices.shape == (8,)
    assert set(indices.tolist()).issubset({0, 1, 2})
    assert len(np.unique(indices)) == 3


def test_clean_and_sample_points_preserves_nonempty_object_crop_and_fixed_count() -> None:
    core = np.array(
        [
            [0.00, 0.00, 0.10],
            [0.01, 0.00, 0.10],
            [0.00, 0.01, 0.10],
            [0.01, 0.01, 0.10],
            [0.02, 0.01, 0.10],
        ],
        dtype=np.float32,
    )
    outliers = np.array(
        [
            [0.50, 0.50, 0.10],
            [-0.40, 0.30, 0.10],
        ],
        dtype=np.float32,
    )
    points = np.concatenate([core, outliers], axis=0)
    colors = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (points.shape[0], 1))

    result = clean_and_sample_points(
        points,
        num_points=16,
        colors=colors,
        workspace={"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.05, 0.2)},
        outlier_method="statistical",
        outlier_nb_neighbors=2,
        outlier_std_ratio=1.0,
        repeat_if_less=True,
        rng=42,
    )

    assert result.points.shape == (16, 3)
    assert result.colors is not None and result.colors.shape == (16, 3)
    assert result.num_input_points == 7
    assert result.num_points_after_workspace == 5
    assert result.num_points_after_outlier > 0
    assert result.num_output_points == 16
    assert set(np.unique(result.kept_indices).tolist()).issubset({0, 1, 2, 3, 4})
