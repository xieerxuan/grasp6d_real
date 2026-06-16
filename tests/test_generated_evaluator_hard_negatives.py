from __future__ import annotations

import math

import numpy as np

from grasp6d_real.scripts.generate_evaluator_hard_negatives import (
    _label_generated_grasps,
    _nearest_gt_diagnostics,
    build_argparser,
)


def test_generated_evaluator_generation_defaults_are_bounded() -> None:
    parser = build_argparser()
    args = parser.parse_args(["--sampler-checkpoint", "checkpoint.pt"])

    assert args.num_grasps_per_object == 32
    assert args.max_kept_per_object == 4
    assert args.target_samples == 100000


def test_generated_evaluator_labeling_requires_collision_and_far_from_gt() -> None:
    generated = np.zeros((6, 10), dtype=np.float32)
    nearest = {
        "distance": np.asarray([0.001, 0.10, 0.10, 0.10, 0.10, 0.002], dtype=np.float32),
        "rotation_error": np.asarray([0.01, 0.2, 0.2, 0.2, 0.2, 0.3], dtype=np.float32),
        "width_error": np.asarray([0.001, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float32),
        "score": np.asarray([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
    }

    labels, reasons = _label_generated_grasps(
        generated,
        collision_mask=np.asarray([True, False, True, False, True, False]),
        empty_mask=np.asarray([False, True, False, False, True, False]),
        nearest=nearest,
        positive_distance=0.015,
        positive_rotation=math.radians(20.0),
        positive_width=0.02,
        positive_score=0.7,
        negative_distance=0.03,
        negative_rotation=math.radians(45.0),
        negative_width=0.04,
        keep_positives=True,
    )

    assert labels.tolist() == [-1.0, -1.0, 0.0, -1.0, 0.0, 1.0]
    assert reasons == [
        "ignore_ambiguous",
        "ignore_ambiguous",
        "collision_far_from_gt",
        "ignore_ambiguous",
        "collision_empty_far_from_gt",
        "near_gt_positive",
    ]


def test_generated_evaluator_labeling_ignores_positives_by_default() -> None:
    generated = np.zeros((1, 10), dtype=np.float32)
    nearest = {
        "distance": np.asarray([0.001], dtype=np.float32),
        "rotation_error": np.asarray([0.01], dtype=np.float32),
        "width_error": np.asarray([0.001], dtype=np.float32),
        "score": np.asarray([0.9], dtype=np.float32),
    }

    labels, reasons = _label_generated_grasps(
        generated,
        collision_mask=np.asarray([False]),
        empty_mask=np.asarray([False]),
        nearest=nearest,
        positive_distance=0.015,
        positive_rotation=math.radians(20.0),
        positive_width=0.02,
        positive_score=0.7,
        negative_distance=0.03,
        negative_rotation=math.radians(45.0),
        negative_width=0.04,
        keep_positives=False,
    )

    assert labels.tolist() == [-1.0]
    assert reasons == ["ignore_ambiguous"]


def test_generated_evaluator_nearest_gt_diagnostics_are_per_candidate() -> None:
    generated = np.zeros((2, 10), dtype=np.float32)
    generated[:, 3] = 1.0
    generated[:, 7] = 1.0
    generated[:, 9] = 0.04
    generated[1, 0] = 0.1
    gt = generated.copy()
    gt[0, 0] = 0.001
    gt[1, 0] = 0.11
    gt_scores = np.asarray([0.8, 0.9], dtype=np.float32)

    diagnostics = _nearest_gt_diagnostics(generated, gt, gt_scores)

    assert diagnostics["distance"].shape == (2,)
    assert diagnostics["rotation_error"].shape == (2,)
    assert diagnostics["width_error"].shape == (2,)
    np.testing.assert_allclose(diagnostics["score"], gt_scores, atol=1.0e-6)
