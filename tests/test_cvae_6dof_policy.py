from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from grasp6d_real.common.se3 import make_transform
from grasp6d_real.model.representation import grasp_repr_to_grasp17d_np, rotation_translation_to_grasp_repr_np
from grasp6d_real.policy import CVAE6DGraspPolicy


class _DummySampler(nn.Module):
    def __init__(self, grasps: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("grasps", grasps)

    def sample(self, points: torch.Tensor, *, num_samples: int = 1) -> torch.Tensor:
        del points
        if int(num_samples) != int(self.grasps.shape[0]):
            raise ValueError(f"expected num_samples={self.grasps.shape[0]}, got {num_samples}")
        return self.grasps.clone()


@dataclass(frozen=True)
class _EvaluatorOutput:
    scores: torch.Tensor


class _DummyEvaluator(nn.Module):
    def forward(self, points: torch.Tensor, grasp: torch.Tensor) -> _EvaluatorOutput:
        del points
        translation = grasp[:, 0]
        width = grasp[:, 9]
        scores = translation - (width - 0.05).abs()
        return _EvaluatorOutput(scores=scores)


@dataclass(frozen=True)
class _RefinerOutput:
    grasps: torch.Tensor
    refined_scores: torch.Tensor


class _DummyRefiner(nn.Module):
    def forward(self, points: torch.Tensor, grasps: torch.Tensor) -> _RefinerOutput:
        del points
        refined = grasps.clone()
        refined[:, 0] = refined[:, 0] + 0.02
        refined[:, 9] = 0.05
        refined_scores = refined[:, 0] - (refined[:, 9] - 0.05).abs() + 0.1
        return _RefinerOutput(grasps=refined, refined_scores=refined_scores)


def _make_grasp(translation: tuple[float, float, float], width: float) -> np.ndarray:
    pose = rotation_translation_to_grasp_repr_np(
        np.eye(3, dtype=np.float32),
        np.asarray(translation, dtype=np.float32),
    )
    return np.concatenate([pose, np.array([width], dtype=np.float32)], axis=0)


def test_cvae_6dof_policy_predict_runs_sample_score_topk_refine_nms_and_17d_export() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.01, 0.0, 0.0), 0.02),
                _make_grasp((0.03, 0.0, 0.0), 0.06),
                _make_grasp((0.03, 0.0, 0.0), 0.06),
                _make_grasp((0.02, 0.0, 0.0), 0.04),
            ],
            axis=0,
        )
    )
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=_DummyEvaluator(),
        refiner=_DummyRefiner(),
        cfg={
            "sampler": {"num_grasps_per_object": 4},
            "inference": {
                "top_k": 3,
                "nms": {
                    "enabled": True,
                    "translation_thresh": 0.005,
                    "rotation_thresh": 1.0,
                },
            },
            "refiner": {
                "enabled": True,
                "width_range": [0.0, 0.08],
            },
            "model": {
                "gripper_depth": 0.03,
                "gripper_height": 0.02,
            },
        },
    )
    points_local = torch.randn(32, 3, dtype=torch.float32)
    T_local_to_cam = make_transform(translation=np.array([0.1, -0.2, 0.3], dtype=np.float32))

    output = policy.predict_object_grasps_full(
        points_local=points_local,
        T_local_to_cam=T_local_to_cam,
        object_id=7,
    )

    assert tuple(output.sampled_grasps_local.shape) == (4, 10)
    assert tuple(output.sampled_scores.shape) == (4,)
    assert output.refined is True

    grasp_group_array = np.asarray(output.grasp_group.grasp_group_array, dtype=np.float32)
    assert grasp_group_array.shape == (2, 17)
    np.testing.assert_allclose(grasp_group_array[:, 0], np.array([0.15, 0.14], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[:, 1], 0.05, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[:, 2], 0.02, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[:, 3], 0.03, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[:, 16], 7.0, atol=1.0e-6)
    np.testing.assert_allclose(
        grasp_group_array[:, 13:16],
        np.array(
            [
                [0.15, -0.2, 0.3],
                [0.14, -0.2, 0.3],
            ],
            dtype=np.float32,
        ),
        atol=1.0e-6,
    )

    assert output.grasps_camera.shape == (2, 10)
    assert output.grasps_local.shape == (2, 10)
    np.testing.assert_allclose(output.grasps_camera[:, 0], np.array([0.15, 0.14], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(output.grasps_local[:, 0], np.array([0.05, 0.04], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(output.scores, np.array([0.15, 0.14], dtype=np.float32), atol=1.0e-6)


def test_cvae_6dof_policy_without_evaluator_or_refiner_uses_uniform_scores() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.0, 0.0, 0.0), 0.04),
                _make_grasp((0.01, 0.0, 0.0), 0.09),
            ],
            axis=0,
        )
    )
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=None,
        refiner=None,
        cfg={
            "sampler": {"num_grasps_per_object": 2},
            "inference": {"top_k": 2, "nms": {"enabled": False}},
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
        },
    )

    result = policy.predict_object_grasps(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=3,
    )
    grasp_group_array = np.asarray(result.grasp_group_array, dtype=np.float32)

    assert grasp_group_array.shape == (2, 17)
    np.testing.assert_allclose(grasp_group_array[:, 0], 1.0, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[:, 1], np.array([0.04, 0.08], dtype=np.float32), atol=1.0e-6)


def test_cvae_6dof_policy_uses_relaxed_pre_collision_and_strict_final_collision() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.10, 0.0, 0.0), 0.04),
                _make_grasp((0.04, 0.0, 0.0), 0.04),
                _make_grasp((0.02, 0.0, 0.0), 0.04),
            ],
            axis=0,
        )
    )
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=_DummyEvaluator(),
        refiner=None,
        cfg={
            "sampler": {"num_grasps_per_object": 3},
            "inference": {
                "top_k": 2,
                "nms": {"enabled": False},
                "collision": {
                    "enabled": True,
                    "empty_thresh": 0,
                    "finger_width": 0.004,
                    "depth_base": 0.02,
                    "workspace_margin": 0.2,
                    "batch_size": 8,
                },
            },
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
            "model": {"gripper_depth": 0.03, "gripper_height": 0.02},
        },
    )
    collision_points = np.array(
        [
            [0.11, -0.022, 0.0],
            [0.04, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    output = policy.predict_object_grasps_full(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=3,
        collision_points=collision_points,
    )

    assert output.num_pre_collision_free == 3
    assert output.pre_collision_keep_mask.tolist() == [True, True, True]
    assert output.num_final_collision_free == 2
    assert output.final_collision_keep_mask.tolist() == [False, True, True]
    np.testing.assert_allclose(
        output.pre_refine_grasps_local[:, 0],
        np.array([0.10, 0.04, 0.02], dtype=np.float32),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(output.grasps_local[:, 0], np.array([0.04, 0.02], dtype=np.float32), atol=1.0e-6)


def test_cvae_6dof_policy_uses_larger_pre_refine_top_k_before_final_top_k() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.10, 0.0, 0.0), 0.04),
                _make_grasp((0.09, 0.0, 0.0), 0.04),
                _make_grasp((0.04, 0.0, 0.0), 0.04),
                _make_grasp((0.03, 0.0, 0.0), 0.04),
            ],
            axis=0,
        )
    )
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=_DummyEvaluator(),
        refiner=None,
        cfg={
            "sampler": {"num_grasps_per_object": 4},
            "inference": {
                "pre_refine_top_k": 4,
                "final_top_k": 2,
                "nms": {"enabled": False},
                "collision": {
                    "enabled": True,
                    "empty_thresh": 0,
                    "finger_width": 0.004,
                    "depth_base": 0.02,
                    "workspace_margin": 0.2,
                    "batch_size": 8,
                    "pre_filter": {"finger_width": 0.002, "depth_base": 0.01},
                    "final_filter": {"finger_width": 0.004, "depth_base": 0.02},
                },
            },
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
            "model": {"gripper_depth": 0.03, "gripper_height": 0.02},
        },
    )
    collision_points = np.array(
        [
            [0.11, -0.022, 0.0],
            [0.10, -0.022, 0.0],
            [0.04, 0.0, 0.0],
            [0.03, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    output = policy.predict_object_grasps_full(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=3,
        collision_points=collision_points,
    )

    np.testing.assert_allclose(
        output.pre_refine_grasps_local[:, 0],
        np.array([0.10, 0.09, 0.04, 0.03], dtype=np.float32),
        atol=1.0e-6,
    )
    assert output.final_collision_keep_mask.tolist() == [False, False, True, True]
    np.testing.assert_allclose(output.grasps_local[:, 0], np.array([0.04, 0.03], dtype=np.float32), atol=1.0e-6)


def test_cvae_6dof_policy_graspnet_oracle_selects_candidate_nearest_gt_without_evaluator() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.05, 0.0, 0.0), 0.04),
                _make_grasp((0.002, 0.0, 0.0), 0.04),
            ],
            axis=0,
        )
    )
    gt_grasp = _make_grasp((0.0, 0.0, 0.0), 0.04)
    oracle_grasps_17d_local = grasp_repr_to_grasp17d_np(
        gt_grasp[:9],
        width=gt_grasp[9],
        depth=0.03,
        height=0.02,
        score=0.8,
        object_id=3,
    ).reshape(1, 17)
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=None,
        refiner=None,
        cfg={
            "sampler": {"num_grasps_per_object": 2},
            "inference": {
                "top_k": 1,
                "selection_mode": "graspnet_oracle",
                "oracle": {"distance_weight": 20.0, "score_weight": 1.0},
                "nms": {"enabled": False},
            },
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
        },
    )

    output = policy.predict_object_grasps_full(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=3,
        oracle_grasps_17d_local=oracle_grasps_17d_local,
    )

    assert output.selection_mode == "graspnet_oracle"
    assert output.refined is False
    np.testing.assert_allclose(output.grasps_local[0, :3], np.array([0.002, 0.0, 0.0], dtype=np.float32), atol=1.0e-6)
    assert float(output.top_scores[0]) > float(output.sampled_scores[0])


def test_cvae_6dof_policy_completes_depth_and_height_from_nearest_gt_candidate() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.001, 0.0, 0.0), 0.055),
                _make_grasp((0.05, 0.0, 0.0), 0.07),
            ],
            axis=0,
        )
    )
    policy = CVAE6DGraspPolicy(
        sampler=_DummySampler(sampled),
        evaluator=None,
        refiner=None,
        cfg={
            "sampler": {"num_grasps_per_object": 2},
            "inference": {"top_k": 1, "nms": {"enabled": False}},
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
            "model": {"gripper_depth": 0.02, "gripper_height": 0.02},
        },
    )
    candidate_grasps_17d = np.stack(
        [
            np.array(
                [
                    0.4,
                    0.02,
                    0.019,
                    0.031,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    8.0,
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    0.1,
                    0.08,
                    0.024,
                    0.05,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.1,
                    0.0,
                    0.0,
                    8.0,
                ],
                dtype=np.float32,
            ),
        ],
        axis=0,
    )

    result = policy.predict_object_grasps(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=8,
        candidate_grasps_17d=candidate_grasps_17d,
    )
    grasp_group_array = np.asarray(result.grasp_group_array, dtype=np.float32)

    assert grasp_group_array.shape == (1, 17)
    np.testing.assert_allclose(grasp_group_array[0, 1], 0.055, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[0, 2], 0.019, atol=1.0e-6)
    np.testing.assert_allclose(grasp_group_array[0, 3], 0.031, atol=1.0e-6)
