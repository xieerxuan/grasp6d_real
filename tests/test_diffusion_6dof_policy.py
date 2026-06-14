from __future__ import annotations

import numpy as np
import torch
from torch import nn

from grasp6d_real.model.representation import rotation_translation_to_grasp_repr_np
from grasp6d_real.policy import Diffusion6DGraspPolicy


class _DummyDiffusionSampler(nn.Module):
    def __init__(self, grasps: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("grasps", grasps)
        self.calls: list[dict[str, object]] = []

    def sample(
        self,
        points: torch.Tensor,
        *,
        num_samples: int = 1,
        method: str = "ddpm",
        num_inference_steps: int | None = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        del points
        self.calls.append(
            {
                "num_samples": int(num_samples),
                "method": method,
                "num_inference_steps": num_inference_steps,
                "eta": float(eta),
            }
        )
        if int(num_samples) != int(self.grasps.shape[0]):
            raise ValueError(f"expected num_samples={self.grasps.shape[0]}, got {num_samples}")
        return self.grasps.clone()


def _make_grasp(translation: tuple[float, float, float], width: float) -> np.ndarray:
    pose = rotation_translation_to_grasp_repr_np(
        np.eye(3, dtype=np.float32),
        np.asarray(translation, dtype=np.float32),
    )
    return np.concatenate([pose, np.array([width], dtype=np.float32)], axis=0)


def test_diffusion_6dof_policy_uses_common_relaxed_pre_and_strict_final_collision_chain() -> None:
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
    sampler = _DummyDiffusionSampler(sampled)
    policy = Diffusion6DGraspPolicy(
        sampler=sampler,
        evaluator=None,
        refiner=None,
        cfg={
            "sampler": {
                "num_grasps_per_object": 3,
                "sampling_method": "ddim",
                "num_inference_steps": 8,
                "eta": 0.2,
            },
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

    assert sampler.calls == [
        {
            "num_samples": 3,
            "method": "ddim",
            "num_inference_steps": 8,
            "eta": 0.2,
        }
    ]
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


def test_diffusion_6dof_policy_can_filter_translations_to_object_workspace_before_scoring() -> None:
    sampled = torch.from_numpy(
        np.stack(
            [
                _make_grasp((0.02, 0.0, 0.0), 0.04),
                _make_grasp((1.00, 0.0, 0.0), 0.04),
                _make_grasp((-1.00, 0.0, 0.0), 0.04),
            ],
            axis=0,
        )
    )
    policy = Diffusion6DGraspPolicy(
        sampler=_DummyDiffusionSampler(sampled),
        evaluator=None,
        refiner=None,
        cfg={
            "sampler": {
                "num_grasps_per_object": 3,
                "sampling_method": "ddim",
                "num_inference_steps": 8,
            },
            "inference": {
                "top_k": 3,
                "selection_mode": "uniform",
                "nms": {"enabled": False},
                "translation_filter": {"enabled": True, "margin": 0.05},
            },
            "refiner": {"enabled": False, "width_range": [0.0, 0.08]},
        },
    )

    output = policy.predict_object_grasps_full(
        points_local=torch.zeros(16, 3, dtype=torch.float32),
        T_local_to_cam=np.eye(4, dtype=np.float32),
        object_id=3,
    )

    assert output.sampled_grasps_local.shape == (1, 10)
    np.testing.assert_allclose(output.sampled_grasps_local[:, 0], np.array([0.02], dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(output.grasps_local[:, 0], np.array([0.02], dtype=np.float32), atol=1.0e-6)
