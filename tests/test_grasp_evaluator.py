from __future__ import annotations

import torch

from grasp6d_real.model.encoder import PointNetEncoder
from grasp6d_real.model.evaluator import CVAEGraspEvaluator, EvaluatorLoss
from grasp6d_real.model.representation.grasp_repr import rotation_translation_to_grasp_repr_np
from grasp6d_real.model.representation.grasp_repr import DEFAULT_GRIPPER_PALM_WIDTH


def _make_encoder() -> PointNetEncoder:
    return PointNetEncoder(
        input_dim=4,
        hidden_dims=(16, 16, 32, 32),
        global_feature_dim=64,
        use_batch_norm=False,
        enable_input_transform=False,
        enable_feature_transform=False,
    )


def test_grasp_evaluator_forward_uses_pose_width_geometry() -> None:
    evaluator = CVAEGraspEvaluator(
        encoder=_make_encoder(),
        hidden_dims=(32, 16),
        dropout=0.0,
        gripper_depth=0.03,
        gripper_height=0.02,
        gripper_num_points=32,
    )
    points = torch.randn(3, 128, 3, dtype=torch.float32)
    pose = torch.from_numpy(
        rotation_translation_to_grasp_repr_np(
            torch.eye(3, dtype=torch.float32).numpy(),
            torch.zeros(3, dtype=torch.float32).numpy(),
        )
    )
    grasp = torch.cat(
        [
            pose.unsqueeze(0).repeat(3, 1),
            torch.tensor([[0.04], [0.06], [0.08]], dtype=torch.float32),
        ],
        dim=1,
    )

    output = evaluator(points, grasp)

    assert tuple(output.logits.shape) == (3,)
    assert tuple(output.scores.shape) == (3,)
    assert tuple(output.gripper_points.shape) == (3, 32, 3)
    assert tuple(output.combined_points.shape) == (3, 160, 4)
    assert tuple(output.object_feature.shape) == (3, 64)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.scores).all()
    assert torch.all((output.scores >= 0.0) & (output.scores <= 1.0))
    assert torch.allclose(output.combined_points[:, :128, 3], torch.zeros(3, 128))
    assert torch.allclose(output.combined_points[:, 128:, 3], torch.ones(3, 32))
    assert torch.allclose(
        output.gripper_points[0, :, 1].amax() - output.gripper_points[0, :, 1].amin(),
        torch.tensor(DEFAULT_GRIPPER_PALM_WIDTH),
        atol=1.0e-5,
    )


def test_grasp_evaluator_supports_single_sample_inputs() -> None:
    evaluator = CVAEGraspEvaluator(
        encoder=_make_encoder(),
        hidden_dims=(32, 16),
        dropout=0.0,
    )
    points = torch.randn(64, 3, dtype=torch.float32)
    grasp = torch.randn(10, dtype=torch.float32)
    grasp[9] = 0.07

    output = evaluator(points, grasp)

    assert output.logits.ndim == 0
    assert output.scores.ndim == 0
    assert tuple(output.gripper_points.shape) == (256, 3)
    assert tuple(output.combined_points.shape) == (320, 4)
    assert tuple(output.object_feature.shape) == (64,)


def test_evaluator_loss_matches_logits_and_labels_shape() -> None:
    criterion = EvaluatorLoss(pos_weight=2.0)
    logits = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float32)
    labels = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

    output = criterion(logits, labels)

    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)
    assert torch.allclose(output.loss, output.bce_loss)
