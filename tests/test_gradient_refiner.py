from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from grasp6d_real.common.rotation import rotation_6d_to_matrix
from grasp6d_real.model.refiner import GradientGraspRefiner


@dataclass(frozen=True)
class _EvaluatorOutput:
    scores: torch.Tensor


class _DummyEvaluator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, points: torch.Tensor, grasp: torch.Tensor) -> _EvaluatorOutput:
        del points
        translation = grasp[..., 0:3]
        rotation = grasp[..., 3:9]
        width = grasp[..., 9]
        score = (
            -translation.square().sum(dim=-1)
            - (rotation - torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=grasp.dtype, device=grasp.device))
            .square()
            .sum(dim=-1)
            - (width - 0.04).square()
            + self.bias
        )
        return _EvaluatorOutput(scores=score)


def test_gradient_refiner_improves_scores_and_respects_projection() -> None:
    evaluator = _DummyEvaluator()
    refiner = GradientGraspRefiner(
        evaluator,
        num_steps=25,
        step_size=0.1,
        translation_radius=0.2,
        width_range=(0.0, 0.08),
    )
    points = torch.zeros(2, 32, 3, dtype=torch.float32)
    grasps = torch.tensor(
        [
            [0.3, -0.1, 0.25, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20],
            [0.0, 0.0, 0.0, -5.0, 2.0, 1.0, 4.0, 0.0, 0.0, -0.10],
        ],
        dtype=torch.float32,
    )

    output = refiner(points, grasps)

    assert tuple(output.grasps.shape) == (2, 10)
    assert tuple(output.score_history.shape) == (26, 2)
    assert torch.all(output.refined_scores >= output.initial_scores)
    assert torch.isfinite(output.grasps).all()
    assert torch.isfinite(output.score_history).all()
    assert torch.all(torch.linalg.norm(output.grasps[:, 0:3], dim=-1) <= 0.200001)
    assert torch.all((output.grasps[:, 9] >= 0.0) & (output.grasps[:, 9] <= 0.08))

    rotation = rotation_6d_to_matrix(output.grasps[:, 3:9])
    identity = torch.eye(3, dtype=torch.float32).expand_as(rotation)
    assert torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1.0e-5)
    assert torch.allclose(torch.linalg.det(rotation), torch.ones(2, dtype=torch.float32), atol=1.0e-5)


def test_gradient_refiner_supports_single_sample_and_restores_evaluator_flags() -> None:
    evaluator = _DummyEvaluator()
    evaluator.train(True)
    refiner = GradientGraspRefiner(
        evaluator,
        num_steps=5,
        step_size=0.05,
        translation_radius=0.2,
    )
    points = torch.zeros(16, 3, dtype=torch.float32)
    grasp = torch.tensor([0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.07], dtype=torch.float32)
    parameter_requires_grad_before = [parameter.requires_grad for parameter in evaluator.parameters()]

    output = refiner(points, grasp)

    assert tuple(output.grasps.shape) == (10,)
    assert output.initial_scores.ndim == 0
    assert output.refined_scores.ndim == 0
    assert tuple(output.score_history.shape) == (6,)
    assert evaluator.training is True
    assert [parameter.requires_grad for parameter in evaluator.parameters()] == parameter_requires_grad_before
