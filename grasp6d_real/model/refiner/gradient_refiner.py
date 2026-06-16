from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from grasp6d_real.common.rotation import project_rotation_6d
from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.model.evaluator import CVAEGraspEvaluator


def _as_width_range(width_range: tuple[float, float] | list[float]) -> tuple[float, float]:
    if len(width_range) != 2:
        raise ValueError(f"width_range must contain exactly 2 values, got {width_range}")
    width_min = float(width_range[0])
    width_max = float(width_range[1])
    if width_min > width_max:
        raise ValueError(f"width_range must satisfy min <= max, got {(width_min, width_max)}")
    return width_min, width_max


@dataclass(frozen=True)
class GradientRefinerOutput:
    grasps: torch.Tensor
    initial_scores: torch.Tensor
    refined_scores: torch.Tensor
    score_history: torch.Tensor


class GradientGraspRefiner(nn.Module):
    """Refine `[t, rot6d, width]` grasps by ascending evaluator scores."""

    def __init__(
        self,
        evaluator: CVAEGraspEvaluator,
        *,
        num_steps: int = 10,
        step_size: float = 0.005,
        translation_radius: float = 0.2,
        width_range: tuple[float, float] | list[float] = (REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX),
    ) -> None:
        super().__init__()
        if int(num_steps) <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        if float(step_size) <= 0.0:
            raise ValueError(f"step_size must be positive, got {step_size}")
        if float(translation_radius) <= 0.0:
            raise ValueError(f"translation_radius must be positive, got {translation_radius}")

        self.evaluator = evaluator
        self.num_steps = int(num_steps)
        self.step_size = float(step_size)
        self.translation_radius = float(translation_radius)
        self.width_range = _as_width_range(width_range)

    def project(self, grasps: torch.Tensor) -> torch.Tensor:
        if grasps.ndim != 2 or grasps.shape[-1] != 10:
            raise ValueError(f"grasps must have shape [B, 10], got {tuple(grasps.shape)}")

        translation = grasps[:, 0:3]
        translation_norm = torch.linalg.norm(translation, dim=-1, keepdim=True)
        safe_norm = torch.where(
            translation_norm > 0.0,
            translation_norm,
            torch.ones_like(translation_norm),
        )
        clamped_scale = torch.clamp(self.translation_radius / safe_norm, max=1.0)
        translation = translation * clamped_scale

        rotation_6d = project_rotation_6d(grasps[:, 3:9])
        width_min, width_max = self.width_range
        width = torch.clamp(grasps[:, 9:10], min=width_min, max=width_max)
        projected = torch.cat([translation, rotation_6d, width], dim=-1)
        return torch.nan_to_num(projected)

    def _normalize_inputs(self, points: torch.Tensor, grasps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            squeeze_batch = True
        if grasps.ndim == 1:
            grasps = grasps.unsqueeze(0)
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"points must have shape [B, N, 3] or [N, 3], got {tuple(points.shape)}")
        if grasps.ndim != 2 or grasps.shape[-1] != 10:
            raise ValueError(f"grasps must have shape [B, 10] or [10], got {tuple(grasps.shape)}")
        if points.shape[0] != grasps.shape[0]:
            raise ValueError("points and grasps batch size must match")
        return points, grasps, squeeze_batch

    def refine(self, points: torch.Tensor, grasps: torch.Tensor) -> GradientRefinerOutput:
        points, grasps, squeeze_batch = self._normalize_inputs(points, grasps)

        training_state = self.evaluator.training
        self.evaluator.eval()
        requires_grad_flags = [parameter.requires_grad for parameter in self.evaluator.parameters()]
        for parameter in self.evaluator.parameters():
            parameter.requires_grad_(False)

        try:
            with torch.no_grad():
                initial_scores = self.evaluator(points, grasps).scores
                if initial_scores.ndim == 0:
                    initial_scores = initial_scores.unsqueeze(0)

            refined = self.project(grasps.detach()).clone()
            score_history: list[torch.Tensor] = [initial_scores.detach()]

            for _ in range(self.num_steps):
                refined = refined.detach().requires_grad_(True)
                scores = self.evaluator(points, refined).scores
                if scores.ndim == 0:
                    scores = scores.unsqueeze(0)
                objective = scores.sum()
                gradient = torch.autograd.grad(objective, refined, only_inputs=True)[0]
                candidate = refined + self.step_size * gradient
                refined = self.project(candidate)

                with torch.no_grad():
                    step_scores = self.evaluator(points, refined).scores
                    if step_scores.ndim == 0:
                        step_scores = step_scores.unsqueeze(0)
                    score_history.append(step_scores.detach())

            refined = refined.detach()
            with torch.no_grad():
                refined_scores = self.evaluator(points, refined).scores
                if refined_scores.ndim == 0:
                    refined_scores = refined_scores.unsqueeze(0)
        finally:
            for parameter, requires_grad in zip(self.evaluator.parameters(), requires_grad_flags):
                parameter.requires_grad_(requires_grad)
            self.evaluator.train(training_state)

        history_tensor = torch.stack(score_history, dim=0)
        if squeeze_batch:
            return GradientRefinerOutput(
                grasps=refined.squeeze(0),
                initial_scores=initial_scores.squeeze(0),
                refined_scores=refined_scores.squeeze(0),
                score_history=history_tensor[:, 0],
            )
        return GradientRefinerOutput(
            grasps=refined,
            initial_scores=initial_scores,
            refined_scores=refined_scores,
            score_history=history_tensor,
        )

    def forward(self, points: torch.Tensor, grasps: torch.Tensor) -> GradientRefinerOutput:
        return self.refine(points, grasps)


__all__ = ["GradientGraspRefiner", "GradientRefinerOutput"]
