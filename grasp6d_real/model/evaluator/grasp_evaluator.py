from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from grasp6d_real.model.encoder import PointNetEncoder
from grasp6d_real.model.representation.grasp_repr import (
    DEFAULT_GRIPPER_HEIGHT,
    DEFAULT_GRIPPER_NUM_POINTS,
    grasp_repr_with_width_to_control_points,
    grasp_repr_with_width_to_gripper_points,
)


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in hidden_dims)
    if len(dims) == 0:
        raise ValueError("hidden_dims must contain at least one layer size")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"hidden_dims must be positive, got {dims}")
    return dims


def _build_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int, *, dropout: float) -> nn.Sequential:
    dims = (int(input_dim), *_validate_hidden_dims(hidden_dims), int(output_dim))
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(nn.ReLU(inplace=True))
        if float(dropout) > 0.0:
            layers.append(nn.Dropout(p=float(dropout)))
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class CVAEGraspEvaluatorOutput:
    logits: torch.Tensor
    scores: torch.Tensor
    gripper_points: torch.Tensor
    combined_points: torch.Tensor
    object_feature: torch.Tensor


class CVAEGraspEvaluator(nn.Module):
    """Binary evaluator over object points plus grasp-conditioned gripper geometry."""

    def __init__(
        self,
        *,
        encoder: PointNetEncoder,
        hidden_dims: Sequence[int] = (256, 256, 128),
        dropout: float = 0.1,
        grasp_dim: int = 10,
        gripper_depth: float = 0.02,
        gripper_height: float = DEFAULT_GRIPPER_HEIGHT,
        gripper_num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
    ) -> None:
        super().__init__()
        if int(grasp_dim) != 10:
            raise ValueError(f"grasp_dim must be 10 for [t, rot6d, width], got {grasp_dim}")
        if int(encoder.input_dim) != 4:
            raise ValueError(
                "encoder.input_dim must be 4 for [x, y, z, is_gripper] combined points, "
                f"got {encoder.input_dim}"
            )
        if float(dropout) < 0.0 or float(dropout) >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if float(gripper_depth) <= 0.0:
            raise ValueError(f"gripper_depth must be positive, got {gripper_depth}")
        if float(gripper_height) <= 0.0:
            raise ValueError(f"gripper_height must be positive, got {gripper_height}")
        if int(gripper_num_points) < 11:
            raise ValueError(f"gripper_num_points must be at least 11, got {gripper_num_points}")

        self.encoder = encoder
        self.feature_dim = int(encoder.output_dim)
        self.grasp_dim = int(grasp_dim)
        self.hidden_dims = _validate_hidden_dims(hidden_dims)
        self.dropout = float(dropout)
        self.gripper_depth = float(gripper_depth)
        self.gripper_height = float(gripper_height)
        self.gripper_num_points = int(gripper_num_points)
        self.head = _build_mlp(self.feature_dim, self.hidden_dims, 1, dropout=self.dropout)

    def _validate_inputs(
        self,
        points: torch.Tensor,
        grasp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            squeeze_batch = True
        if grasp.ndim == 1:
            grasp = grasp.unsqueeze(0)

        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"points must have shape [B, N, 3] or [N, 3], got {tuple(points.shape)}")
        if grasp.ndim != 2 or grasp.shape[-1] != self.grasp_dim:
            raise ValueError(
                f"grasp must have shape [B, {self.grasp_dim}] or [{self.grasp_dim}], got {tuple(grasp.shape)}"
            )
        if points.shape[0] != grasp.shape[0]:
            raise ValueError("points and grasp batch size must match")
        return points, grasp, squeeze_batch

    def _build_combined_points(self, points: torch.Tensor, grasp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gripper_num_points == 11:
            gripper_points = grasp_repr_with_width_to_control_points(
                grasp,
                depth=self.gripper_depth,
                height=self.gripper_height,
            )
        else:
            gripper_points = grasp_repr_with_width_to_gripper_points(
                grasp,
                depth=self.gripper_depth,
                height=self.gripper_height,
                num_points=self.gripper_num_points,
            )
        object_indicator = torch.zeros(
            points.shape[0],
            points.shape[1],
            1,
            dtype=points.dtype,
            device=points.device,
        )
        gripper_indicator = torch.ones(
            gripper_points.shape[0],
            gripper_points.shape[1],
            1,
            dtype=gripper_points.dtype,
            device=gripper_points.device,
        )
        object_points = torch.cat([points, object_indicator], dim=-1)
        gripper_points_with_label = torch.cat([gripper_points, gripper_indicator], dim=-1)
        combined_points = torch.cat([object_points, gripper_points_with_label], dim=1)
        return combined_points, gripper_points

    def forward(self, points: torch.Tensor, grasp: torch.Tensor) -> CVAEGraspEvaluatorOutput:
        points, grasp, squeeze_batch = self._validate_inputs(points, grasp)
        combined_points, gripper_points = self._build_combined_points(points, grasp)
        object_feature = self.encoder(combined_points)
        if object_feature.ndim == 1:
            object_feature = object_feature.unsqueeze(0)
        logits = self.head(object_feature).squeeze(-1)
        scores = torch.sigmoid(logits)

        if squeeze_batch:
            return CVAEGraspEvaluatorOutput(
                logits=logits.squeeze(0),
                scores=scores.squeeze(0),
                gripper_points=gripper_points.squeeze(0),
                combined_points=combined_points.squeeze(0),
                object_feature=object_feature.squeeze(0),
            )
        return CVAEGraspEvaluatorOutput(
            logits=logits,
            scores=scores,
            gripper_points=gripper_points,
            combined_points=combined_points,
            object_feature=object_feature,
        )


__all__ = ["CVAEGraspEvaluator", "CVAEGraspEvaluatorOutput"]
