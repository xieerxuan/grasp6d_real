from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

from grasp6d_real.model.representation.rotation_6d import matrix_to_rotation_6d, rotation_6d_to_matrix

Sample = dict[str, Any]


def _clone_sample(sample: Sample) -> Sample:
    cloned: Sample = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            cloned[key] = value.clone()
        else:
            cloned[key] = value
    return cloned


def _rotate_grasps(grasps: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    if grasps.shape[-1] < 9:
        raise ValueError(f"grasps must have shape [..., D>=9], got {tuple(grasps.shape)}")
    output = grasps.clone()
    output[..., 0:3] = torch.matmul(grasps[..., 0:3], rotation.T)
    grasp_rotation = rotation_6d_to_matrix(grasps[..., 3:9])
    rotated_grasp = torch.matmul(rotation, grasp_rotation)
    output[..., 3:9] = matrix_to_rotation_6d(rotated_grasp)
    return output


def _yaw_rotation_matrix(angle: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)
    return torch.tensor(
        [
            [cos_theta, -sin_theta, 0.0],
            [sin_theta, cos_theta, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=dtype,
        device=device,
    )


class Compose:
    def __init__(self, transforms: Sequence[Callable[[Sample], Sample]]) -> None:
        self.transforms = list(transforms)

    def __call__(self, sample: Sample) -> Sample:
        output = sample
        for transform in self.transforms:
            output = transform(output)
        return output


class RandomYawRotation:
    def __init__(
        self,
        *,
        min_angle: float = -math.pi,
        max_angle: float = math.pi,
        p: float = 0.5,
    ) -> None:
        if max_angle < min_angle:
            raise ValueError("max_angle must be greater than or equal to min_angle")
        self.min_angle = float(min_angle)
        self.max_angle = float(max_angle)
        self.p = float(p)

    def __call__(self, sample: Sample) -> Sample:
        if self.p <= 0.0 or torch.rand(()) > self.p:
            return sample
        output = _clone_sample(sample)
        points = output.get("points")
        if not torch.is_tensor(points):
            raise KeyError("sample must contain tensor field 'points'")

        angle = float(torch.empty((), device=points.device).uniform_(self.min_angle, self.max_angle).item())
        rotation = _yaw_rotation_matrix(angle, device=points.device, dtype=points.dtype)
        output["points"] = torch.matmul(points, rotation.T)

        for key in ("grasp", "grasps", "all_grasps", "positive_grasp"):
            value = output.get(key)
            if torch.is_tensor(value):
                output[key] = _rotate_grasps(value, rotation)
        return output


class PointJitter:
    def __init__(
        self,
        *,
        std: float = 0.002,
        clip: float = 0.01,
        p: float = 0.5,
    ) -> None:
        if std < 0.0:
            raise ValueError("std must be non-negative")
        if clip < 0.0:
            raise ValueError("clip must be non-negative")
        self.std = float(std)
        self.clip = float(clip)
        self.p = float(p)

    def __call__(self, sample: Sample) -> Sample:
        if self.std == 0.0 or self.p <= 0.0 or torch.rand(()) > self.p:
            return sample
        output = _clone_sample(sample)
        points = output.get("points")
        if not torch.is_tensor(points):
            raise KeyError("sample must contain tensor field 'points'")
        noise = torch.randn_like(points) * self.std
        if self.clip > 0.0:
            noise = noise.clamp(min=-self.clip, max=self.clip)
        output["points"] = points + noise
        return output


class PointDropout:
    def __init__(
        self,
        *,
        max_dropout_ratio: float = 0.3,
        p: float = 0.5,
    ) -> None:
        if not 0.0 <= max_dropout_ratio < 1.0:
            raise ValueError("max_dropout_ratio must be in [0, 1)")
        self.max_dropout_ratio = float(max_dropout_ratio)
        self.p = float(p)

    def __call__(self, sample: Sample) -> Sample:
        if self.max_dropout_ratio == 0.0 or self.p <= 0.0 or torch.rand(()) > self.p:
            return sample
        output = _clone_sample(sample)
        points = output.get("points")
        if not torch.is_tensor(points):
            raise KeyError("sample must contain tensor field 'points'")
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError(f"points must have shape [N, 3], got {tuple(points.shape)}")
        dropout_ratio = float(torch.empty((), device=points.device).uniform_(0.0, self.max_dropout_ratio).item())
        keep_mask = torch.rand(points.shape[0], device=points.device) > dropout_ratio
        if bool(keep_mask.all()):
            return output
        if not bool(keep_mask.any()):
            keep_mask[0] = True
        dropped = points.clone()
        first_valid = int(torch.nonzero(keep_mask, as_tuple=False)[0].item())
        dropped[~keep_mask] = dropped[first_valid]
        output["points"] = dropped
        return output


__all__ = [
    "Compose",
    "PointDropout",
    "PointJitter",
    "RandomYawRotation",
]
