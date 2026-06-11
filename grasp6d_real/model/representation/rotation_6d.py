from __future__ import annotations

from typing import overload

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1.0e-8
_FALLBACK_AXES = np.eye(3, dtype=np.float32)


def _normalize_np(vector: np.ndarray, *, eps: float = EPS) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    safe = np.maximum(norm, eps)
    return vector / safe, norm


def _fallback_orthogonal_np(first: np.ndarray) -> np.ndarray:
    candidates = np.broadcast_to(_FALLBACK_AXES, first.shape[:-1] + (3, 3))
    alignment = np.abs(np.sum(candidates * first[..., None, :], axis=-1))
    best_axis = np.argmin(alignment, axis=-1)
    fallback = np.take_along_axis(candidates, best_axis[..., None, None], axis=-2)[..., 0, :]
    projection = np.sum(fallback * first, axis=-1, keepdims=True) * first
    orthogonal = fallback - projection
    orthogonal, _ = _normalize_np(orthogonal)
    return orthogonal.astype(np.float32, copy=False)


def rotation_6d_to_matrix_np(rotation_6d: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    rotation_6d_array = np.asarray(rotation_6d, dtype=np.float32)
    if rotation_6d_array.shape[-1] != 6:
        raise ValueError(f"rotation_6d must have shape [..., 6], got {rotation_6d_array.shape}")

    first_raw = rotation_6d_array[..., 0:3]
    second_raw = rotation_6d_array[..., 3:6]

    first, first_norm = _normalize_np(first_raw, eps=eps)
    first = np.where(first_norm > eps, first, np.broadcast_to(_FALLBACK_AXES[0], first.shape)).astype(
        np.float32,
        copy=False,
    )

    second = second_raw - np.sum(first * second_raw, axis=-1, keepdims=True) * first
    second, second_norm = _normalize_np(second, eps=eps)
    second = np.where(second_norm > eps, second, _fallback_orthogonal_np(first)).astype(np.float32, copy=False)

    third = np.cross(first, second, axis=-1)
    third, _ = _normalize_np(third, eps=eps)
    second = np.cross(third, first, axis=-1)
    second, _ = _normalize_np(second, eps=eps)

    return np.stack([first, second, third], axis=-1).astype(np.float32, copy=False)


def matrix_to_rotation_6d_np(rotation: np.ndarray) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float32)
    if rotation_array.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {rotation_array.shape}")
    return np.concatenate([rotation_array[..., :, 0], rotation_array[..., :, 1]], axis=-1).astype(
        np.float32,
        copy=False,
    )


def project_rotation_6d_np(rotation_6d: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    return matrix_to_rotation_6d_np(rotation_6d_to_matrix_np(rotation_6d, eps=eps))


def rotation_6d_to_matrix(rotation_6d: torch.Tensor, *, eps: float = EPS) -> torch.Tensor:
    if rotation_6d.shape[-1] != 6:
        raise ValueError(f"rotation_6d must have shape [..., 6], got {tuple(rotation_6d.shape)}")

    first_raw = rotation_6d[..., 0:3]
    second_raw = rotation_6d[..., 3:6]

    first_norm = torch.linalg.norm(first_raw, dim=-1, keepdim=True)
    first = F.normalize(first_raw, dim=-1, eps=eps)
    fallback_first = torch.zeros_like(first)
    fallback_first[..., 0] = 1.0
    first = torch.where(first_norm > eps, first, fallback_first)

    second = second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first
    second_norm = torch.linalg.norm(second, dim=-1, keepdim=True)

    candidates = torch.eye(3, dtype=rotation_6d.dtype, device=rotation_6d.device)
    view_shape = (1,) * (first.ndim - 1) + (3, 3)
    candidates = candidates.view(view_shape).expand(first.shape[:-1] + (3, 3))
    alignment = torch.abs((candidates * first.unsqueeze(-2)).sum(dim=-1))
    best_axis = alignment.argmin(dim=-1)
    fallback = torch.gather(
        candidates,
        dim=-2,
        index=best_axis.unsqueeze(-1).unsqueeze(-1).expand(first.shape[:-1] + (1, 3)),
    ).squeeze(-2)
    fallback = fallback - (fallback * first).sum(dim=-1, keepdim=True) * first
    fallback = F.normalize(fallback, dim=-1, eps=eps)
    second = torch.where(second_norm > eps, F.normalize(second, dim=-1, eps=eps), fallback)

    third = F.normalize(torch.cross(first, second, dim=-1), dim=-1, eps=eps)
    second = F.normalize(torch.cross(third, first, dim=-1), dim=-1, eps=eps)
    return torch.stack([first, second, third], dim=-1)


def matrix_to_rotation_6d(rotation: torch.Tensor) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {tuple(rotation.shape)}")
    return torch.cat([rotation[..., :, 0], rotation[..., :, 1]], dim=-1)


def project_rotation_6d(rotation_6d: torch.Tensor, *, eps: float = EPS) -> torch.Tensor:
    return matrix_to_rotation_6d(rotation_6d_to_matrix(rotation_6d, eps=eps))


@overload
def rotation_6d_apply(rotation_6d: np.ndarray, points: np.ndarray, *, inverse: bool = False) -> np.ndarray: ...


@overload
def rotation_6d_apply(rotation_6d: torch.Tensor, points: torch.Tensor, *, inverse: bool = False) -> torch.Tensor: ...


def rotation_6d_apply(
    rotation_6d: np.ndarray | torch.Tensor,
    points: np.ndarray | torch.Tensor,
    *,
    inverse: bool = False,
) -> np.ndarray | torch.Tensor:
    if isinstance(rotation_6d, torch.Tensor):
        if not isinstance(points, torch.Tensor):
            raise TypeError("points must be a torch.Tensor when rotation_6d is a torch.Tensor")
        rotation = rotation_6d_to_matrix(rotation_6d)
        return torch.matmul(points, rotation if inverse else rotation.transpose(-1, -2))

    if isinstance(points, torch.Tensor):
        raise TypeError("points must be a numpy.ndarray when rotation_6d is a numpy.ndarray")
    rotation_np = rotation_6d_to_matrix_np(rotation_6d)
    return points @ (rotation_np if inverse else np.swapaxes(rotation_np, -1, -2))


__all__ = [
    "EPS",
    "matrix_to_rotation_6d",
    "matrix_to_rotation_6d_np",
    "project_rotation_6d",
    "project_rotation_6d_np",
    "rotation_6d_apply",
    "rotation_6d_to_matrix",
    "rotation_6d_to_matrix_np",
]
