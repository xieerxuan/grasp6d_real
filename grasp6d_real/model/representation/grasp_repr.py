from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
import torch

from grasp6d_real.common.rotation import (
    matrix_to_rotation_6d,
    matrix_to_rotation_6d_np,
    rotation_6d_to_matrix,
    rotation_6d_to_matrix_np,
)

DEFAULT_GRIPPER_HEIGHT = 0.02
DEFAULT_GRIPPER_FINGER_WIDTH = 0.004
DEFAULT_GRIPPER_DEPTH_BASE = 0.02
DEFAULT_GRIPPER_TAIL_LENGTH = 0.04
DEFAULT_GRIPPER_PALM_WIDTH = 0.08
DEFAULT_GRIPPER_NUM_POINTS = 256


@dataclass(frozen=True)
class ParallelJawGripperConfig:
    height: float = DEFAULT_GRIPPER_HEIGHT
    finger_width: float = DEFAULT_GRIPPER_FINGER_WIDTH
    depth_base: float = DEFAULT_GRIPPER_DEPTH_BASE
    tail_length: float = DEFAULT_GRIPPER_TAIL_LENGTH
    palm_width: float = DEFAULT_GRIPPER_PALM_WIDTH


def _as_gripper_config(config: ParallelJawGripperConfig | None) -> ParallelJawGripperConfig:
    return config if config is not None else ParallelJawGripperConfig()


def _validate_grasp_repr_shape(shape: tuple[int, ...]) -> None:
    if shape[-1] != 9:
        raise ValueError(f"grasp representation must have shape [..., 9], got {shape}")


def _validate_grasp_repr_with_width_shape(shape: tuple[int, ...]) -> None:
    if shape[-1] != 10:
        raise ValueError(f"grasp representation with width must have shape [..., 10], got {shape}")


def _validate_grasp_17d_shape(shape: tuple[int, ...]) -> None:
    if shape[-1] != 17:
        raise ValueError(f"grasp 17d representation must have shape [..., 17], got {shape}")


def _validate_control_points_shape(shape: tuple[int, ...]) -> None:
    if len(shape) < 2 or shape[-1] != 3:
        raise ValueError(f"control points must have shape [..., K, 3], got {shape}")


def _validate_gripper_num_points(num_points: int) -> int:
    value = int(num_points)
    if value < 11:
        raise ValueError(f"num_points must be at least 11 for gripper point cloud sampling, got {num_points}")
    return value


def _broadcast_numpy_param(
    value: float | np.ndarray,
    *,
    target_shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    try:
        return np.broadcast_to(array, target_shape).astype(np.float32, copy=False)
    except ValueError as exc:
        raise ValueError(f"{name} cannot broadcast to target shape {target_shape}: got {array.shape}") from exc


def _canonical_control_points_np(
    *,
    width: np.ndarray,
    depth: np.ndarray,
    height: np.ndarray,
    config: ParallelJawGripperConfig,
) -> np.ndarray:
    dtype = np.float32
    finger_width = np.asarray(config.finger_width, dtype=dtype)
    depth_base = np.asarray(config.depth_base, dtype=dtype)
    tail_length = np.asarray(config.tail_length, dtype=dtype)
    palm_width = np.asarray(config.palm_width, dtype=dtype)
    width = np.asarray(width, dtype=dtype)
    depth = np.asarray(depth, dtype=dtype)
    height = np.asarray(height, dtype=dtype)

    zeros = np.zeros_like(width, dtype=dtype)
    half_width = width * 0.5
    half_height = height * 0.5

    palm_back_x = -(depth_base + finger_width)
    tail_back_x = -(tail_length + depth_base + finger_width)
    tip_x = depth

    def _point(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack([x, y, z], axis=-1)

    points = [
        _point(zeros, zeros, zeros),
        _point(palm_back_x + zeros, -half_width, zeros),
        _point(palm_back_x + zeros, half_width, zeros),
        _point(tip_x, -half_width, zeros),
        _point(tip_x, half_width, zeros),
        _point(tip_x, zeros, zeros),
        _point(tail_back_x + zeros, zeros, zeros),
        _point(tip_x, -half_width, half_height),
        _point(tip_x, -half_width, -half_height),
        _point(tip_x, half_width, half_height),
        _point(tip_x, half_width, -half_height),
    ]
    return np.stack(points, axis=-2).astype(np.float32, copy=False)


def _canonical_control_points_torch(
    *,
    width: torch.Tensor,
    depth: torch.Tensor,
    height: torch.Tensor,
    config: ParallelJawGripperConfig,
) -> torch.Tensor:
    dtype = width.dtype
    device = width.device
    finger_width = torch.as_tensor(float(config.finger_width), dtype=dtype, device=device)
    depth_base = torch.as_tensor(float(config.depth_base), dtype=dtype, device=device)
    tail_length = torch.as_tensor(float(config.tail_length), dtype=dtype, device=device)

    zeros = torch.zeros_like(width)
    half_width = width * 0.5
    half_height = height * 0.5

    palm_back_x = -(depth_base + finger_width)
    tail_back_x = -(tail_length + depth_base + finger_width)
    tip_x = depth

    points = [
        torch.stack([zeros, zeros, zeros], dim=-1),
        torch.stack([palm_back_x + zeros, -half_width, zeros], dim=-1),
        torch.stack([palm_back_x + zeros, half_width, zeros], dim=-1),
        torch.stack([tip_x, -half_width, zeros], dim=-1),
        torch.stack([tip_x, half_width, zeros], dim=-1),
        torch.stack([tip_x, zeros, zeros], dim=-1),
        torch.stack([tail_back_x + zeros, zeros, zeros], dim=-1),
        torch.stack([tip_x, -half_width, half_height], dim=-1),
        torch.stack([tip_x, -half_width, -half_height], dim=-1),
        torch.stack([tip_x, half_width, half_height], dim=-1),
        torch.stack([tip_x, half_width, -half_height], dim=-1),
    ]
    return torch.stack(points, dim=-2)


def _canonical_gripper_points_np(
    *,
    width: np.ndarray,
    depth: np.ndarray,
    height: np.ndarray,
    config: ParallelJawGripperConfig,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> np.ndarray:
    """Sample a dense, deterministic parallel-jaw gripper point cloud.

    The points approximate the two fingers, palm, and tail with line samples.
    This is intentionally denser than the 11 control points used by pose losses.
    """

    num_points = _validate_gripper_num_points(num_points)
    dtype = np.float32
    finger_width = np.asarray(config.finger_width, dtype=dtype)
    depth_base = np.asarray(config.depth_base, dtype=dtype)
    tail_length = np.asarray(config.tail_length, dtype=dtype)
    palm_width = np.asarray(config.palm_width, dtype=dtype)
    width = np.asarray(width, dtype=dtype)
    depth = np.asarray(depth, dtype=dtype)
    height = np.asarray(height, dtype=dtype)

    zeros = np.zeros_like(width, dtype=dtype)
    half_width = width * 0.5
    half_height = height * 0.5
    half_finger_width = finger_width * 0.5
    half_palm_width = palm_width * 0.5
    palm_back_x = -(depth_base + finger_width)
    palm_front_x = -depth_base
    tail_back_x = -(tail_length + depth_base + finger_width)
    finger_x = np.linspace(0.0, 1.0, num=max(num_points // 8, 4), dtype=dtype)
    palm_x = np.linspace(0.0, 1.0, num=max(num_points // 16, 4), dtype=dtype)
    palm_y = np.linspace(0.0, 1.0, num=max(num_points // 16, 4), dtype=dtype)
    tail_x = np.linspace(0.0, 1.0, num=max(num_points // 16, 4), dtype=dtype)

    points: list[np.ndarray] = []

    def _point(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack([x, y, z], axis=-1)

    def _append_point(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        points.append(_point(x, y, z))

    def _lerp(start: np.ndarray, end: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        return start + (end - start) * alpha

    for side in (-1.0, 1.0):
        center_y = side * half_width
        inner_y = side * (half_width - half_finger_width)
        outer_y = side * (half_width + half_finger_width)
        finger_y_values = (inner_y, outer_y, center_y)
        for x_alpha in finger_x:
            x = _lerp(palm_back_x, depth, np.asarray(x_alpha, dtype=dtype))
            for y in finger_y_values:
                _append_point(x + zeros, y, half_height)
                _append_point(x + zeros, y, -half_height)
            _append_point(x + zeros, inner_y, zeros)
            _append_point(x + zeros, outer_y, zeros)

    for x_alpha in palm_x:
        x = _lerp(palm_back_x, palm_front_x, np.asarray(x_alpha, dtype=dtype))
        for y_alpha in palm_y:
            y = _lerp(-half_palm_width, half_palm_width, np.asarray(y_alpha, dtype=dtype))
            _append_point(x + zeros, y, half_height)
            _append_point(x + zeros, y, -half_height)
        _append_point(x + zeros, -half_palm_width, zeros)
        _append_point(x + zeros, half_palm_width, zeros)

    for x_alpha in tail_x:
        x = _lerp(tail_back_x, palm_back_x, np.asarray(x_alpha, dtype=dtype))
        _append_point(x + zeros, zeros, zeros)
        _append_point(x + zeros, zeros, half_height)
        _append_point(x + zeros, zeros, -half_height)

    stacked = np.stack(points, axis=-2).astype(dtype, copy=False)
    indices = np.linspace(0, stacked.shape[-2] - 1, num=num_points, dtype=np.float32)
    indices = np.rint(indices).astype(np.int64)
    return np.take(stacked, indices, axis=-2).astype(dtype, copy=False)


def _canonical_gripper_points_torch(
    *,
    width: torch.Tensor,
    depth: torch.Tensor,
    height: torch.Tensor,
    config: ParallelJawGripperConfig,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> torch.Tensor:
    """Torch equivalent of :func:`_canonical_gripper_points_np`."""

    num_points = _validate_gripper_num_points(num_points)
    dtype = width.dtype
    device = width.device
    finger_width = torch.as_tensor(float(config.finger_width), dtype=dtype, device=device)
    depth_base = torch.as_tensor(float(config.depth_base), dtype=dtype, device=device)
    tail_length = torch.as_tensor(float(config.tail_length), dtype=dtype, device=device)
    palm_width = torch.as_tensor(float(config.palm_width), dtype=dtype, device=device)

    zeros = torch.zeros_like(width)
    half_width = width * 0.5
    half_height = height * 0.5
    half_finger_width = finger_width * 0.5
    half_palm_width = palm_width * 0.5
    palm_back_x = -(depth_base + finger_width)
    palm_front_x = -depth_base
    tail_back_x = -(tail_length + depth_base + finger_width)
    finger_x = torch.linspace(0.0, 1.0, steps=max(num_points // 8, 4), dtype=dtype, device=device)
    palm_x = torch.linspace(0.0, 1.0, steps=max(num_points // 16, 4), dtype=dtype, device=device)
    palm_y = torch.linspace(0.0, 1.0, steps=max(num_points // 16, 4), dtype=dtype, device=device)
    tail_x = torch.linspace(0.0, 1.0, steps=max(num_points // 16, 4), dtype=dtype, device=device)

    points: list[torch.Tensor] = []

    def _append_point(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
        x, y, z = torch.broadcast_tensors(x, y, z)
        points.append(torch.stack([x, y, z], dim=-1))

    def _lerp(start: torch.Tensor, end: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        return start + (end - start) * alpha

    for side in (-1.0, 1.0):
        center_y = half_width * side
        inner_y = half_width * side - half_finger_width * side
        outer_y = half_width * side + half_finger_width * side
        finger_y_values = (inner_y, outer_y, center_y)
        for x_alpha in finger_x:
            x = _lerp(palm_back_x, depth, x_alpha)
            for y in finger_y_values:
                _append_point(x + zeros, y, half_height)
                _append_point(x + zeros, y, -half_height)
            _append_point(x + zeros, inner_y, zeros)
            _append_point(x + zeros, outer_y, zeros)

    for x_alpha in palm_x:
        x = _lerp(palm_back_x, palm_front_x, x_alpha)
        for y_alpha in palm_y:
            y = _lerp(-half_palm_width, half_palm_width, y_alpha)
            _append_point(x + zeros, y, half_height)
            _append_point(x + zeros, y, -half_height)
        _append_point(x + zeros, -half_palm_width, zeros)
        _append_point(x + zeros, half_palm_width, zeros)

    for x_alpha in tail_x:
        x = _lerp(tail_back_x, palm_back_x, x_alpha)
        _append_point(x + zeros, zeros, zeros)
        _append_point(x + zeros, zeros, half_height)
        _append_point(x + zeros, zeros, -half_height)

    stacked = torch.stack(points, dim=-2)
    indices = torch.linspace(0, stacked.shape[-2] - 1, steps=num_points, dtype=torch.float32, device=device)
    indices = torch.round(indices).to(dtype=torch.long)
    return stacked.index_select(dim=-2, index=indices)


def grasp_repr_to_rotation_translation_np(grasp_repr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grasp_array = np.asarray(grasp_repr, dtype=np.float32)
    _validate_grasp_repr_shape(grasp_array.shape)
    translation = grasp_array[..., 0:3]
    rotation = rotation_6d_to_matrix_np(grasp_array[..., 3:9])
    return rotation, translation


def grasp_repr_to_rotation_translation(grasp_repr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_grasp_repr_shape(tuple(grasp_repr.shape))
    translation = grasp_repr[..., 0:3]
    rotation = rotation_6d_to_matrix(grasp_repr[..., 3:9])
    return rotation, translation


def rotation_translation_to_grasp_repr_np(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float32)
    translation_array = np.asarray(translation, dtype=np.float32)
    if rotation_array.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {rotation_array.shape}")
    if translation_array.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {translation_array.shape}")
    return np.concatenate([translation_array, matrix_to_rotation_6d_np(rotation_array)], axis=-1).astype(
        np.float32,
        copy=False,
    )


def rotation_translation_to_grasp_repr(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {tuple(rotation.shape)}")
    if translation.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {tuple(translation.shape)}")
    return torch.cat([translation, matrix_to_rotation_6d(rotation)], dim=-1)


def grasp_repr_to_control_points_np(
    grasp_repr: np.ndarray,
    *,
    width: float | np.ndarray,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> np.ndarray:
    rotation, translation = grasp_repr_to_rotation_translation_np(grasp_repr)
    return rotation_translation_to_control_points_np(
        rotation=rotation,
        translation=translation,
        width=width,
        depth=depth,
        height=height,
        config=config,
    )


def grasp_repr_to_control_points(
    grasp_repr: torch.Tensor,
    *,
    width: float | torch.Tensor,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> torch.Tensor:
    rotation, translation = grasp_repr_to_rotation_translation(grasp_repr)
    return rotation_translation_to_control_points(
        rotation=rotation,
        translation=translation,
        width=width,
        depth=depth,
        height=height,
        config=config,
    )


def grasp_repr_with_width_to_control_points_np(
    grasp_repr: np.ndarray,
    *,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> np.ndarray:
    grasp_array = np.asarray(grasp_repr, dtype=np.float32)
    _validate_grasp_repr_with_width_shape(grasp_array.shape)
    return grasp_repr_to_control_points_np(
        grasp_array[..., :9],
        width=grasp_array[..., 9],
        depth=depth,
        height=height,
        config=config,
    )


def grasp_repr_with_width_to_control_points(
    grasp_repr: torch.Tensor,
    *,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> torch.Tensor:
    _validate_grasp_repr_with_width_shape(tuple(grasp_repr.shape))
    return grasp_repr_to_control_points(
        grasp_repr[..., :9],
        width=grasp_repr[..., 9],
        depth=depth,
        height=height,
        config=config,
    )


def grasp_repr_to_gripper_points_np(
    grasp_repr: np.ndarray,
    *,
    width: float | np.ndarray,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> np.ndarray:
    rotation, translation = grasp_repr_to_rotation_translation_np(grasp_repr)
    return rotation_translation_to_gripper_points_np(
        rotation=rotation,
        translation=translation,
        width=width,
        depth=depth,
        height=height,
        config=config,
        num_points=num_points,
    )


def grasp_repr_to_gripper_points(
    grasp_repr: torch.Tensor,
    *,
    width: float | torch.Tensor,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> torch.Tensor:
    rotation, translation = grasp_repr_to_rotation_translation(grasp_repr)
    return rotation_translation_to_gripper_points(
        rotation=rotation,
        translation=translation,
        width=width,
        depth=depth,
        height=height,
        config=config,
        num_points=num_points,
    )


def grasp_repr_with_width_to_gripper_points_np(
    grasp_repr: np.ndarray,
    *,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> np.ndarray:
    grasp_array = np.asarray(grasp_repr, dtype=np.float32)
    _validate_grasp_repr_with_width_shape(grasp_array.shape)
    return grasp_repr_to_gripper_points_np(
        grasp_array[..., :9],
        width=grasp_array[..., 9],
        depth=depth,
        height=height,
        config=config,
        num_points=num_points,
    )


def grasp_repr_with_width_to_gripper_points(
    grasp_repr: torch.Tensor,
    *,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> torch.Tensor:
    _validate_grasp_repr_with_width_shape(tuple(grasp_repr.shape))
    return grasp_repr_to_gripper_points(
        grasp_repr[..., :9],
        width=grasp_repr[..., 9],
        depth=depth,
        height=height,
        config=config,
        num_points=num_points,
    )


def grasp_17d_to_grasp_repr_np(grasp_17d: np.ndarray) -> np.ndarray:
    grasp_array = np.asarray(grasp_17d, dtype=np.float32)
    _validate_grasp_17d_shape(grasp_array.shape)
    rotation = grasp_array[..., 4:13].reshape(grasp_array.shape[:-1] + (3, 3))
    translation = grasp_array[..., 13:16]
    return rotation_translation_to_grasp_repr_np(rotation=rotation, translation=translation)


def grasp_17d_to_control_points_np(
    grasp_17d: np.ndarray,
    *,
    config: ParallelJawGripperConfig | None = None,
) -> np.ndarray:
    grasp_array = np.asarray(grasp_17d, dtype=np.float32)
    _validate_grasp_17d_shape(grasp_array.shape)
    return grasp_repr_to_control_points_np(
        grasp_17d_to_grasp_repr_np(grasp_array),
        width=grasp_array[..., 1],
        depth=grasp_array[..., 3],
        height=grasp_array[..., 2],
        config=config,
    )


def grasp_17d_to_control_points(
    grasp_17d: torch.Tensor,
    *,
    config: ParallelJawGripperConfig | None = None,
) -> torch.Tensor:
    _validate_grasp_17d_shape(tuple(grasp_17d.shape))
    rotation = grasp_17d[..., 4:13].reshape(grasp_17d.shape[:-1] + (3, 3))
    translation = grasp_17d[..., 13:16]
    return rotation_translation_to_control_points(
        rotation=rotation,
        translation=translation,
        width=grasp_17d[..., 1],
        depth=grasp_17d[..., 3],
        height=grasp_17d[..., 2],
        config=config,
    )


def rotation_translation_to_control_points_np(
    *,
    rotation: np.ndarray,
    translation: np.ndarray,
    width: float | np.ndarray,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float32)
    translation_array = np.asarray(translation, dtype=np.float32)
    if rotation_array.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {rotation_array.shape}")
    if translation_array.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {translation_array.shape}")
    config_value = _as_gripper_config(config)
    batch_shape = translation_array.shape[:-1]
    local_points = _canonical_control_points_np(
        width=_broadcast_numpy_param(width, target_shape=batch_shape, name="width"),
        depth=_broadcast_numpy_param(depth, target_shape=batch_shape, name="depth"),
        height=_broadcast_numpy_param(height, target_shape=batch_shape, name="height"),
        config=config_value,
    )
    rotated = np.einsum("...ki,...ji->...kj", local_points, rotation_array, optimize=True)
    return (rotated + translation_array[..., None, :]).astype(np.float32, copy=False)


def rotation_translation_to_control_points(
    *,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    width: float | torch.Tensor,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {tuple(rotation.shape)}")
    if translation.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {tuple(translation.shape)}")
    config_value = _as_gripper_config(config)
    batch_shape = translation.shape[:-1]
    width_tensor = torch.as_tensor(width, dtype=translation.dtype, device=translation.device)
    depth_tensor = torch.as_tensor(depth, dtype=translation.dtype, device=translation.device)
    height_tensor = torch.as_tensor(height, dtype=translation.dtype, device=translation.device)
    try:
        width_tensor = torch.broadcast_to(width_tensor, batch_shape)
        depth_tensor = torch.broadcast_to(depth_tensor, batch_shape)
        height_tensor = torch.broadcast_to(height_tensor, batch_shape)
    except RuntimeError as exc:
        raise ValueError(
            "width, depth, and height must broadcast to the grasp batch shape "
            f"{tuple(batch_shape)}; got {tuple(width_tensor.shape)}, "
            f"{tuple(depth_tensor.shape)}, {tuple(height_tensor.shape)}"
        ) from exc
    local_points = _canonical_control_points_torch(
        width=width_tensor,
        depth=depth_tensor,
        height=height_tensor,
        config=config_value,
    )
    rotated = torch.einsum("...ki,...ji->...kj", local_points, rotation)
    return rotated + translation.unsqueeze(-2)


def rotation_translation_to_gripper_points_np(
    *,
    rotation: np.ndarray,
    translation: np.ndarray,
    width: float | np.ndarray,
    depth: float | np.ndarray,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float32)
    translation_array = np.asarray(translation, dtype=np.float32)
    if rotation_array.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {rotation_array.shape}")
    if translation_array.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {translation_array.shape}")
    config_value = _as_gripper_config(config)
    batch_shape = translation_array.shape[:-1]
    local_points = _canonical_gripper_points_np(
        width=_broadcast_numpy_param(width, target_shape=batch_shape, name="width"),
        depth=_broadcast_numpy_param(depth, target_shape=batch_shape, name="depth"),
        height=_broadcast_numpy_param(height, target_shape=batch_shape, name="height"),
        config=config_value,
        num_points=num_points,
    )
    rotated = np.einsum("...ki,...ji->...kj", local_points, rotation_array, optimize=True)
    return (rotated + translation_array[..., None, :]).astype(np.float32, copy=False)


def rotation_translation_to_gripper_points(
    *,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    width: float | torch.Tensor,
    depth: float | torch.Tensor,
    height: float | torch.Tensor = DEFAULT_GRIPPER_HEIGHT,
    config: ParallelJawGripperConfig | None = None,
    num_points: int = DEFAULT_GRIPPER_NUM_POINTS,
) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {tuple(rotation.shape)}")
    if translation.shape[-1] != 3:
        raise ValueError(f"translation must have shape [..., 3], got {tuple(translation.shape)}")
    config_value = _as_gripper_config(config)
    batch_shape = translation.shape[:-1]
    width_tensor = torch.as_tensor(width, dtype=translation.dtype, device=translation.device)
    depth_tensor = torch.as_tensor(depth, dtype=translation.dtype, device=translation.device)
    height_tensor = torch.as_tensor(height, dtype=translation.dtype, device=translation.device)
    try:
        width_tensor = torch.broadcast_to(width_tensor, batch_shape)
        depth_tensor = torch.broadcast_to(depth_tensor, batch_shape)
        height_tensor = torch.broadcast_to(height_tensor, batch_shape)
    except RuntimeError as exc:
        raise ValueError(
            "width, depth, and height must broadcast to the grasp batch shape "
            f"{tuple(batch_shape)}; got {tuple(width_tensor.shape)}, "
            f"{tuple(depth_tensor.shape)}, {tuple(height_tensor.shape)}"
        ) from exc
    local_points = _canonical_gripper_points_torch(
        width=width_tensor,
        depth=depth_tensor,
        height=height_tensor,
        config=config_value,
        num_points=num_points,
    )
    rotated = torch.einsum("...ki,...ji->...kj", local_points, rotation)
    return rotated + translation.unsqueeze(-2)


@overload
def control_point_distance(
    source: np.ndarray,
    target: np.ndarray,
    *,
    reduction: str = "mean",
) -> np.ndarray: ...


@overload
def control_point_distance(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor: ...


def control_point_distance(
    source: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    *,
    reduction: str = "mean",
) -> np.ndarray | torch.Tensor:
    if isinstance(source, torch.Tensor):
        if not isinstance(target, torch.Tensor):
            raise TypeError("target must be a torch.Tensor when source is a torch.Tensor")
        _validate_control_points_shape(tuple(source.shape))
        _validate_control_points_shape(tuple(target.shape))
        distance = torch.linalg.norm(source - target, dim=-1)
        if reduction == "none":
            return distance
        if reduction == "mean":
            return distance.mean(dim=-1)
        if reduction == "sum":
            return distance.sum(dim=-1)
        raise ValueError(f"unsupported reduction={reduction!r}")

    if isinstance(target, torch.Tensor):
        raise TypeError("target must be a numpy.ndarray when source is a numpy.ndarray")
    source_array = np.asarray(source, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    _validate_control_points_shape(source_array.shape)
    _validate_control_points_shape(target_array.shape)
    distance = np.linalg.norm(source_array - target_array, axis=-1)
    if reduction == "none":
        return distance.astype(np.float32, copy=False)
    if reduction == "mean":
        return distance.mean(axis=-1).astype(np.float32, copy=False)
    if reduction == "sum":
        return distance.sum(axis=-1).astype(np.float32, copy=False)
    raise ValueError(f"unsupported reduction={reduction!r}")


def match_grasp_attributes_by_control_points(
    grasp_repr: np.ndarray,
    *,
    query_width: float | np.ndarray | None = None,
    candidate_widths: np.ndarray,
    candidate_depths: np.ndarray,
    candidate_heights: np.ndarray | None = None,
    candidate_scores: np.ndarray | None = None,
    candidate_grasps_repr: np.ndarray | None = None,
    candidate_grasps_17d: np.ndarray | None = None,
    config: ParallelJawGripperConfig | None = None,
) -> dict[str, np.ndarray]:
    query = np.asarray(grasp_repr, dtype=np.float32)
    _validate_grasp_repr_shape(query.shape)

    widths = np.asarray(candidate_widths, dtype=np.float32)
    depths = np.asarray(candidate_depths, dtype=np.float32)
    heights = (
        np.asarray(candidate_heights, dtype=np.float32)
        if candidate_heights is not None
        else np.full_like(widths, DEFAULT_GRIPPER_HEIGHT, dtype=np.float32)
    )
    if widths.shape != depths.shape or widths.shape != heights.shape:
        raise ValueError("candidate widths/depths/heights must share the same shape")
    if widths.ndim != 1:
        raise ValueError(f"candidate widths/depths/heights must be rank-1, got {widths.shape}")

    if candidate_grasps_repr is not None and candidate_grasps_17d is not None:
        raise ValueError("provide either candidate_grasps_repr or candidate_grasps_17d, not both")
    if candidate_grasps_repr is None and candidate_grasps_17d is None:
        raise ValueError("candidate grasp poses are required")

    if candidate_grasps_repr is not None:
        candidates_repr = np.asarray(candidate_grasps_repr, dtype=np.float32)
        _validate_grasp_repr_shape(candidates_repr.shape)
    else:
        candidate_grasps_17d_array = np.asarray(candidate_grasps_17d, dtype=np.float32)
        _validate_grasp_17d_shape(candidate_grasps_17d_array.shape)
        candidates_repr = grasp_17d_to_grasp_repr_np(candidate_grasps_17d_array)

    if candidates_repr.shape[0] != widths.shape[0]:
        raise ValueError("candidate grasp count must match candidate attribute count")
    query_batch = query.reshape(-1, 9)
    num_queries = query_batch.shape[0]
    num_candidates = candidates_repr.shape[0]
    if query_width is None:
        query_widths = np.broadcast_to(widths[None, :], (num_queries, num_candidates))
    else:
        query_width_array = _broadcast_numpy_param(query_width, target_shape=query_batch.shape[:-1], name="query_width")
        query_widths = np.broadcast_to(query_width_array[:, None], (num_queries, num_candidates))

    query_expanded = np.broadcast_to(query_batch[:, None, :], (num_queries, num_candidates, 9))
    query_cp = grasp_repr_to_control_points_np(
        query_expanded,
        width=query_widths,
        depth=np.broadcast_to(depths[None, :], (num_queries, num_candidates)),
        height=np.broadcast_to(heights[None, :], (num_queries, num_candidates)),
        config=config,
    )
    candidate_cp = grasp_repr_to_control_points_np(
        np.broadcast_to(candidates_repr[None, :, :], (num_queries, num_candidates, 9)),
        width=np.broadcast_to(widths[None, :], (num_queries, num_candidates)),
        depth=np.broadcast_to(depths[None, :], (num_queries, num_candidates)),
        height=np.broadcast_to(heights[None, :], (num_queries, num_candidates)),
        config=config,
    )
    distances = np.linalg.norm(candidate_cp - query_cp, axis=-1).mean(axis=-1)
    best_indices = np.argmin(distances, axis=-1).astype(np.int64)

    result = {
        "index": best_indices.astype(np.int64, copy=False),
        "width": widths[best_indices].astype(np.float32, copy=False),
        "depth": depths[best_indices].astype(np.float32, copy=False),
        "height": heights[best_indices].astype(np.float32, copy=False),
        "distance": distances[np.arange(num_queries), best_indices].astype(np.float32, copy=False),
    }
    if candidate_scores is not None:
        scores = np.asarray(candidate_scores, dtype=np.float32)
        if scores.shape != widths.shape:
            raise ValueError("candidate_scores must match candidate widths shape")
        result["score"] = scores[best_indices].astype(np.float32, copy=False)
    if query.ndim == 1:
        return {key: value[0] for key, value in result.items()}
    return result


def complete_grasp17d_attributes_by_control_points(
    predicted_grasp_17d: np.ndarray,
    *,
    candidate_grasps_17d: np.ndarray,
    config: ParallelJawGripperConfig | None = None,
) -> np.ndarray:
    predicted_array = np.asarray(predicted_grasp_17d, dtype=np.float32)
    _validate_grasp_17d_shape(predicted_array.shape)
    candidate_array = np.asarray(candidate_grasps_17d, dtype=np.float32)
    _validate_grasp_17d_shape(candidate_array.shape)
    if candidate_array.shape[0] == 0:
        raise ValueError("candidate_grasps_17d must be non-empty")

    matches = match_grasp_attributes_by_control_points(
        grasp_17d_to_grasp_repr_np(predicted_array),
        query_width=predicted_array[..., 1],
        candidate_widths=candidate_array[:, 1],
        candidate_depths=candidate_array[:, 3],
        candidate_heights=candidate_array[:, 2],
        candidate_scores=candidate_array[:, 0],
        candidate_grasps_17d=candidate_array,
        config=config,
    )

    completed = predicted_array.copy()
    completed[..., 2] = np.asarray(matches["height"], dtype=np.float32)
    completed[..., 3] = np.asarray(matches["depth"], dtype=np.float32)
    return completed.astype(np.float32, copy=False)


def grasp_repr_to_grasp17d_np(
    grasp_repr: np.ndarray,
    *,
    width: float | np.ndarray,
    depth: float | np.ndarray,
    score: float | np.ndarray = 1.0,
    object_id: int | np.ndarray = 0,
    height: float | np.ndarray = DEFAULT_GRIPPER_HEIGHT,
) -> np.ndarray:
    grasp_array = np.asarray(grasp_repr, dtype=np.float32)
    _validate_grasp_repr_shape(grasp_array.shape)
    rotation, translation = grasp_repr_to_rotation_translation_np(grasp_array)
    batch_shape = grasp_array.shape[:-1]
    score_array = _broadcast_numpy_param(score, target_shape=batch_shape, name="score")
    width_array = _broadcast_numpy_param(width, target_shape=batch_shape, name="width")
    height_array = _broadcast_numpy_param(height, target_shape=batch_shape, name="height")
    depth_array = _broadcast_numpy_param(depth, target_shape=batch_shape, name="depth")
    object_id_array = _broadcast_numpy_param(object_id, target_shape=batch_shape, name="object_id")
    components = [
        score_array[..., None],
        width_array[..., None],
        height_array[..., None],
        depth_array[..., None],
        rotation.reshape(rotation.shape[:-2] + (9,)),
        translation,
        object_id_array[..., None],
    ]
    return np.concatenate(components, axis=-1).astype(np.float32, copy=False)


__all__ = [
    "DEFAULT_GRIPPER_DEPTH_BASE",
    "DEFAULT_GRIPPER_FINGER_WIDTH",
    "DEFAULT_GRIPPER_HEIGHT",
    "DEFAULT_GRIPPER_NUM_POINTS",
    "DEFAULT_GRIPPER_PALM_WIDTH",
    "DEFAULT_GRIPPER_TAIL_LENGTH",
    "ParallelJawGripperConfig",
    "control_point_distance",
    "grasp_17d_to_control_points",
    "grasp_17d_to_control_points_np",
    "grasp_17d_to_grasp_repr_np",
    "grasp_repr_to_control_points",
    "grasp_repr_to_control_points_np",
    "grasp_repr_to_gripper_points",
    "grasp_repr_to_gripper_points_np",
    "grasp_repr_with_width_to_control_points",
    "grasp_repr_with_width_to_control_points_np",
    "grasp_repr_with_width_to_gripper_points",
    "grasp_repr_with_width_to_gripper_points_np",
    "grasp_repr_to_grasp17d_np",
    "grasp_repr_to_rotation_translation",
    "grasp_repr_to_rotation_translation_np",
    "match_grasp_attributes_by_control_points",
    "rotation_translation_to_control_points",
    "rotation_translation_to_control_points_np",
    "rotation_translation_to_gripper_points",
    "rotation_translation_to_gripper_points_np",
    "rotation_translation_to_grasp_repr",
    "rotation_translation_to_grasp_repr_np",
]
