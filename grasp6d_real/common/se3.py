from __future__ import annotations

import numpy as np


def _as_rotation_matrix(rotation: np.ndarray | None) -> np.ndarray:
    if rotation is None:
        return np.eye(3, dtype=np.float32)
    rotation_array = np.asarray(rotation, dtype=np.float32)
    if rotation_array.shape != (3, 3):
        raise ValueError(f"rotation must have shape [3, 3], got {rotation_array.shape}")
    if not np.isfinite(rotation_array).all():
        raise ValueError("rotation must contain only finite values")
    return rotation_array


def _as_translation_vector(translation: np.ndarray | None) -> np.ndarray:
    if translation is None:
        return np.zeros(3, dtype=np.float32)
    translation_array = np.asarray(translation, dtype=np.float32).reshape(-1)
    if translation_array.shape != (3,):
        raise ValueError(f"translation must have shape [3], got {translation_array.shape}")
    if not np.isfinite(translation_array).all():
        raise ValueError("translation must contain only finite values")
    return translation_array


def as_transform_matrix(T: np.ndarray) -> np.ndarray:
    transform = np.asarray(T, dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"transform must have shape [4, 4], got {transform.shape}")
    if not np.isfinite(transform).all():
        raise ValueError("transform must contain only finite values")
    return transform


def make_transform(
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = _as_rotation_matrix(rotation)
    transform[:3, 3] = _as_translation_vector(translation)
    return transform


def invert_transform(T: np.ndarray) -> np.ndarray:
    transform = as_transform_matrix(T)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]

    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def compose_transforms(*transforms: np.ndarray) -> np.ndarray:
    if not transforms:
        raise ValueError("compose_transforms requires at least one transform")

    composed = np.eye(4, dtype=np.float32)
    for transform in transforms:
        composed = composed @ as_transform_matrix(transform)
    return composed.astype(np.float32)


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.shape[-1] != 3:
        raise ValueError(f"points must have shape [..., 3], got {points_array.shape}")

    transform = as_transform_matrix(T)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]

    flat_points = points_array.reshape(-1, 3)
    transformed = flat_points @ rotation.T + translation[None, :]
    return transformed.reshape(points_array.shape).astype(np.float32)


def transform_pose(
    rotation: np.ndarray,
    translation: np.ndarray,
    T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation_array = _as_rotation_matrix(rotation)
    translation_array = _as_translation_vector(translation)
    transform = as_transform_matrix(T)

    frame_rotation = transform[:3, :3]
    frame_translation = transform[:3, 3]
    transformed_rotation = frame_rotation @ rotation_array
    transformed_translation = frame_rotation @ translation_array + frame_translation
    return transformed_rotation.astype(np.float32), transformed_translation.astype(np.float32)
