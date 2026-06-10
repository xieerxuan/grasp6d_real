from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree


ArrayLike = np.ndarray


@dataclass(frozen=True)
class PointCloudSamplingResult:
    points: np.ndarray
    colors: np.ndarray | None
    kept_indices: np.ndarray
    num_input_points: int
    num_points_after_workspace: int
    num_points_after_outlier: int
    num_output_points: int


def _as_points(points: ArrayLike) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points_array.shape}")
    if points_array.shape[0] == 0:
        raise ValueError("points must contain at least one point")
    if not np.isfinite(points_array).all():
        raise ValueError("points must contain only finite values")
    return points_array


def _as_optional_colors(colors: ArrayLike | None, num_points: int) -> np.ndarray | None:
    if colors is None:
        return None
    colors_array = np.asarray(colors)
    if colors_array.shape != (num_points, 3):
        raise ValueError(f"colors must have shape {(num_points, 3)}, got {colors_array.shape}")
    return colors_array.copy()


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def finite_point_mask(points: ArrayLike) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points_array.shape}")
    return np.isfinite(points_array).all(axis=1)


def workspace_mask(
    points: ArrayLike,
    *,
    x: tuple[float, float] | list[float] | None = None,
    y: tuple[float, float] | list[float] | None = None,
    z: tuple[float, float] | list[float] | None = None,
) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points_array.shape}")

    mask = finite_point_mask(points_array)
    for axis_index, bounds in enumerate((x, y, z)):
        if bounds is None:
            continue
        if len(bounds) != 2:
            raise ValueError(f"workspace bounds must contain exactly two values, got {bounds}")
        lower, upper = float(bounds[0]), float(bounds[1])
        if lower > upper:
            raise ValueError(f"workspace lower bound must be <= upper bound, got {bounds}")
        axis_values = points_array[:, axis_index]
        mask &= axis_values >= lower
        mask &= axis_values <= upper
    return mask


def filter_points(
    points: ArrayLike,
    *,
    colors: ArrayLike | None = None,
    mask: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points_array.shape}")
    colors_array = _as_optional_colors(colors, points_array.shape[0])

    if mask is None:
        keep_mask = finite_point_mask(points_array)
    else:
        keep_mask = np.asarray(mask, dtype=bool)
        if keep_mask.shape != (points_array.shape[0],):
            raise ValueError(f"mask must have shape {(points_array.shape[0],)}, got {keep_mask.shape}")
        keep_mask &= finite_point_mask(points_array)

    keep_indices = np.flatnonzero(keep_mask)
    filtered_points = points_array[keep_indices]
    filtered_colors = colors_array[keep_indices] if colors_array is not None else None
    return filtered_points, filtered_colors, keep_indices.astype(np.int64)


def statistical_outlier_mask(
    points: ArrayLike,
    *,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> np.ndarray:
    points_array = _as_points(points)
    num_points = points_array.shape[0]
    if num_points <= 2:
        return np.ones(num_points, dtype=bool)

    k = min(max(int(nb_neighbors), 1), num_points - 1)
    if k <= 0:
        return np.ones(num_points, dtype=bool)
    if std_ratio < 0.0:
        raise ValueError(f"std_ratio must be non-negative, got {std_ratio}")

    tree = cKDTree(points_array.astype(np.float64, copy=False))
    distances, _ = tree.query(points_array.astype(np.float64, copy=False), k=k + 1)
    neighbor_distances = np.asarray(distances[:, 1:], dtype=np.float32)
    mean_neighbor_distance = neighbor_distances.mean(axis=1)

    global_mean = float(mean_neighbor_distance.mean())
    global_std = float(mean_neighbor_distance.std())
    if global_std == 0.0:
        return np.ones(num_points, dtype=bool)
    threshold = global_mean + float(std_ratio) * global_std
    return mean_neighbor_distance <= threshold


def random_sample_indices(
    num_points: int,
    num_samples: int,
    *,
    replace_if_less: bool = True,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    if num_points <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    generator = _as_rng(rng)
    if num_points >= num_samples:
        return generator.choice(num_points, size=num_samples, replace=False).astype(np.int64)
    if not replace_if_less:
        raise ValueError(f"cannot sample {num_samples} points without replacement from only {num_points} points")
    base = np.arange(num_points, dtype=np.int64)
    extra = generator.choice(num_points, size=num_samples - num_points, replace=True).astype(np.int64)
    return np.concatenate([base, extra], axis=0)


def sample_points(
    points: ArrayLike,
    *,
    num_points: int,
    colors: ArrayLike | None = None,
    method: Literal["random"] = "random",
    repeat_if_less: bool = True,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    points_array = _as_points(points)
    colors_array = _as_optional_colors(colors, points_array.shape[0])
    if method != "random":
        raise ValueError(f"unsupported sampling method: {method}")

    sample_indices = random_sample_indices(
        points_array.shape[0],
        int(num_points),
        replace_if_less=bool(repeat_if_less),
        rng=rng,
    )
    sampled_points = points_array[sample_indices].astype(np.float32, copy=False)
    sampled_colors = colors_array[sample_indices] if colors_array is not None else None
    return sampled_points, sampled_colors, sample_indices


def clean_and_sample_points(
    points: ArrayLike,
    *,
    num_points: int,
    colors: ArrayLike | None = None,
    workspace: dict[str, tuple[float, float] | list[float] | None] | None = None,
    outlier_method: Literal["none", "statistical"] = "statistical",
    outlier_nb_neighbors: int = 20,
    outlier_std_ratio: float = 2.0,
    repeat_if_less: bool = True,
    rng: np.random.Generator | int | None = None,
) -> PointCloudSamplingResult:
    points_array = _as_points(points)
    colors_array = _as_optional_colors(colors, points_array.shape[0])

    workspace_cfg = workspace or {}
    base_mask = workspace_mask(
        points_array,
        x=workspace_cfg.get("x"),
        y=workspace_cfg.get("y"),
        z=workspace_cfg.get("z"),
    )
    workspace_points, workspace_colors, workspace_indices = filter_points(
        points_array,
        colors=colors_array,
        mask=base_mask,
    )
    if workspace_points.shape[0] == 0:
        workspace_points = points_array
        workspace_colors = colors_array
        workspace_indices = np.arange(points_array.shape[0], dtype=np.int64)

    if outlier_method == "none":
        outlier_mask = np.ones(workspace_points.shape[0], dtype=bool)
    elif outlier_method == "statistical":
        outlier_mask = statistical_outlier_mask(
            workspace_points,
            nb_neighbors=int(outlier_nb_neighbors),
            std_ratio=float(outlier_std_ratio),
        )
    else:
        raise ValueError(f"unsupported outlier method: {outlier_method}")

    if not np.any(outlier_mask):
        outlier_mask = np.ones(workspace_points.shape[0], dtype=bool)

    cleaned_points, cleaned_colors, cleaned_local_indices = filter_points(
        workspace_points,
        colors=workspace_colors,
        mask=outlier_mask,
    )
    cleaned_source_indices = workspace_indices[cleaned_local_indices]

    sampled_points, sampled_colors, sampled_local_indices = sample_points(
        cleaned_points,
        num_points=int(num_points),
        colors=cleaned_colors,
        method="random",
        repeat_if_less=bool(repeat_if_less),
        rng=rng,
    )

    return PointCloudSamplingResult(
        points=sampled_points,
        colors=sampled_colors,
        kept_indices=cleaned_source_indices[sampled_local_indices].astype(np.int64),
        num_input_points=int(points_array.shape[0]),
        num_points_after_workspace=int(workspace_points.shape[0]),
        num_points_after_outlier=int(cleaned_points.shape[0]),
        num_output_points=int(sampled_points.shape[0]),
    )
