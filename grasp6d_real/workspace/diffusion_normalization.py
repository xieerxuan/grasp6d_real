from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from grasp6d_real.model.diffusion import GRASP_DIM, GraspNormalizer


@dataclass
class GraspNormalizationStats:
    """Streaming translation/width stats for 10D diffusion grasps."""

    count: int
    translation_mean: torch.Tensor
    translation_std: torch.Tensor
    width_mean: torch.Tensor
    width_std: torch.Tensor


class GraspNormalizationStatsAccumulator:
    """Accumulate train split stats without materializing all grasps."""

    def __init__(self, *, eps: float = 1.0e-6) -> None:
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)
        self.count = 0
        self.translation_sum = torch.zeros(3, dtype=torch.float64)
        self.translation_sum_sq = torch.zeros(3, dtype=torch.float64)
        self.width_sum = torch.zeros(1, dtype=torch.float64)
        self.width_sum_sq = torch.zeros(1, dtype=torch.float64)

    def update(self, grasps: torch.Tensor) -> None:
        if not torch.is_tensor(grasps):
            raise TypeError(f"grasps must be a tensor, got {type(grasps).__name__}")
        if not torch.is_floating_point(grasps):
            raise ValueError(f"grasps must be a floating point tensor, got {grasps.dtype}")
        if grasps.ndim < 1 or grasps.shape[-1] != GRASP_DIM:
            raise ValueError(f"grasps must have shape [..., {GRASP_DIM}], got {tuple(grasps.shape)}")

        flat = grasps.detach().reshape(-1, GRASP_DIM).to(device="cpu", dtype=torch.float64)
        if flat.numel() == 0:
            return
        if not torch.isfinite(flat).all():
            raise ValueError("grasps must contain only finite values")

        translation = flat[:, 0:3]
        width = flat[:, 9:10]
        self.count += int(flat.shape[0])
        self.translation_sum += translation.sum(dim=0)
        self.translation_sum_sq += (translation * translation).sum(dim=0)
        self.width_sum += width.sum(dim=0)
        self.width_sum_sq += (width * width).sum(dim=0)

    def compute(self) -> GraspNormalizationStats:
        if self.count <= 0:
            raise ValueError("cannot compute normalization stats from an empty dataloader")

        count = float(self.count)
        translation_mean = self.translation_sum / count
        width_mean = self.width_sum / count
        translation_var = (self.translation_sum_sq / count - translation_mean.square()).clamp_min(0.0)
        width_var = (self.width_sum_sq / count - width_mean.square()).clamp_min(0.0)
        return GraspNormalizationStats(
            count=self.count,
            translation_mean=translation_mean.to(dtype=torch.float32),
            translation_std=translation_var.sqrt().clamp_min(self.eps).to(dtype=torch.float32),
            width_mean=width_mean.to(dtype=torch.float32),
            width_std=width_var.sqrt().clamp_min(self.eps).to(dtype=torch.float32),
        )


def _cfg_get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    getter = getattr(mapping, "get", None)
    if getter is not None:
        return getter(key, default)
    return default


def _normalization_eps(normalization_cfg: Any) -> float:
    translation_cfg = _cfg_get(normalization_cfg, "translation", {})
    width_cfg = _cfg_get(normalization_cfg, "width", {})
    return float(
        _cfg_get(
            normalization_cfg,
            "eps",
            _cfg_get(translation_cfg, "eps", _cfg_get(width_cfg, "eps", 1.0e-6)),
        )
    )


def _grasps_from_batch(batch: Any, *, grasp_key: str) -> Iterable[torch.Tensor]:
    if torch.is_tensor(batch):
        yield batch
        return

    if isinstance(batch, Mapping):
        value = batch.get(grasp_key)
        if value is None:
            raise KeyError(f"batch does not contain grasp key {grasp_key!r}")
        yield from _grasps_from_batch(value, grasp_key=grasp_key)
        return

    if isinstance(batch, (list, tuple)):
        for item in batch:
            yield from _grasps_from_batch(item, grasp_key=grasp_key)
        return

    raise TypeError(f"unsupported batch type {type(batch).__name__} for normalization stats")


def compute_grasp_normalization_stats(
    dataloader: Iterable[Any],
    *,
    grasp_key: str = "grasp",
    eps: float = 1.0e-6,
) -> GraspNormalizationStats:
    """Compute train split normalization stats from batches produced by a dataloader."""

    accumulator = GraspNormalizationStatsAccumulator(eps=eps)
    for batch in dataloader:
        for grasps in _grasps_from_batch(batch, grasp_key=grasp_key):
            accumulator.update(grasps)
    return accumulator.compute()


def build_grasp_normalizer_from_stats(
    stats: GraspNormalizationStats,
    normalization_cfg: Any,
    *,
    dtype: torch.dtype = torch.float32,
) -> GraspNormalizer:
    translation_cfg = _cfg_get(normalization_cfg, "translation", {})
    rotation_cfg = _cfg_get(normalization_cfg, "rotation_6d", {})
    width_cfg = _cfg_get(normalization_cfg, "width", {})
    eps = _normalization_eps(normalization_cfg)
    return GraspNormalizer(
        translation_mode=str(_cfg_get(translation_cfg, "mode", "dataset_std")),
        translation_mean=stats.translation_mean,
        translation_std=stats.translation_std,
        translation_scale=_cfg_get(translation_cfg, "scale"),
        rotation_6d_mode=str(_cfg_get(rotation_cfg, "mode", "none")),
        width_mode=str(_cfg_get(width_cfg, "mode", "fixed_scale")),
        width_mean=stats.width_mean,
        width_std=stats.width_std,
        width_scale=_cfg_get(width_cfg, "scale", 0.08),
        eps=eps,
        dtype=dtype,
    )


def build_grasp_normalizer_from_dataloader(
    dataloader: Iterable[Any],
    normalization_cfg: Any,
    *,
    grasp_key: str = "grasp",
    dtype: torch.dtype = torch.float32,
) -> GraspNormalizer:
    """Build a diffusion grasp normalizer by scanning a train dataloader once."""

    stats = compute_grasp_normalization_stats(
        dataloader,
        grasp_key=grasp_key,
        eps=_normalization_eps(normalization_cfg),
    )
    return build_grasp_normalizer_from_stats(stats, normalization_cfg, dtype=dtype)


def load_or_build_grasp_normalizer(
    *,
    stats_path: str | Path,
    dataloader: Iterable[Any],
    normalization_cfg: Any,
    grasp_key: str = "grasp",
    dtype: torch.dtype = torch.float32,
) -> GraspNormalizer:
    """Load `normalization.json` if present, otherwise build it from the train loader."""

    path = Path(stats_path)
    if path.is_file():
        return GraspNormalizer.load(path, dtype=dtype)

    normalizer = build_grasp_normalizer_from_dataloader(
        dataloader,
        normalization_cfg,
        grasp_key=grasp_key,
        dtype=dtype,
    )
    normalizer.save(path)
    return normalizer


__all__ = [
    "GraspNormalizationStats",
    "GraspNormalizationStatsAccumulator",
    "build_grasp_normalizer_from_dataloader",
    "build_grasp_normalizer_from_stats",
    "compute_grasp_normalization_stats",
    "load_or_build_grasp_normalizer",
]
