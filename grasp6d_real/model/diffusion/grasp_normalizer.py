from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn


GRASP_DIM = 10
TRANSLATION_DIM = 3
WIDTH_DIM = 1

VALID_MODES = {"none", "dataset_std", "fixed_scale"}


def _as_1d_tensor(
    value: torch.Tensor | list[float] | tuple[float, ...] | float,
    *,
    size: int,
    name: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=dtype).reshape(-1)
    if tensor.numel() == 1 and size != 1:
        tensor = tensor.expand(size).clone()
    if tensor.numel() != size:
        raise ValueError(f"{name} must have {size} value(s), got shape {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _validate_mode(mode: str, *, name: str) -> str:
    normalized = str(mode)
    if normalized not in VALID_MODES:
        raise ValueError(f"{name} mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    return normalized


class GraspNormalizer(nn.Module):
    """Normalize 10D `[translation, rot6d, width]` grasps for diffusion training."""

    def __init__(
        self,
        *,
        translation_mode: str = "dataset_std",
        translation_mean: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        translation_std: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        translation_scale: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        rotation_6d_mode: str = "none",
        width_mode: str = "fixed_scale",
        width_mean: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        width_std: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        width_scale: torch.Tensor | list[float] | tuple[float, ...] | float | None = 0.08,
        eps: float = 1.0e-6,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"dtype must be a floating point dtype, got {dtype}")
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.translation_mode = _validate_mode(translation_mode, name="translation")
        self.rotation_6d_mode = _validate_mode(rotation_6d_mode, name="rotation_6d")
        self.width_mode = _validate_mode(width_mode, name="width")
        self.eps = float(eps)

        if self.rotation_6d_mode != "none":
            raise ValueError("rotation_6d_mode currently supports only 'none'")

        translation_mean_tensor = _as_1d_tensor(
            [0.0, 0.0, 0.0] if translation_mean is None else translation_mean,
            size=TRANSLATION_DIM,
            name="translation_mean",
            dtype=dtype,
        )
        translation_std_tensor = _as_1d_tensor(
            [1.0, 1.0, 1.0] if translation_std is None else translation_std,
            size=TRANSLATION_DIM,
            name="translation_std",
            dtype=dtype,
        )
        translation_scale_tensor = _as_1d_tensor(
            [1.0, 1.0, 1.0] if translation_scale is None else translation_scale,
            size=TRANSLATION_DIM,
            name="translation_scale",
            dtype=dtype,
        )
        width_mean_tensor = _as_1d_tensor(
            [0.0] if width_mean is None else width_mean,
            size=WIDTH_DIM,
            name="width_mean",
            dtype=dtype,
        )
        width_std_tensor = _as_1d_tensor(
            [1.0] if width_std is None else width_std,
            size=WIDTH_DIM,
            name="width_std",
            dtype=dtype,
        )
        width_scale_tensor = _as_1d_tensor(
            [1.0] if width_scale is None else width_scale,
            size=WIDTH_DIM,
            name="width_scale",
            dtype=dtype,
        )

        self._check_positive_scale(translation_std_tensor, name="translation_std")
        self._check_positive_scale(translation_scale_tensor, name="translation_scale")
        self._check_positive_scale(width_std_tensor, name="width_std")
        self._check_positive_scale(width_scale_tensor, name="width_scale")

        self.register_buffer("translation_mean", translation_mean_tensor)
        self.register_buffer("translation_std", translation_std_tensor.clamp_min(self.eps))
        self.register_buffer("translation_scale", translation_scale_tensor.clamp_min(self.eps))
        self.register_buffer("width_mean", width_mean_tensor)
        self.register_buffer("width_std", width_std_tensor.clamp_min(self.eps))
        self.register_buffer("width_scale", width_scale_tensor.clamp_min(self.eps))

    @staticmethod
    def _check_positive_scale(value: torch.Tensor, *, name: str) -> None:
        if torch.any(value <= 0.0):
            raise ValueError(f"{name} must be positive")

    @classmethod
    def from_grasps(
        cls,
        grasps: torch.Tensor,
        *,
        translation_mode: str = "dataset_std",
        rotation_6d_mode: str = "none",
        width_mode: str = "fixed_scale",
        translation_scale: torch.Tensor | list[float] | tuple[float, ...] | float | None = None,
        width_scale: torch.Tensor | list[float] | tuple[float, ...] | float | None = 0.08,
        eps: float = 1.0e-6,
    ) -> "GraspNormalizer":
        """Build a normalizer from a tensor of 10D training grasps."""
        if not torch.is_floating_point(grasps):
            raise ValueError(f"grasps must be a floating point tensor, got {grasps.dtype}")
        cls._validate_grasp_shape(grasps)
        flat = grasps.reshape(-1, GRASP_DIM)
        if flat.shape[0] == 0:
            raise ValueError("grasps must contain at least one grasp")
        if not torch.isfinite(flat).all():
            raise ValueError("grasps must contain only finite values")

        translation = flat[:, 0:3]
        width = flat[:, 9:10]
        translation_std = translation.std(dim=0, unbiased=False).clamp_min(float(eps))
        width_std = width.std(dim=0, unbiased=False).clamp_min(float(eps))
        return cls(
            translation_mode=translation_mode,
            translation_mean=translation.mean(dim=0),
            translation_std=translation_std,
            translation_scale=translation_scale,
            rotation_6d_mode=rotation_6d_mode,
            width_mode=width_mode,
            width_mean=width.mean(dim=0),
            width_std=width_std,
            width_scale=width_scale,
            eps=eps,
            dtype=grasps.dtype,
        )

    @staticmethod
    def _validate_grasp_shape(grasps: torch.Tensor) -> None:
        if grasps.ndim < 1 or grasps.shape[-1] != GRASP_DIM:
            raise ValueError(f"grasps must have shape [..., {GRASP_DIM}], got {tuple(grasps.shape)}")

    def _buffer_like(self, name: str, reference: torch.Tensor) -> torch.Tensor:
        return getattr(self, name).to(device=reference.device, dtype=reference.dtype)

    def _normalize_field(
        self,
        value: torch.Tensor,
        *,
        mode: str,
        mean_name: str,
        std_name: str,
        scale_name: str,
    ) -> torch.Tensor:
        if mode == "none":
            return value
        if mode == "dataset_std":
            mean = self._buffer_like(mean_name, value)
            std = self._buffer_like(std_name, value).clamp_min(self.eps)
            return (value - mean) / std
        if mode == "fixed_scale":
            scale = self._buffer_like(scale_name, value).clamp_min(self.eps)
            return value / scale
        raise AssertionError(f"unexpected normalization mode {mode!r}")

    def _unnormalize_field(
        self,
        value: torch.Tensor,
        *,
        mode: str,
        mean_name: str,
        std_name: str,
        scale_name: str,
    ) -> torch.Tensor:
        if mode == "none":
            return value
        if mode == "dataset_std":
            mean = self._buffer_like(mean_name, value)
            std = self._buffer_like(std_name, value).clamp_min(self.eps)
            return value * std + mean
        if mode == "fixed_scale":
            scale = self._buffer_like(scale_name, value).clamp_min(self.eps)
            return value * scale
        raise AssertionError(f"unexpected normalization mode {mode!r}")

    def normalize(self, grasps: torch.Tensor) -> torch.Tensor:
        """Normalize grasps while preserving input shape, dtype, and device."""
        if not torch.is_floating_point(grasps):
            raise ValueError(f"grasps must be a floating point tensor, got {grasps.dtype}")
        self._validate_grasp_shape(grasps)
        translation = self._normalize_field(
            grasps[..., 0:3],
            mode=self.translation_mode,
            mean_name="translation_mean",
            std_name="translation_std",
            scale_name="translation_scale",
        )
        rotation_6d = grasps[..., 3:9]
        width = self._normalize_field(
            grasps[..., 9:10],
            mode=self.width_mode,
            mean_name="width_mean",
            std_name="width_std",
            scale_name="width_scale",
        )
        return torch.cat([translation, rotation_6d, width], dim=-1)

    def unnormalize(self, grasps: torch.Tensor) -> torch.Tensor:
        """Invert :meth:`normalize` for 10D grasps."""
        if not torch.is_floating_point(grasps):
            raise ValueError(f"grasps must be a floating point tensor, got {grasps.dtype}")
        self._validate_grasp_shape(grasps)
        translation = self._unnormalize_field(
            grasps[..., 0:3],
            mode=self.translation_mode,
            mean_name="translation_mean",
            std_name="translation_std",
            scale_name="translation_scale",
        )
        rotation_6d = grasps[..., 3:9]
        width = self._unnormalize_field(
            grasps[..., 9:10],
            mode=self.width_mode,
            mean_name="width_mean",
            std_name="width_std",
            scale_name="width_scale",
        )
        return torch.cat([translation, rotation_6d, width], dim=-1)

    def forward(self, grasps: torch.Tensor) -> torch.Tensor:
        return self.normalize(grasps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize modes and stats to a JSON-compatible dictionary."""
        return {
            "grasp_dim": GRASP_DIM,
            "eps": self.eps,
            "translation": {
                "mode": self.translation_mode,
                "mean": self.translation_mean.detach().cpu().tolist(),
                "std": self.translation_std.detach().cpu().tolist(),
                "scale": self.translation_scale.detach().cpu().tolist(),
            },
            "rotation_6d": {
                "mode": self.rotation_6d_mode,
            },
            "width": {
                "mode": self.width_mode,
                "mean": self.width_mean.detach().cpu().tolist(),
                "std": self.width_std.detach().cpu().tolist(),
                "scale": self.width_scale.detach().cpu().tolist(),
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, dtype: torch.dtype = torch.float32) -> "GraspNormalizer":
        if int(payload.get("grasp_dim", GRASP_DIM)) != GRASP_DIM:
            raise ValueError(f"normalization grasp_dim must be {GRASP_DIM}, got {payload.get('grasp_dim')}")
        translation = payload.get("translation", {})
        rotation_6d = payload.get("rotation_6d", {})
        width = payload.get("width", {})
        return cls(
            translation_mode=translation.get("mode", "dataset_std"),
            translation_mean=translation.get("mean"),
            translation_std=translation.get("std"),
            translation_scale=translation.get("scale"),
            rotation_6d_mode=rotation_6d.get("mode", "none"),
            width_mode=width.get("mode", "fixed_scale"),
            width_mean=width.get("mean"),
            width_std=width.get("std"),
            width_scale=width.get("scale", 0.08),
            eps=float(payload.get("eps", 1.0e-6)),
            dtype=dtype,
        )

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, dtype: torch.dtype = torch.float32) -> "GraspNormalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload, dtype=dtype)


__all__ = ["GRASP_DIM", "GraspNormalizer"]
