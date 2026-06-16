from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.model.encoder import PointNetEncoder


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in hidden_dims)
    if len(dims) == 0:
        raise ValueError("hidden_dims must contain at least one layer size")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"hidden_dims must be positive, got {dims}")
    return dims


class CVAEDecoder(nn.Module):
    """Decode `[points, z]` point features into a 10D grasp vector."""

    def __init__(
        self,
        *,
        point_encoder: PointNetEncoder,
        latent_dim: int,
        grasp_dim: int = 10,
        hidden_dims: Sequence[int] = (512, 256),
        width_min: float = REAL_GRIPPER_WIDTH_MIN,
        width_max: float = REAL_GRIPPER_WIDTH_MAX,
    ) -> None:
        super().__init__()
        if int(latent_dim) <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if int(grasp_dim) <= 0:
            raise ValueError(f"grasp_dim must be positive, got {grasp_dim}")

        self.point_encoder = point_encoder
        self.feature_dim = int(point_encoder.output_dim)
        self.latent_dim = int(latent_dim)
        self.grasp_dim = int(grasp_dim)
        self.hidden_dims = _validate_hidden_dims(hidden_dims)
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        if self.grasp_dim < 10:
            raise ValueError(f"bounded width output requires grasp_dim >= 10, got {self.grasp_dim}")
        if self.width_min > self.width_max:
            raise ValueError(f"width_min must be <= width_max, got {(self.width_min, self.width_max)}")

        dims = (self.feature_dim, *self.hidden_dims)
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True)])
        self.backbone = nn.Sequential(*layers)
        self.output_layer = nn.Linear(dims[-1], self.grasp_dim)

    def forward(
        self,
        points: torch.Tensor,
        latent: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
            squeeze_batch = True
        if latent.ndim == 1:
            latent = latent.unsqueeze(0)

        if points.ndim != 3:
            raise ValueError(f"points must have shape [B, N, 3] or [N, 3], got {tuple(points.shape)}")
        if latent.ndim != 2:
            raise ValueError(f"latent must have shape [B, Z] or [Z], got {tuple(latent.shape)}")
        if points.shape[0] != latent.shape[0]:
            raise ValueError("points and latent batch size must match")
        if latent.shape[1] != self.latent_dim:
            raise ValueError(f"latent dim must match latent_dim={self.latent_dim}, got {tuple(latent.shape)}")

        num_points = points.shape[1]
        latent_tiled = latent.unsqueeze(1).expand(-1, num_points, -1)
        decoder_input = torch.cat([points, latent_tiled], dim=-1)
        point_feature = self.point_encoder(decoder_input, mask=mask)
        if point_feature.ndim == 1:
            point_feature = point_feature.unsqueeze(0)

        hidden = self.backbone(point_feature)
        grasp = self.output_layer(hidden)
        width = self.width_min + (self.width_max - self.width_min) * torch.sigmoid(grasp[..., 9:10])
        grasp = torch.cat([grasp[..., :9], width, grasp[..., 10:]], dim=-1)
        if squeeze_batch:
            return grasp.squeeze(0)
        return grasp


__all__ = ["CVAEDecoder"]
