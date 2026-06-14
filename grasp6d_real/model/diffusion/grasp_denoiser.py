from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from grasp6d_real.model.diffusion.grasp_normalizer import GRASP_DIM
from grasp6d_real.model.diffusion.time_embedding import SinusoidalTimeEmbedding
from grasp6d_real.model.encoder import PointNetEncoder


def _validate_hidden_dims(hidden_dims: Sequence[int], *, name: str) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in hidden_dims)
    if len(dims) == 0:
        raise ValueError(f"{name} must contain at least one layer size")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"{name} must contain positive values, got {dims}")
    return dims


def _build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    dropout: float = 0.0,
) -> nn.Sequential:
    if int(input_dim) <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")
    if int(output_dim) <= 0:
        raise ValueError(f"output_dim must be positive, got {output_dim}")
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")

    dims = (int(input_dim), *_validate_hidden_dims(hidden_dims, name="hidden_dims"), int(output_dim))
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(nn.ReLU(inplace=True))
        if float(dropout) > 0.0:
            layers.append(nn.Dropout(p=float(dropout)))
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


class GraspDenoiser(nn.Module):
    """PointNet-conditioned MLP that predicts DDPM epsilon for 10D grasps."""

    def __init__(
        self,
        *,
        encoder: PointNetEncoder,
        grasp_dim: int = GRASP_DIM,
        time_embedding_dim: int = 128,
        grasp_embedding_dim: int = 128,
        denoiser_hidden_dims: Sequence[int] = (1024, 512, 512, 256),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if int(grasp_dim) <= 0:
            raise ValueError(f"grasp_dim must be positive, got {grasp_dim}")
        if int(time_embedding_dim) <= 0:
            raise ValueError(f"time_embedding_dim must be positive, got {time_embedding_dim}")
        if int(grasp_embedding_dim) <= 0:
            raise ValueError(f"grasp_embedding_dim must be positive, got {grasp_embedding_dim}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.encoder = encoder
        self.grasp_dim = int(grasp_dim)
        self.time_embedding_dim = int(time_embedding_dim)
        self.grasp_embedding_dim = int(grasp_embedding_dim)
        self.denoiser_hidden_dims = _validate_hidden_dims(denoiser_hidden_dims, name="denoiser_hidden_dims")
        self.dropout = float(dropout)
        self.feature_dim = int(encoder.output_dim)

        self.time_embedding = SinusoidalTimeEmbedding(self.time_embedding_dim)
        self.grasp_embedding = _build_mlp(
            self.grasp_dim,
            (self.grasp_embedding_dim,),
            self.grasp_embedding_dim,
            dropout=self.dropout,
        )
        self.denoiser = _build_mlp(
            self.feature_dim + self.time_embedding_dim + self.grasp_embedding_dim,
            self.denoiser_hidden_dims,
            self.grasp_dim,
            dropout=self.dropout,
        )

    @staticmethod
    def _ensure_batched_timesteps(timesteps: torch.Tensor, *, batch_size: int) -> torch.Tensor:
        if timesteps.ndim == 0:
            timesteps = timesteps.reshape(1)
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")
        if timesteps.shape[0] != batch_size:
            raise ValueError(
                f"timesteps batch size must match x_t batch size {batch_size}, got {timesteps.shape[0]}"
            )
        return timesteps

    def forward(
        self,
        points: torch.Tensor,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.is_floating_point(x_t):
            raise ValueError(f"x_t must be a floating point tensor, got {x_t.dtype}")
        if x_t.ndim != 2 or x_t.shape[1] != self.grasp_dim:
            raise ValueError(f"x_t must have shape [B, {self.grasp_dim}], got {tuple(x_t.shape)}")
        if not torch.isfinite(x_t).all():
            raise ValueError("x_t contains non-finite values")

        timesteps = self._ensure_batched_timesteps(timesteps, batch_size=x_t.shape[0])
        object_feature = self.encoder(points, mask=mask)
        if object_feature.ndim == 1:
            object_feature = object_feature.unsqueeze(0)
        if object_feature.ndim != 2:
            raise ValueError(f"encoder output must have shape [B, F], got {tuple(object_feature.shape)}")
        if object_feature.shape[0] != x_t.shape[0]:
            raise ValueError(
                f"points and x_t batch size must match, got {object_feature.shape[0]} and {x_t.shape[0]}"
            )

        time_feature = self.time_embedding(timesteps.to(device=x_t.device)).to(dtype=x_t.dtype)
        grasp_feature = self.grasp_embedding(x_t)
        hidden = torch.cat([object_feature.to(dtype=x_t.dtype), time_feature, grasp_feature], dim=-1)
        eps_pred = self.denoiser(hidden)
        if eps_pred.shape != x_t.shape:
            raise RuntimeError(f"denoiser output shape {tuple(eps_pred.shape)} does not match x_t {tuple(x_t.shape)}")
        return eps_pred


__all__ = ["GraspDenoiser"]
