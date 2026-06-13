from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    *,
    max_period: float = 10_000.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Create sinusoidal embeddings for a batch of diffusion timesteps."""
    embedding_dim = int(embedding_dim)
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
    if float(max_period) <= 0.0:
        raise ValueError(f"max_period must be positive, got {max_period}")
    if timesteps.ndim != 1:
        raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")

    if dtype is None:
        dtype = timesteps.dtype if timesteps.is_floating_point() else torch.get_default_dtype()
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise ValueError(f"dtype must be a floating point dtype, got {dtype}")

    half_dim = embedding_dim // 2
    timesteps = timesteps.to(dtype=dtype)
    if timesteps.is_floating_point() and not torch.isfinite(timesteps).all():
        raise ValueError("timesteps contains non-finite values")

    if half_dim == 0:
        return torch.zeros((timesteps.shape[0], embedding_dim), dtype=dtype, device=timesteps.device)

    frequencies = torch.exp(
        -math.log(float(max_period))
        * torch.arange(half_dim, dtype=dtype, device=timesteps.device)
        / float(half_dim)
    )
    angles = timesteps[:, None] * frequencies[None, :]
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if embedding_dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding used by diffusion denoisers."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        max_period: float = 10_000.0,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        embedding_dim = int(embedding_dim)
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if float(max_period) <= 0.0:
            raise ValueError(f"max_period must be positive, got {max_period}")
        if dtype is not None and not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError(f"dtype must be a floating point dtype, got {dtype}")
        self.embedding_dim = embedding_dim
        self.max_period = float(max_period)
        self.dtype = dtype

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return sinusoidal_timestep_embedding(
            timesteps,
            self.embedding_dim,
            max_period=self.max_period,
            dtype=self.dtype,
        )


__all__ = ["SinusoidalTimeEmbedding", "sinusoidal_timestep_embedding"]
