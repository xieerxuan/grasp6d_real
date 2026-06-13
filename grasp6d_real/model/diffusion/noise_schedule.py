from __future__ import annotations

import math

import torch
from torch import nn


def make_beta_schedule(
    *,
    num_train_timesteps: int,
    beta_schedule: str = "cosine",
    beta_start: float = 1.0e-4,
    beta_end: float = 2.0e-2,
    cosine_s: float = 0.008,
    max_beta: float = 0.999,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create a DDPM beta schedule."""
    num_train_timesteps = int(num_train_timesteps)
    if num_train_timesteps <= 0:
        raise ValueError(f"num_train_timesteps must be positive, got {num_train_timesteps}")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"dtype must be a floating point dtype, got {dtype}")

    if beta_schedule == "linear":
        if not 0.0 < float(beta_start) < float(beta_end) < 1.0:
            raise ValueError(
                "linear beta schedule requires 0 < beta_start < beta_end < 1, "
                f"got beta_start={beta_start}, beta_end={beta_end}"
            )
        return torch.linspace(
            float(beta_start),
            float(beta_end),
            num_train_timesteps,
            dtype=dtype,
            device=device,
        )

    if beta_schedule == "cosine":
        if float(cosine_s) < 0.0:
            raise ValueError(f"cosine_s must be non-negative, got {cosine_s}")
        if not 0.0 < float(max_beta) < 1.0:
            raise ValueError(f"max_beta must be in (0, 1), got {max_beta}")

        steps = torch.arange(
            num_train_timesteps + 1,
            dtype=torch.float64,
            device=device,
        )
        t = steps / float(num_train_timesteps)
        alpha_bar = torch.cos((t + float(cosine_s)) / (1.0 + float(cosine_s)) * math.pi * 0.5).pow(2)
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        betas = torch.clamp(betas, min=1.0e-12, max=float(max_beta))
        return betas.to(dtype=dtype)

    raise ValueError(f"unsupported beta_schedule {beta_schedule!r}; expected 'linear' or 'cosine'")


class DDPMNoiseSchedule(nn.Module):
    """DDPM schedule buffers for forward noising in normalized grasp space."""

    def __init__(
        self,
        *,
        num_train_timesteps: int,
        beta_schedule: str = "cosine",
        beta_start: float = 1.0e-4,
        beta_end: float = 2.0e-2,
        cosine_s: float = 0.008,
        max_beta: float = 0.999,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        betas = make_beta_schedule(
            num_train_timesteps=num_train_timesteps,
            beta_schedule=beta_schedule,
            beta_start=beta_start,
            beta_end=beta_end,
            cosine_s=cosine_s,
            max_beta=max_beta,
            dtype=dtype,
        )
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        if not torch.isfinite(alpha_bars).all():
            raise ValueError("alpha_bars contains non-finite values")
        if torch.any(alpha_bars <= 0.0) or torch.any(alpha_bars > 1.0):
            raise ValueError("alpha_bars must stay in (0, 1]")

        self.num_train_timesteps = int(num_train_timesteps)
        self.beta_schedule = str(beta_schedule)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def _extract(self, values: torch.Tensor, timesteps: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")
        if target.ndim < 1:
            raise ValueError(f"target must have at least one dimension, got {tuple(target.shape)}")
        if target.shape[0] != timesteps.shape[0]:
            raise ValueError(
                "target and timesteps batch size must match, "
                f"got {target.shape[0]} and {timesteps.shape[0]}"
            )
        timesteps = timesteps.to(device=values.device, dtype=torch.long)
        if torch.any(timesteps < 0) or torch.any(timesteps >= self.num_train_timesteps):
            raise ValueError(
                f"timesteps must be in [0, {self.num_train_timesteps - 1}], "
                f"got min={int(timesteps.min())}, max={int(timesteps.max())}"
            )
        coeff = values.gather(0, timesteps)
        return coeff.reshape((-1,) + (1,) * (target.ndim - 1)).to(dtype=target.dtype, device=target.device)

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Sample x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * eps."""
        if x0.shape != noise.shape:
            raise ValueError(f"x0 and noise must share the same shape, got {tuple(x0.shape)} and {tuple(noise.shape)}")
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, timesteps, x0)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, timesteps, x0)
        return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise

    def predict_x0_from_eps(
        self,
        xt: torch.Tensor,
        eps: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Recover x_0 estimate from x_t and predicted epsilon."""
        if xt.shape != eps.shape:
            raise ValueError(f"xt and eps must share the same shape, got {tuple(xt.shape)} and {tuple(eps.shape)}")
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, timesteps, xt)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, timesteps, xt)
        return (xt - sqrt_one_minus_alpha_bar * eps) / sqrt_alpha_bar


__all__ = ["DDPMNoiseSchedule", "make_beta_schedule"]
