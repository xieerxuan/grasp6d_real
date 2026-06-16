from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.model.cvae.cvae_decoder import CVAEDecoder
from grasp6d_real.model.encoder import PointNetEncoder


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in hidden_dims)
    if len(dims) == 0:
        raise ValueError("hidden_dims must contain at least one layer size")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"hidden_dims must be positive, got {dims}")
    return dims


def _build_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    dims = (int(input_dim), *_validate_hidden_dims(hidden_dims), int(output_dim))
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
        layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True)])
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class CVAESamplerOutput:
    grasp_pred: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    latent: torch.Tensor
    object_feature: torch.Tensor


class CVAESampler(nn.Module):
    """PointNet-conditioned CVAE for `[t, rot6d, width]` grasp prediction."""

    def __init__(
        self,
        *,
        encoder: PointNetEncoder,
        latent_dim: int = 2,
        grasp_dim: int = 10,
        posterior_hidden_dims: Sequence[int] = (512, 256),
        decoder_hidden_dims: Sequence[int] = (512, 256),
        width_min: float = REAL_GRIPPER_WIDTH_MIN,
        width_max: float = REAL_GRIPPER_WIDTH_MAX,
    ) -> None:
        super().__init__()
        if int(latent_dim) <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if int(grasp_dim) <= 0:
            raise ValueError(f"grasp_dim must be positive, got {grasp_dim}")

        self.encoder = encoder
        self.feature_dim = int(encoder.output_dim)
        self.latent_dim = int(latent_dim)
        self.grasp_dim = int(grasp_dim)
        self.posterior_hidden_dims = _validate_hidden_dims(posterior_hidden_dims)
        self.decoder_hidden_dims = _validate_hidden_dims(decoder_hidden_dims)
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        if self.width_min > self.width_max:
            raise ValueError(f"width_min must be <= width_max, got {(self.width_min, self.width_max)}")

        self.posterior_encoder = self._clone_point_encoder(
            encoder,
            input_dim=int(encoder.input_dim + self.grasp_dim),
        )
        posterior_output_dim = self.latent_dim * 2
        self.posterior = _build_mlp(
            self.feature_dim,
            self.posterior_hidden_dims,
            posterior_output_dim,
        )
        self.decoder = CVAEDecoder(
            point_encoder=self._clone_point_encoder(
                encoder,
                input_dim=int(encoder.input_dim + self.latent_dim),
            ),
            latent_dim=self.latent_dim,
            grasp_dim=self.grasp_dim,
            hidden_dims=self.decoder_hidden_dims,
            width_min=self.width_min,
            width_max=self.width_max,
        )

    @staticmethod
    def _clone_point_encoder(template: PointNetEncoder, *, input_dim: int) -> PointNetEncoder:
        clone_fn = getattr(template, "clone_with_input_dim", None)
        if callable(clone_fn):
            return clone_fn(int(input_dim))
        return PointNetEncoder(
            input_dim=int(input_dim),
            hidden_dims=template.hidden_dims,
            global_feature_dim=template.global_feature_dim,
            use_batch_norm=template.use_batch_norm,
            enable_input_transform=bool(template.enable_input_transform and int(input_dim) == template.input_dim),
            enable_feature_transform=template.enable_feature_transform,
        )

    def encode_object(self, points: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(points, mask=mask)

    def encode_posterior(
        self,
        points: torch.Tensor,
        grasp: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
            squeeze_batch = True
        if grasp.ndim == 1:
            grasp = grasp.unsqueeze(0)

        if points.ndim != 3:
            raise ValueError(f"points must have shape [B, N, 3] or [N, 3], got {tuple(points.shape)}")
        if grasp.ndim != 2:
            raise ValueError(f"grasp must have shape [B, D], got {tuple(grasp.shape)}")
        if points.shape[0] != grasp.shape[0]:
            raise ValueError("points and grasp batch size must match")
        if grasp.shape[1] != self.grasp_dim:
            raise ValueError(f"grasp dim must match grasp_dim={self.grasp_dim}, got {tuple(grasp.shape)}")

        num_points = points.shape[1]
        grasp_tiled = grasp.unsqueeze(1).expand(-1, num_points, -1)
        posterior_input = torch.cat([points, grasp_tiled], dim=-1)
        posterior_feature = self.posterior_encoder(posterior_input, mask=mask)
        if posterior_feature.ndim == 1:
            posterior_feature = posterior_feature.unsqueeze(0)
        stats = self.posterior(posterior_feature)
        mu, logvar = torch.chunk(stats, chunks=2, dim=-1)
        if squeeze_batch:
            return mu.squeeze(0), logvar.squeeze(0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if mu.shape != logvar.shape:
            raise ValueError(f"mu and logvar must share the same shape, got {tuple(mu.shape)} and {tuple(logvar.shape)}")
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(
        self,
        points: torch.Tensor,
        latent: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decoder(points, latent, mask=mask)

    def forward(
        self,
        points: torch.Tensor,
        *,
        grasp: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> CVAESamplerOutput:
        object_feature = self.encode_object(points, mask=mask)
        if object_feature.ndim == 1:
            object_feature = object_feature.unsqueeze(0)
        batch_size = object_feature.shape[0]

        if latent is not None and latent.ndim == 1:
            latent = latent.unsqueeze(0)
        if grasp is not None and grasp.ndim == 1:
            grasp = grasp.unsqueeze(0)

        if latent is not None:
            if latent.ndim != 2 or latent.shape != (batch_size, self.latent_dim):
                raise ValueError(
                    f"latent must have shape [B, {self.latent_dim}], got {tuple(latent.shape)}"
                )
            mu = torch.zeros_like(latent)
            logvar = torch.zeros_like(latent)
            latent_sample = latent
        else:
            if grasp is None:
                latent_sample = torch.randn(
                    batch_size,
                    self.latent_dim,
                    dtype=object_feature.dtype,
                    device=object_feature.device,
                )
                mu = torch.zeros_like(latent_sample)
                logvar = torch.zeros_like(latent_sample)
            else:
                mu, logvar = self.encode_posterior(points, grasp, mask=mask)
                latent_sample = self.reparameterize(mu, logvar)

        grasp_pred = self.decode(points, latent_sample, mask=mask)
        return CVAESamplerOutput(
            grasp_pred=grasp_pred,
            mu=mu,
            logvar=logvar,
            latent=latent_sample,
            object_feature=object_feature,
        )

    @torch.no_grad()
    def sample(
        self,
        points: torch.Tensor,
        *,
        num_samples: int = 1,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(num_samples) <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        object_feature = self.encode_object(points, mask=mask)
        squeeze_batch = object_feature.ndim == 1
        if squeeze_batch:
            object_feature = object_feature.unsqueeze(0)
        batch_size = object_feature.shape[0]

        if points.ndim == 2:
            points = points.unsqueeze(0)
        if mask is not None and mask.ndim == 1:
            mask = mask.unsqueeze(0)

        repeated_points = points.unsqueeze(1).expand(batch_size, num_samples, points.shape[1], points.shape[2])
        repeated_points = repeated_points.reshape(batch_size * num_samples, points.shape[1], points.shape[2])
        repeated_mask = None
        if mask is not None:
            repeated_mask = mask.unsqueeze(1).expand(batch_size, num_samples, mask.shape[1]).reshape(
                batch_size * num_samples,
                mask.shape[1],
            )
        latent = torch.randn(
            batch_size * num_samples,
            self.latent_dim,
            dtype=object_feature.dtype,
            device=object_feature.device,
        )
        grasp_pred = self.decode(repeated_points, latent, mask=repeated_mask).reshape(
            batch_size,
            num_samples,
            self.grasp_dim,
        )
        if squeeze_batch:
            return grasp_pred.squeeze(0)
        return grasp_pred


__all__ = ["CVAESampler", "CVAESamplerOutput"]
