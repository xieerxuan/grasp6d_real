from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from grasp6d_real.common.rotation import project_rotation_6d
from grasp6d_real.model.diffusion.diffusion_loss import DiffusionLoss, DiffusionLossOutput
from grasp6d_real.model.diffusion.grasp_denoiser import GraspDenoiser
from grasp6d_real.model.diffusion.grasp_normalizer import GRASP_DIM, GraspNormalizer
from grasp6d_real.model.diffusion.noise_schedule import DDPMNoiseSchedule
from grasp6d_real.model.encoder import PointNetEncoder


@dataclass(frozen=True)
class DiffusionGraspSamplerOutput:
    loss: torch.Tensor
    eps_pred: torch.Tensor
    x0: torch.Tensor
    x_t: torch.Tensor
    noise: torch.Tensor
    timesteps: torch.Tensor
    x0_pred: torch.Tensor
    loss_output: DiffusionLossOutput


class DiffusionGraspSampler(nn.Module):
    """PointNet-conditioned DDPM sampler for 10D grasp diffusion."""

    def __init__(
        self,
        *,
        encoder: PointNetEncoder,
        schedule: DDPMNoiseSchedule | None = None,
        normalizer: GraspNormalizer | None = None,
        criterion: DiffusionLoss | None = None,
        grasp_dim: int = GRASP_DIM,
        time_embedding_dim: int = 128,
        grasp_embedding_dim: int = 128,
        denoiser_hidden_dims: Sequence[int] = (1024, 512, 512, 256),
        dropout: float = 0.0,
        num_train_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        prediction_type: str = "epsilon",
        width_min: float = 0.0,
        width_max: float = 0.08,
        gripper_depth: float = 0.02,
        gripper_height: float = 0.02,
    ) -> None:
        super().__init__()
        if int(grasp_dim) != GRASP_DIM:
            raise ValueError(f"DiffusionGraspSampler supports grasp_dim={GRASP_DIM}, got {grasp_dim}")

        self.grasp_dim = int(grasp_dim)
        self.normalizer = normalizer if normalizer is not None else (
            criterion.normalizer if criterion is not None else GraspNormalizer()
        )
        self.schedule = schedule if schedule is not None else (
            criterion.schedule
            if criterion is not None
            else DDPMNoiseSchedule(
                num_train_timesteps=int(num_train_timesteps),
                beta_schedule=str(beta_schedule),
            )
        )
        self.denoiser = GraspDenoiser(
            encoder=encoder,
            grasp_dim=self.grasp_dim,
            time_embedding_dim=int(time_embedding_dim),
            grasp_embedding_dim=int(grasp_embedding_dim),
            denoiser_hidden_dims=denoiser_hidden_dims,
            dropout=float(dropout),
        )
        self.criterion = criterion if criterion is not None else DiffusionLoss(
            schedule=self.schedule,
            normalizer=self.normalizer,
            prediction_type=str(prediction_type),
            width_min=float(width_min),
            width_max=float(width_max),
            gripper_depth=float(gripper_depth),
            gripper_height=float(gripper_height),
        )

        if self.criterion.schedule is not self.schedule:
            raise ValueError("criterion.schedule must be the same schedule used by DiffusionGraspSampler")
        if self.criterion.normalizer is not self.normalizer:
            raise ValueError("criterion.normalizer must be the same normalizer used by DiffusionGraspSampler")

    @staticmethod
    def _ensure_batched_grasp(grasp: torch.Tensor) -> torch.Tensor:
        if grasp.ndim == 1:
            grasp = grasp.unsqueeze(0)
        if not torch.is_floating_point(grasp):
            raise ValueError(f"grasp must be a floating point tensor, got {grasp.dtype}")
        if grasp.ndim != 2 or grasp.shape[1] != GRASP_DIM:
            raise ValueError(f"grasp must have shape [B, {GRASP_DIM}] or [{GRASP_DIM}], got {tuple(grasp.shape)}")
        if not torch.isfinite(grasp).all():
            raise ValueError("grasp contains non-finite values")
        return grasp

    @staticmethod
    def _ensure_batched_points(
        points: torch.Tensor,
        *,
        mask: torch.Tensor | None,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if points.ndim == 2:
            points = points.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
        if points.ndim != 3:
            raise ValueError(f"points must have shape [B, N, C] or [N, C], got {tuple(points.shape)}")
        if points.shape[0] != batch_size:
            raise ValueError(f"points and grasp batch size must match, got {points.shape[0]} and {batch_size}")
        if mask is not None and (mask.ndim != 2 or mask.shape[0] != batch_size):
            raise ValueError(f"mask must have shape [B, N] or [N], got {tuple(mask.shape)}")
        return points, mask

    @staticmethod
    def _ensure_sampling_points(
        points: torch.Tensor,
        *,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        if not torch.is_floating_point(points):
            raise ValueError(f"points must be a floating point tensor, got {points.dtype}")
        squeeze_batch = points.ndim == 2
        if squeeze_batch:
            points = points.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
        if points.ndim != 3:
            raise ValueError(f"points must have shape [B, N, C] or [N, C], got {tuple(points.shape)}")
        if mask is not None and (mask.ndim != 2 or mask.shape[0] != points.shape[0]):
            raise ValueError(f"mask must have shape [B, N] or [N], got {tuple(mask.shape)}")
        return points, mask, squeeze_batch

    def _repeat_sampling_condition(
        self,
        points: torch.Tensor,
        *,
        mask: torch.Tensor | None,
        num_samples: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, num_points, point_dim = points.shape
        repeated_points = points.unsqueeze(1).expand(batch_size, num_samples, num_points, point_dim)
        repeated_points = repeated_points.reshape(batch_size * num_samples, num_points, point_dim)
        repeated_mask = None
        if mask is not None:
            repeated_mask = mask.unsqueeze(1).expand(batch_size, num_samples, mask.shape[1])
            repeated_mask = repeated_mask.reshape(batch_size * num_samples, mask.shape[1])
        return repeated_points, repeated_mask

    def _postprocess_grasps(self, grasps: torch.Tensor) -> torch.Tensor:
        """Project sampled grasps back to a valid 10D grasp representation."""
        if not torch.is_floating_point(grasps):
            raise ValueError(f"grasps must be a floating point tensor, got {grasps.dtype}")
        if grasps.ndim < 1 or grasps.shape[-1] != GRASP_DIM:
            raise ValueError(f"grasps must have shape [..., {GRASP_DIM}], got {tuple(grasps.shape)}")

        original_shape = grasps.shape
        flat = grasps.reshape(-1, GRASP_DIM)
        flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)

        translation = flat[:, 0:3]
        rotation_6d = flat[:, 3:9]
        rotation_scale = rotation_6d.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        rotation_6d = project_rotation_6d(rotation_6d / rotation_scale)
        width = flat[:, 9:10].clamp(min=self.criterion.width_min, max=self.criterion.width_max)

        postprocessed = torch.cat([translation, rotation_6d, width], dim=-1)
        postprocessed = torch.nan_to_num(postprocessed, nan=0.0, posinf=0.0, neginf=0.0)
        return postprocessed.reshape(original_shape)

    def _ddpm_previous_sample(
        self,
        x_t: torch.Tensor,
        eps_pred: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        beta_t = self.schedule._extract(self.schedule.betas, timesteps, x_t)
        alpha_t = self.schedule._extract(self.schedule.alphas, timesteps, x_t)
        alpha_bar_t = self.schedule._extract(self.schedule.alpha_bars, timesteps, x_t)

        previous_timesteps = torch.clamp(timesteps - 1, min=0)
        alpha_bar_prev = self.schedule._extract(self.schedule.alpha_bars, previous_timesteps, x_t)
        alpha_bar_prev = torch.where(
            (timesteps > 0).reshape((-1,) + (1,) * (x_t.ndim - 1)),
            alpha_bar_prev,
            torch.ones_like(alpha_bar_prev),
        )

        mean = (x_t - beta_t / torch.sqrt((1.0 - alpha_bar_t).clamp_min(1.0e-20)) * eps_pred) / torch.sqrt(alpha_t)
        posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp_min(1.0e-20)
        posterior_variance = posterior_variance.clamp_min(0.0)

        nonzero_mask = (timesteps > 0).reshape((-1,) + (1,) * (x_t.ndim - 1)).to(dtype=x_t.dtype)
        noise = torch.randn(
            x_t.shape,
            dtype=x_t.dtype,
            device=x_t.device,
            generator=generator,
        )
        return mean + nonzero_mask * torch.sqrt(posterior_variance) * noise

    def _make_ddim_timesteps(self, num_inference_steps: int | None) -> torch.Tensor:
        if num_inference_steps is None:
            num_inference_steps = min(50, self.schedule.num_train_timesteps)
        num_inference_steps = int(num_inference_steps)
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        if num_inference_steps > self.schedule.num_train_timesteps:
            raise ValueError(
                "num_inference_steps must be <= num_train_timesteps, "
                f"got {num_inference_steps} > {self.schedule.num_train_timesteps}"
            )
        return torch.linspace(
            self.schedule.num_train_timesteps - 1,
            0,
            steps=num_inference_steps,
            dtype=torch.float64,
        ).round().to(dtype=torch.long)

    def _ddim_previous_sample(
        self,
        x_t: torch.Tensor,
        eps_pred: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        previous_timestep: int,
        eta: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        alpha_bar_t = self.schedule._extract(self.schedule.alpha_bars, timesteps, x_t)
        if previous_timestep >= 0:
            previous_timesteps = torch.full_like(timesteps, int(previous_timestep))
            alpha_bar_prev = self.schedule._extract(self.schedule.alpha_bars, previous_timesteps, x_t)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_t)

        x0_pred = self.schedule.predict_x0_from_eps(x_t, eps_pred, timesteps)
        variance = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp_min(1.0e-20)
        variance = variance * (1.0 - alpha_bar_t / alpha_bar_prev.clamp_min(1.0e-20))
        sigma = float(eta) * torch.sqrt(variance.clamp_min(0.0))
        direction_scale = torch.sqrt((1.0 - alpha_bar_prev - sigma.square()).clamp_min(0.0))
        x_prev = torch.sqrt(alpha_bar_prev) * x0_pred + direction_scale * eps_pred

        if float(eta) > 0.0 and previous_timestep >= 0:
            noise = torch.randn(
                x_t.shape,
                dtype=x_t.dtype,
                device=x_t.device,
                generator=generator,
            )
            x_prev = x_prev + sigma * noise
        return x_prev

    def forward(
        self,
        points: torch.Tensor,
        *,
        grasp: torch.Tensor,
        mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> DiffusionGraspSamplerOutput:
        grasp = self._ensure_batched_grasp(grasp)
        points, mask = self._ensure_batched_points(points, mask=mask, batch_size=grasp.shape[0])

        x0 = self.normalizer.normalize(grasp)
        if timesteps is None:
            timesteps = self.criterion.sample_timesteps(x0.shape[0], device=x0.device)
        else:
            timesteps = timesteps.to(device=x0.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x0)
        else:
            noise = noise.to(device=x0.device, dtype=x0.dtype)
        x_t = self.schedule.add_noise(x0, noise, timesteps)
        eps_pred = self.denoiser(points, x_t, timesteps, mask=mask)
        loss_output = self.criterion(
            eps_pred=eps_pred,
            x0=x0,
            x_t=x_t,
            noise=noise,
            timesteps=timesteps,
        )
        return DiffusionGraspSamplerOutput(
            loss=loss_output.loss,
            eps_pred=eps_pred,
            x0=x0,
            x_t=loss_output.x_t,
            noise=loss_output.noise,
            timesteps=loss_output.timesteps,
            x0_pred=loss_output.x0_pred,
            loss_output=loss_output,
        )

    @torch.no_grad()
    def sample(
        self,
        points: torch.Tensor,
        *,
        num_samples: int = 1,
        mask: torch.Tensor | None = None,
        method: str = "ddpm",
        num_inference_steps: int | None = None,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if int(num_samples) <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        method = str(method).lower()
        if method not in {"ddpm", "ddim"}:
            raise ValueError(f"unsupported sampling method {method!r}; expected 'ddpm' or 'ddim'")
        if float(eta) < 0.0:
            raise ValueError(f"eta must be non-negative, got {eta}")
        if method == "ddpm" and num_inference_steps is not None:
            expected_steps = self.schedule.num_train_timesteps
            if int(num_inference_steps) != expected_steps:
                raise ValueError(
                    "num_inference_steps for DDPM must match num_train_timesteps; "
                    f"got {num_inference_steps}, expected {expected_steps}"
                )

        points, mask, squeeze_batch = self._ensure_sampling_points(points, mask=mask)
        num_samples = int(num_samples)
        batch_size = points.shape[0]
        repeated_points, repeated_mask = self._repeat_sampling_condition(
            points,
            mask=mask,
            num_samples=num_samples,
        )

        x_t = torch.randn(
            batch_size * num_samples,
            self.grasp_dim,
            dtype=points.dtype,
            device=points.device,
            generator=generator,
        )
        if method == "ddpm":
            for timestep in range(self.schedule.num_train_timesteps - 1, -1, -1):
                timesteps = torch.full(
                    (x_t.shape[0],),
                    timestep,
                    dtype=torch.long,
                    device=x_t.device,
                )
                eps_pred = self.denoiser(repeated_points, x_t, timesteps, mask=repeated_mask)
                x_t = self._ddpm_previous_sample(
                    x_t,
                    eps_pred,
                    timesteps,
                    generator=generator,
                )
                if not torch.isfinite(x_t).all():
                    raise ValueError(f"DDPM sampling produced non-finite values at timestep {timestep}")
        else:
            ddim_timesteps = self._make_ddim_timesteps(num_inference_steps).to(device=x_t.device)
            for step_index, timestep_tensor in enumerate(ddim_timesteps):
                timestep = int(timestep_tensor.item())
                previous_timestep = (
                    int(ddim_timesteps[step_index + 1].item())
                    if step_index + 1 < len(ddim_timesteps)
                    else -1
                )
                timesteps = torch.full(
                    (x_t.shape[0],),
                    timestep,
                    dtype=torch.long,
                    device=x_t.device,
                )
                eps_pred = self.denoiser(repeated_points, x_t, timesteps, mask=repeated_mask)
                x_t = self._ddim_previous_sample(
                    x_t,
                    eps_pred,
                    timesteps,
                    previous_timestep=previous_timestep,
                    eta=float(eta),
                    generator=generator,
                )
                if not torch.isfinite(x_t).all():
                    raise ValueError(f"DDIM sampling produced non-finite values at timestep {timestep}")

        grasps = self.normalizer.unnormalize(x_t).reshape(batch_size, num_samples, self.grasp_dim)
        if not torch.isfinite(grasps).all():
            raise ValueError(f"{method.upper()} sampling produced non-finite grasps")
        grasps = self._postprocess_grasps(grasps)
        if squeeze_batch:
            return grasps.squeeze(0)
        return grasps


__all__ = ["DiffusionGraspSampler", "DiffusionGraspSamplerOutput"]
