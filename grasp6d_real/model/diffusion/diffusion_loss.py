from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from grasp6d_real.common.rotation import project_rotation_6d
from grasp6d_real.model.diffusion.grasp_normalizer import GRASP_DIM, GraspNormalizer
from grasp6d_real.model.diffusion.noise_schedule import DDPMNoiseSchedule
from grasp6d_real.model.representation.grasp_repr import (
    DEFAULT_GRIPPER_HEIGHT,
    grasp_repr_with_width_to_control_points,
)


@dataclass(frozen=True)
class DiffusionLossOutput:
    loss: torch.Tensor
    eps_mse: torch.Tensor
    x0_pred: torch.Tensor
    x_t: torch.Tensor
    noise: torch.Tensor
    timesteps: torch.Tensor
    x0_l1: torch.Tensor
    translation_l1_x0: torch.Tensor
    width_l1_x0: torch.Tensor
    control_point_distance_x0: torch.Tensor


class DiffusionLoss(nn.Module):
    """DDPM epsilon-prediction loss with x0 reconstruction diagnostics."""

    def __init__(
        self,
        *,
        schedule: DDPMNoiseSchedule,
        normalizer: GraspNormalizer | None = None,
        prediction_type: str = "epsilon",
        width_min: float = 0.0,
        width_max: float = 0.08,
        gripper_depth: float = 0.02,
        gripper_height: float = DEFAULT_GRIPPER_HEIGHT,
    ) -> None:
        super().__init__()
        if prediction_type != "epsilon":
            raise ValueError(f"prediction_type currently supports only 'epsilon', got {prediction_type!r}")
        if float(width_min) > float(width_max):
            raise ValueError(f"width_min must be <= width_max, got {width_min} > {width_max}")
        if float(gripper_depth) <= 0.0:
            raise ValueError(f"gripper_depth must be positive, got {gripper_depth}")
        if float(gripper_height) <= 0.0:
            raise ValueError(f"gripper_height must be positive, got {gripper_height}")

        self.schedule = schedule
        self.normalizer = normalizer if normalizer is not None else GraspNormalizer()
        self.prediction_type = prediction_type
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        self.gripper_depth = float(gripper_depth)
        self.gripper_height = float(gripper_height)

    @staticmethod
    def _validate_grasp(name: str, value: torch.Tensor) -> None:
        if not torch.is_floating_point(value):
            raise ValueError(f"{name} must be a floating point tensor, got {value.dtype}")
        if value.ndim != 2 or value.shape[1] != GRASP_DIM:
            raise ValueError(f"{name} must have shape [B, {GRASP_DIM}], got {tuple(value.shape)}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")

    @staticmethod
    def _validate_timesteps(timesteps: torch.Tensor, *, batch_size: int) -> None:
        if timesteps.ndim != 1:
            raise ValueError(f"timesteps must have shape [B], got {tuple(timesteps.shape)}")
        if timesteps.shape[0] != batch_size:
            raise ValueError(f"timesteps batch size must be {batch_size}, got {timesteps.shape[0]}")

    def sample_timesteps(self, batch_size: int, *, device: torch.device) -> torch.Tensor:
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        return torch.randint(
            low=0,
            high=self.schedule.num_train_timesteps,
            size=(int(batch_size),),
            device=device,
            dtype=torch.long,
        )

    def project_grasp(self, grasp: torch.Tensor) -> torch.Tensor:
        self._validate_grasp("grasp", grasp)
        translation = grasp[:, 0:3]
        rotation_6d = project_rotation_6d(grasp[:, 3:9])
        width = grasp[:, 9:10].clamp(min=self.width_min, max=self.width_max)
        return torch.nan_to_num(torch.cat([translation, rotation_6d, width], dim=-1))

    def _control_point_distance(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        predicted_control_points = grasp_repr_with_width_to_control_points(
            predicted,
            depth=self.gripper_depth,
            height=self.gripper_height,
        )
        target_control_points = grasp_repr_with_width_to_control_points(
            target,
            depth=self.gripper_depth,
            height=self.gripper_height,
        )
        return torch.linalg.norm(predicted_control_points - target_control_points, dim=-1).mean()

    def forward(
        self,
        *,
        eps_pred: torch.Tensor,
        x0: torch.Tensor,
        x_t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> DiffusionLossOutput:
        self._validate_grasp("eps_pred", eps_pred)
        self._validate_grasp("x0", x0)
        if x0.shape != eps_pred.shape:
            raise ValueError(f"x0 and eps_pred must share shape, got {tuple(x0.shape)} and {tuple(eps_pred.shape)}")

        if timesteps is None:
            timesteps = self.sample_timesteps(x0.shape[0], device=x0.device)
        else:
            self._validate_timesteps(timesteps, batch_size=x0.shape[0])
            timesteps = timesteps.to(device=x0.device, dtype=torch.long)

        if noise is None:
            noise = torch.randn_like(x0)
        else:
            self._validate_grasp("noise", noise)
            if noise.shape != x0.shape:
                raise ValueError(f"noise and x0 must share shape, got {tuple(noise.shape)} and {tuple(x0.shape)}")
            noise = noise.to(device=x0.device, dtype=x0.dtype)

        if x_t is None:
            x_t = self.schedule.add_noise(x0, noise, timesteps)
        else:
            self._validate_grasp("x_t", x_t)
            if x_t.shape != x0.shape:
                raise ValueError(f"x_t and x0 must share shape, got {tuple(x_t.shape)} and {tuple(x0.shape)}")
            x_t = x_t.to(device=x0.device, dtype=x0.dtype)

        eps_mse = F.mse_loss(eps_pred, noise)
        x0_pred = self.schedule.predict_x0_from_eps(x_t, eps_pred, timesteps)
        x0_l1 = F.l1_loss(x0_pred, x0)

        x0_pred_denorm = self.project_grasp(self.normalizer.unnormalize(x0_pred))
        x0_denorm = self.project_grasp(self.normalizer.unnormalize(x0))
        translation_l1_x0 = F.l1_loss(x0_pred_denorm[:, 0:3], x0_denorm[:, 0:3])
        width_l1_x0 = F.l1_loss(x0_pred_denorm[:, 9:10], x0_denorm[:, 9:10])
        control_point_distance_x0 = self._control_point_distance(x0_pred_denorm, x0_denorm)

        if not torch.isfinite(eps_mse):
            raise ValueError("eps_mse is non-finite")
        if not torch.isfinite(x0_pred).all():
            raise ValueError("x0_pred contains non-finite values")

        return DiffusionLossOutput(
            loss=eps_mse,
            eps_mse=eps_mse,
            x0_pred=x0_pred,
            x_t=x_t,
            noise=noise,
            timesteps=timesteps,
            x0_l1=x0_l1,
            translation_l1_x0=translation_l1_x0,
            width_l1_x0=width_l1_x0,
            control_point_distance_x0=control_point_distance_x0,
        )


__all__ = ["DiffusionLoss", "DiffusionLossOutput"]
