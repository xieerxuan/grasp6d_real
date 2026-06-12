from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from grasp6d_real.model.representation.grasp_repr import (
    control_point_distance,
    grasp_repr_with_width_to_control_points,
)


@dataclass(frozen=True)
class CVAELossOutput:
    loss: torch.Tensor
    reconstruction_loss: torch.Tensor
    kl_loss: torch.Tensor
    predicted_control_points: torch.Tensor
    target_control_points: torch.Tensor


class CVAELoss(torch.nn.Module):
    """Control-point reconstruction loss with KL regularization."""

    def __init__(
        self,
        *,
        kl_weight: float = 0.01,
        reconstruction_reduction: str = "mean",
        reconstruction_loss_type: str = "l1",
        smooth_l1_beta: float = 0.01,
    ) -> None:
        super().__init__()
        if float(kl_weight) < 0.0:
            raise ValueError(f"kl_weight must be non-negative, got {kl_weight}")
        if reconstruction_reduction not in {"mean", "sum"}:
            raise ValueError(
                "reconstruction_reduction must be 'mean' or 'sum', "
                f"got {reconstruction_reduction!r}"
            )
        if reconstruction_loss_type not in {"l1", "euclidean", "mse", "smooth_l1"}:
            raise ValueError(
                "reconstruction_loss_type must be one of "
                "'l1', 'euclidean', 'mse', or 'smooth_l1', "
                f"got {reconstruction_loss_type!r}"
            )
        if float(smooth_l1_beta) <= 0.0:
            raise ValueError(f"smooth_l1_beta must be positive, got {smooth_l1_beta}")
        self.kl_weight = float(kl_weight)
        self.reconstruction_reduction = reconstruction_reduction
        self.reconstruction_loss_type = reconstruction_loss_type
        self.smooth_l1_beta = float(smooth_l1_beta)

    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if mu.shape != logvar.shape:
            raise ValueError(f"mu and logvar must share the same shape, got {tuple(mu.shape)} and {tuple(logvar.shape)}")
        return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)

    @staticmethod
    def _broadcast_param(
        value: float | torch.Tensor,
        *,
        batch_shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
        try:
            return torch.broadcast_to(tensor, tuple(batch_shape))
        except RuntimeError as exc:
            raise ValueError(f"{name} cannot broadcast to batch shape {tuple(batch_shape)}") from exc

    def _reconstruction_per_sample(
        self,
        predicted_control_points: torch.Tensor,
        target_control_points: torch.Tensor,
    ) -> torch.Tensor:
        if self.reconstruction_loss_type == "euclidean":
            return control_point_distance(
                predicted_control_points,
                target_control_points,
                reduction="mean",
            )

        if self.reconstruction_loss_type == "mse":
            per_coord = (predicted_control_points - target_control_points).pow(2)
            return per_coord.mean(dim=(-1, -2))

        if self.reconstruction_loss_type == "l1":
            per_coord = (predicted_control_points - target_control_points).abs()
            return per_coord.mean(dim=(-1, -2))

        per_coord = F.smooth_l1_loss(
            predicted_control_points,
            target_control_points,
            reduction="none",
            beta=self.smooth_l1_beta,
        )
        return per_coord.mean(dim=(-1, -2))

    def forward(
        self,
        grasp_pred: torch.Tensor,
        grasp_target: torch.Tensor,
        *,
        depth: float | torch.Tensor,
        height: float | torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> CVAELossOutput:
        if grasp_pred.shape != grasp_target.shape:
            raise ValueError(
                f"grasp_pred and grasp_target must share the same shape, got "
                f"{tuple(grasp_pred.shape)} and {tuple(grasp_target.shape)}"
            )
        if grasp_pred.shape[-1] != 10:
            raise ValueError(f"grasp tensors must have shape [..., 10], got {tuple(grasp_pred.shape)}")
        batch_shape = grasp_pred.shape[:-1]
        depth_tensor = self._broadcast_param(
            depth,
            batch_shape=batch_shape,
            dtype=grasp_pred.dtype,
            device=grasp_pred.device,
            name="depth",
        )
        height_tensor = self._broadcast_param(
            height,
            batch_shape=batch_shape,
            dtype=grasp_pred.dtype,
            device=grasp_pred.device,
            name="height",
        )

        predicted_control_points = grasp_repr_with_width_to_control_points(
            grasp_pred,
            depth=depth_tensor,
            height=height_tensor,
        )
        target_control_points = grasp_repr_with_width_to_control_points(
            grasp_target,
            depth=depth_tensor,
            height=height_tensor,
        )

        reconstruction_per_sample = self._reconstruction_per_sample(
            predicted_control_points,
            target_control_points,
        )
        kl_per_sample = self.kl_divergence(mu, logvar)

        if self.reconstruction_reduction == "sum":
            reconstruction_loss = reconstruction_per_sample.sum()
            kl_loss = kl_per_sample.sum()
        else:
            reconstruction_loss = reconstruction_per_sample.mean()
            kl_loss = kl_per_sample.mean()
        loss = reconstruction_loss + self.kl_weight * kl_loss

        return CVAELossOutput(
            loss=loss,
            reconstruction_loss=reconstruction_loss,
            kl_loss=kl_loss,
            predicted_control_points=predicted_control_points,
            target_control_points=target_control_points,
        )


__all__ = ["CVAELoss", "CVAELossOutput"]
