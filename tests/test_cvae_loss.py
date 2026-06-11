from __future__ import annotations

import torch

from grasp6d_real.model.cvae import CVAELoss
from grasp6d_real.model.representation import grasp_repr_with_width_to_control_points


def _example_grasps() -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.tensor(
        [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.08]],
        dtype=torch.float32,
    )
    pred = target.clone()
    pred[..., 0] = 0.03
    pred[..., 9] = 0.04
    return pred, target


def test_cvae_loss_is_zero_when_prediction_matches_target_and_kl_is_zero() -> None:
    criterion = CVAELoss(kl_weight=0.1)
    grasp = torch.tensor(
        [
            [0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.05],
            [-0.1, 0.2, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.08],
        ],
        dtype=torch.float32,
    )
    zeros = torch.zeros(2, 4, dtype=torch.float32)

    output = criterion(
        grasp,
        grasp,
        depth=torch.tensor([0.03, 0.04], dtype=torch.float32),
        height=torch.tensor([0.02, 0.025], dtype=torch.float32),
        mu=zeros,
        logvar=zeros,
    )

    assert torch.allclose(output.reconstruction_loss, torch.tensor(0.0), atol=1.0e-7)
    assert torch.allclose(output.kl_loss, torch.tensor(0.0), atol=1.0e-7)
    assert torch.allclose(output.loss, torch.tensor(0.0), atol=1.0e-7)


def test_cvae_loss_defaults_to_l1_control_point_reconstruction() -> None:
    criterion = CVAELoss(kl_weight=0.0)
    pred, target = _example_grasps()
    zeros = torch.zeros(1, 2, dtype=torch.float32)

    output = criterion(
        pred,
        target,
        depth=0.03,
        height=0.02,
        mu=zeros,
        logvar=zeros,
    )

    predicted_control_points = grasp_repr_with_width_to_control_points(pred, depth=0.03, height=0.02)
    target_control_points = grasp_repr_with_width_to_control_points(target, depth=0.03, height=0.02)
    expected_l1 = (predicted_control_points - target_control_points).abs().mean()

    assert torch.allclose(output.reconstruction_loss, expected_l1, atol=1.0e-7)


def test_cvae_loss_supports_multiple_reconstruction_loss_types() -> None:
    pred, target = _example_grasps()
    mu = torch.tensor([[0.3, -0.1]], dtype=torch.float32)
    logvar = torch.tensor([[0.2, -0.4]], dtype=torch.float32)
    expected_kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    predicted_control_points = grasp_repr_with_width_to_control_points(pred, depth=0.03, height=0.02)
    target_control_points = grasp_repr_with_width_to_control_points(target, depth=0.03, height=0.02)
    delta = predicted_control_points - target_control_points

    criteria = {
        "l1": ((delta.abs().mean()), CVAELoss(kl_weight=0.5, reconstruction_loss_type="l1")),
        "mse": ((delta.pow(2).mean()), CVAELoss(kl_weight=0.5, reconstruction_loss_type="mse")),
        "euclidean": (
            torch.linalg.norm(delta, dim=-1).mean(),
            CVAELoss(kl_weight=0.5, reconstruction_loss_type="euclidean"),
        ),
        "smooth_l1": (
            torch.nn.functional.smooth_l1_loss(
                predicted_control_points,
                target_control_points,
                reduction="mean",
                beta=0.01,
            ),
            CVAELoss(kl_weight=0.5, reconstruction_loss_type="smooth_l1", smooth_l1_beta=0.01),
        ),
    }

    for expected_recon, criterion in criteria.values():
        output = criterion(
            pred,
            target,
            depth=0.03,
            height=0.02,
            mu=mu,
            logvar=logvar,
        )

        assert torch.allclose(output.reconstruction_loss, expected_recon, atol=1.0e-7)
        assert torch.allclose(output.kl_loss, expected_kl, atol=1.0e-7)
        assert torch.allclose(output.loss, expected_recon + 0.5 * expected_kl, atol=1.0e-7)
        assert tuple(output.predicted_control_points.shape) == (1, 11, 3)
        assert tuple(output.target_control_points.shape) == (1, 11, 3)
