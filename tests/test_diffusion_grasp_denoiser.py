from __future__ import annotations

import pytest
import torch

from grasp6d_real.model.diffusion import GraspDenoiser
from grasp6d_real.model.encoder import PointNetEncoder


def _make_denoiser() -> GraspDenoiser:
    encoder = PointNetEncoder(
        hidden_dims=(16, 16, 32, 32),
        global_feature_dim=64,
        use_batch_norm=False,
        enable_input_transform=False,
        enable_feature_transform=False,
    )
    return GraspDenoiser(
        encoder=encoder,
        time_embedding_dim=32,
        grasp_embedding_dim=32,
        denoiser_hidden_dims=(128, 64),
    )


def test_grasp_denoiser_outputs_batched_10d_epsilon_and_backpropagates() -> None:
    model = _make_denoiser()
    points = torch.randn(4, 32, 3)
    x_t = torch.randn(4, 10, requires_grad=True)
    timesteps = torch.tensor([0, 3, 7, 15], dtype=torch.long)

    eps_pred = model(points, x_t, timesteps)
    loss = eps_pred.pow(2).mean()
    loss.backward()

    assert tuple(eps_pred.shape) == (4, 10)
    assert torch.isfinite(eps_pred).all()
    assert x_t.grad is not None
    assert torch.isfinite(x_t.grad).all()
    assert any(param.grad is not None for param in model.parameters())


def test_grasp_denoiser_accepts_point_mask() -> None:
    model = _make_denoiser()
    points = torch.randn(2, 8, 3)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, False, False, False, False, False],
        ]
    )
    x_t = torch.randn(2, 10)
    timesteps = torch.tensor([1, 2], dtype=torch.long)

    eps_pred = model(points, x_t, timesteps, mask=mask)

    assert tuple(eps_pred.shape) == (2, 10)
    assert torch.isfinite(eps_pred).all()


def test_grasp_denoiser_rejects_mismatched_batch_shapes() -> None:
    model = _make_denoiser()

    with pytest.raises(ValueError, match="timesteps batch size"):
        model(torch.randn(2, 8, 3), torch.randn(2, 10), torch.tensor([1]))

    with pytest.raises(ValueError, match="x_t must have shape"):
        model(torch.randn(2, 8, 3), torch.randn(2, 9), torch.tensor([1, 2]))
