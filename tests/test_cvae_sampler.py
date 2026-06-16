from __future__ import annotations

import torch

from grasp6d_real.model.cvae import CVAEDecoder, CVAESampler
from grasp6d_real.model.encoder import PointNetEncoder


def _make_encoder() -> PointNetEncoder:
    return PointNetEncoder(
        hidden_dims=(16, 16, 32, 32),
        global_feature_dim=64,
        use_batch_norm=False,
        enable_input_transform=False,
        enable_feature_transform=False,
    )


def test_cvae_decoder_returns_expected_shape() -> None:
    decoder = CVAEDecoder(
        point_encoder=PointNetEncoder(
            input_dim=11,
            hidden_dims=(16, 16, 32, 32),
            global_feature_dim=64,
            use_batch_norm=False,
            enable_input_transform=False,
            enable_feature_transform=False,
        ),
        latent_dim=8,
        grasp_dim=10,
        hidden_dims=(32, 16),
    )
    points = torch.randn(4, 96, 3, dtype=torch.float32)
    latent = torch.randn(4, 8, dtype=torch.float32)

    grasp = decoder(points, latent)

    assert tuple(grasp.shape) == (4, 10)
    assert torch.isfinite(grasp).all()
    assert torch.all(grasp[:, 9] >= 0.003)
    assert torch.all(grasp[:, 9] <= 0.08)


def test_cvae_sampler_forward_with_posterior_returns_grasp_mu_logvar() -> None:
    sampler = CVAESampler(
        encoder=_make_encoder(),
        latent_dim=8,
        grasp_dim=10,
        posterior_hidden_dims=(32, 16),
        decoder_hidden_dims=(32, 16),
    )
    points = torch.randn(3, 128, 3, dtype=torch.float32)
    grasp = torch.randn(3, 10, dtype=torch.float32)

    output = sampler(points, grasp=grasp)

    assert tuple(output.grasp_pred.shape) == (3, 10)
    assert tuple(output.mu.shape) == (3, 8)
    assert tuple(output.logvar.shape) == (3, 8)
    assert tuple(output.latent.shape) == (3, 8)
    assert tuple(output.object_feature.shape) == (3, 64)
    assert torch.isfinite(output.grasp_pred).all()
    assert torch.all(output.grasp_pred[:, 9] >= sampler.width_min)
    assert torch.all(output.grasp_pred[:, 9] <= sampler.width_max)
    assert torch.isfinite(output.mu).all()
    assert torch.isfinite(output.logvar).all()


def test_cvae_sampler_forward_without_grasp_uses_prior_sample() -> None:
    sampler = CVAESampler(
        encoder=_make_encoder(),
        latent_dim=8,
        grasp_dim=10,
        posterior_hidden_dims=(32, 16),
        decoder_hidden_dims=(32, 16),
    )
    points = torch.randn(2, 96, 3, dtype=torch.float32)

    output = sampler(points)

    assert tuple(output.grasp_pred.shape) == (2, 10)
    assert torch.allclose(output.mu, torch.zeros_like(output.mu))
    assert torch.allclose(output.logvar, torch.zeros_like(output.logvar))


def test_cvae_sampler_sample_returns_requested_number_of_grasps() -> None:
    sampler = CVAESampler(
        encoder=_make_encoder(),
        latent_dim=8,
        grasp_dim=10,
        posterior_hidden_dims=(32, 16),
        decoder_hidden_dims=(32, 16),
    )
    points = torch.randn(2, 64, 3, dtype=torch.float32)

    sampled = sampler.sample(points, num_samples=5)

    assert tuple(sampled.shape) == (2, 5, 10)
    assert torch.isfinite(sampled).all()
    assert torch.all(sampled[..., 9] >= sampler.width_min)
    assert torch.all(sampled[..., 9] <= sampler.width_max)


def test_cvae_sampler_supports_single_sample_inputs() -> None:
    sampler = CVAESampler(
        encoder=_make_encoder(),
        latent_dim=8,
        grasp_dim=10,
        posterior_hidden_dims=(32, 16),
        decoder_hidden_dims=(32, 16),
    )
    points = torch.randn(64, 3, dtype=torch.float32)
    grasp = torch.randn(10, dtype=torch.float32)

    output = sampler(points, grasp=grasp)

    assert tuple(output.grasp_pred.shape) == (10,)
    assert tuple(output.mu.shape) == (8,)
    assert tuple(output.logvar.shape) == (8,)
