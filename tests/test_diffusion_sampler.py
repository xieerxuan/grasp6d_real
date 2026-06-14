from __future__ import annotations

import pytest
import torch

from grasp6d_real.common.rotation import rotation_6d_to_matrix
from grasp6d_real.model.diffusion import DDPMNoiseSchedule, DiffusionGraspSampler, GraspNormalizer
from grasp6d_real.model.encoder import PointNetEncoder


def _make_encoder() -> PointNetEncoder:
    return PointNetEncoder(
        hidden_dims=(16, 16, 32, 32),
        global_feature_dim=64,
        use_batch_norm=False,
        enable_input_transform=False,
        enable_feature_transform=False,
    )


def _make_grasps() -> torch.Tensor:
    translation = torch.tensor(
        [
            [0.01, -0.02, 0.03],
            [0.04, 0.00, -0.01],
            [-0.02, 0.03, 0.02],
        ],
        dtype=torch.float32,
    )
    rot6d = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.707, 0.707, 0.0, -0.707, 0.707, 0.0],
        ],
        dtype=torch.float32,
    )
    width = torch.tensor([[0.02], [0.04], [0.06]], dtype=torch.float32)
    return torch.cat([translation, rot6d, width], dim=-1)


def _make_sampler(grasps: torch.Tensor) -> DiffusionGraspSampler:
    return DiffusionGraspSampler(
        encoder=_make_encoder(),
        schedule=DDPMNoiseSchedule(num_train_timesteps=16, beta_schedule="linear"),
        normalizer=GraspNormalizer.from_grasps(grasps),
        time_embedding_dim=32,
        grasp_embedding_dim=32,
        denoiser_hidden_dims=(128, 64),
    )


def _assert_valid_sample(sampled: torch.Tensor, *, sampler: DiffusionGraspSampler) -> None:
    assert torch.isfinite(sampled).all()
    rotation = rotation_6d_to_matrix(sampled[..., 3:9])
    identity = torch.eye(3, dtype=sampled.dtype, device=sampled.device).expand_as(rotation)
    assert torch.isfinite(rotation).all()
    assert torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1.0e-5)
    assert torch.all(sampled[..., 9] >= sampler.criterion.width_min)
    assert torch.all(sampled[..., 9] <= sampler.criterion.width_max)


def test_diffusion_grasp_sampler_forward_returns_loss_tensors_and_backpropagates() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)
    points = torch.randn(3, 32, 3)
    timesteps = torch.tensor([0, 5, 15], dtype=torch.long)
    noise = torch.randn_like(sampler.normalizer.normalize(grasps))

    output = sampler(points, grasp=grasps, timesteps=timesteps, noise=noise)
    output.loss.backward()

    expected_x0 = sampler.normalizer.normalize(grasps)
    expected_x_t = sampler.schedule.add_noise(expected_x0, noise, timesteps)
    assert output.loss.shape == ()
    assert output.eps_pred.shape == (3, 10)
    assert output.x0.shape == (3, 10)
    assert output.x_t.shape == (3, 10)
    assert output.noise.shape == (3, 10)
    assert output.timesteps.shape == (3,)
    assert output.x0_pred.shape == (3, 10)
    assert output.loss_output.loss is output.loss
    assert torch.allclose(output.x0, expected_x0)
    assert torch.allclose(output.x_t, expected_x_t)
    assert torch.equal(output.timesteps, timesteps)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.eps_pred).all()
    assert torch.isfinite(output.x0_pred).all()
    assert any(param.grad is not None for param in sampler.parameters())


def test_diffusion_grasp_sampler_forward_accepts_point_mask() -> None:
    grasps = _make_grasps()[:2]
    sampler = _make_sampler(grasps)
    points = torch.randn(2, 8, 3)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, False, False, False, False, False],
        ]
    )

    output = sampler(points, grasp=grasps, mask=mask)

    assert output.eps_pred.shape == (2, 10)
    assert output.timesteps.shape == (2,)
    assert torch.isfinite(output.loss)


def test_diffusion_grasp_sampler_forward_rejects_bad_batch_shapes() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)

    with pytest.raises(ValueError, match="points and grasp batch size"):
        sampler(torch.randn(2, 16, 3), grasp=grasps)

    with pytest.raises(ValueError, match="grasp must have shape"):
        sampler(torch.randn(3, 16, 3), grasp=torch.randn(3, 9))


def test_diffusion_grasp_sampler_postprocess_projects_rotation_and_clamps_width() -> None:
    grasps = _make_grasps()
    sampler = DiffusionGraspSampler(
        encoder=_make_encoder(),
        schedule=DDPMNoiseSchedule(num_train_timesteps=4, beta_schedule="linear"),
        normalizer=GraspNormalizer.from_grasps(grasps),
        width_min=0.01,
        width_max=0.05,
        time_embedding_dim=32,
        grasp_embedding_dim=32,
        denoiser_hidden_dims=(128, 64),
    )
    raw = torch.tensor(
        [
            [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [3.0, 4.0, 5.0, 1.0e20, 0.0, 0.0, 0.0, 1.0e20, 0.0, 0.2],
            [float("nan"), 0.0, 0.0, float("inf"), 0.0, 0.0, 0.0, 1.0, 0.0, float("-inf")],
        ],
        dtype=torch.float32,
    ).reshape(1, 3, 10)

    postprocessed = sampler._postprocess_grasps(raw)
    rotation = rotation_6d_to_matrix(postprocessed[..., 3:9])
    identity = torch.eye(3).expand_as(rotation)

    assert postprocessed.shape == raw.shape
    assert torch.isfinite(postprocessed).all()
    assert torch.isfinite(rotation).all()
    assert torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1.0e-5)
    assert torch.allclose(torch.linalg.det(rotation), torch.ones(1, 3), atol=1.0e-5)
    assert torch.all(postprocessed[..., 9] >= 0.01)
    assert torch.all(postprocessed[..., 9] <= 0.05)
    assert postprocessed[0, 0, 9].item() == pytest.approx(0.01)
    assert postprocessed[0, 1, 9].item() == pytest.approx(0.05)


def test_diffusion_grasp_sampler_ddpm_sample_returns_requested_single_point_cloud_shape() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)
    points = torch.randn(32, 3)
    generator = torch.Generator(device=points.device).manual_seed(7)

    sampled = sampler.sample(points, num_samples=4, method="ddpm", generator=generator)

    assert sampled.shape == (4, 10)
    _assert_valid_sample(sampled, sampler=sampler)


def test_diffusion_grasp_sampler_ddpm_sample_returns_requested_batched_shape_with_mask() -> None:
    grasps = _make_grasps()[:2]
    sampler = _make_sampler(grasps)
    points = torch.randn(2, 8, 3)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, False, False, False, False, False],
        ]
    )
    generator = torch.Generator(device=points.device).manual_seed(11)

    sampled = sampler.sample(points, num_samples=3, mask=mask, method="ddpm", generator=generator)

    assert sampled.shape == (2, 3, 10)
    _assert_valid_sample(sampled, sampler=sampler)


def test_diffusion_grasp_sampler_ddim_sample_returns_requested_single_point_cloud_shape() -> None:
    grasps = _make_grasps()
    sampler = DiffusionGraspSampler(
        encoder=_make_encoder(),
        schedule=DDPMNoiseSchedule(num_train_timesteps=50, beta_schedule="linear"),
        normalizer=GraspNormalizer.from_grasps(grasps),
        time_embedding_dim=32,
        grasp_embedding_dim=32,
        denoiser_hidden_dims=(128, 64),
    )
    points = torch.randn(16, 3)
    generator = torch.Generator(device=points.device).manual_seed(17)

    sampled = sampler.sample(points, num_samples=2, method="ddim", num_inference_steps=50, generator=generator)

    assert sampled.shape == (2, 10)
    _assert_valid_sample(sampled, sampler=sampler)


def test_diffusion_grasp_sampler_ddim_sample_returns_requested_batched_shape_with_mask() -> None:
    grasps = _make_grasps()[:2]
    sampler = _make_sampler(grasps)
    points = torch.randn(2, 8, 3)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, False, False, False, False, False],
        ]
    )
    generator = torch.Generator(device=points.device).manual_seed(19)

    sampled = sampler.sample(points, num_samples=3, mask=mask, method="ddim", num_inference_steps=8, generator=generator)

    assert sampled.shape == (2, 3, 10)
    _assert_valid_sample(sampled, sampler=sampler)


def test_diffusion_grasp_sampler_ddim_sampling_is_deterministic_with_seed() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)
    points = torch.randn(16, 3)

    sampled_a = sampler.sample(
        points,
        num_samples=4,
        method="ddim",
        num_inference_steps=8,
        generator=torch.Generator(device=points.device).manual_seed(23),
    )
    sampled_b = sampler.sample(
        points,
        num_samples=4,
        method="ddim",
        num_inference_steps=8,
        generator=torch.Generator(device=points.device).manual_seed(23),
    )

    assert torch.allclose(sampled_a, sampled_b)


def test_diffusion_grasp_sampler_sample_rejects_unsupported_method() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)

    with pytest.raises(ValueError, match="unsupported sampling method"):
        sampler.sample(torch.randn(16, 3), num_samples=2, method="plms")


def test_diffusion_grasp_sampler_sample_rejects_bad_step_and_eta_values() -> None:
    grasps = _make_grasps()
    sampler = _make_sampler(grasps)
    points = torch.randn(16, 3)

    with pytest.raises(ValueError, match="num_inference_steps must be positive"):
        sampler.sample(points, num_samples=2, method="ddim", num_inference_steps=0)

    with pytest.raises(ValueError, match="num_inference_steps must be <="):
        sampler.sample(points, num_samples=2, method="ddim", num_inference_steps=17)

    with pytest.raises(ValueError, match="num_inference_steps for DDPM"):
        sampler.sample(points, num_samples=2, method="ddpm", num_inference_steps=8)

    with pytest.raises(ValueError, match="eta must be non-negative"):
        sampler.sample(points, num_samples=2, method="ddim", eta=-1.0)
