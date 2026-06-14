from __future__ import annotations

import pytest
import torch

from grasp6d_real.model.diffusion import DDPMNoiseSchedule, DiffusionLoss, GraspNormalizer


def _make_x0() -> torch.Tensor:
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


def test_diffusion_loss_returns_eps_mse_and_x0_pred_with_batch_shapes() -> None:
    schedule = DDPMNoiseSchedule(num_train_timesteps=16)
    x0 = _make_x0()
    normalizer = GraspNormalizer.from_grasps(x0)
    x0_norm = normalizer.normalize(x0)
    timesteps = torch.tensor([0, 5, 15], dtype=torch.long)
    noise = torch.randn_like(x0_norm)
    x_t = schedule.add_noise(x0_norm, noise, timesteps)
    eps_pred = (noise + 0.1 * torch.randn_like(noise)).requires_grad_()
    criterion = DiffusionLoss(schedule=schedule, normalizer=normalizer)

    output = criterion(eps_pred=eps_pred, x0=x0_norm, x_t=x_t, noise=noise, timesteps=timesteps)
    output.loss.backward()

    assert output.loss.shape == ()
    assert output.eps_mse.shape == ()
    assert output.x0_pred.shape == x0_norm.shape
    assert output.x_t.shape == x0_norm.shape
    assert output.noise.shape == x0_norm.shape
    assert output.timesteps.shape == (3,)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.eps_mse)
    assert torch.isfinite(output.x0_pred).all()
    assert torch.isfinite(output.x0_l1)
    assert torch.isfinite(output.translation_l1_x0)
    assert torch.isfinite(output.width_l1_x0)
    assert torch.isfinite(output.control_point_distance_x0)
    assert eps_pred.grad is not None
    assert torch.isfinite(eps_pred.grad).all()


def test_diffusion_loss_x0_pred_matches_schedule_formula_for_perfect_noise() -> None:
    schedule = DDPMNoiseSchedule(num_train_timesteps=8, beta_schedule="linear")
    x0 = _make_x0()
    normalizer = GraspNormalizer.from_grasps(x0)
    x0_norm = normalizer.normalize(x0)
    timesteps = torch.tensor([0, 3, 7], dtype=torch.long)
    noise = torch.randn_like(x0_norm)
    x_t = schedule.add_noise(x0_norm, noise, timesteps)
    criterion = DiffusionLoss(schedule=schedule, normalizer=normalizer)

    output = criterion(eps_pred=noise, x0=x0_norm, x_t=x_t, noise=noise, timesteps=timesteps)

    assert torch.allclose(output.loss, torch.tensor(0.0), atol=1.0e-7)
    assert torch.allclose(output.eps_mse, torch.tensor(0.0), atol=1.0e-7)
    assert torch.allclose(output.x0_pred, x0_norm, atol=1.0e-6)
    assert torch.allclose(output.x0_l1, torch.tensor(0.0), atol=1.0e-6)


def test_diffusion_loss_can_sample_noise_and_timesteps_internally() -> None:
    schedule = DDPMNoiseSchedule(num_train_timesteps=4)
    x0 = _make_x0()
    normalizer = GraspNormalizer.from_grasps(x0)
    x0_norm = normalizer.normalize(x0)
    eps_pred = torch.zeros_like(x0_norm)
    criterion = DiffusionLoss(schedule=schedule, normalizer=normalizer)

    output = criterion(eps_pred=eps_pred, x0=x0_norm)

    assert output.x_t.shape == x0_norm.shape
    assert output.noise.shape == x0_norm.shape
    assert output.timesteps.shape == (3,)
    assert torch.all(output.timesteps >= 0)
    assert torch.all(output.timesteps < schedule.num_train_timesteps)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.x0_pred).all()


def test_diffusion_loss_rejects_bad_shapes_and_prediction_types() -> None:
    schedule = DDPMNoiseSchedule(num_train_timesteps=4)
    criterion = DiffusionLoss(schedule=schedule)

    with pytest.raises(ValueError, match="prediction_type"):
        DiffusionLoss(schedule=schedule, prediction_type="sample")

    with pytest.raises(ValueError, match="eps_pred must have shape"):
        criterion(eps_pred=torch.zeros(2, 9), x0=torch.zeros(2, 10))

    with pytest.raises(ValueError, match="timesteps batch size"):
        criterion(eps_pred=torch.zeros(2, 10), x0=torch.zeros(2, 10), timesteps=torch.tensor([1]))
