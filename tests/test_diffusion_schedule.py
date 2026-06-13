from __future__ import annotations

import pytest
import torch

from grasp6d_real.model.diffusion import DDPMNoiseSchedule, make_beta_schedule


def test_linear_beta_schedule_shapes_and_monotonic_alpha_bar() -> None:
    schedule = DDPMNoiseSchedule(
        num_train_timesteps=16,
        beta_schedule="linear",
        beta_start=1.0e-4,
        beta_end=2.0e-2,
    )

    assert tuple(schedule.betas.shape) == (16,)
    assert tuple(schedule.alphas.shape) == (16,)
    assert tuple(schedule.alpha_bars.shape) == (16,)
    assert torch.isfinite(schedule.betas).all()
    assert torch.isfinite(schedule.alphas).all()
    assert torch.isfinite(schedule.alpha_bars).all()
    assert torch.all(schedule.betas > 0.0)
    assert torch.all(schedule.betas < 1.0)
    assert torch.all(schedule.alphas > 0.0)
    assert torch.all(schedule.alphas < 1.0)
    assert torch.all(schedule.alpha_bars[1:] < schedule.alpha_bars[:-1])


def test_cosine_beta_schedule_shapes_and_finite_values() -> None:
    betas = make_beta_schedule(num_train_timesteps=1000, beta_schedule="cosine")
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)

    assert tuple(betas.shape) == (1000,)
    assert torch.isfinite(betas).all()
    assert torch.isfinite(alpha_bars).all()
    assert torch.all(betas > 0.0)
    assert torch.all(betas < 1.0)
    assert torch.all(alpha_bars[1:] < alpha_bars[:-1])
    assert alpha_bars[-1] > 0.0


def test_add_noise_and_predict_x0_round_trip_preserve_shape_dtype_and_device() -> None:
    schedule = DDPMNoiseSchedule(num_train_timesteps=8, beta_schedule="cosine", dtype=torch.float64)
    x0 = torch.randn(3, 10, dtype=torch.float64)
    noise = torch.randn_like(x0)
    timesteps = torch.tensor([0, 3, 7], dtype=torch.long)

    xt = schedule.add_noise(x0, noise, timesteps)
    recovered = schedule.predict_x0_from_eps(xt, noise, timesteps)

    assert xt.shape == x0.shape
    assert xt.dtype == x0.dtype
    assert xt.device == x0.device
    assert torch.isfinite(xt).all()
    assert torch.allclose(recovered, x0, atol=1.0e-12)


def test_schedule_moves_with_module_device_when_cuda_is_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    schedule = DDPMNoiseSchedule(num_train_timesteps=8).cuda()
    x0 = torch.randn(2, 10, device="cuda")
    noise = torch.randn_like(x0)
    timesteps = torch.tensor([1, 7], device="cuda")

    xt = schedule.add_noise(x0, noise, timesteps)

    assert xt.device.type == "cuda"
    assert torch.isfinite(xt).all()


def test_invalid_schedule_configuration_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="num_train_timesteps"):
        DDPMNoiseSchedule(num_train_timesteps=0)
    with pytest.raises(ValueError, match="unsupported beta_schedule"):
        DDPMNoiseSchedule(num_train_timesteps=8, beta_schedule="quadratic")
    with pytest.raises(ValueError, match="timesteps must be in"):
        schedule = DDPMNoiseSchedule(num_train_timesteps=8)
        x0 = torch.zeros(1, 10)
        schedule.add_noise(x0, torch.zeros_like(x0), torch.tensor([8]))
