from __future__ import annotations

import math

import pytest
import torch

from grasp6d_real.model.diffusion import SinusoidalTimeEmbedding, sinusoidal_timestep_embedding


def test_sinusoidal_time_embedding_shape_and_known_zero_values() -> None:
    module = SinusoidalTimeEmbedding(embedding_dim=6)
    timesteps = torch.tensor([0, 1, 7], dtype=torch.long)

    embedding = module(timesteps)

    assert tuple(embedding.shape) == (3, 6)
    assert embedding.dtype == torch.float32
    assert embedding.device == timesteps.device
    assert torch.isfinite(embedding).all()
    assert torch.allclose(embedding[0, :3], torch.zeros(3), atol=1.0e-7)
    assert torch.allclose(embedding[0, 3:], torch.ones(3), atol=1.0e-7)


def test_sinusoidal_time_embedding_matches_formula_for_float64_input() -> None:
    timesteps = torch.tensor([1.5, 3.0], dtype=torch.float64)

    embedding = sinusoidal_timestep_embedding(timesteps, embedding_dim=5, max_period=100.0)

    frequencies = torch.exp(
        -math.log(100.0) * torch.arange(2, dtype=torch.float64) / 2.0
    )
    expected_angles = timesteps[:, None] * frequencies[None, :]
    expected = torch.cat([torch.sin(expected_angles), torch.cos(expected_angles)], dim=-1)
    expected = torch.nn.functional.pad(expected, (0, 1))

    assert tuple(embedding.shape) == (2, 5)
    assert embedding.dtype == torch.float64
    assert embedding.device == timesteps.device
    assert torch.allclose(embedding, expected, atol=1.0e-12)


def test_sinusoidal_time_embedding_can_force_dtype_for_integer_timesteps() -> None:
    module = SinusoidalTimeEmbedding(embedding_dim=4, dtype=torch.float64)
    timesteps = torch.tensor([2, 4], dtype=torch.long)

    embedding = module(timesteps)

    assert tuple(embedding.shape) == (2, 4)
    assert embedding.dtype == torch.float64
    assert embedding.device == timesteps.device


def test_sinusoidal_time_embedding_preserves_cuda_device_when_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    module = SinusoidalTimeEmbedding(embedding_dim=8, dtype=torch.float16)
    timesteps = torch.tensor([0, 9], device="cuda")

    embedding = module(timesteps)

    assert tuple(embedding.shape) == (2, 8)
    assert embedding.dtype == torch.float16
    assert embedding.device.type == "cuda"
    assert torch.isfinite(embedding).all()


def test_invalid_time_embedding_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="embedding_dim"):
        SinusoidalTimeEmbedding(embedding_dim=0)
    with pytest.raises(ValueError, match="max_period"):
        SinusoidalTimeEmbedding(embedding_dim=4, max_period=0.0)
    with pytest.raises(ValueError, match="timesteps must have shape"):
        sinusoidal_timestep_embedding(torch.zeros(2, 1), embedding_dim=4)
    with pytest.raises(ValueError, match="dtype must be a floating point dtype"):
        sinusoidal_timestep_embedding(torch.zeros(2), embedding_dim=4, dtype=torch.long)
