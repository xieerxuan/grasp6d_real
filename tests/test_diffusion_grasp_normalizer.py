from __future__ import annotations

import json

import pytest
import torch

from grasp6d_real.model.diffusion import GraspNormalizer


def _make_grasps(dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> torch.Tensor:
    translations = torch.tensor(
        [
            [0.01, -0.02, 0.03],
            [0.04, 0.00, -0.01],
            [-0.02, 0.03, 0.02],
            [0.02, -0.04, 0.01],
        ],
        dtype=dtype,
        device=device,
    )
    rot6d = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.707, 0.707, 0.0, -0.707, 0.707, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    width = torch.tensor([[0.02], [0.04], [0.06], [0.08]], dtype=dtype, device=device)
    return torch.cat([translations, rot6d, width], dim=-1)


def test_normalizer_round_trip_preserves_10d_grasp_values() -> None:
    grasps = _make_grasps(dtype=torch.float64)
    normalizer = GraspNormalizer.from_grasps(
        grasps,
        translation_mode="dataset_std",
        width_mode="fixed_scale",
        width_scale=0.08,
        eps=1.0e-9,
    )

    normalized = normalizer.normalize(grasps)
    recovered = normalizer.unnormalize(normalized)

    assert normalized.shape == grasps.shape
    assert recovered.shape == grasps.shape
    assert normalized.dtype == grasps.dtype
    assert recovered.device == grasps.device
    assert torch.allclose(recovered, grasps, atol=1.0e-12)
    assert torch.allclose(normalized[:, 3:9], grasps[:, 3:9], atol=0.0, rtol=0.0)
    assert torch.allclose(normalized[:, 9], grasps[:, 9] / 0.08)


def test_dataset_std_stats_are_computed_for_translation_and_width() -> None:
    grasps = _make_grasps()
    normalizer = GraspNormalizer.from_grasps(
        grasps,
        translation_mode="dataset_std",
        width_mode="dataset_std",
    )
    normalized = normalizer.normalize(grasps)

    assert torch.allclose(normalized[:, 0:3].mean(dim=0), torch.zeros(3), atol=1.0e-6)
    assert torch.allclose(normalized[:, 0:3].std(dim=0, unbiased=False), torch.ones(3), atol=1.0e-6)
    assert torch.allclose(normalized[:, 9:10].mean(dim=0), torch.zeros(1), atol=1.0e-6)
    assert torch.allclose(normalized[:, 9:10].std(dim=0, unbiased=False), torch.ones(1), atol=1.0e-6)


def test_normalization_stats_can_be_saved_and_loaded(tmp_path) -> None:
    grasps = _make_grasps()
    normalizer = GraspNormalizer.from_grasps(
        grasps,
        translation_mode="dataset_std",
        width_mode="dataset_std",
        eps=1.0e-7,
    )
    stats_path = tmp_path / "normalization.json"

    normalizer.save(stats_path)
    loaded = GraspNormalizer.load(stats_path)

    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    assert payload["translation"]["mode"] == "dataset_std"
    assert payload["width"]["mode"] == "dataset_std"
    assert "mean" in payload["translation"]
    assert "std" in payload["translation"]
    assert "mean" in payload["width"]
    assert "std" in payload["width"]
    assert torch.allclose(loaded.normalize(grasps), normalizer.normalize(grasps))
    assert torch.allclose(loaded.unnormalize(normalizer.normalize(grasps)), grasps, atol=1.0e-6)


def test_normalizer_preserves_input_dtype_and_device() -> None:
    grasps = _make_grasps(dtype=torch.float64)
    normalizer = GraspNormalizer.from_grasps(grasps.float())

    normalized = normalizer.normalize(grasps)
    recovered = normalizer.unnormalize(normalized)

    assert normalized.dtype == torch.float64
    assert normalized.device == grasps.device
    assert torch.allclose(recovered, grasps, atol=1.0e-12)


def test_normalizer_moves_with_module_device_when_cuda_is_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    grasps = _make_grasps(device="cuda")
    normalizer = GraspNormalizer.from_grasps(grasps.cpu()).cuda()

    normalized = normalizer.normalize(grasps)
    recovered = normalizer.unnormalize(normalized)

    assert normalized.device.type == "cuda"
    assert torch.allclose(recovered, grasps, atol=1.0e-6)


def test_invalid_normalizer_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="shape"):
        GraspNormalizer.from_grasps(torch.zeros(2, 9))
    with pytest.raises(ValueError, match="translation mode"):
        GraspNormalizer(translation_mode="bad")
    with pytest.raises(ValueError, match="width_scale"):
        GraspNormalizer(width_scale=0.0)
