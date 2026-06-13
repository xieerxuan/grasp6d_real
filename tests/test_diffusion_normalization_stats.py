from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from grasp6d_real.workspace.diffusion_normalization import (
    build_grasp_normalizer_from_dataloader,
    compute_grasp_normalization_stats,
    load_or_build_grasp_normalizer,
)


def _make_grasps() -> torch.Tensor:
    translations = torch.tensor(
        [
            [0.01, -0.02, 0.03],
            [0.04, 0.00, -0.01],
            [-0.02, 0.03, 0.02],
            [0.02, -0.04, 0.01],
            [0.05, 0.02, -0.03],
        ],
        dtype=torch.float32,
    )
    rot6d = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.707, 0.707, 0.0, -0.707, 0.707, 0.0],
            [0.5, 0.5, 0.707, -0.5, 0.5, 0.707],
        ],
        dtype=torch.float32,
    )
    width = torch.tensor([[0.02], [0.04], [0.06], [0.08], [0.03]], dtype=torch.float32)
    return torch.cat([translations, rot6d, width], dim=-1)


def _normalization_cfg(*, width_mode: str = "fixed_scale"):
    return OmegaConf.create(
        {
            "translation": {"mode": "dataset_std", "eps": 1.0e-6},
            "rotation_6d": {"mode": "none"},
            "width": {"mode": width_mode, "scale": 0.08},
        }
    )


def _batch_loader(grasps: torch.Tensor):
    return [
        {"grasp": grasps[:2]},
        {"grasp": grasps[2:4]},
        {"grasp": grasps[4:]},
    ]


def test_compute_grasp_normalization_stats_from_train_dataloader() -> None:
    grasps = _make_grasps()

    stats = compute_grasp_normalization_stats(_batch_loader(grasps))

    assert stats.count == grasps.shape[0]
    assert torch.allclose(stats.translation_mean, grasps[:, 0:3].mean(dim=0))
    assert torch.allclose(stats.translation_std, grasps[:, 0:3].std(dim=0, unbiased=False))
    assert torch.allclose(stats.width_mean, grasps[:, 9:10].mean(dim=0))
    assert torch.allclose(stats.width_std, grasps[:, 9:10].std(dim=0, unbiased=False))


def test_build_grasp_normalizer_from_dataloader_uses_config_modes() -> None:
    grasps = _make_grasps()
    normalizer = build_grasp_normalizer_from_dataloader(
        _batch_loader(grasps),
        _normalization_cfg(width_mode="dataset_std"),
    )

    normalized = normalizer.normalize(grasps)

    assert torch.allclose(normalized[:, 0:3].mean(dim=0), torch.zeros(3), atol=1.0e-6)
    assert torch.allclose(normalized[:, 0:3].std(dim=0, unbiased=False), torch.ones(3), atol=1.0e-6)
    assert torch.allclose(normalized[:, 9:10].mean(dim=0), torch.zeros(1), atol=1.0e-6)
    assert torch.allclose(normalized[:, 9:10].std(dim=0, unbiased=False), torch.ones(1), atol=1.0e-6)


def test_load_or_build_grasp_normalizer_writes_normalization_json(tmp_path) -> None:
    grasps = _make_grasps()
    stats_path = tmp_path / "normalization.json"

    normalizer = load_or_build_grasp_normalizer(
        stats_path=stats_path,
        dataloader=_batch_loader(grasps),
        normalization_cfg=_normalization_cfg(),
    )

    assert stats_path.is_file()
    assert torch.allclose(normalizer.translation_mean, grasps[:, 0:3].mean(dim=0))
    assert torch.allclose(normalizer.width_mean, grasps[:, 9:10].mean(dim=0))
    assert torch.allclose(normalizer.normalize(grasps)[:, 9:10], grasps[:, 9:10] / 0.08)


def test_load_or_build_grasp_normalizer_reuses_existing_json_without_scanning(tmp_path) -> None:
    grasps = _make_grasps()
    stats_path = tmp_path / "normalization.json"
    expected = load_or_build_grasp_normalizer(
        stats_path=stats_path,
        dataloader=_batch_loader(grasps),
        normalization_cfg=_normalization_cfg(width_mode="dataset_std"),
    )

    def exploding_loader():
        raise AssertionError("dataloader should not be scanned when stats already exist")
        yield {"grasp": grasps}

    loaded = load_or_build_grasp_normalizer(
        stats_path=stats_path,
        dataloader=exploding_loader(),
        normalization_cfg=_normalization_cfg(width_mode="fixed_scale"),
    )

    assert torch.allclose(loaded.normalize(grasps), expected.normalize(grasps))


def test_empty_dataloader_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="empty dataloader"):
        compute_grasp_normalization_stats([])
