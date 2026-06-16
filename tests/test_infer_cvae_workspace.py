from __future__ import annotations

import numpy as np
from graspnetAPI import GraspGroup
from hydra import compose, initialize_config_dir

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.workspace.infer_cvae_workspace import merge_grasp_groups


def _make_grasp(score: float, object_id: int) -> np.ndarray:
    grasp = np.zeros(17, dtype=np.float32)
    grasp[0] = float(score)
    grasp[1] = 0.04
    grasp[2] = 0.02
    grasp[3] = 0.02
    grasp[4:13] = np.eye(3, dtype=np.float32).reshape(9)
    grasp[16] = float(object_id)
    return grasp


def test_merge_grasp_groups_concatenates_and_sorts_by_score() -> None:
    first = GraspGroup(np.stack([_make_grasp(0.2, 1), _make_grasp(0.9, 1)], axis=0))
    second = GraspGroup(np.stack([_make_grasp(0.5, 2)], axis=0))

    merged = merge_grasp_groups([first, GraspGroup(np.zeros((0, 17), dtype=np.float32)), second])
    array = np.asarray(merged.grasp_group_array, dtype=np.float32)

    assert array.shape == (3, 17)
    np.testing.assert_allclose(array[:, 0], np.array([0.9, 0.5, 0.2], dtype=np.float32))
    np.testing.assert_allclose(array[:, 16], np.array([1.0, 2.0, 1.0], dtype=np.float32))


def test_infer_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/infer_cvae_workspace")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "InferCVAEWorkspace"
    assert cfg.dataset.sample_level == "scene"
    assert cfg.inference.top_k == 5
    assert cfg.inference.collision.enabled is True
    assert cfg.inference.save_dump is True
    assert cfg.inference.dump_dir is None
    assert list(cfg.inference.width_range) == [0.003, 0.08]
    assert list(cfg.inference.refiner.width_range) == [0.003, 0.08]
    assert cfg.name == "infer_cvae_pointnet2_rs_width_0p003_0p08"
    assert str(cfg.inference.sampler_checkpoint).endswith(
        "outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt"
    )
    assert str(cfg.inference.evaluator_checkpoint).endswith(
        "outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt"
    )
