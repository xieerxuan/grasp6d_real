from __future__ import annotations

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from grasp6d_real.common.config import config_root, instantiate_workspace
from grasp6d_real.model.encoder import PointNet2Encoder, PointNetEncoder


def test_train_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/train_cvae_sampler_workspace")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "TrainCVAESamplerWorkspace"
    assert cfg.dataset.camera == "realsense"
    assert cfg.train.persistent_workers is True
    assert isinstance(instantiate(cfg.model.encoder), PointNetEncoder)


def test_evaluator_train_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/train_cvae_evaluator_workspace")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "TrainCVAEEvaluatorWorkspace"
    assert cfg.dataset.camera == "realsense"
    assert isinstance(instantiate(cfg.model.encoder), PointNetEncoder)


def test_pointnet2_sampler_train_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/train_cvae_sampler_pointnet2_workspace")
    workspace = instantiate_workspace(cfg)
    encoder = instantiate(cfg.model.encoder)
    assert workspace.__class__.__name__ == "TrainCVAESamplerWorkspace"
    assert cfg.model.name == "cvae_sampler_pointnet2"
    assert cfg.name == "train_cvae_sampler_pointnet2_rs"
    assert isinstance(encoder, PointNet2Encoder)


def test_pointnet2_evaluator_train_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="workspace/train_cvae_evaluator_pointnet2_workspace")
    workspace = instantiate_workspace(cfg)
    encoder = instantiate(cfg.model.encoder)
    assert workspace.__class__.__name__ == "TrainCVAEEvaluatorWorkspace"
    assert cfg.model.name == "grasp_evaluator_pointnet2"
    assert cfg.name == "train_cvae_evaluator_pointnet2_rs_regularized"
    assert isinstance(encoder, PointNet2Encoder)


def test_visualization_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="visualization/vis_depth_cloud")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "VisualizeWorkspace"


def test_processed_visualization_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="visualization/vis_processed_sample")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "VisualizeWorkspace"


def test_prediction_visualization_config_can_instantiate_workspace() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        cfg = compose(config_name="visualization/vis_prediction")
    workspace = instantiate_workspace(cfg)
    assert workspace.__class__.__name__ == "VisualizeWorkspace"
    assert cfg.prediction.use_gradient_refine is False
    assert str(cfg.prediction.evaluator_checkpoint).endswith("outputs/train_cvae_evaluator_rs/checkpoints/best.pt")
    assert cfg.open_window is True
