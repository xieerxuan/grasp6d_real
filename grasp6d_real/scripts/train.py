from __future__ import annotations

import hydra
from omegaconf import DictConfig

from grasp6d_real.common.config import config_root, instantiate_workspace


@hydra.main(version_base=None, config_path=str(config_root()), config_name="workspace/train_cvae_sampler_pointnet2_workspace")
def main(cfg: DictConfig) -> None:
    workspace = instantiate_workspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
