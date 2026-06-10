from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from grasp6d_real.common.config import resolve_path, save_config
from grasp6d_real.common.logger import get_logger
from grasp6d_real.common.seed import set_seed


class BaseWorkspace(abc.ABC):
    mode: str = "base"

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.logger = get_logger(self.__class__.__name__)
        self.name = str(cfg.get("name", self.__class__.__name__.lower()))
        self.output_dir = resolve_path(cfg.workspace.output_dir)
        assert self.output_dir is not None

    def setup(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_config(self.cfg, self.output_dir / "resolved_config.yaml")
        seed = int(self.cfg.workspace.get("seed", 0))
        set_seed(seed)
        self.logger.info("workspace=%s mode=%s output_dir=%s", self.__class__.__name__, self.mode, self.output_dir)

    def run(self) -> Any:
        self.setup()
        result = self._run()
        self.logger.info("completed mode=%s", self.mode)
        return result

    @abc.abstractmethod
    def _run(self) -> Any:
        raise NotImplementedError

    def summary(self) -> dict[str, Any]:
        return {
            "workspace": self.__class__.__name__,
            "mode": self.mode,
            "name": self.name,
            "output_dir": str(self.output_dir),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
