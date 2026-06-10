from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def config_root() -> Path:
    return project_root() / "configs"


def resolve_path(path_like: str | Path | None, base: Path | None = None) -> Path | None:
    if path_like is None:
        return None
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    anchor = base or project_root()
    return (anchor / path).resolve()


def ensure_parent(path: str | Path) -> Path:
    resolved = resolve_path(path)
    assert resolved is not None
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def to_container(cfg: DictConfig | Any, resolve: bool = True) -> Any:
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=resolve)
    return cfg


def save_config(cfg: DictConfig, output_path: str | Path) -> Path:
    path = ensure_parent(output_path)
    OmegaConf.save(cfg, path)
    return path


def instantiate_workspace(cfg: DictConfig):
    if "workspace" not in cfg:
        raise KeyError("Config missing required 'workspace' section.")
    resolved_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    target = resolved_cfg.workspace.get("_target_")
    if not target:
        raise KeyError("Config missing required 'workspace._target_' field.")
    workspace_cls = get_class(target)
    return workspace_cls(cfg=resolved_cfg)
