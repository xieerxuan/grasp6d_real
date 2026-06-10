from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import loadmat

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.constants import FRAME_FILE_SUFFIXES


@dataclass(frozen=True)
class FrameRecord:
    scene_index: int
    scene_id: str
    camera: str
    frame_index: int
    frame_id: str
    rgb_path: str
    depth_path: str
    label_path: str
    meta_path: str
    annotation_path: str
    camera_pose_path: str
    cam0_wrt_table_path: str
    camK_path: str
    collision_label_path: str
    object_ids: list[int]
    num_objects: int
    factor_depth: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "FrameRecord":
        return cls(**json.loads(line))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    resolved = resolve_path(path)
    assert resolved is not None
    if not resolved.exists():
        return []
    with resolved.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any] | FrameRecord]) -> Path:
    resolved = resolve_path(path)
    assert resolved is not None
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as stream:
        for row in rows:
            payload = row.to_json() if isinstance(row, FrameRecord) else json.dumps(row, ensure_ascii=True, sort_keys=True)
            stream.write(payload + "\n")
    return resolved


def list_frame_ids(camera_dir: Path) -> list[str]:
    frame_ids = None
    for subdir_name, suffix in FRAME_FILE_SUFFIXES.items():
        subdir = camera_dir / subdir_name
        current = sorted(path.stem for path in subdir.glob(f"*{suffix}"))
        if frame_ids is None:
            frame_ids = current
            continue
        frame_ids = sorted(set(frame_ids).intersection(current))
    return frame_ids or []


def load_frame_meta(meta_path: str | Path) -> dict[str, Any]:
    resolved = resolve_path(meta_path)
    assert resolved is not None
    meta = loadmat(resolved)
    cls_indexes = meta["cls_indexes"].reshape(-1).astype(np.int32).tolist()
    factor_depth = float(np.asarray(meta["factor_depth"]).reshape(-1)[0])
    return {
        "object_ids": cls_indexes,
        "num_objects": len(cls_indexes),
        "factor_depth": factor_depth,
    }
