from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.io import loadmat

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.constants import FRAME_FILE_SUFFIXES


@dataclass(frozen=True)
class FrameRecord:
    scene_index: int
    scene_id: str
    split: str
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
        payload = json.loads(line)
        if "split" not in payload:
            from grasp6d_real.graspnet.splits import split_from_scene_id

            payload["split"] = split_from_scene_id(payload["scene_id"])
        return cls(**payload)


@dataclass
class RGBDFrame:
    scene_id: str
    frame_id: str
    camera: str
    rgb: np.ndarray
    depth: np.ndarray
    label: np.ndarray
    camK: np.ndarray
    factor_depth: float
    object_ids: list[int]
    num_objects: int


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


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any] | FrameRecord]) -> Path:
    resolved = resolve_path(path)
    assert resolved is not None
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as stream:
        for row in rows:
            payload = row.to_json() if isinstance(row, FrameRecord) else json.dumps(row, ensure_ascii=True, sort_keys=True)
            stream.write(payload + "\n")
        stream.flush()
        os.fsync(stream.fileno())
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


def normalize_scene_id(scene_id: str | int) -> str:
    if isinstance(scene_id, str) and scene_id.startswith("scene_"):
        return scene_id
    return f"scene_{int(scene_id):04d}"


def normalize_frame_id(frame_id: str | int) -> str:
    if isinstance(frame_id, str) and frame_id.isdigit() and len(frame_id) == 4:
        return frame_id
    return f"{int(frame_id):04d}"


def load_rgbd_frame(
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    camera: str,
) -> RGBDFrame:
    root = resolve_path(dataset_root)
    assert root is not None

    scene_name = normalize_scene_id(scene_id)
    frame_name = normalize_frame_id(frame_id)
    camera_dir = root / "scenes" / scene_name / camera

    rgb_path = camera_dir / "rgb" / f"{frame_name}.png"
    depth_path = camera_dir / "depth" / f"{frame_name}.png"
    label_path = camera_dir / "label" / f"{frame_name}.png"
    meta_path = camera_dir / "meta" / f"{frame_name}.mat"
    camK_path = camera_dir / "camK.npy"

    missing_paths = [path for path in (rgb_path, depth_path, label_path, meta_path, camK_path) if not path.exists()]
    if missing_paths:
        missing = ", ".join(str(path.relative_to(root)) for path in missing_paths)
        raise FileNotFoundError(f"missing frame assets for {scene_name}/{camera}/{frame_name}: {missing}")

    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    label = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or depth is None or label is None:
        raise RuntimeError(f"failed to read RGB-D assets for {scene_name}/{camera}/{frame_name}")

    meta = load_frame_meta(meta_path)
    camK = np.load(camK_path).astype(np.float32)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    return RGBDFrame(
        scene_id=scene_name,
        frame_id=frame_name,
        camera=camera,
        rgb=rgb,
        depth=depth,
        label=label,
        camK=camK,
        factor_depth=meta["factor_depth"],
        object_ids=meta["object_ids"],
        num_objects=meta["num_objects"],
    )
