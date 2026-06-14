from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.io import normalize_frame_id, normalize_scene_id


@dataclass(frozen=True)
class GraspNetDumpRecord:
    scene_id: str
    camera: str
    frame_id: str
    path: str
    num_grasps: int

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


@dataclass(frozen=True)
class GraspNetDumpSummary:
    dump_dir: str
    num_frames: int
    num_grasps: int
    records: list[GraspNetDumpRecord]

    def to_dict(self) -> dict[str, object]:
        return {
            "dump_dir": self.dump_dir,
            "num_frames": self.num_frames,
            "num_grasps": self.num_grasps,
            "records": [record.to_dict() for record in self.records],
        }


def _resolve_dump_dir(dump_dir: str | Path) -> Path:
    resolved = resolve_path(dump_dir)
    if resolved is None:
        raise ValueError("dump_dir must not be None")
    return resolved


def _as_grasp_group(grasp_group: GraspGroup | np.ndarray) -> GraspGroup:
    if isinstance(grasp_group, GraspGroup):
        array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
        return GraspGroup(array)
    array = np.asarray(grasp_group, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 17:
        raise ValueError(f"grasp array must have shape [N, 17], got {array.shape}")
    return GraspGroup(array.astype(np.float32, copy=False))


def graspnet_dump_path(
    dump_dir: str | Path,
    *,
    scene_id: str | int,
    camera: str,
    frame_id: str | int,
) -> Path:
    root = _resolve_dump_dir(dump_dir)
    scene_name = normalize_scene_id(scene_id)
    frame_name = normalize_frame_id(frame_id)
    return root / scene_name / str(camera) / f"{frame_name}.npy"


def save_graspnet_dump(
    grasp_group: GraspGroup | np.ndarray,
    dump_dir: str | Path,
    *,
    scene_id: str | int,
    camera: str,
    frame_id: str | int,
) -> GraspNetDumpRecord:
    gg = _as_grasp_group(grasp_group)
    path = graspnet_dump_path(dump_dir, scene_id=scene_id, camera=camera, frame_id=frame_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    gg.save_npy(str(path))
    return GraspNetDumpRecord(
        scene_id=normalize_scene_id(scene_id),
        camera=str(camera),
        frame_id=normalize_frame_id(frame_id),
        path=str(path),
        num_grasps=int(len(gg)),
    )


def save_graspnet_dumps(
    frames: Iterable[dict[str, object]],
    dump_dir: str | Path,
) -> GraspNetDumpSummary:
    records: list[GraspNetDumpRecord] = []
    for frame in frames:
        if "grasp_group" not in frame:
            raise KeyError("each frame must contain a 'grasp_group' entry")
        records.append(
            save_graspnet_dump(
                frame["grasp_group"],  # type: ignore[arg-type]
                dump_dir,
                scene_id=frame["scene_id"],  # type: ignore[arg-type]
                camera=str(frame["camera"]),
                frame_id=frame["frame_id"],  # type: ignore[arg-type]
            )
        )
    return GraspNetDumpSummary(
        dump_dir=str(_resolve_dump_dir(dump_dir)),
        num_frames=len(records),
        num_grasps=sum(record.num_grasps for record in records),
        records=records,
    )


__all__ = [
    "GraspNetDumpRecord",
    "GraspNetDumpSummary",
    "graspnet_dump_path",
    "save_graspnet_dump",
    "save_graspnet_dumps",
]
