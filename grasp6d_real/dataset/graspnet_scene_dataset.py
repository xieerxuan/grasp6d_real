from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.io import (
    FrameRecord,
    RGBDFrame,
    load_jsonl,
    load_rgbd_frame,
    normalize_frame_id,
    normalize_scene_id,
)


def _normalize_optional_scene_ids(scene_ids: Sequence[str | int] | str | int | None) -> set[str] | None:
    if scene_ids is None:
        return None
    if isinstance(scene_ids, (str, int)):
        values = [scene_ids]
    else:
        values = list(scene_ids)
    return {normalize_scene_id(value) for value in values}


def _normalize_optional_frame_ids(frame_ids: Sequence[str | int] | str | int | None) -> set[str] | None:
    if frame_ids is None:
        return None
    if isinstance(frame_ids, (str, int)):
        values = [frame_ids]
    else:
        values = list(frame_ids)
    return {normalize_frame_id(value) for value in values}


@dataclass(frozen=True)
class SceneFrameSample:
    record: FrameRecord
    frame: RGBDFrame

    @property
    def scene_id(self) -> str:
        return self.record.scene_id

    @property
    def frame_id(self) -> str:
        return self.record.frame_id

    @property
    def camera(self) -> str:
        return self.record.camera

    @property
    def object_ids(self) -> list[int]:
        return list(self.record.object_ids)


class GraspNetSceneDataset(Dataset[SceneFrameSample]):
    """Frame-level GraspNet dataset backed by the reusable frame index."""

    def __init__(
        self,
        *,
        dataset_root: str | Path,
        index_path: str | Path,
        split: str | None = None,
        camera: str | None = None,
        scene_ids: Sequence[str | int] | str | int | None = None,
        frame_ids: Sequence[str | int] | str | int | None = None,
        max_frames: int | None = None,
    ) -> None:
        self.dataset_root = resolve_path(dataset_root)
        if self.dataset_root is None:
            raise ValueError("dataset_root must not be None")
        self.index_path = resolve_path(index_path)
        if self.index_path is None:
            raise ValueError("index_path must not be None")
        if not self.index_path.is_file():
            raise FileNotFoundError(f"frame index not found: {self.index_path}")

        scene_filter = _normalize_optional_scene_ids(scene_ids)
        frame_filter = _normalize_optional_frame_ids(frame_ids)
        split_filter = None if split in {None, "all", "*"} else str(split)
        camera_filter = None if camera in {None, "all", "*"} else str(camera)

        rows = load_jsonl(self.index_path)
        records: list[FrameRecord] = []
        for row in rows:
            record = (
                row
                if isinstance(row, FrameRecord)
                else FrameRecord.from_json(json.dumps(row, ensure_ascii=True))
            )
            if split_filter is not None and record.split != split_filter:
                continue
            if camera_filter is not None and record.camera != camera_filter:
                continue
            if scene_filter is not None and record.scene_id not in scene_filter:
                continue
            if frame_filter is not None and record.frame_id not in frame_filter:
                continue
            records.append(record)
            if max_frames is not None and len(records) >= int(max_frames):
                break

        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SceneFrameSample:
        record = self.records[int(index)]
        frame = load_rgbd_frame(
            dataset_root=self.dataset_root,
            scene_id=record.scene_id,
            frame_id=record.frame_id,
            camera=record.camera,
        )
        return SceneFrameSample(record=record, frame=frame)

    def summary(self) -> dict[str, Any]:
        scene_ids = sorted({record.scene_id for record in self.records})
        return {
            "dataset_root": str(self.dataset_root),
            "index_path": str(self.index_path),
            "num_frames": len(self.records),
            "num_scenes": len(scene_ids),
            "scene_ids": scene_ids,
        }


__all__ = ["GraspNetSceneDataset", "SceneFrameSample"]
