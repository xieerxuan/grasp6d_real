from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.dataset_writer import (
    ProcessedSampleRecord,
    ProcessedShardReader,
    load_processed_index,
    load_processed_meta,
)


def _scene_index(scene_id: str) -> int:
    return int(str(scene_id).split("_")[-1])


def _stable_bucket(value: str, modulo: int) -> int:
    if modulo <= 0:
        raise ValueError(f"modulo must be positive, got {modulo}")
    return zlib.crc32(value.encode("utf-8")) % modulo


class ProcessedObjectDatasetBase(Dataset):
    """Shared reader for object-level preprocessed GraspNet samples.

    Split policy:
    - `all`: keep every record
    - `test`: keep scenes with `scene_index >= 100`
    - `train` / `val`: keep scenes with `scene_index < 100`, then use a
      deterministic hash holdout over `sample_id` to reserve validation samples.
    """

    def __init__(
        self,
        *,
        processed_root: str | Path = "data/graspnet_pointcloud",
        split: str = "train",
        camera: str | None = None,
        seed: int = 0,
        max_samples: int | None = None,
        val_holdout_stride: int = 10,
    ) -> None:
        root = resolve_path(processed_root)
        if root is None:
            raise ValueError(f"failed to resolve processed_root={processed_root!r}")
        self.processed_root = root
        self.meta = load_processed_meta(root / "meta.json")
        self.split = str(split)
        self.seed = int(seed)
        self.val_holdout_stride = max(int(val_holdout_stride), 2)
        self.camera = str(camera or self.meta.get("camera", "realsense"))
        self.reader = ProcessedShardReader(root)

        records = load_processed_index(root / "index.jsonl")
        self.records = self._filter_records(records)
        if max_samples is not None:
            self.records = self.records[: max(int(max_samples), 0)]
        if not self.records:
            raise ValueError(
                f"no processed samples found for split={self.split!r}, camera={self.camera!r} under {self.processed_root}"
            )

    def _filter_records(self, records: list[ProcessedSampleRecord]) -> list[ProcessedSampleRecord]:
        filtered = [record for record in records if record.camera == self.camera and self._keep_record(record)]
        return sorted(filtered, key=lambda record: record.sample_id)

    def _keep_record(self, record: ProcessedSampleRecord) -> bool:
        split = self.split.lower()
        scene_idx = _scene_index(record.scene_id)
        if split == "all":
            return True
        if split == "test":
            return scene_idx >= 100
        if scene_idx >= 100:
            return False

        bucket = _stable_bucket(record.sample_id, self.val_holdout_stride)
        if split == "train":
            return bucket != 0
        if split == "val":
            return bucket == 0
        raise ValueError(f"unsupported split={self.split!r}")

    def _rng_for_index(self, index: int, *, salt: int = 0) -> np.random.Generator:
        mask = (1 << 64) - 1
        state = int(self.seed) & mask
        state ^= ((int(index) + 1) * 0x9E3779B185EBCA87) & mask
        state ^= ((int(salt) + 1) * 0xC2B2AE3D27D4EB4F) & mask
        state &= (1 << 63) - 1
        return np.random.default_rng(state)

    def _load_object_sample(
        self,
        index: int,
    ) -> tuple[ProcessedSampleRecord, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        record = self.records[index]
        sample = self.reader.load_sample(record)
        points = np.asarray(sample["points_local"], dtype=np.float32)
        grasps = np.asarray(sample["grasps_local"], dtype=np.float32)
        scores = np.asarray(sample["grasp_scores"], dtype=np.float32)
        if points.shape != (int(self.meta["num_points"]), 3):
            raise ValueError(f"points_local shape mismatch for {record.sample_id}: got {points.shape}")
        if grasps.ndim != 2 or grasps.shape[1] != int(self.meta["grasp_repr_dim"]):
            raise ValueError(f"grasps_local shape mismatch for {record.sample_id}: got {grasps.shape}")
        if scores.shape != (grasps.shape[0],):
            raise ValueError(f"grasp_scores shape mismatch for {record.sample_id}: got {scores.shape}")
        return record, sample, points, grasps, scores

    @staticmethod
    def _to_tensor(array: np.ndarray, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        tensor = torch.from_numpy(np.asarray(array))
        return tensor.to(dtype=dtype)

    @staticmethod
    def _base_output(record: ProcessedSampleRecord) -> dict[str, Any]:
        return {
            "sample_id": record.sample_id,
            "scene_id": record.scene_id,
            "frame_id": record.frame_id,
            "ann_id": int(record.ann_id),
            "object_id": int(record.object_id),
            "num_points": int(record.num_points),
            "num_grasps": int(record.num_grasps),
            "radius": float(record.radius),
        }
