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

    @staticmethod
    def _compose_grasps_with_width(grasps: np.ndarray, widths: np.ndarray) -> np.ndarray:
        grasp_array = np.asarray(grasps, dtype=np.float32)
        width_array = np.asarray(widths, dtype=np.float32)
        if grasp_array.ndim != 2:
            raise ValueError(f"grasps must have shape [M, D], got {grasp_array.shape}")
        if width_array.shape != (grasp_array.shape[0],):
            raise ValueError(
                f"grasp_widths shape mismatch: expected {(grasp_array.shape[0],)}, got {width_array.shape}"
            )
        if grasp_array.shape[1] == 10:
            output = grasp_array.astype(np.float32, copy=True)
            output[:, 9] = width_array
            return output
        if grasp_array.shape[1] != 9:
            raise ValueError(f"unsupported grasp representation dimension {grasp_array.shape[1]}")
        return np.concatenate([grasp_array, width_array[:, None]], axis=1).astype(np.float32, copy=False)

    def _load_object_sample(
        self,
        index: int,
    ) -> tuple[ProcessedSampleRecord, dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        record = self.records[index]
        sample = self.reader.load_sample(record)
        points = np.asarray(sample["points_local"], dtype=np.float32)
        grasps_local = np.asarray(sample["grasps_local"], dtype=np.float32)
        widths = np.asarray(sample["grasp_widths"], dtype=np.float32)
        depths = np.asarray(sample["grasp_depths"], dtype=np.float32)
        heights = np.asarray(sample["grasp_heights"], dtype=np.float32)
        scores = np.asarray(sample["grasp_scores"], dtype=np.float32)
        if points.shape != (int(self.meta["num_points"]), 3):
            raise ValueError(f"points_local shape mismatch for {record.sample_id}: got {points.shape}")
        if grasps_local.ndim != 2:
            raise ValueError(f"grasps_local shape mismatch for {record.sample_id}: got {grasps_local.shape}")
        if grasps_local.shape[1] not in (int(self.meta["grasp_repr_dim"]), 10):
            raise ValueError(f"grasps_local shape mismatch for {record.sample_id}: got {grasps_local.shape}")
        if widths.shape != (grasps_local.shape[0],):
            raise ValueError(f"grasp_widths shape mismatch for {record.sample_id}: got {widths.shape}")
        if depths.shape != (grasps_local.shape[0],):
            raise ValueError(f"grasp_depths shape mismatch for {record.sample_id}: got {depths.shape}")
        if heights.shape != (grasps_local.shape[0],):
            raise ValueError(f"grasp_heights shape mismatch for {record.sample_id}: got {heights.shape}")
        if scores.shape != (grasps_local.shape[0],):
            raise ValueError(f"grasp_scores shape mismatch for {record.sample_id}: got {scores.shape}")
        grasps = self._compose_grasps_with_width(grasps_local, widths)
        return record, sample, points, grasps, scores, widths, depths, heights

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
