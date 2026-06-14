from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.dataset_writer import ProcessedShardReader
from grasp6d_real.graspnet.splits import split_from_scene_id


GENERATED_EVALUATOR_FORMAT_VERSION = 1
GENERATED_EVALUATOR_REQUIRED_KEYS = (
    "sample_id",
    "source_sample_id",
    "scene_id",
    "frame_id",
    "camera",
    "object_id",
    "points_local",
    "grasp",
    "label",
    "label_reason",
    "sampler_score",
    "collision",
    "empty",
    "inner_count",
    "nearest_gt_distance",
    "nearest_gt_rotation_error",
    "nearest_gt_width_error",
    "nearest_gt_score",
)


@dataclass(frozen=True)
class GeneratedEvaluatorRecord:
    sample_id: str
    source_sample_id: str
    shard_id: int
    shard_path: str
    sample_offset: int
    scene_id: str
    split: str
    frame_id: str
    camera: str
    object_id: int
    label: float
    label_reason: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, sort_keys=True)

    @classmethod
    def from_json(cls, line: str | dict[str, Any]) -> "GeneratedEvaluatorRecord":
        payload = json.loads(line) if isinstance(line, str) else dict(line)
        if "split" not in payload:
            payload["split"] = split_from_scene_id(payload["scene_id"])
        return cls(**payload)


def load_generated_evaluator_index(path: str | Path) -> list[GeneratedEvaluatorRecord]:
    index_path = resolve_path(path)
    if index_path is None or not index_path.is_file():
        raise FileNotFoundError(f"generated evaluator index not found: {path}")
    records: list[GeneratedEvaluatorRecord] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(GeneratedEvaluatorRecord.from_json(stripped))
    return records


def load_generated_evaluator_meta(path: str | Path) -> dict[str, Any]:
    meta_path = resolve_path(path)
    if meta_path is None or not meta_path.is_file():
        raise FileNotFoundError(f"generated evaluator meta not found: {path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


class GeneratedEvaluatorDataset(Dataset):
    """Static on-generator evaluator samples produced by a sampler checkpoint.

    Each item is a single candidate grasp with an oracle-derived binary label.
    The dataset is deliberately separate from ``graspnet_pointcloud`` so the
    original positive-label data remains unchanged and reproducible.
    """

    SAMPLE_KEYS = (
        "points_local",
        "grasp",
        "label",
        "label_reason",
        "sampler_score",
        "collision",
        "empty",
        "inner_count",
        "nearest_gt_distance",
        "nearest_gt_rotation_error",
        "nearest_gt_width_error",
        "nearest_gt_score",
    )

    def __init__(
        self,
        *,
        generated_root: str | Path,
        split: str = "train",
        camera: str | None = None,
        label_filter: str = "all",
        max_samples: int | None = None,
        max_cached_shards: int | None = 2,
    ) -> None:
        root = resolve_path(generated_root)
        if root is None:
            raise ValueError(f"failed to resolve generated_root={generated_root!r}")
        self.generated_root = root
        self.meta = load_generated_evaluator_meta(root / "meta.json")
        version = int(self.meta.get("dataset_format_version", -1))
        if version != GENERATED_EVALUATOR_FORMAT_VERSION:
            raise ValueError(
                "unsupported generated evaluator dataset_format_version="
                f"{version}; expected {GENERATED_EVALUATOR_FORMAT_VERSION}"
            )
        self.split = str(split)
        self.camera = str(camera or self.meta.get("camera", "realsense"))
        self.label_filter = str(label_filter).lower()
        if self.label_filter not in {"all", "positive", "negative"}:
            raise ValueError("label_filter must be one of 'all', 'positive', or 'negative'")
        self.reader = ProcessedShardReader(root, max_cached_shards=max_cached_shards)

        records = load_generated_evaluator_index(root / "index.jsonl")
        self.records = self._filter_records(records)
        if max_samples is not None:
            self.records = self.records[: max(int(max_samples), 0)]
        if not self.records:
            raise ValueError(
                f"no generated evaluator samples found for split={self.split!r}, "
                f"camera={self.camera!r} under {self.generated_root}"
            )

    def _filter_records(self, records: list[GeneratedEvaluatorRecord]) -> list[GeneratedEvaluatorRecord]:
        split = self.split.lower()
        if split not in {"all", "train", "val", "test"}:
            raise ValueError(f"unsupported split={self.split!r}")
        filtered = [
            record
            for record in records
            if record.camera == self.camera
            and (split == "all" or record.split == split)
            and (
                self.label_filter == "all"
                or (self.label_filter == "positive" and float(record.label) > 0.5)
                or (self.label_filter == "negative" and float(record.label) < 0.5)
            )
        ]
        return sorted(filtered, key=lambda record: record.sample_id)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _to_tensor(array: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        tensor = torch.as_tensor(np.asarray(array))
        return tensor.to(dtype=dtype)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        sample = self.reader.load_sample(record, keys=self.SAMPLE_KEYS)
        label = float(sample["label"])
        grasp = np.asarray(sample["grasp"], dtype=np.float32)
        output = {
            "sample_id": record.sample_id,
            "source_sample_id": record.source_sample_id,
            "scene_id": record.scene_id,
            "frame_id": record.frame_id,
            "object_id": int(record.object_id),
            "points": self._to_tensor(sample["points_local"]),
            "grasp": self._to_tensor(grasp),
            "label": torch.tensor(label, dtype=torch.float32),
            "quality": torch.tensor(float(sample["nearest_gt_score"]) if label > 0.5 else 0.0, dtype=torch.float32),
            "grasp_width": torch.tensor(float(grasp[9]), dtype=torch.float32),
            "grasp_depth": torch.tensor(float(self.meta.get("gripper_depth", 0.02)), dtype=torch.float32),
            "grasp_height": torch.tensor(float(self.meta.get("gripper_height", 0.02)), dtype=torch.float32),
            "positive_grasp": self._to_tensor(grasp),
            "positive_quality": torch.tensor(float(sample["nearest_gt_score"]), dtype=torch.float32),
            "positive_grasp_width": torch.tensor(float(grasp[9]), dtype=torch.float32),
            "positive_grasp_depth": torch.tensor(float(self.meta.get("gripper_depth", 0.02)), dtype=torch.float32),
            "positive_grasp_height": torch.tensor(float(self.meta.get("gripper_height", 0.02)), dtype=torch.float32),
            "positive_index": -1,
            "is_negative": bool(label < 0.5),
            "negative_kind": "generated" if label < 0.5 else "generated_positive",
            "label_reason": str(sample["label_reason"]),
            "sampler_score": torch.tensor(float(sample["sampler_score"]), dtype=torch.float32),
            "collision": bool(sample["collision"]),
            "empty": bool(sample["empty"]),
            "inner_count": int(sample["inner_count"]),
            "nearest_gt_distance": torch.tensor(float(sample["nearest_gt_distance"]), dtype=torch.float32),
            "nearest_gt_rotation_error": torch.tensor(float(sample["nearest_gt_rotation_error"]), dtype=torch.float32),
            "nearest_gt_width_error": torch.tensor(float(sample["nearest_gt_width_error"]), dtype=torch.float32),
            "nearest_gt_score": torch.tensor(float(sample["nearest_gt_score"]), dtype=torch.float32),
        }
        return output


__all__ = [
    "GENERATED_EVALUATOR_FORMAT_VERSION",
    "GENERATED_EVALUATOR_REQUIRED_KEYS",
    "GeneratedEvaluatorDataset",
    "GeneratedEvaluatorRecord",
    "load_generated_evaluator_index",
    "load_generated_evaluator_meta",
]
