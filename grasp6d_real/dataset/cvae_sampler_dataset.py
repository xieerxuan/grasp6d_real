from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from grasp6d_real.dataset._processed_dataset import ProcessedObjectDatasetBase
from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN


class CVAESamplerDataset(ProcessedObjectDatasetBase):
    """Object-level dataset for CVAE grasp sampler training.

    Each item keeps one object crop and randomly selects one positive grasp from
    that object's GT grasp set.
    """

    def __init__(
        self,
        *,
        processed_root: str | Path = "data/graspnet_pointcloud",
        split: str = "train",
        camera: str | None = None,
        seed: int = 0,
        max_samples: int | None = None,
        max_cached_shards: int | None = 2,
        return_all_grasps: bool = False,
        width_min: float = REAL_GRIPPER_WIDTH_MIN,
        width_max: float = REAL_GRIPPER_WIDTH_MAX,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.width_min = float(width_min)
        self.width_max = float(width_max)
        if self.width_min > self.width_max:
            raise ValueError(f"width_min must be <= width_max, got {(self.width_min, self.width_max)}")
        super().__init__(
            processed_root=processed_root,
            split=split,
            camera=camera,
            seed=seed,
            max_samples=max_samples,
            max_cached_shards=max_cached_shards,
        )
        self.return_all_grasps = bool(return_all_grasps)
        self.transform = transform

    def _keep_loaded_sample(
        self,
        record,
        sample: dict[str, Any],
    ) -> bool:
        widths = torch.as_tensor(sample["grasp_widths"], dtype=torch.float32)
        return bool(torch.any((widths >= self.width_min) & (widths <= self.width_max)).item())

    def _filter_loaded_records(self, records):
        return [
            record
            for record in records
            if self._keep_loaded_sample(record, self.reader.load_sample(record, keys=self.OBJECT_SAMPLE_KEYS))
        ]

    def _load_object_sample(self, index: int):
        record, sample, points, grasps, scores, widths, depths, heights = super()._load_object_sample(index)
        keep_mask = (widths >= self.width_min) & (widths <= self.width_max)
        if not bool(keep_mask.any()):
            raise ValueError(
                f"no executable grasps remain for {record.sample_id} after width filtering "
                f"[{self.width_min}, {self.width_max}]"
            )
        return (
            record,
            sample,
            points,
            grasps[keep_mask],
            scores[keep_mask],
            widths[keep_mask],
            depths[keep_mask],
            heights[keep_mask],
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, _sample, points, grasps, scores, widths, depths, heights = self._load_object_sample(index)
        rng = self._rng_for_index(index, salt=17)
        grasp_index = int(rng.integers(0, grasps.shape[0]))

        output: dict[str, Any] = {
            **self._base_output(record),
            "points": self._to_tensor(points),
            "grasp": self._to_tensor(grasps[grasp_index]),
            "grasp_index": grasp_index,
            "grasp_width": torch.tensor(float(widths[grasp_index]), dtype=torch.float32),
            "grasp_depth": torch.tensor(float(depths[grasp_index]), dtype=torch.float32),
            "grasp_height": torch.tensor(float(heights[grasp_index]), dtype=torch.float32),
            "quality": torch.tensor(float(scores[grasp_index]), dtype=torch.float32),
        }
        if self.return_all_grasps:
            all_grasps = self._to_tensor(grasps)
            output["all_grasps"] = all_grasps
            output["grasps"] = all_grasps
            output["grasp_widths"] = self._to_tensor(widths)
            output["grasp_depths"] = self._to_tensor(depths)
            output["grasp_heights"] = self._to_tensor(heights)
            output["qualities"] = self._to_tensor(scores)
        if self.transform is not None:
            output = self.transform(output)
        return output
