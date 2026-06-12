from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from grasp6d_real.dataset._processed_dataset import ProcessedObjectDatasetBase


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
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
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
