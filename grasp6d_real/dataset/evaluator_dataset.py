from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grasp6d_real.dataset._processed_dataset import ProcessedObjectDatasetBase
from grasp6d_real.model.representation.rotation_6d import matrix_to_rotation_6d_np, rotation_6d_to_matrix_np


class EvaluatorDataset(ProcessedObjectDatasetBase):
    """Object-level evaluator dataset with positive/negative grasp sampling."""

    def __init__(
        self,
        *,
        processed_root: str | Path = "data/graspnet_pointcloud",
        split: str = "train",
        camera: str | None = None,
        seed: int = 0,
        max_samples: int | None = None,
        val_holdout_stride: int = 10,
        negative_ratio: float = 0.5,
        hard_negative_ratio: float = 0.5,
        translation_noise_scale: float = 0.015,
        rotation_noise_scale: float = 0.35,
        min_negative_translation: float = 0.01,
        score_positive_threshold: float = 0.0,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            processed_root=processed_root,
            split=split,
            camera=camera,
            seed=seed,
            max_samples=max_samples,
            val_holdout_stride=val_holdout_stride,
        )
        self.negative_ratio = float(negative_ratio)
        self.hard_negative_ratio = float(hard_negative_ratio)
        self.translation_noise_scale = float(translation_noise_scale)
        self.rotation_noise_scale = float(rotation_noise_scale)
        self.min_negative_translation = float(min_negative_translation)
        self.score_positive_threshold = float(score_positive_threshold)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, _sample, points, grasps, scores, widths, depths, heights = self._load_object_sample(index)
        rng = self._rng_for_index(index, salt=31)
        positive_index = int(rng.integers(0, grasps.shape[0]))
        positive_grasp = grasps[positive_index].astype(np.float32, copy=True)
        positive_quality = float(scores[positive_index])
        positive_width = float(widths[positive_index])
        positive_depth = float(depths[positive_index])
        positive_height = float(heights[positive_index])

        sample_negative = bool(rng.random() < self.negative_ratio)
        if sample_negative:
            use_hard_negative = bool(rng.random() < self.hard_negative_ratio)
            if use_hard_negative:
                grasp = self._sample_hard_negative(
                    positive_grasp=positive_grasp,
                    radius=float(record.radius),
                    rng=rng,
                )
                negative_kind = "hard"
            else:
                grasp = self._sample_random_negative(
                    points=points,
                    candidate_widths=widths,
                    radius=float(record.radius),
                    rng=rng,
                )
                negative_kind = "random"
            label = 0.0
            quality = 0.0
        else:
            grasp = positive_grasp
            negative_kind = "positive"
            label = 1.0
            quality = max(positive_quality, self.score_positive_threshold)

        output = {
            **self._base_output(record),
            "points": self._to_tensor(points),
            "grasp": self._to_tensor(grasp),
            "label": torch.tensor(label, dtype=torch.float32),
            "quality": torch.tensor(float(quality), dtype=torch.float32),
            "grasp_width": torch.tensor(float(grasp[9]), dtype=torch.float32),
            "grasp_depth": torch.tensor(positive_depth, dtype=torch.float32),
            "grasp_height": torch.tensor(positive_height, dtype=torch.float32),
            "positive_grasp": self._to_tensor(positive_grasp),
            "positive_quality": torch.tensor(positive_quality, dtype=torch.float32),
            "positive_grasp_width": torch.tensor(positive_width, dtype=torch.float32),
            "positive_grasp_depth": torch.tensor(positive_depth, dtype=torch.float32),
            "positive_grasp_height": torch.tensor(positive_height, dtype=torch.float32),
            "positive_index": positive_index,
            "is_negative": bool(sample_negative),
            "negative_kind": negative_kind,
        }
        if self.transform is not None:
            output = self.transform(output)
        return output

    def _sample_hard_negative(
        self,
        *,
        positive_grasp: np.ndarray,
        radius: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        grasp = positive_grasp.astype(np.float32, copy=True)

        translation_noise = rng.normal(
            loc=0.0,
            scale=max(radius * self.translation_noise_scale, self.min_negative_translation),
            size=(3,),
        ).astype(np.float32)
        if np.linalg.norm(translation_noise) < self.min_negative_translation:
            direction = rng.normal(size=(3,)).astype(np.float32)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 1.0e-8:
                direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            else:
                direction = direction / direction_norm
            translation_noise = direction * self.min_negative_translation
        grasp[:3] += translation_noise

        rotation = rotation_6d_to_matrix_np(grasp[3:9])
        angle = float(abs(rng.normal(loc=self.rotation_noise_scale, scale=self.rotation_noise_scale * 0.25)))
        axis = rng.normal(size=(3,)).astype(np.float32)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1.0e-8:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            axis = axis / axis_norm
        skew = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=np.float32,
        )
        delta_rotation = (
            np.eye(3, dtype=np.float32)
            + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew)
        )
        rotated = delta_rotation @ rotation
        grasp[3:9] = matrix_to_rotation_6d_np(rotated)
        return grasp.astype(np.float32, copy=False)

    @staticmethod
    def _sample_random_negative(
        *,
        points: np.ndarray,
        candidate_widths: np.ndarray,
        radius: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if points.shape[0] == 0:
            raise ValueError("points must be non-empty")
        widths = np.asarray(candidate_widths, dtype=np.float32)
        if widths.ndim != 1 or widths.shape[0] == 0:
            raise ValueError(f"candidate_widths must have shape [M], got {widths.shape}")
        anchor = points[int(rng.integers(0, points.shape[0]))].astype(np.float32, copy=True)
        offset = rng.normal(loc=0.0, scale=max(radius * 0.25, 0.02), size=(3,)).astype(np.float32)
        translation = anchor + offset

        random_basis = rng.normal(size=(3, 3)).astype(np.float32)
        q, _ = np.linalg.qr(random_basis)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        rot6d = matrix_to_rotation_6d_np(q.astype(np.float32))
        width = np.array([float(widths[int(rng.integers(0, widths.shape[0]))])], dtype=np.float32)
        return np.concatenate([translation, rot6d, width], axis=0).astype(np.float32)
