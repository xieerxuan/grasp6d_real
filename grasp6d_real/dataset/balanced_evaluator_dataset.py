from __future__ import annotations

import math
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from grasp6d_real.dataset.evaluator_dataset import EvaluatorDataset
from grasp6d_real.dataset.generated_evaluator_dataset import GeneratedEvaluatorDataset


class BalancedEvaluatorDataset(Dataset):
    """Evaluator dataset with explicit positive/negative source balancing."""

    SOURCE_POSITIVE = 0
    SOURCE_SYNTHETIC_NEGATIVE = 1
    SOURCE_GENERATED_NEGATIVE = 2
    SOURCE_NAMES = {
        SOURCE_POSITIVE: "positive",
        SOURCE_SYNTHETIC_NEGATIVE: "synthetic_negative",
        SOURCE_GENERATED_NEGATIVE: "generated_negative",
    }

    def __init__(
        self,
        *,
        positive_dataset: EvaluatorDataset,
        synthetic_negative_dataset: EvaluatorDataset | None = None,
        generated_negative_dataset: GeneratedEvaluatorDataset | None = None,
        epoch_size: int | None = None,
        positive_fraction: float = 0.5,
        generated_negative_fraction: float = 0.5,
        seed: int = 0,
    ) -> None:
        if not 0.0 < float(positive_fraction) < 1.0:
            raise ValueError(f"positive_fraction must be in (0, 1), got {positive_fraction}")
        if not 0.0 <= float(generated_negative_fraction) <= 1.0:
            raise ValueError(
                f"generated_negative_fraction must be in [0, 1], got {generated_negative_fraction}"
            )
        if synthetic_negative_dataset is None and generated_negative_dataset is None:
            raise ValueError("at least one negative dataset is required")

        self.positive_dataset = positive_dataset
        self.synthetic_negative_dataset = synthetic_negative_dataset
        self.generated_negative_dataset = generated_negative_dataset
        self.positive_fraction = float(positive_fraction)
        self.generated_negative_fraction = float(generated_negative_fraction)
        self.synthetic_negative_fraction = 1.0 - self.generated_negative_fraction
        default_epoch_size = 2 * len(positive_dataset)
        self.epoch_size = max(int(epoch_size if epoch_size is not None else default_epoch_size), 1)
        self.seed = int(seed)
        self.epoch = 0
        self._encode_stride = max(
            len(self.positive_dataset),
            len(self.synthetic_negative_dataset) if self.synthetic_negative_dataset is not None else 0,
            len(self.generated_negative_dataset) if self.generated_negative_dataset is not None else 0,
            1,
        )

    def __len__(self) -> int:
        return self.epoch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng_for_index(self, index: int) -> np.random.Generator:
        mask = (1 << 64) - 1
        state = int(self.seed) & mask
        state ^= ((int(self.epoch) + 1) * 0x9E3779B185EBCA87) & mask
        state ^= ((int(index) + 1) * 0xC2B2AE3D27D4EB4F) & mask
        return np.random.default_rng(state & ((1 << 63) - 1))

    @staticmethod
    def _select_fraction_slot(index: int, fraction: float) -> bool:
        if fraction <= 0.0:
            return False
        if fraction >= 1.0:
            return True
        return math.floor((int(index) + 1) * fraction) > math.floor(int(index) * fraction)

    @staticmethod
    def _sample_from(dataset: Dataset, rng: np.random.Generator) -> dict[str, Any]:
        index = int(rng.integers(0, len(dataset)))
        return dict(dataset[index])

    def source_for_virtual_index(self, index: int) -> int:
        if self._select_fraction_slot(index, self.positive_fraction):
            return self.SOURCE_POSITIVE
        positives_before = math.floor(int(index) * self.positive_fraction)
        negative_ordinal = int(index) - positives_before
        use_generated = (
            self.generated_negative_dataset is not None
            and (
                self.synthetic_negative_dataset is None
                or self._select_fraction_slot(negative_ordinal, self.generated_negative_fraction)
            )
        )
        if use_generated:
            return self.SOURCE_GENERATED_NEGATIVE
        return self.SOURCE_SYNTHETIC_NEGATIVE

    def source_dataset(self, source: int) -> Dataset:
        if int(source) == self.SOURCE_POSITIVE:
            return self.positive_dataset
        if int(source) == self.SOURCE_SYNTHETIC_NEGATIVE:
            if self.synthetic_negative_dataset is None:
                raise ValueError("synthetic negative dataset is not available")
            return self.synthetic_negative_dataset
        if int(source) == self.SOURCE_GENERATED_NEGATIVE:
            if self.generated_negative_dataset is None:
                raise ValueError("generated negative dataset is not available")
            return self.generated_negative_dataset
        raise ValueError(f"unknown balanced source {source}")

    def encode_source_index(self, *, source: int, sample_index: int) -> int:
        source = int(source)
        sample_index = int(sample_index)
        if source not in self.SOURCE_NAMES:
            raise ValueError(f"unknown balanced source {source}")
        if sample_index < 0 or sample_index >= len(self.source_dataset(source)):
            raise IndexError(f"sample_index={sample_index} out of range for source={source}")
        return self.epoch_size + source * self._encode_stride + sample_index

    def decode_source_index(self, index: int) -> tuple[int, int] | None:
        index = int(index)
        if index < self.epoch_size:
            return None
        encoded = index - self.epoch_size
        source = encoded // self._encode_stride
        sample_index = encoded % self._encode_stride
        if source not in self.SOURCE_NAMES:
            raise IndexError(f"encoded balanced index={index} has unknown source={source}")
        if sample_index >= len(self.source_dataset(source)):
            raise IndexError(f"encoded balanced index={index} sample offset is out of range")
        return int(source), int(sample_index)

    def _get_from_source(self, *, source: int, sample_index: int) -> dict[str, Any]:
        sample = dict(self.source_dataset(source)[int(sample_index)])
        sample["balanced_source"] = self.SOURCE_NAMES[int(source)]
        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        decoded = self.decode_source_index(index)
        if decoded is not None:
            source, sample_index = decoded
            return self._get_from_source(source=source, sample_index=sample_index)

        rng = self._rng_for_index(index)
        source = self.source_for_virtual_index(index)
        return self._get_from_source(
            source=source,
            sample_index=int(rng.integers(0, len(self.source_dataset(source)))),
        )


__all__ = ["BalancedEvaluatorDataset"]
