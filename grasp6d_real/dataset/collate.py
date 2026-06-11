from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch


def grasp_batch_collate(batch: Sequence[Any]) -> Any:
    if not batch:
        raise ValueError("batch must be non-empty")

    first = batch[0]
    if first is None:
        return list(batch)

    if torch.is_tensor(first):
        shapes = {tuple(item.shape) for item in batch}
        if len(shapes) == 1:
            return torch.stack(list(batch), dim=0)
        return list(batch)

    if isinstance(first, np.ndarray):
        arrays = [torch.as_tensor(item) for item in batch]
        return grasp_batch_collate(arrays)

    if isinstance(first, Mapping):
        collated: dict[str, Any] = {}
        ordered_keys: list[str] = []
        for item in batch:
            for key in item.keys():
                if key not in collated:
                    ordered_keys.append(key)
                    collated[key] = None
        output: dict[str, Any] = {}
        for key in ordered_keys:
            values = [item.get(key) for item in batch]
            if any(value is None for value in values):
                output[key] = values
            else:
                output[key] = grasp_batch_collate(values)
        return output

    if isinstance(first, bool):
        return torch.tensor(batch, dtype=torch.bool)

    if isinstance(first, int):
        return torch.tensor(batch, dtype=torch.int64)

    if isinstance(first, float):
        return torch.tensor(batch, dtype=torch.float32)

    if isinstance(first, str):
        return list(batch)

    if isinstance(first, tuple):
        return [grasp_batch_collate(items) for items in zip(*batch, strict=False)]

    if isinstance(first, list):
        lengths = {len(item) for item in batch}
        if len(lengths) == 1 and first and all(not isinstance(item, str) for item in first):
            return [grasp_batch_collate(items) for items in zip(*batch, strict=False)]
        return list(batch)

    return list(batch)


__all__ = ["grasp_batch_collate"]
