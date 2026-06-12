from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class EvaluatorLossOutput:
    loss: torch.Tensor
    bce_loss: torch.Tensor


class EvaluatorLoss(torch.nn.Module):
    """Binary classification loss for grasp evaluator."""

    def __init__(
        self,
        *,
        pos_weight: float | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")
        if pos_weight is not None and float(pos_weight) <= 0.0:
            raise ValueError(f"pos_weight must be positive when provided, got {pos_weight}")
        self.pos_weight = None if pos_weight is None else float(pos_weight)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> EvaluatorLossOutput:
        logits = logits.to(dtype=torch.float32)
        labels = labels.to(device=logits.device, dtype=torch.float32)
        if logits.shape != labels.shape:
            raise ValueError(f"logits and labels must share the same shape, got {tuple(logits.shape)} and {tuple(labels.shape)}")
        pos_weight = None
        if self.pos_weight is not None:
            pos_weight = torch.tensor(self.pos_weight, dtype=logits.dtype, device=logits.device)
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=pos_weight,
            reduction=self.reduction,
        )
        return EvaluatorLossOutput(loss=bce_loss, bce_loss=bce_loss)


__all__ = ["EvaluatorLoss", "EvaluatorLossOutput"]
