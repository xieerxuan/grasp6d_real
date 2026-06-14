from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


def _validate_feature_dims(hidden_dims: Sequence[int], global_feature_dim: int) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in hidden_dims)
    if len(dims) != 4:
        raise ValueError(
            "hidden_dims must contain four values for PointNet shared MLP "
            f"(expected something like (64, 64, 64, 128)), got {dims}"
        )
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"hidden_dims must be positive, got {dims}")
    if int(global_feature_dim) <= 0:
        raise ValueError(f"global_feature_dim must be positive, got {global_feature_dim}")
    return dims


def _build_shared_conv1d(in_dim: int, out_dim: int, *, use_batch_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv1d(in_dim, out_dim, kernel_size=1, bias=not use_batch_norm)]
    if use_batch_norm:
        layers.append(nn.BatchNorm1d(out_dim))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _build_fc_block(in_dim: int, out_dim: int, *, use_batch_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, out_dim, bias=not use_batch_norm)]
    if use_batch_norm:
        layers.append(nn.BatchNorm1d(out_dim))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class TNet(nn.Module):
    """PointNet transform net from the original paper."""

    def __init__(self, *, k: int, use_batch_norm: bool) -> None:
        super().__init__()
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        self.k = int(k)
        self.conv1 = _build_shared_conv1d(self.k, 64, use_batch_norm=use_batch_norm)
        self.conv2 = _build_shared_conv1d(64, 128, use_batch_norm=use_batch_norm)
        self.conv3 = _build_shared_conv1d(128, 1024, use_batch_norm=use_batch_norm)
        self.fc1 = _build_fc_block(1024, 512, use_batch_norm=use_batch_norm)
        self.fc2 = _build_fc_block(512, 256, use_batch_norm=use_batch_norm)
        self.fc3 = nn.Linear(256, self.k * self.k)

        nn.init.zeros_(self.fc3.weight)
        identity = torch.eye(self.k, dtype=torch.float32).reshape(-1)
        with torch.no_grad():
            self.fc3.bias.copy_(identity)

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if features.ndim != 3 or features.shape[1] != self.k:
            raise ValueError(
                f"features must have shape [B, {self.k}, N] for TNet, got {tuple(features.shape)}"
            )

        transformed = self.conv1(features)
        transformed = self.conv2(transformed)
        transformed = self.conv3(transformed)
        pooled = PointNetEncoder._masked_global_max_channel_first(transformed, mask)
        pooled = self.fc1(pooled)
        pooled = self.fc2(pooled)
        matrix = self.fc3(pooled).reshape(-1, self.k, self.k)
        return matrix


@dataclass(frozen=True)
class PointNetEncoderOutput:
    global_feature: torch.Tensor
    point_features: torch.Tensor


class PointNetEncoder(nn.Module):
    """PointNet encoder following the original paper structure.

    Pipeline:
    input transform -> shared MLP(64,64) -> feature transform ->
    shared MLP(hidden_dims[2], hidden_dims[3], global_feature_dim) -> max pool.

    Input shape is `[B, N, C]` or `[N, C]`, where `C` defaults to 3.
    `point_features` returns the per-point features after the last shared MLP,
    matching the tensor used for global max pooling.
    """

    def __init__(
        self,
        *,
        input_dim: int = 3,
        hidden_dims: Sequence[int] = (64, 64, 64, 128),
        global_feature_dim: int = 1024,
        use_batch_norm: bool = True,
        enable_input_transform: bool = True,
        enable_feature_transform: bool = True,
    ) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")

        self.input_dim = int(input_dim)
        self.hidden_dims = _validate_feature_dims(hidden_dims, global_feature_dim)
        self.global_feature_dim = int(global_feature_dim)
        self.use_batch_norm = bool(use_batch_norm)
        self.enable_input_transform = bool(enable_input_transform)
        self.enable_feature_transform = bool(enable_feature_transform)

        first_dim, second_dim, third_dim, fourth_dim = self.hidden_dims
        self.input_transform = (
            TNet(k=self.input_dim, use_batch_norm=self.use_batch_norm)
            if self.enable_input_transform
            else None
        )
        self.conv1 = _build_shared_conv1d(self.input_dim, first_dim, use_batch_norm=self.use_batch_norm)
        self.conv2 = _build_shared_conv1d(first_dim, second_dim, use_batch_norm=self.use_batch_norm)
        self.feature_transform = (
            TNet(k=second_dim, use_batch_norm=self.use_batch_norm)
            if self.enable_feature_transform
            else None
        )
        self.conv3 = _build_shared_conv1d(second_dim, third_dim, use_batch_norm=self.use_batch_norm)
        self.conv4 = _build_shared_conv1d(third_dim, fourth_dim, use_batch_norm=self.use_batch_norm)
        self.conv5 = _build_shared_conv1d(fourth_dim, self.global_feature_dim, use_batch_norm=self.use_batch_norm)

    @property
    def output_dim(self) -> int:
        return self.global_feature_dim

    def clone_with_input_dim(self, input_dim: int) -> "PointNetEncoder":
        return PointNetEncoder(
            input_dim=int(input_dim),
            hidden_dims=self.hidden_dims,
            global_feature_dim=self.global_feature_dim,
            use_batch_norm=self.use_batch_norm,
            enable_input_transform=bool(self.enable_input_transform and int(input_dim) == self.input_dim),
            enable_feature_transform=self.enable_feature_transform,
        )

    @staticmethod
    def _masked_global_max_channel_first(features: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return features.amax(dim=2)

        if mask.dtype != torch.bool:
            mask = mask.to(dtype=torch.bool)
        if mask.ndim != 2 or mask.shape[0] != features.shape[0] or mask.shape[1] != features.shape[2]:
            raise ValueError(
                f"mask must have shape [B, N] matching features [B, C, N], got {tuple(mask.shape)} "
                f"for features {tuple(features.shape)}"
            )

        masked_features = features.masked_fill(~mask.unsqueeze(1), float("-inf"))
        pooled = masked_features.amax(dim=2)
        invalid_rows = ~mask.any(dim=1)
        if invalid_rows.any():
            pooled[invalid_rows] = 0.0
        return pooled

    @staticmethod
    def _validate_input(points: torch.Tensor, mask: torch.Tensor | None, input_dim: int) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)
            squeeze_batch = True

        if points.ndim != 3:
            raise ValueError(f"points must have shape [B, N, C] or [N, C], got {tuple(points.shape)}")
        if points.shape[-1] != input_dim:
            raise ValueError(f"points feature dim must match input_dim={input_dim}, got {tuple(points.shape)}")
        if points.shape[1] <= 0:
            raise ValueError("points must contain at least one point")
        if mask is not None and mask.ndim != 2:
            raise ValueError(f"mask must have shape [B, N] or [N], got {tuple(mask.shape)}")
        return points, mask, squeeze_batch

    @staticmethod
    def _apply_transform(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
        return torch.bmm(points, transform)

    def forward_features(
        self,
        points: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> PointNetEncoderOutput:
        points, mask, squeeze_batch = self._validate_input(points, mask, self.input_dim)

        transformed_points = points
        if self.input_transform is not None:
            input_transform = self.input_transform(points.transpose(1, 2), mask=mask)
            transformed_points = self._apply_transform(points, input_transform)

        features = transformed_points.transpose(1, 2)
        features = self.conv1(features)
        features = self.conv2(features)

        if self.feature_transform is not None:
            feature_transform = self.feature_transform(features, mask=mask)
            features = torch.bmm(feature_transform, features)

        features = self.conv3(features)
        features = self.conv4(features)
        features = self.conv5(features)

        global_feature = self._masked_global_max_channel_first(features, mask)
        point_features = features.transpose(1, 2)

        if squeeze_batch:
            point_features = point_features.squeeze(0)
            global_feature = global_feature.squeeze(0)

        return PointNetEncoderOutput(
            global_feature=global_feature,
            point_features=point_features,
        )

    def forward(self, points: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_features(points, mask=mask).global_feature
