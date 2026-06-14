from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn


def _as_tuple(values: Sequence[int | float], *, name: str, length: int | None = None) -> tuple:
    output = tuple(values)
    if length is not None and len(output) != length:
        raise ValueError(f"{name} must contain {length} values, got {output}")
    if len(output) == 0:
        raise ValueError(f"{name} must not be empty")
    return output


def _build_shared_mlp2d(
    channels: Sequence[int],
    *,
    use_batch_norm: bool,
) -> nn.Sequential:
    dims = tuple(int(channel) for channel in channels)
    if len(dims) < 2:
        raise ValueError(f"channels must contain at least input and output dim, got {dims}")
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"channels must be positive, got {dims}")

    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=not use_batch_norm))
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_dim))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _build_fc_block(in_dim: int, out_dim: int, *, use_batch_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, out_dim, bias=not use_batch_norm)]
    if use_batch_norm:
        layers.append(nn.BatchNorm1d(out_dim))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _validate_input(
    points: torch.Tensor,
    mask: torch.Tensor | None,
    input_dim: int,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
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
    if points.shape[-1] < 3:
        raise ValueError("PointNet2Encoder requires at least three coordinate channels")
    if points.shape[1] <= 0:
        raise ValueError("points must contain at least one point")
    if mask is not None:
        if mask.ndim != 2:
            raise ValueError(f"mask must have shape [B, N] or [N], got {tuple(mask.shape)}")
        if mask.shape != points.shape[:2]:
            raise ValueError(f"mask shape {tuple(mask.shape)} must match points shape {tuple(points.shape[:2])}")
        mask = mask.to(dtype=torch.bool, device=points.device)
    return points, mask, squeeze_batch


def _index_points(points: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if indices.ndim == 2:
        batch_indices = torch.arange(points.shape[0], device=points.device).view(-1, 1)
        return points[batch_indices, indices]
    if indices.ndim == 3:
        batch_indices = torch.arange(points.shape[0], device=points.device).view(-1, 1, 1)
        return points[batch_indices, indices]
    raise ValueError(f"indices must have shape [B, S] or [B, S, K], got {tuple(indices.shape)}")


def _masked_farthest_point_sample(
    xyz: torch.Tensor,
    *,
    npoint: int,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    batch_size, num_points, _ = xyz.shape
    if npoint <= 0:
        raise ValueError(f"npoint must be positive, got {npoint}")

    valid_mask = torch.ones(batch_size, num_points, dtype=torch.bool, device=xyz.device) if mask is None else mask
    centroids = torch.zeros(batch_size, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((batch_size, num_points), 1.0e10, dtype=xyz.dtype, device=xyz.device)
    first_valid = valid_mask.to(dtype=torch.long).argmax(dim=1)
    farthest = first_valid
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=xyz.device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid_xyz = xyz[batch_indices, farthest].view(batch_size, 1, 3)
        dist = torch.sum((xyz - centroid_xyz) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        masked_distance = distance.masked_fill(~valid_mask, -1.0)
        farthest = masked_distance.argmax(dim=1)

    return centroids


def _query_ball_point(
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    *,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    if nsample <= 0:
        raise ValueError(f"nsample must be positive, got {nsample}")

    batch_size, num_points, _ = xyz.shape
    squared_distance = torch.cdist(new_xyz, xyz, p=2) ** 2
    valid = torch.ones(batch_size, 1, num_points, dtype=torch.bool, device=xyz.device) if mask is None else mask.unsqueeze(1)
    in_radius = squared_distance <= float(radius) ** 2
    candidate_distance = squared_distance.masked_fill(~(valid & in_radius), float("inf"))

    k = min(int(nsample), num_points)
    nearest_distance, nearest_indices = torch.topk(candidate_distance, k=k, dim=-1, largest=False, sorted=False)
    fallback_distance = squared_distance.masked_fill(~valid, float("inf"))
    fallback_indices = fallback_distance.argmin(dim=-1, keepdim=True)
    nearest_indices = torch.where(
        torch.isfinite(nearest_distance),
        nearest_indices,
        fallback_indices.expand_as(nearest_indices),
    )

    if k < nsample:
        pad = nearest_indices[..., :1].expand(batch_size, new_xyz.shape[1], nsample - k)
        nearest_indices = torch.cat([nearest_indices, pad], dim=-1)
    return nearest_indices


@dataclass(frozen=True)
class PointNet2EncoderOutput:
    global_feature: torch.Tensor
    point_features: torch.Tensor
    sampled_xyz: torch.Tensor


class PointNetSetAbstraction(nn.Module):
    """Single-scale PointNet++ set abstraction layer."""

    def __init__(
        self,
        *,
        npoint: int | None,
        radius: float | None,
        nsample: int | None,
        in_channels: int,
        mlp_channels: Sequence[int],
        group_all: bool = False,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if group_all:
            if npoint is not None or radius is not None or nsample is not None:
                raise ValueError("group_all=True expects npoint, radius, and nsample to be None")
        else:
            if npoint is None or radius is None or nsample is None:
                raise ValueError("set abstraction layer requires npoint, radius, and nsample unless group_all=True")
            if int(npoint) <= 0:
                raise ValueError(f"npoint must be positive, got {npoint}")
            if float(radius) <= 0.0:
                raise ValueError(f"radius must be positive, got {radius}")
            if int(nsample) <= 0:
                raise ValueError(f"nsample must be positive, got {nsample}")

        self.npoint = None if npoint is None else int(npoint)
        self.radius = None if radius is None else float(radius)
        self.nsample = None if nsample is None else int(nsample)
        self.in_channels = int(in_channels)
        self.mlp_channels = tuple(int(channel) for channel in mlp_channels)
        if any(channel <= 0 for channel in self.mlp_channels):
            raise ValueError(f"mlp_channels must be positive, got {self.mlp_channels}")
        self.group_all = bool(group_all)
        self.mlp = _build_shared_mlp2d(
            (self.in_channels + 3, *self.mlp_channels),
            use_batch_norm=use_batch_norm,
        )

    @property
    def output_dim(self) -> int:
        return self.mlp_channels[-1]

    def forward(
        self,
        xyz: torch.Tensor,
        point_features: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"xyz must have shape [B, N, 3], got {tuple(xyz.shape)}")
        if point_features.ndim != 3 or point_features.shape[:2] != xyz.shape[:2]:
            raise ValueError(
                f"point_features must have shape [B, N, C] matching xyz, got {tuple(point_features.shape)}"
            )
        if point_features.shape[-1] != self.in_channels:
            raise ValueError(
                f"point feature dim must match in_channels={self.in_channels}, got {tuple(point_features.shape)}"
            )

        if self.group_all:
            new_xyz = torch.zeros(xyz.shape[0], 1, 3, dtype=xyz.dtype, device=xyz.device)
            grouped_xyz = xyz.unsqueeze(1)
            grouped_features = point_features.unsqueeze(1)
            grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)
            if mask is not None:
                valid = mask.unsqueeze(1).unsqueeze(1)
                grouped_features = grouped_features.masked_fill(~valid.transpose(2, 3), 0.0)
                grouped_xyz_norm = grouped_xyz_norm.masked_fill(~valid.transpose(2, 3), 0.0)
            new_mask = torch.ones(xyz.shape[0], 1, dtype=torch.bool, device=xyz.device)
        else:
            assert self.npoint is not None
            assert self.radius is not None
            assert self.nsample is not None
            sample_indices = _masked_farthest_point_sample(xyz, npoint=self.npoint, mask=mask)
            new_xyz = _index_points(xyz, sample_indices)
            group_indices = _query_ball_point(self.radius, self.nsample, xyz, new_xyz, mask=mask)
            grouped_xyz = _index_points(xyz, group_indices)
            grouped_features = _index_points(point_features, group_indices)
            grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)
            new_mask = None

        local_features = torch.cat([grouped_xyz_norm, grouped_features], dim=-1)
        local_features = local_features.permute(0, 3, 2, 1).contiguous()
        local_features = self.mlp(local_features)
        new_features = local_features.amax(dim=2).transpose(1, 2).contiguous()
        return new_xyz, new_features, new_mask


class PointNet2Encoder(nn.Module):
    """PointNet++ SSG backbone matching the NVlabs 6-DOF GraspNet layout.

    The original GraspNet sampler/evaluator use three set-abstraction layers
    with 128, 32, and global centroids, radii 2 cm, 4 cm, and infinity, MLP
    channels [64, 64, 128], [128, 128, 256], [256, 256, 512], followed by two
    1024-unit fully connected layers. The first three input channels are used
    as xyz coordinates; all input channels are also provided as point features,
    matching the NVlabs TensorFlow implementation's `l0_points`.
    """

    def __init__(
        self,
        *,
        input_dim: int = 3,
        npoints: Sequence[int] = (128, 32),
        radii: Sequence[float] = (0.02, 0.04),
        nsamples: Sequence[int] = (64, 128),
        sa_channels: Sequence[Sequence[int]] = ((64, 64, 128), (128, 128, 256), (256, 256, 512)),
        fc_dims: Sequence[int] = (1024, 1024),
        scale: int | float = 1,
        use_batch_norm: bool = True,
        hidden_dims: Sequence[int] | None = None,
        global_feature_dim: int | None = None,
        enable_input_transform: bool | None = None,
        enable_feature_transform: bool | None = None,
    ) -> None:
        super().__init__()
        if int(input_dim) < 3:
            raise ValueError(f"input_dim must be at least 3, got {input_dim}")
        if float(scale) <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}")

        self.input_dim = int(input_dim)
        self.npoints = tuple(int(value) for value in _as_tuple(npoints, name="npoints", length=2))
        self.radii = tuple(float(value) for value in _as_tuple(radii, name="radii", length=2))
        self.nsamples = tuple(int(value) for value in _as_tuple(nsamples, name="nsamples", length=2))
        if any(value <= 0 for value in self.npoints):
            raise ValueError(f"npoints must be positive, got {self.npoints}")
        if any(value <= 0.0 for value in self.radii):
            raise ValueError(f"radii must be positive, got {self.radii}")
        if any(value <= 0 for value in self.nsamples):
            raise ValueError(f"nsamples must be positive, got {self.nsamples}")

        self.enable_input_transform = bool(enable_input_transform) if enable_input_transform is not None else False
        self.enable_feature_transform = bool(enable_feature_transform) if enable_feature_transform is not None else False
        self.hidden_dims = None if hidden_dims is None else tuple(int(dim) for dim in hidden_dims)
        if self.hidden_dims is not None:
            if len(self.hidden_dims) != 4:
                raise ValueError(
                    "hidden_dims is a legacy PointNet compatibility override and must contain four values, "
                    f"got {self.hidden_dims}"
                )
            if any(dim <= 0 for dim in self.hidden_dims):
                raise ValueError(f"hidden_dims must be positive, got {self.hidden_dims}")
            h1, h2, h3, h4 = self.hidden_dims
            sa_channels = ((h1, h1, h2), (h2, h2, h3), (h3, h3, h4))
        if global_feature_dim is not None:
            if int(global_feature_dim) <= 0:
                raise ValueError(f"global_feature_dim must be positive, got {global_feature_dim}")
            fc_dims = (int(global_feature_dim),)

        self.global_feature_dim = None if global_feature_dim is None else int(global_feature_dim)
        self.scale = float(scale)
        raw_sa_channels = tuple(tuple(int(round(float(channel) * self.scale)) for channel in layer) for layer in sa_channels)
        if len(raw_sa_channels) != 3:
            raise ValueError(f"sa_channels must contain three layers, got {raw_sa_channels}")
        if any(len(layer) == 0 for layer in raw_sa_channels):
            raise ValueError(f"each sa_channels layer must be non-empty, got {raw_sa_channels}")
        self.sa_channels = raw_sa_channels
        self.fc_dims = tuple(int(round(float(dim) * self.scale)) for dim in _as_tuple(fc_dims, name="fc_dims"))
        if any(dim <= 0 for dim in self.fc_dims):
            raise ValueError(f"fc_dims must be positive, got {self.fc_dims}")
        self.use_batch_norm = bool(use_batch_norm)

        self.sa1 = PointNetSetAbstraction(
            npoint=self.npoints[0],
            radius=self.radii[0],
            nsample=self.nsamples[0],
            in_channels=self.input_dim,
            mlp_channels=self.sa_channels[0],
            use_batch_norm=self.use_batch_norm,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=self.npoints[1],
            radius=self.radii[1],
            nsample=self.nsamples[1],
            in_channels=self.sa1.output_dim,
            mlp_channels=self.sa_channels[1],
            use_batch_norm=self.use_batch_norm,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channels=self.sa2.output_dim,
            mlp_channels=self.sa_channels[2],
            group_all=True,
            use_batch_norm=self.use_batch_norm,
        )

        layers: list[nn.Module] = []
        dims = (self.sa3.output_dim, *self.fc_dims)
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(_build_fc_block(in_dim, out_dim, use_batch_norm=self.use_batch_norm))
        self.fc = nn.Sequential(*layers)

    @property
    def output_dim(self) -> int:
        return self.fc_dims[-1]

    def clone_with_input_dim(self, input_dim: int) -> "PointNet2Encoder":
        return PointNet2Encoder(
            input_dim=int(input_dim),
            npoints=self.npoints,
            radii=self.radii,
            nsamples=self.nsamples,
            sa_channels=self.sa_channels,
            fc_dims=self.fc_dims,
            scale=1,
            use_batch_norm=self.use_batch_norm,
            hidden_dims=None,
            global_feature_dim=None,
            enable_input_transform=self.enable_input_transform,
            enable_feature_transform=self.enable_feature_transform,
        )

    def forward_features(
        self,
        points: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> PointNet2EncoderOutput:
        points, mask, squeeze_batch = _validate_input(points, mask, self.input_dim)
        xyz = points[..., :3]
        point_features = points

        l1_xyz, l1_points, l1_mask = self.sa1(xyz, point_features, mask=mask)
        l2_xyz, l2_points, l2_mask = self.sa2(l1_xyz, l1_points, mask=l1_mask)
        l3_xyz, l3_points, _ = self.sa3(l2_xyz, l2_points, mask=l2_mask)

        global_feature = self.fc(l3_points.squeeze(1))
        if squeeze_batch:
            return PointNet2EncoderOutput(
                global_feature=global_feature.squeeze(0),
                point_features=l3_points.squeeze(0),
                sampled_xyz=l3_xyz.squeeze(0),
            )
        return PointNet2EncoderOutput(
            global_feature=global_feature,
            point_features=l3_points,
            sampled_xyz=l3_xyz,
        )

    def forward(self, points: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_features(points, mask=mask).global_feature


__all__ = ["PointNet2Encoder", "PointNet2EncoderOutput", "PointNetSetAbstraction"]
