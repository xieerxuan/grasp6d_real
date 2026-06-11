from __future__ import annotations

import torch

from grasp6d_real.model.encoder import PointNetEncoder


def test_pointnet_encoder_returns_expected_global_and_point_shapes() -> None:
    encoder = PointNetEncoder(
        hidden_dims=(32, 32, 64, 64),
        global_feature_dim=128,
        use_batch_norm=False,
    )
    points = torch.randn(4, 1024, 3, dtype=torch.float32)

    output = encoder.forward_features(points)

    assert tuple(output.global_feature.shape) == (4, 128)
    assert tuple(output.point_features.shape) == (4, 1024, 128)
    assert torch.isfinite(output.global_feature).all()
    assert torch.isfinite(output.point_features).all()
    assert encoder.output_dim == 128


def test_pointnet_encoder_mask_excludes_padded_points_from_global_pooling() -> None:
    encoder = PointNetEncoder(
        hidden_dims=(16, 16, 32, 32),
        global_feature_dim=64,
        use_batch_norm=False,
    )

    valid_points = torch.tensor(
        [
            [0.0, 0.2, 0.1],
            [0.3, -0.4, 0.5],
        ],
        dtype=torch.float32,
    )
    padded_points = torch.tensor(
        [
            [99.0, 99.0, 99.0],
            [-99.0, -99.0, -99.0],
        ],
        dtype=torch.float32,
    )

    points = torch.cat([valid_points, padded_points], dim=0)
    mask = torch.tensor([True, True, False, False])

    masked_feature = encoder(points, mask=mask)
    trimmed_feature = encoder(valid_points)

    assert tuple(masked_feature.shape) == (64,)
    assert torch.allclose(masked_feature, trimmed_feature, atol=1.0e-6)


def test_pointnet_encoder_transform_nets_initialize_close_to_identity() -> None:
    encoder = PointNetEncoder(global_feature_dim=128)
    points = torch.randn(2, 64, 3, dtype=torch.float32)

    with torch.no_grad():
        input_transform = encoder.input_transform(points.transpose(1, 2))
        intermediate = encoder.conv2(encoder.conv1(points.transpose(1, 2)))
        feature_transform = encoder.feature_transform(intermediate)

    expected_input = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(2, -1, -1)
    expected_feature = torch.eye(64, dtype=torch.float32).unsqueeze(0).expand(2, -1, -1)
    assert torch.allclose(input_transform, expected_input, atol=1.0e-5)
    assert torch.allclose(feature_transform, expected_feature, atol=1.0e-5)
