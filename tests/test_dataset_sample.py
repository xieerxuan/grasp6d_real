from __future__ import annotations

import math
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from grasp6d_real.dataset import (
    BalancedEvaluatorDataset,
    CVAESamplerDataset,
    Compose,
    EvaluatorDataset,
    GeneratedEvaluatorDataset,
    PointDropout,
    PointJitter,
    RandomYawRotation,
    grasp_batch_collate,
)
from grasp6d_real.dataset.generated_evaluator_dataset import (
    GENERATED_EVALUATOR_FORMAT_VERSION,
    GeneratedEvaluatorRecord,
)


def test_cvae_sampler_dataset_returns_expected_shapes() -> None:
    dataset = CVAESamplerDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=7,
        max_samples=8,
    )

    sample = dataset[0]
    assert tuple(sample["points"].shape) == (1024, 3)
    assert tuple(sample["grasp"].shape) == (10,)
    assert sample["grasp_width"].ndim == 0
    assert sample["grasp_depth"].ndim == 0
    assert sample["grasp_height"].ndim == 0
    assert sample["quality"].ndim == 0

    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=grasp_batch_collate)
    batch = next(iter(loader))

    assert tuple(batch["points"].shape) == (4, 1024, 3)
    assert tuple(batch["grasp"].shape) == (4, 10)
    assert tuple(batch["grasp_width"].shape) == (4,)
    assert tuple(batch["quality"].shape) == (4,)


def test_evaluator_dataset_returns_balanced_positive_negative_samples() -> None:
    dataset = EvaluatorDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=11,
        max_samples=64,
        negative_ratio=0.5,
        hard_negative_ratio=0.5,
    )

    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=grasp_batch_collate)
    batch = next(iter(loader))

    assert tuple(batch["points"].shape) == (32, 1024, 3)
    assert tuple(batch["grasp"].shape) == (32, 10)
    assert tuple(batch["label"].shape) == (32,)
    assert tuple(batch["grasp_width"].shape) == (32,)

    num_negative = int((batch["label"] == 0).sum().item())
    num_positive = int((batch["label"] == 1).sum().item())
    assert num_negative > 0
    assert num_positive > 0
    assert abs(num_negative - num_positive) <= 12


def test_evaluator_negative_grasps_differ_from_positive_reference() -> None:
    dataset = EvaluatorDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=19,
        max_samples=128,
        negative_ratio=1.0,
        hard_negative_ratio=1.0,
    )

    sample = dataset[0]
    assert sample["is_negative"] is True
    assert sample["negative_kind"] == "hard"
    assert tuple(sample["grasp"].shape) == (10,)
    assert tuple(sample["positive_grasp"].shape) == (10,)

    diff = torch.norm(sample["grasp"] - sample["positive_grasp"], p=2).item()
    translation_diff = torch.norm(sample["grasp"][:3] - sample["positive_grasp"][:3], p=2).item()
    assert diff > 1.0e-4
    assert translation_diff >= dataset.min_negative_translation - 1.0e-6
    assert torch.allclose(sample["grasp"][9:], sample["positive_grasp"][9:], atol=1.0e-6)


def test_sampler_dataset_transform_rotates_points_and_grasp_consistently() -> None:
    base_dataset = CVAESamplerDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=5,
        max_samples=4,
    )
    rotated_dataset = CVAESamplerDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=5,
        max_samples=4,
        transform=Compose(
            [
                RandomYawRotation(min_angle=math.pi / 2.0, max_angle=math.pi / 2.0, p=1.0),
                PointJitter(std=0.0, p=1.0),
                PointDropout(max_dropout_ratio=0.0, p=1.0),
            ]
        ),
    )

    base = base_dataset[0]
    rotated = rotated_dataset[0]
    expected_points = torch.stack([-base["points"][:, 1], base["points"][:, 0], base["points"][:, 2]], dim=-1)
    expected_translation = torch.tensor(
        [-base["grasp"][1], base["grasp"][0], base["grasp"][2]],
        dtype=base["grasp"].dtype,
    )

    assert torch.allclose(rotated["points"], expected_points, atol=1.0e-5)
    assert torch.allclose(rotated["grasp"][:3], expected_translation, atol=1.0e-5)
    assert torch.allclose(rotated["grasp"][9:], base["grasp"][9:], atol=1.0e-6)
    assert torch.allclose(
        torch.linalg.norm(rotated["points"], dim=-1),
        torch.linalg.norm(base["points"], dim=-1),
        atol=1.0e-5,
    )


def test_grasp_batch_collate_keeps_variable_length_tensors_as_lists() -> None:
    batch = [
        {
            "sample_id": "a",
            "points": torch.zeros(4, 3),
            "grasps": torch.zeros(2, 10),
            "is_negative": False,
        },
        {
            "sample_id": "b",
            "points": torch.ones(4, 3),
            "grasps": torch.ones(3, 10),
            "is_negative": True,
        },
    ]

    collated = grasp_batch_collate(batch)

    assert tuple(collated["points"].shape) == (2, 4, 3)
    assert isinstance(collated["grasps"], list)
    assert len(collated["grasps"]) == 2
    assert tuple(collated["grasps"][0].shape) == (2, 10)
    assert tuple(collated["grasps"][1].shape) == (3, 10)
    assert collated["sample_id"] == ["a", "b"]
    assert torch.equal(collated["is_negative"], torch.tensor([False, True]))


def _write_generated_evaluator_fixture(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir()
    points = np.zeros((2, 4, 3), dtype=np.float32)
    grasp = np.zeros((2, 10), dtype=np.float32)
    grasp[:, 3] = 1.0
    grasp[:, 7] = 1.0
    grasp[:, 9] = 0.04
    np.savez_compressed(
        root / "shards" / "shard_000000.npz",
        sample_id=np.asarray(["scene_0000_0000_object_001_gen_0000", "scene_0000_0000_object_001_gen_0001"]),
        source_sample_id=np.asarray(["scene_0000_0000_object_001", "scene_0000_0000_object_001"]),
        scene_id=np.asarray(["scene_0000", "scene_0000"]),
        frame_id=np.asarray(["0000", "0000"]),
        camera=np.asarray(["realsense", "realsense"]),
        object_id=np.asarray([1, 1], dtype=np.int32),
        points_local=points,
        grasp=grasp,
        label=np.asarray([0.0, 1.0], dtype=np.float32),
        label_reason=np.asarray(["collision", "near_gt_positive"]),
        sampler_score=np.asarray([1.0, 1.0], dtype=np.float32),
        collision=np.asarray([True, False], dtype=bool),
        empty=np.asarray([False, False], dtype=bool),
        inner_count=np.asarray([3, 5], dtype=np.int32),
        nearest_gt_distance=np.asarray([0.1, 0.001], dtype=np.float32),
        nearest_gt_rotation_error=np.asarray([1.0, 0.01], dtype=np.float32),
        nearest_gt_width_error=np.asarray([0.05, 0.001], dtype=np.float32),
        nearest_gt_score=np.asarray([0.2, 0.9], dtype=np.float32),
    )
    records = [
        GeneratedEvaluatorRecord(
            sample_id="scene_0000_0000_object_001_gen_0000",
            source_sample_id="scene_0000_0000_object_001",
            shard_id=0,
            shard_path="shards/shard_000000.npz",
            sample_offset=0,
            scene_id="scene_0000",
            split="train",
            frame_id="0000",
            camera="realsense",
            object_id=1,
            label=0.0,
            label_reason="collision",
        ),
        GeneratedEvaluatorRecord(
            sample_id="scene_0000_0000_object_001_gen_0001",
            source_sample_id="scene_0000_0000_object_001",
            shard_id=0,
            shard_path="shards/shard_000000.npz",
            sample_offset=1,
            scene_id="scene_0000",
            split="train",
            frame_id="0000",
            camera="realsense",
            object_id=1,
            label=1.0,
            label_reason="near_gt_positive",
        ),
    ]
    (root / "index.jsonl").write_text(
        "\n".join(json.dumps(asdict(record), ensure_ascii=True, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
    (root / "meta.json").write_text(
        json.dumps(
            {
                "dataset_format_version": GENERATED_EVALUATOR_FORMAT_VERSION,
                "camera": "realsense",
                "num_points": 4,
                "num_samples": 2,
                "gripper_depth": 0.02,
                "gripper_height": 0.02,
            },
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )


def test_generated_evaluator_dataset_reads_static_on_generator_samples(tmp_path: Path) -> None:
    root = tmp_path / "generated_eval"
    _write_generated_evaluator_fixture(root)

    dataset = GeneratedEvaluatorDataset(generated_root=root, split="train", camera="realsense")
    sample = dataset[0]

    assert len(dataset) == 2
    assert tuple(sample["points"].shape) == (4, 3)
    assert tuple(sample["grasp"].shape) == (10,)
    assert sample["label"].item() == 0.0
    assert sample["is_negative"] is True
    assert sample["negative_kind"] == "generated"
    assert sample["label_reason"] == "collision"


def test_balanced_evaluator_dataset_keeps_positive_negative_ratio(tmp_path: Path) -> None:
    generated_root = tmp_path / "generated_eval"
    _write_generated_evaluator_fixture(generated_root)
    positive_dataset = EvaluatorDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=31,
        max_samples=8,
        negative_ratio=0.0,
    )
    synthetic_negative_dataset = EvaluatorDataset(
        processed_root="data/graspnet_pointcloud",
        split="train",
        seed=37,
        max_samples=8,
        negative_ratio=1.0,
    )
    generated_dataset = GeneratedEvaluatorDataset(
        generated_root=generated_root,
        split="train",
        camera="realsense",
        label_filter="negative",
    )
    dataset = BalancedEvaluatorDataset(
        positive_dataset=positive_dataset,
        synthetic_negative_dataset=synthetic_negative_dataset,
        generated_negative_dataset=generated_dataset,
        epoch_size=512,
        positive_fraction=0.5,
        generated_negative_fraction=0.5,
        seed=41,
    )

    labels = []
    sources = []
    for index in range(len(dataset)):
        sample = dataset[index]
        labels.append(float(sample["label"].item()))
        sources.append(sample["balanced_source"])

    positive_count = sum(1 for label in labels if label > 0.5)
    negative_count = len(labels) - positive_count
    generated_count = sources.count("generated_negative")
    synthetic_count = sources.count("synthetic_negative")

    assert abs(positive_count - negative_count) <= 80
    assert abs(generated_count - synthetic_count) <= 80
    assert sources.count("positive") == positive_count


def test_dataset_split_matches_fixed_scene_ranges() -> None:
    index_path = "data/graspnet_pointcloud/index.jsonl"
    with open(index_path, "r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    train_expected = sum(1 for row in rows if int(row["scene_id"].split("_")[-1]) <= 19)
    val_expected = sum(1 for row in rows if 20 <= int(row["scene_id"].split("_")[-1]) <= 24)
    test_expected = sum(1 for row in rows if 25 <= int(row["scene_id"].split("_")[-1]) <= 29)

    train_dataset = CVAESamplerDataset(processed_root="data/graspnet_pointcloud", split="train", seed=1)
    val_dataset = CVAESamplerDataset(processed_root="data/graspnet_pointcloud", split="val", seed=1)
    test_dataset = CVAESamplerDataset(processed_root="data/graspnet_pointcloud", split="test", seed=1)

    assert len(train_dataset) == train_expected
    assert len(val_dataset) == val_expected
    assert len(test_dataset) == test_expected

    assert all(int(record.scene_id.split("_")[-1]) <= 19 for record in train_dataset.records)
    assert all(20 <= int(record.scene_id.split("_")[-1]) <= 24 for record in val_dataset.records)
    assert all(25 <= int(record.scene_id.split("_")[-1]) <= 29 for record in test_dataset.records)
