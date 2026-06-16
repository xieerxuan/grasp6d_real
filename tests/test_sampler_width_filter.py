from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from grasp6d_real.dataset import CVAESamplerDataset
from grasp6d_real.graspnet.dataset_writer import ProcessedSampleRecord, load_processed_index, load_processed_meta
from grasp6d_real.graspnet.io import write_jsonl
from grasp6d_real.scripts.filter_sampler_width_dataset import filter_processed_sampler_width_dataset


def _make_record(*, sample_id: str, sample_offset: int, num_grasps: int) -> ProcessedSampleRecord:
    return ProcessedSampleRecord(
        sample_id=sample_id,
        shard_id=0,
        shard_path="shards/shard_000000.npz",
        sample_offset=sample_offset,
        scene_id="scene_0000",
        split="train",
        frame_id=f"{sample_offset:04d}",
        ann_id=sample_offset,
        camera="realsense",
        object_id=1,
        num_points=4,
        num_grasps=num_grasps,
        valid_point_count=4,
        num_points_after_workspace=4,
        num_points_after_outlier=4,
        center_cam=[0.0, 0.0, 0.0],
        radius=0.1,
        factor_depth=1000.0,
    )


def _write_processed_fixture(root: Path) -> None:
    (root / "shards").mkdir(parents=True)
    points = np.zeros((2, 4, 3), dtype=np.float32)
    grasps = np.empty((2,), dtype=object)
    widths = np.empty((2,), dtype=object)
    depths = np.empty((2,), dtype=object)
    heights = np.empty((2,), dtype=object)
    scores = np.empty((2,), dtype=object)
    raw_17d = np.empty((2,), dtype=object)

    grasps[0] = np.zeros((3, 9), dtype=np.float32)
    widths[0] = np.asarray([0.005, 0.04, 0.09], dtype=np.float32)
    depths[0] = np.asarray([0.02, 0.02, 0.02], dtype=np.float32)
    heights[0] = np.asarray([0.02, 0.02, 0.02], dtype=np.float32)
    scores[0] = np.asarray([0.1, 0.9, 0.2], dtype=np.float32)
    raw_17d[0] = np.zeros((3, 17), dtype=np.float32)
    raw_17d[0][:, 1] = widths[0]

    grasps[1] = np.zeros((2, 9), dtype=np.float32)
    widths[1] = np.asarray([0.081, 0.12], dtype=np.float32)
    depths[1] = np.asarray([0.02, 0.02], dtype=np.float32)
    heights[1] = np.asarray([0.02, 0.02], dtype=np.float32)
    scores[1] = np.asarray([0.3, 0.4], dtype=np.float32)
    raw_17d[1] = np.zeros((2, 17), dtype=np.float32)
    raw_17d[1][:, 1] = widths[1]

    np.savez_compressed(
        root / "shards" / "shard_000000.npz",
        sample_id=np.asarray(["sample_valid", "sample_invalid"]),
        scene_id=np.asarray(["scene_0000", "scene_0000"]),
        frame_id=np.asarray(["0000", "0001"]),
        ann_id=np.asarray([0, 1], dtype=np.int32),
        camera=np.asarray(["realsense", "realsense"]),
        object_id=np.asarray([1, 1], dtype=np.int32),
        factor_depth=np.asarray([1000.0, 1000.0], dtype=np.float32),
        points_local=points,
        grasps_local=grasps,
        grasp_widths=widths,
        grasp_depths=depths,
        grasp_heights=heights,
        grasp_scores=scores,
        grasps_raw_17d=raw_17d,
        T_local_to_cam=np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], axis=0),
        T_cam_to_local=np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], axis=0),
        center_cam=np.zeros((2, 3), dtype=np.float32),
        radius=np.asarray([0.1, 0.1], dtype=np.float32),
        valid_point_count=np.asarray([4, 4], dtype=np.int32),
        num_points_after_workspace=np.asarray([4, 4], dtype=np.int32),
        num_points_after_outlier=np.asarray([4, 4], dtype=np.int32),
    )
    records = [
        _make_record(sample_id="sample_valid", sample_offset=0, num_grasps=3),
        _make_record(sample_id="sample_invalid", sample_offset=1, num_grasps=2),
    ]
    write_jsonl(root / "index.jsonl", [asdict(record) for record in records])
    (root / "meta.json").write_text(
        """{
  "camera": "realsense",
  "dataset_format_version": 1,
  "grasp_repr_dim": 9,
  "num_points": 4,
  "num_samples": 2,
  "num_shards": 1
}
""",
        encoding="utf-8",
    )


def test_cvae_sampler_dataset_filters_positive_widths(tmp_path: Path) -> None:
    root = tmp_path / "processed"
    _write_processed_fixture(root)

    dataset = CVAESamplerDataset(processed_root=root, split="train", width_min=0.01, width_max=0.08)

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["sample_id"] == "sample_valid"
    np.testing.assert_allclose(float(sample["grasp_width"]), 0.04, atol=1.0e-6)
    np.testing.assert_allclose(float(sample["grasp"][9]), 0.04, atol=1.0e-6)


def test_filter_processed_sampler_width_dataset_writes_new_filtered_root(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "filtered"
    _write_processed_fixture(source_root)

    summary = filter_processed_sampler_width_dataset(
        input_root=source_root,
        output_root=target_root,
        num_workers=2,
        compress=False,
    )

    assert summary["num_samples"] == 1
    assert summary["dropped_samples"] == 1
    assert summary["total_source_grasps"] == 5
    assert summary["total_kept_grasps"] == 2
    assert summary["compressed"] is False
    assert summary["num_workers"] == 2
    assert (target_root / "index.jsonl").is_file()
    assert (target_root / "shards" / "shard_000000.npz").is_file()

    records = load_processed_index(target_root / "index.jsonl")
    assert len(records) == 1
    assert records[0].sample_id == "sample_valid"
    assert records[0].num_grasps == 2

    meta = load_processed_meta(target_root / "meta.json")
    assert meta["num_samples"] == 1
    assert meta["sampler_width_filter"]["width_min"] == 0.003
    assert meta["sampler_width_filter"]["width_max"] == 0.08
    assert meta["sampler_width_filter"]["compressed"] is False
    assert meta["sampler_width_filter"]["num_workers"] == 2

    dataset = CVAESamplerDataset(processed_root=target_root, split="train", return_all_grasps=True)
    sample = dataset[0]
    np.testing.assert_allclose(sample["grasp_widths"].numpy(), np.asarray([0.005, 0.04], dtype=np.float32))
