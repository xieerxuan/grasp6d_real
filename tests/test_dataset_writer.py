from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from grasp6d_real.graspnet.dataset_writer import (
    ProcessedShardReader,
    PreprocessConfig,
    load_frame_records,
    load_processed_index,
    load_processed_meta,
    preprocess_graspnet_dataset,
)
from grasp6d_real.graspnet.io import load_rgbd_frame


def test_preprocess_graspnet_dataset_writes_readable_shards(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:2], num_objects=min(2, original.num_objects))]

    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(tmp_path / "graspnet_pointcloud"),
        shard_size=8,
        random_seed=7,
    )

    meta_path, index_path, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )

    assert meta_path.exists()
    assert index_path.exists()
    assert len(records) > 0

    meta = load_processed_meta(meta_path)
    assert meta["camera"] == "realsense"
    assert meta["num_points"] == 1024
    assert meta["num_samples"] == len(records)

    index_records = load_processed_index(index_path)
    assert len(index_records) == len(records)
    assert index_records[0].scene_id == frame_records[0].scene_id

    reader = ProcessedShardReader(config.output_root)
    sample = reader.load_sample(index_records[0])

    assert np.asarray(sample["points_local"], dtype=np.float32).shape == (1024, 3)
    assert np.asarray(sample["grasps_local"], dtype=np.float32).ndim == 2
    assert np.asarray(sample["grasps_local"], dtype=np.float32).shape[1] == 9
    assert np.asarray(sample["grasps_raw_17d"], dtype=np.float32).shape[1] == 17
    assert np.asarray(sample["T_local_to_cam"], dtype=np.float32).shape == (4, 4)
    assert np.asarray(sample["center_cam"], dtype=np.float32).shape == (3,)
