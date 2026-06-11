from __future__ import annotations

from dataclasses import asdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from grasp6d_real.graspnet.dataset_writer import (
    GRASP_REPR_FIELD_NAMES,
    ProcessedShardReader,
    PROCESSED_INDEX_FIELD_NAMES,
    PROCESSED_SHARD_OPTIONAL_KEYS,
    PROCESSED_SHARD_REQUIRED_KEYS,
    PreprocessConfig,
    load_frame_records,
    load_processed_index,
    load_processed_meta,
    preprocess_graspnet_dataset,
)
from grasp6d_real.graspnet.io import write_jsonl
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.visualization.processed_sample_vis import inspect_processed_sample, select_processed_sample_record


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
    assert meta["depth_scale"] == 1000.0
    assert meta["grasp_repr"] == "translation_rotation_6d"
    assert meta["num_points"] == 1024
    assert meta["num_samples"] == len(records)
    assert meta["num_shards"] == 1
    assert meta["grasp_repr_dim"] == 9
    assert meta["grasp_repr_fields"] == list(GRASP_REPR_FIELD_NAMES)
    assert meta["index_schema"]["record_fields"] == list(PROCESSED_INDEX_FIELD_NAMES)
    assert meta["shard_schema"]["required_keys"] == list(PROCESSED_SHARD_REQUIRED_KEYS)
    assert meta["shard_schema"]["optional_keys"] == list(PROCESSED_SHARD_OPTIONAL_KEYS)
    assert meta["compatibility"]["index_sample_locator"] == ["shard_path", "sample_offset"]

    index_records = load_processed_index(index_path)
    assert len(index_records) == len(records)
    assert index_records[0].scene_id == frame_records[0].scene_id
    assert set(index_records[0].__dict__.keys()) == set(PROCESSED_INDEX_FIELD_NAMES)
    assert index_records[0].split == frame_records[0].split

    reader = ProcessedShardReader(config.output_root)
    sample = reader.load_sample(index_records[0])

    assert np.asarray(sample["points_local"], dtype=np.float32).shape == (1024, 3)
    assert np.asarray(sample["grasps_local"], dtype=np.float32).ndim == 2
    assert np.asarray(sample["grasps_local"], dtype=np.float32).shape[1] == 9
    assert np.asarray(sample["grasps_raw_17d"], dtype=np.float32).shape[1] == 17
    assert np.asarray(sample["T_local_to_cam"], dtype=np.float32).shape == (4, 4)
    assert np.asarray(sample["center_cam"], dtype=np.float32).shape == (3,)
    assert set(PROCESSED_SHARD_REQUIRED_KEYS).issubset(sample.keys())
    assert set(PROCESSED_SHARD_OPTIONAL_KEYS).issubset(sample.keys())


def test_preprocess_graspnet_dataset_meta_tracks_current_artifact_contract(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:3], num_objects=min(3, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_contract"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=2,
        random_seed=31,
    )

    meta_path, index_path, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )

    assert len(records) >= 1

    meta = load_processed_meta(meta_path)
    index_records = load_processed_index(index_path)
    assert meta["camera"] == "realsense"
    assert meta["depth_scale"] == 1000.0
    assert meta["num_points"] == 1024
    assert meta["grasp_repr"] == "translation_rotation_6d"
    assert meta["num_samples"] == len(records) == len(index_records)
    assert meta["num_shards"] == len(list((output_root / "shards").glob("shard_*.npz")))

    for record in index_records:
        assert record.camera == meta["camera"]
        assert record.num_points == meta["num_points"]
        assert record.factor_depth == meta["depth_scale"]
        assert record.shard_path.startswith("shards/shard_")
        assert record.split in {"train", "val", "test"}


def test_preprocess_graspnet_dataset_parallel_writes_readable_shards(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:3], num_objects=min(3, original.num_objects))]

    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(tmp_path / "graspnet_pointcloud_parallel"),
        shard_size=8,
        random_seed=11,
        num_workers=2,
        frames_per_task=1,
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
    assert meta["num_workers"] == 2
    assert meta["frames_per_task"] == 1

    index_records = load_processed_index(index_path)
    reader = ProcessedShardReader(config.output_root)
    sample = reader.load_sample(index_records[-1])

    assert np.asarray(sample["points_local"], dtype=np.float32).shape == (1024, 3)
    assert np.asarray(sample["grasps_local"], dtype=np.float32).shape[1] == 9


def test_preprocess_graspnet_dataset_resumes_from_existing_outputs(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:4], num_objects=min(4, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_resume"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=2,
        random_seed=13,
    )

    _, _, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )
    assert len(records) >= 2

    first_pass_records = load_processed_index(output_root / "index.jsonl")
    keep_records = first_pass_records[:2]
    keep_shard_ids = {record.shard_id for record in keep_records}
    keep_sample_ids = {record.sample_id for record in keep_records}

    write_jsonl(output_root / "index.jsonl", [asdict(record) for record in keep_records])
    for shard_path in (output_root / "shards").glob("shard_*.npz"):
        shard_id = int(shard_path.stem.rsplit("_", 1)[-1])
        if shard_id not in keep_shard_ids:
            shard_path.unlink()

    _, _, resumed_records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )

    resumed_index = load_processed_index(output_root / "index.jsonl")
    resumed_sample_ids = {record.sample_id for record in resumed_index}
    assert keep_sample_ids.issubset(resumed_sample_ids)
    assert len(resumed_records) == len(resumed_index)
    assert len(resumed_index) >= len(first_pass_records)


def test_preprocess_graspnet_dataset_recovers_index_from_shards(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:3], num_objects=min(3, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_recover"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=2,
        random_seed=17,
    )

    _, _, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )
    assert len(records) > 0

    (output_root / "index.jsonl").unlink()

    _, _, recovered_records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )

    recovered_index = load_processed_index(output_root / "index.jsonl")
    assert len(recovered_records) == len(recovered_index)
    assert {record.sample_id for record in recovered_index} == {record.sample_id for record in records}


def test_select_processed_sample_record_filters_by_scene_frame_object(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:3], num_objects=min(3, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_select"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=8,
        random_seed=19,
    )

    _, _, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )
    assert records

    target = records[0]
    selected = select_processed_sample_record(
        output_root,
        scene_id=target.scene_id,
        frame_id=target.frame_id,
        object_id=target.object_id,
    )

    assert selected.sample_id == target.sample_id


def test_inspect_processed_sample_writes_report_and_cloud_without_window(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:2], num_objects=min(2, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_vis"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=8,
        random_seed=23,
    )

    _, _, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )
    assert records

    vis_output_dir = tmp_path / "vis_processed_sample"
    result = inspect_processed_sample(
        output_root,
        output_dir=vis_output_dir,
        sample_id=records[0].sample_id,
        open_window=False,
        point_size=2.0,
        max_grasps_to_show=10,
    )

    assert Path(result["report_path"]).exists()
    assert Path(result["artifacts"]["cloud_path"]).exists()
    assert result["record"]["sample_id"] == records[0].sample_id
    assert result["report"]["sample"]["num_points"] == 1024
    assert result["artifacts"]["window_opened"] is False


def test_inspect_processed_sample_works_without_meta_json(tmp_path: Path) -> None:
    original = load_frame_records("data/index/graspnet_realsense_frames.jsonl")[0]
    frame_records = [replace(original, object_ids=original.object_ids[:1], num_objects=min(1, original.num_objects))]

    output_root = tmp_path / "graspnet_pointcloud_no_meta"
    config = PreprocessConfig(
        dataset_root="data/graspnet_raw",
        index_path="data/index/graspnet_realsense_frames.jsonl",
        output_root=str(output_root),
        shard_size=8,
        random_seed=29,
    )

    meta_path, _, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )
    assert records
    meta_path.unlink()

    result = inspect_processed_sample(
        output_root,
        output_dir=tmp_path / "vis_processed_sample_no_meta",
        sample_id=records[0].sample_id,
        open_window=False,
    )

    assert result["report"]["meta"]["metadata_complete"] is False
    assert Path(result["report_path"]).exists()


def test_load_processed_index_backfills_split_for_legacy_rows(tmp_path: Path) -> None:
    legacy_index = tmp_path / "index.jsonl"
    write_jsonl(
        legacy_index,
        [
            {
                "sample_id": "scene_0000_0000_object_001",
                "shard_id": 0,
                "shard_path": "shards/shard_000000.npz",
                "sample_offset": 0,
                "scene_id": "scene_0000",
                "frame_id": "0000",
                "ann_id": 0,
                "camera": "realsense",
                "object_id": 1,
                "num_points": 1024,
                "num_grasps": 8,
                "valid_point_count": 900,
                "num_points_after_workspace": 900,
                "num_points_after_outlier": 860,
                "center_cam": [0.0, 0.0, 0.5],
                "radius": 0.12,
                "factor_depth": 1000.0,
            },
            {
                "sample_id": "scene_0023_0000_object_001",
                "shard_id": 0,
                "shard_path": "shards/shard_000000.npz",
                "sample_offset": 1,
                "scene_id": "scene_0023",
                "frame_id": "0000",
                "ann_id": 0,
                "camera": "realsense",
                "object_id": 1,
                "num_points": 1024,
                "num_grasps": 8,
                "valid_point_count": 900,
                "num_points_after_workspace": 900,
                "num_points_after_outlier": 860,
                "center_cam": [0.0, 0.0, 0.5],
                "radius": 0.12,
                "factor_depth": 1000.0,
            },
            {
                "sample_id": "scene_0028_0000_object_001",
                "shard_id": 0,
                "shard_path": "shards/shard_000000.npz",
                "sample_offset": 2,
                "scene_id": "scene_0028",
                "frame_id": "0000",
                "ann_id": 0,
                "camera": "realsense",
                "object_id": 1,
                "num_points": 1024,
                "num_grasps": 8,
                "valid_point_count": 900,
                "num_points_after_workspace": 900,
                "num_points_after_outlier": 860,
                "center_cam": [0.0, 0.0, 0.5],
                "radius": 0.12,
                "factor_depth": 1000.0,
            },
        ],
    )

    records = load_processed_index(legacy_index)
    assert [record.split for record in records] == ["train", "val", "test"]
