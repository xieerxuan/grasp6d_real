from __future__ import annotations

from pathlib import Path

from grasp6d_real.dataset import GraspNetSceneDataset
from grasp6d_real.graspnet.io import FrameRecord


def _write_index(path: Path) -> None:
    rows = [
        FrameRecord(
            scene_index=0,
            scene_id="scene_0000",
            split="train",
            camera="realsense",
            frame_index=0,
            frame_id="0000",
            rgb_path="",
            depth_path="",
            label_path="",
            meta_path="",
            annotation_path="",
            camera_pose_path="",
            cam0_wrt_table_path="",
            camK_path="",
            collision_label_path="",
            object_ids=[1, 2],
            num_objects=2,
            factor_depth=1000.0,
        ),
        FrameRecord(
            scene_index=25,
            scene_id="scene_0025",
            split="test",
            camera="realsense",
            frame_index=7,
            frame_id="0007",
            rgb_path="",
            depth_path="",
            label_path="",
            meta_path="",
            annotation_path="",
            camera_pose_path="",
            cam0_wrt_table_path="",
            camK_path="",
            collision_label_path="",
            object_ids=[3],
            num_objects=1,
            factor_depth=1000.0,
        ),
    ]
    path.write_text("\n".join(row.to_json() for row in rows) + "\n", encoding="utf-8")


def test_scene_dataset_filters_index_records_without_loading_frames(tmp_path: Path) -> None:
    index_path = tmp_path / "index.jsonl"
    _write_index(index_path)

    dataset = GraspNetSceneDataset(
        dataset_root=tmp_path,
        index_path=index_path,
        split="test",
        camera="realsense",
        scene_ids=[25],
        frame_ids=[7],
    )

    assert len(dataset) == 1
    assert dataset.records[0].scene_id == "scene_0025"
    assert dataset.records[0].frame_id == "0007"
    assert dataset.records[0].object_ids == [3]
    assert dataset.summary()["scene_ids"] == ["scene_0025"]


def test_scene_dataset_max_frames_zero_is_empty(tmp_path: Path) -> None:
    index_path = tmp_path / "index.jsonl"
    _write_index(index_path)

    dataset = GraspNetSceneDataset(
        dataset_root=tmp_path,
        index_path=index_path,
        split="test",
        camera="realsense",
        max_frames=0,
    )

    assert len(dataset) == 0
    assert dataset.summary()["num_frames"] == 0
