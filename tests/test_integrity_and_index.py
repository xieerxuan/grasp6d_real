from __future__ import annotations

from pathlib import Path

from grasp6d_real.graspnet.constants import FRAME_FILE_SUFFIXES
from grasp6d_real.graspnet.index_builder import build_frame_index, inspect_graspnet_subset
from grasp6d_real.graspnet.io import load_jsonl


def _expected_subset_stats(dataset_root: Path, camera: str) -> tuple[int, int, int]:
    scenes_root = dataset_root / "scenes"
    scene_dirs = sorted(path for path in scenes_root.iterdir() if path.is_dir() and path.name.startswith("scene_"))
    model_count = len(sorted(path for path in (dataset_root / "models").iterdir() if path.is_dir()))
    total_frames = 0
    for scene_dir in scene_dirs:
        camera_dir = scene_dir / camera
        frame_sets = []
        for subdir_name, suffix in FRAME_FILE_SUFFIXES.items():
            frame_sets.append({path.stem for path in (camera_dir / subdir_name).glob(f"*{suffix}")})
        total_frames += len(set.intersection(*frame_sets))
    return len(scene_dirs), model_count, total_frames


def test_integrity_report_for_local_subset() -> None:
    dataset_root = Path("data/graspnet_raw")
    report = inspect_graspnet_subset(dataset_root, camera="realsense")
    expected_scene_count, expected_model_count, expected_total_frames = _expected_subset_stats(dataset_root, "realsense")
    assert report.ok
    assert report.scene_count == expected_scene_count
    assert report.model_count == expected_model_count
    assert report.total_frames == expected_total_frames


def test_build_frame_index(tmp_path: Path) -> None:
    output = tmp_path / "graspnet_realsense_frames.jsonl"
    build_frame_index("data/graspnet_raw", output, camera="realsense")
    rows = load_jsonl(output)
    assert len(rows) == 30 * 256
    sample = rows[0]
    assert sample["scene_id"] == "scene_0000"
    assert sample["scene_index"] == 0
    assert sample["split"] == "train"
    assert sample["camera"] == "realsense"
    assert sample["frame_id"] == "0000"
    assert sample["frame_index"] == 0
    assert sample["rgb_path"].endswith("/realsense/rgb/0000.png")
    assert sample["meta_path"].endswith("/realsense/meta/0000.mat")
    assert sample["num_objects"] == len(sample["object_ids"])
    assert sample["factor_depth"] > 0.0

    assert rows[20 * 256]["scene_id"] == "scene_0020"
    assert rows[20 * 256]["split"] == "val"
    assert rows[25 * 256]["scene_id"] == "scene_0025"
    assert rows[25 * 256]["split"] == "test"
