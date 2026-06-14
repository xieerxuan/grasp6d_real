from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from graspnetAPI import GraspGroup

from grasp6d_real.graspnet.dump_adapter import graspnet_dump_path, save_graspnet_dump, save_graspnet_dumps


def _make_grasp(score: float = 0.8, width: float = 0.04, object_id: int = 1) -> np.ndarray:
    grasp = np.zeros(17, dtype=np.float32)
    grasp[0] = float(score)
    grasp[1] = float(width)
    grasp[2] = 0.02
    grasp[3] = 0.02
    grasp[4:13] = np.eye(3, dtype=np.float32).reshape(9)
    grasp[16] = float(object_id)
    return grasp


def test_graspnet_dump_path_normalizes_scene_and_frame(tmp_path: Path) -> None:
    path = graspnet_dump_path(tmp_path, scene_id=25, camera="realsense", frame_id=7)

    assert path == tmp_path / "scene_0025" / "realsense" / "0007.npy"


def test_save_graspnet_dump_writes_scene_camera_frame_npy(tmp_path: Path) -> None:
    grasp_array = np.stack([_make_grasp(score=0.9, width=0.031, object_id=3)], axis=0)
    record = save_graspnet_dump(
        GraspGroup(grasp_array),
        tmp_path,
        scene_id="scene_0025",
        camera="realsense",
        frame_id="0007",
    )

    expected_path = tmp_path / "scene_0025" / "realsense" / "0007.npy"
    assert record.path == str(expected_path)
    assert record.num_grasps == 1
    assert expected_path.is_file()
    np.testing.assert_allclose(np.load(expected_path), grasp_array, atol=1.0e-6)


def test_save_graspnet_dump_accepts_empty_17d_array(tmp_path: Path) -> None:
    record = save_graspnet_dump(
        np.zeros((0, 17), dtype=np.float32),
        tmp_path,
        scene_id=25,
        camera="realsense",
        frame_id=0,
    )

    saved = np.load(tmp_path / "scene_0025" / "realsense" / "0000.npy")
    assert record.num_grasps == 0
    assert saved.shape == (0, 17)


def test_save_graspnet_dump_rejects_non_17d_arrays(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="shape"):
        save_graspnet_dump(np.zeros((2, 10), dtype=np.float32), tmp_path, scene_id=0, camera="realsense", frame_id=0)


def test_save_graspnet_dumps_returns_summary(tmp_path: Path) -> None:
    first = np.stack([_make_grasp(score=0.6), _make_grasp(score=0.5)], axis=0)
    second = np.zeros((0, 17), dtype=np.float32)

    summary = save_graspnet_dumps(
        [
            {"scene_id": "scene_0025", "camera": "realsense", "frame_id": "0000", "grasp_group": first},
            {"scene_id": "scene_0025", "camera": "realsense", "frame_id": "0001", "grasp_group": second},
        ],
        tmp_path,
    )

    assert summary.num_frames == 2
    assert summary.num_grasps == 2
    assert [record.frame_id for record in summary.records] == ["0000", "0001"]
    assert (tmp_path / "scene_0025" / "realsense" / "0000.npy").is_file()
    assert (tmp_path / "scene_0025" / "realsense" / "0001.npy").is_file()
