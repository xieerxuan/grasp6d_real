from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grasp6d_real.graspnet.dump_adapter import save_graspnet_dump
from grasp6d_real.graspnet.eval_adapter import (
    _make_graspnet_evaluator,
    diagnose_frame_grasps,
    summarize_grasp_diagnostics,
    write_evaluation_summary,
    write_grasp_diagnostics_jsonl,
)
from grasp6d_real.graspnet.io import RGBDFrame


def _make_grasp(score: float, *, tx: float, width: float = 0.04, object_id: int = 1) -> np.ndarray:
    grasp = np.zeros(17, dtype=np.float32)
    grasp[0] = float(score)
    grasp[1] = float(width)
    grasp[2] = 0.02
    grasp[3] = 0.02
    grasp[4:13] = np.eye(3, dtype=np.float32).reshape(9)
    grasp[13:16] = np.array([tx, 0.0, 1.0], dtype=np.float32)
    grasp[16] = float(object_id)
    return grasp


def _make_frame() -> RGBDFrame:
    depth = np.zeros((5, 5), dtype=np.uint16)
    depth[2, 2] = 1000
    return RGBDFrame(
        scene_id="scene_0025",
        frame_id="0000",
        camera="realsense",
        rgb=np.zeros((5, 5, 3), dtype=np.uint8),
        depth=depth,
        label=np.zeros((5, 5), dtype=np.uint16),
        camK=np.array([[1000.0, 0.0, 2.0], [0.0, 1000.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        factor_depth=1000.0,
        object_ids=[1],
        num_objects=1,
    )


def test_diagnose_frame_grasps_exports_collision_and_valid_contact(tmp_path: Path) -> None:
    grasps = np.stack(
        [
            _make_grasp(0.9, tx=0.0, object_id=3),
            _make_grasp(0.4, tx=0.2, object_id=4),
        ],
        axis=0,
    )
    save_graspnet_dump(grasps, tmp_path, scene_id=25, camera="realsense", frame_id=0)

    frame_summary, diagnostics = diagnose_frame_grasps(
        dump_dir=tmp_path,
        frame=_make_frame(),
        empty_thresh=1,
        batch_size=16,
    )

    assert frame_summary.num_grasps == 2
    assert frame_summary.num_valid_contact == 1
    assert frame_summary.num_collision_free_and_valid_contact == 1
    assert frame_summary.non_empty_closing_region_ratio == 0.5
    assert [row.grasp_index for row in diagnostics] == [0, 1]
    assert [row.score for row in diagnostics] == [0.8999999761581421, 0.4000000059604645]
    assert [row.valid_contact for row in diagnostics] == [True, False]
    assert [row.non_empty_closing_region for row in diagnostics] == [True, False]
    assert [row.collision_free_and_valid_contact for row in diagnostics] == [True, False]
    assert [row.object_id for row in diagnostics] == [3, 4]


def test_grasp_diagnostic_summary_and_json_outputs(tmp_path: Path) -> None:
    grasps = np.stack([_make_grasp(0.8, tx=0.0)], axis=0)
    save_graspnet_dump(grasps, tmp_path / "dump", scene_id=25, camera="realsense", frame_id=0)
    frame_summary, diagnostics = diagnose_frame_grasps(
        dump_dir=tmp_path / "dump",
        frame=_make_frame(),
        empty_thresh=1,
    )

    jsonl_path = write_grasp_diagnostics_jsonl(tmp_path / "diagnostics" / "grasps.jsonl", diagnostics)
    summary = summarize_grasp_diagnostics(
        [frame_summary],
        dump_dir=tmp_path / "dump",
        jsonl_path=jsonl_path,
        summary_path=tmp_path / "diagnostics" / "summary.json",
    )
    summary_path = write_evaluation_summary(tmp_path / "diagnostics" / "summary.json", summary)

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rows[0]["scene_id"] == "scene_0025"
    assert rows[0]["collision"] is False
    assert rows[0]["valid_contact"] is True
    assert payload["num_frames"] == 1
    assert payload["num_grasps"] == 1
    assert payload["collision_grasp_ratio"] == 0.0
    assert payload["non_empty_closing_region_ratio"] == 1.0
    assert payload["collision_free_and_valid_contact_ratio"] == 1.0


def test_valid_contact_uses_non_empty_closing_region_when_empty_filter_is_disabled(tmp_path: Path) -> None:
    grasps = np.stack(
        [
            _make_grasp(0.9, tx=0.0),
            _make_grasp(0.4, tx=0.2),
        ],
        axis=0,
    )
    save_graspnet_dump(grasps, tmp_path, scene_id=25, camera="realsense", frame_id=0)

    frame_summary, diagnostics = diagnose_frame_grasps(
        dump_dir=tmp_path,
        frame=_make_frame(),
        empty_thresh=0,
    )

    assert [row.inner_count for row in diagnostics] == [1, 0]
    assert [row.valid_contact for row in diagnostics] == [True, False]
    assert frame_summary.non_empty_closing_region_ratio == 0.5


def test_scene_evaluator_uses_custom_scene_ids_for_local_subset() -> None:
    evaluator = _make_graspnet_evaluator(
        root=Path("data/graspnet_raw"),
        camera="realsense",
        scene_ids=["scene_0000", "scene_0019"],
        split="train",
    )

    assert evaluator.split == "train"
    assert evaluator.sceneIds == [0, 19]
