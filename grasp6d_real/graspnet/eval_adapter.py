from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from graspnetAPI import GraspGroup

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.collision_adapter import filter_collision_free_grasps
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.dump_adapter import graspnet_dump_path
from grasp6d_real.graspnet.io import RGBDFrame, normalize_scene_id


@dataclass(frozen=True)
class SceneEvaluationResult:
    scene_id: str
    ap: float
    num_annotations: int
    accuracy_shape: list[int]
    path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationSummary:
    dump_dir: str
    camera: str
    split: str
    top_k: int
    max_width: float
    scene_ids: list[str]
    num_scenes: int
    scene_ap: dict[str, float]
    mean_ap: float
    scene_results: list[SceneEvaluationResult]

    def to_dict(self) -> dict[str, object]:
        return {
            "dump_dir": self.dump_dir,
            "camera": self.camera,
            "split": self.split,
            "top_k": self.top_k,
            "max_width": self.max_width,
            "scene_ids": self.scene_ids,
            "num_scenes": self.num_scenes,
            "scene_ap": self.scene_ap,
            "mean_ap": self.mean_ap,
            "scene_results": [result.to_dict() for result in self.scene_results],
        }


@dataclass(frozen=True)
class GraspDiagnostic:
    scene_id: str
    frame_id: str
    camera: str
    grasp_index: int
    score: float
    width: float
    collision: bool
    valid_contact: bool
    non_empty_closing_region: bool
    collision_free_and_valid_contact: bool
    inner_count: int
    object_id: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FrameDiagnosticSummary:
    scene_id: str
    frame_id: str
    camera: str
    path: str
    num_grasps: int
    num_collision: int
    num_valid_contact: int
    num_collision_free_and_valid_contact: int
    collision_grasp_ratio: float
    non_empty_closing_region_ratio: float
    collision_free_and_valid_contact_ratio: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiagnosticSummary:
    dump_dir: str
    num_frames: int
    num_grasps: int
    num_collision: int
    num_valid_contact: int
    num_collision_free_and_valid_contact: int
    collision_grasp_ratio: float
    non_empty_closing_region_ratio: float
    collision_free_and_valid_contact_ratio: float
    frames: list[FrameDiagnosticSummary]
    jsonl_path: str | None = None
    summary_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "dump_dir": self.dump_dir,
            "num_frames": self.num_frames,
            "num_grasps": self.num_grasps,
            "num_collision": self.num_collision,
            "num_valid_contact": self.num_valid_contact,
            "num_collision_free_and_valid_contact": self.num_collision_free_and_valid_contact,
            "collision_grasp_ratio": self.collision_grasp_ratio,
            "non_empty_closing_region_ratio": self.non_empty_closing_region_ratio,
            "collision_free_and_valid_contact_ratio": self.collision_free_and_valid_contact_ratio,
            "jsonl_path": self.jsonl_path,
            "summary_path": self.summary_path,
            "frames": [frame.to_dict() for frame in self.frames],
        }


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _scene_int(scene_id: str | int) -> int:
    scene_name = normalize_scene_id(scene_id)
    return int(scene_name.split("_", maxsplit=1)[1])


def _normalize_scene_ids(scene_ids: Sequence[str | int] | str | int | None) -> list[str]:
    if scene_ids is None:
        return [normalize_scene_id(scene_id) for scene_id in range(25, 30)]
    if isinstance(scene_ids, (str, int)):
        values = [scene_ids]
    else:
        values = list(scene_ids)
    return [normalize_scene_id(value) for value in values]


def _make_graspnet_evaluator(*, root: Path, camera: str, scene_ids: Sequence[str | int], split: str):
    from graspnetAPI import GraspNet, GraspNetEval

    scene_indices = [_scene_int(scene_id) for scene_id in scene_ids]
    evaluator = GraspNetEval.__new__(GraspNetEval)
    GraspNet.__init__(
        evaluator,
        root=str(root),
        camera=str(camera),
        split="custom",
        sceneIds=scene_indices,
    )
    evaluator.split = str(split)
    return evaluator


def _write_json(path: str | Path, payload: dict[str, object]) -> Path:
    resolved = resolve_path(path)
    if resolved is None:
        raise ValueError("output path must not be None")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
        stream.write("\n")
    return resolved


def _load_dump_grasp_group(
    dump_dir: str | Path,
    *,
    scene_id: str | int,
    camera: str,
    frame_id: str | int,
    allow_missing: bool,
) -> tuple[GraspGroup, Path]:
    path = graspnet_dump_path(dump_dir, scene_id=scene_id, camera=camera, frame_id=frame_id)
    if not path.is_file():
        if allow_missing:
            return GraspGroup(np.zeros((0, 17), dtype=np.float32)), path
        raise FileNotFoundError(f"missing GraspNet dump file: {path}")
    return GraspGroup().from_npy(str(path)), path


def run_graspnet_scene_evaluation(
    *,
    dataset_root: str | Path,
    dump_dir: str | Path,
    camera: str,
    scene_ids: Sequence[str | int] | str | int | None = None,
    split: str = "test",
    top_k: int = 50,
    max_width: float = 0.1,
    output_dir: str | Path | None = None,
) -> EvaluationSummary:
    """Run official GraspNetAPI scene evaluation for selected scenes."""

    root = resolve_path(dataset_root)
    if root is None:
        raise ValueError("dataset_root must not be None")
    dump_root = resolve_path(dump_dir)
    if dump_root is None:
        raise ValueError("dump_dir must not be None")
    if not dump_root.is_dir():
        raise FileNotFoundError(f"dump_dir not found: {dump_root}")

    normalized_scenes = _normalize_scene_ids(scene_ids)
    evaluator = _make_graspnet_evaluator(
        root=root,
        camera=str(camera),
        scene_ids=normalized_scenes,
        split=str(split),
    )
    result_dir = resolve_path(output_dir) if output_dir is not None else None
    if result_dir is not None:
        result_dir.mkdir(parents=True, exist_ok=True)

    scene_results: list[SceneEvaluationResult] = []
    for scene_name in normalized_scenes:
        scene_index = _scene_int(scene_name)
        accuracy = evaluator.eval_scene(
            scene_index,
            str(dump_root),
            TOP_K=int(top_k),
            return_list=False,
            vis=False,
            max_width=float(max_width),
        )
        accuracy_array = np.asarray(accuracy, dtype=np.float32)
        ap = float(np.mean(accuracy_array)) if accuracy_array.size else 0.0
        path = ""
        if result_dir is not None:
            scene_path = result_dir / f"{scene_name}_accuracy.npy"
            np.save(scene_path, accuracy_array)
            path = str(scene_path)
        scene_results.append(
            SceneEvaluationResult(
                scene_id=scene_name,
                ap=ap,
                num_annotations=int(accuracy_array.shape[0]) if accuracy_array.ndim >= 1 else 0,
                accuracy_shape=list(accuracy_array.shape),
                path=path,
            )
        )

    scene_ap = {result.scene_id: result.ap for result in scene_results}
    mean_ap = float(np.mean(list(scene_ap.values()))) if scene_ap else 0.0
    return EvaluationSummary(
        dump_dir=str(dump_root),
        camera=str(camera),
        split=str(split),
        top_k=int(top_k),
        max_width=float(max_width),
        scene_ids=normalized_scenes,
        num_scenes=len(scene_results),
        scene_ap=scene_ap,
        mean_ap=mean_ap,
        scene_results=scene_results,
    )


def diagnose_frame_grasps(
    *,
    dump_dir: str | Path,
    frame: RGBDFrame,
    empty_thresh: int = 0,
    finger_width: float = 0.004,
    depth_base: float = 0.02,
    height: float = 0.02,
    workspace_margin: float = 0.08,
    batch_size: int = 256,
    allow_missing: bool = False,
) -> tuple[FrameDiagnosticSummary, list[GraspDiagnostic]]:
    """Export collision/contact diagnostics for one prediction dump frame."""

    grasp_group, path = _load_dump_grasp_group(
        dump_dir,
        scene_id=frame.scene_id,
        camera=frame.camera,
        frame_id=frame.frame_id,
        allow_missing=allow_missing,
    )
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
    points, _valid_mask = depth_to_cloud(frame.depth, frame.camK, frame.factor_depth, organized=False)
    collision_result = filter_collision_free_grasps(
        grasp_group,
        points,
        empty_thresh=int(empty_thresh),
        finger_width=float(finger_width),
        depth_base=float(depth_base),
        height=float(height),
        workspace_margin=float(workspace_margin),
        batch_size=int(batch_size),
    )

    diagnostics: list[GraspDiagnostic] = []
    valid_contact_threshold = max(1, int(empty_thresh))
    for index, grasp in enumerate(grasp_array):
        collision = bool(collision_result.collision_mask[index])
        inner_count = int(collision_result.inner_counts[index])
        valid_contact = inner_count >= valid_contact_threshold
        collision_free_and_valid_contact = (not collision) and valid_contact
        diagnostics.append(
            GraspDiagnostic(
                scene_id=frame.scene_id,
                frame_id=frame.frame_id,
                camera=frame.camera,
                grasp_index=int(index),
                score=float(grasp[0]),
                width=float(grasp[1]),
                collision=collision,
                valid_contact=valid_contact,
                non_empty_closing_region=valid_contact,
                collision_free_and_valid_contact=collision_free_and_valid_contact,
                inner_count=inner_count,
                object_id=int(round(float(grasp[16]))),
            )
        )

    num_grasps = len(diagnostics)
    num_collision = sum(int(row.collision) for row in diagnostics)
    num_valid_contact = sum(int(row.valid_contact) for row in diagnostics)
    num_both = sum(int(row.collision_free_and_valid_contact) for row in diagnostics)
    summary = FrameDiagnosticSummary(
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        camera=frame.camera,
        path=str(path),
        num_grasps=num_grasps,
        num_collision=num_collision,
        num_valid_contact=num_valid_contact,
        num_collision_free_and_valid_contact=num_both,
        collision_grasp_ratio=_safe_ratio(num_collision, num_grasps),
        non_empty_closing_region_ratio=_safe_ratio(num_valid_contact, num_grasps),
        collision_free_and_valid_contact_ratio=_safe_ratio(num_both, num_grasps),
    )
    return summary, diagnostics


def summarize_grasp_diagnostics(
    frame_summaries: Iterable[FrameDiagnosticSummary],
    *,
    dump_dir: str | Path,
    jsonl_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> DiagnosticSummary:
    frames = list(frame_summaries)
    num_grasps = sum(frame.num_grasps for frame in frames)
    num_collision = sum(frame.num_collision for frame in frames)
    num_valid_contact = sum(frame.num_valid_contact for frame in frames)
    num_both = sum(frame.num_collision_free_and_valid_contact for frame in frames)
    return DiagnosticSummary(
        dump_dir=str(resolve_path(dump_dir) or dump_dir),
        num_frames=len(frames),
        num_grasps=num_grasps,
        num_collision=num_collision,
        num_valid_contact=num_valid_contact,
        num_collision_free_and_valid_contact=num_both,
        collision_grasp_ratio=_safe_ratio(num_collision, num_grasps),
        non_empty_closing_region_ratio=_safe_ratio(num_valid_contact, num_grasps),
        collision_free_and_valid_contact_ratio=_safe_ratio(num_both, num_grasps),
        frames=frames,
        jsonl_path=str(jsonl_path) if jsonl_path is not None else None,
        summary_path=str(summary_path) if summary_path is not None else None,
    )


def write_grasp_diagnostics_jsonl(
    path: str | Path,
    diagnostics: Iterable[GraspDiagnostic],
) -> Path:
    resolved = resolve_path(path)
    if resolved is None:
        raise ValueError("diagnostics path must not be None")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as stream:
        for row in diagnostics:
            stream.write(json.dumps(row.to_dict(), ensure_ascii=True, sort_keys=True) + "\n")
    return resolved


def write_evaluation_summary(path: str | Path, summary: EvaluationSummary | DiagnosticSummary) -> Path:
    return _write_json(path, summary.to_dict())


__all__ = [
    "DiagnosticSummary",
    "EvaluationSummary",
    "FrameDiagnosticSummary",
    "GraspDiagnostic",
    "SceneEvaluationResult",
    "diagnose_frame_grasps",
    "run_graspnet_scene_evaluation",
    "summarize_grasp_diagnostics",
    "write_evaluation_summary",
    "write_grasp_diagnostics_jsonl",
]
