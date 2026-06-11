from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.logger import get_logger
from grasp6d_real.graspnet.constants import (
    CAMERA_REQUIRED_DIRS,
    CAMERA_REQUIRED_FILES,
    COLLISION_LABEL_FILENAME,
    DEFAULT_CAMERA,
    FRAME_FILE_SUFFIXES,
    MODEL_REQUIRED_FILES,
    ROOT_REQUIRED_DIRS,
)
from grasp6d_real.graspnet.io import FrameRecord, list_frame_ids, load_frame_meta, write_jsonl
from grasp6d_real.graspnet.splits import split_from_scene_index

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class IntegrityIssue:
    severity: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class IntegrityReport:
    dataset_root: str
    camera: str
    scene_count: int
    model_count: int
    total_frames: int
    missing_count: int
    warning_count: int
    issues: list[IntegrityIssue]

    @property
    def ok(self) -> bool:
        return self.missing_count == 0


def _rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _check_exists(path: Path, root: Path, issues: list[IntegrityIssue], message: str) -> bool:
    if path.exists():
        return True
    issues.append(IntegrityIssue(severity="missing", path=_rel(path, root), message=message))
    return False


def _iter_scene_dirs(scenes_root: Path) -> list[Path]:
    return sorted(path for path in scenes_root.iterdir() if path.is_dir() and path.name.startswith("scene_"))


def _check_models(models_root: Path, root: Path, issues: list[IntegrityIssue]) -> int:
    model_dirs = sorted(path for path in models_root.iterdir() if path.is_dir())
    for model_dir in model_dirs:
        for file_name in MODEL_REQUIRED_FILES:
            _check_exists(model_dir / file_name, root, issues, f"model asset missing: {file_name}")
    return len(model_dirs)


def _check_scene_common(scene_dir: Path, dataset_root: Path, issues: list[IntegrityIssue]) -> bool:
    scene_name = scene_dir.name
    collision_path = dataset_root / "collision_label" / scene_name / COLLISION_LABEL_FILENAME
    return _check_exists(collision_path, dataset_root, issues, "collision label missing")


def _check_camera_dir(camera_dir: Path, root: Path, issues: list[IntegrityIssue]) -> bool:
    ok = True
    for directory_name in CAMERA_REQUIRED_DIRS:
        ok = _check_exists(camera_dir / directory_name, root, issues, f"camera directory missing: {directory_name}") and ok
    for file_name in CAMERA_REQUIRED_FILES:
        ok = _check_exists(camera_dir / file_name, root, issues, f"camera metadata file missing: {file_name}") and ok
    return ok


def _frame_path(camera_dir: Path, frame_id: str, subdir_name: str) -> Path:
    suffix = FRAME_FILE_SUFFIXES[subdir_name]
    return camera_dir / subdir_name / f"{frame_id}{suffix}"


def _collect_frame_ids(camera_dir: Path) -> dict[str, set[str]]:
    frame_ids_by_kind: dict[str, set[str]] = {}
    for subdir_name, suffix in FRAME_FILE_SUFFIXES.items():
        subdir = camera_dir / subdir_name
        frame_ids_by_kind[subdir_name] = {path.stem for path in subdir.glob(f"*{suffix}")} if subdir.exists() else set()
    return frame_ids_by_kind


def inspect_graspnet_subset(dataset_root: str | Path, camera: str = DEFAULT_CAMERA) -> IntegrityReport:
    root = resolve_path(dataset_root)
    assert root is not None
    issues: list[IntegrityIssue] = []

    for directory_name in ROOT_REQUIRED_DIRS:
        _check_exists(root / directory_name, root, issues, f"root directory missing: {directory_name}")

    scenes_root = root / "scenes"
    models_root = root / "models"
    scene_dirs = _iter_scene_dirs(scenes_root) if scenes_root.exists() else []
    model_count = _check_models(models_root, root, issues) if models_root.exists() else 0

    total_frames = 0
    for scene_dir in scene_dirs:
        scene_ok = _check_scene_common(scene_dir, root, issues)
        camera_dir = scene_dir / camera
        camera_ok = _check_camera_dir(camera_dir, root, issues) if scene_ok else False
        if not camera_ok:
            continue
        frame_ids_by_kind = _collect_frame_ids(camera_dir)
        common_frame_ids = set.intersection(*frame_ids_by_kind.values()) if frame_ids_by_kind else set()
        all_frame_ids = set.union(*frame_ids_by_kind.values()) if frame_ids_by_kind else set()
        total_frames += len(common_frame_ids)
        for subdir_name, ids in frame_ids_by_kind.items():
            missing_ids = sorted(all_frame_ids - ids)
            for frame_id in missing_ids:
                issues.append(
                    IntegrityIssue(
                        severity="missing",
                        path=_rel(_frame_path(camera_dir, frame_id, subdir_name), root),
                        message=f"frame file missing for {scene_dir.name}/{camera}/{frame_id}: {subdir_name}",
                    )
                )
        for frame_id in sorted(common_frame_ids):
            for subdir_name in FRAME_FILE_SUFFIXES:
                _check_exists(_frame_path(camera_dir, frame_id, subdir_name), root, issues, f"frame file missing for {scene_dir.name}/{camera}/{frame_id}: {subdir_name}")

    missing_count = sum(issue.severity == "missing" for issue in issues)
    warning_count = sum(issue.severity == "warning" for issue in issues)
    report = IntegrityReport(
        dataset_root=str(root),
        camera=camera,
        scene_count=len(scene_dirs),
        model_count=model_count,
        total_frames=total_frames,
        missing_count=missing_count,
        warning_count=warning_count,
        issues=issues,
    )
    return report


def build_frame_index(dataset_root: str | Path, output_path: str | Path, camera: str = DEFAULT_CAMERA) -> Path:
    root = resolve_path(dataset_root)
    assert root is not None
    report = inspect_graspnet_subset(root, camera=camera)
    if not report.ok:
        raise RuntimeError(f"dataset integrity check failed before index build:\n{summarize_integrity(report)}")
    scenes_root = root / "scenes"
    records: list[FrameRecord] = []
    for scene_dir in _iter_scene_dirs(scenes_root):
        camera_dir = scene_dir / camera
        collision_label_path = root / "collision_label" / scene_dir.name / COLLISION_LABEL_FILENAME
        for frame_id in list_frame_ids(camera_dir):
            meta_path = _frame_path(camera_dir, frame_id, "meta")
            meta = load_frame_meta(meta_path)
            record = FrameRecord(
                scene_index=int(scene_dir.name.split("_")[-1]),
                scene_id=scene_dir.name,
                split=split_from_scene_index(int(scene_dir.name.split("_")[-1])),
                camera=camera,
                frame_index=int(frame_id),
                frame_id=frame_id,
                rgb_path=str(_frame_path(camera_dir, frame_id, "rgb").relative_to(root)),
                depth_path=str(_frame_path(camera_dir, frame_id, "depth").relative_to(root)),
                label_path=str(_frame_path(camera_dir, frame_id, "label").relative_to(root)),
                meta_path=str(meta_path.relative_to(root)),
                annotation_path=str(_frame_path(camera_dir, frame_id, "annotations").relative_to(root)),
                camera_pose_path=str((camera_dir / "camera_poses.npy").relative_to(root)),
                cam0_wrt_table_path=str((camera_dir / "cam0_wrt_table.npy").relative_to(root)),
                camK_path=str((camera_dir / "camK.npy").relative_to(root)),
                collision_label_path=str(collision_label_path.relative_to(root)),
                object_ids=meta["object_ids"],
                num_objects=meta["num_objects"],
                factor_depth=meta["factor_depth"],
            )
            records.append(record)
    output = write_jsonl(output_path, records)
    LOGGER.info("Wrote %d frame records to %s", len(records), output)
    return output


def summarize_integrity(report: IntegrityReport, max_issues: int = 20) -> str:
    lines = [
        f"dataset_root={report.dataset_root}",
        f"camera={report.camera}",
        f"scene_count={report.scene_count}",
        f"model_count={report.model_count}",
        f"total_frames={report.total_frames}",
        f"missing_count={report.missing_count}",
        f"warning_count={report.warning_count}",
        f"status={'ok' if report.ok else 'failed'}",
    ]
    for issue in report.issues[:max_issues]:
        lines.append(f"{issue.severity}: {issue.path} | {issue.message}")
    remaining = len(report.issues) - min(len(report.issues), max_issues)
    if remaining > 0:
        lines.append(f"... {remaining} more issues")
    return "\n".join(lines)
