from __future__ import annotations

import os
import json
import multiprocessing as mp
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.logger import get_logger
from grasp6d_real.common.pointcloud import clean_and_sample_points
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import FrameRecord, append_jsonl, load_jsonl, write_jsonl
from grasp6d_real.graspnet.label_adapter import (
    clear_graspnet_caches,
    filter_grasps_by_object,
    grasp_group_to_local_grasp_labels,
    load_frame_grasp_labels,
    load_object_local_grasp_labels,
)
from grasp6d_real.graspnet.object_crop import ObjectCrop, crop_object_from_frame
from grasp6d_real.graspnet.splits import split_from_scene_id


LOGGER = get_logger(__name__)

DATASET_FORMAT_VERSION = 1
PROCESSED_INDEX_FIELD_NAMES = (
    "sample_id",
    "shard_id",
    "shard_path",
    "sample_offset",
    "scene_id",
    "split",
    "frame_id",
    "ann_id",
    "camera",
    "object_id",
    "num_points",
    "num_grasps",
    "valid_point_count",
    "num_points_after_workspace",
    "num_points_after_outlier",
    "center_cam",
    "radius",
    "factor_depth",
)
PROCESSED_SHARD_REQUIRED_KEYS = (
    "sample_id",
    "scene_id",
    "frame_id",
    "ann_id",
    "camera",
    "object_id",
    "factor_depth",
    "points_local",
    "grasps_local",
    "grasp_widths",
    "grasp_depths",
    "grasp_heights",
    "grasp_scores",
    "grasps_raw_17d",
    "T_local_to_cam",
    "T_cam_to_local",
    "center_cam",
    "radius",
    "valid_point_count",
    "num_points_after_workspace",
    "num_points_after_outlier",
)
PROCESSED_SHARD_OPTIONAL_KEYS = (
    "points_cam",
    "colors",
)
GRASP_REPR_FIELD_NAMES = (
    "tx",
    "ty",
    "tz",
    "rot6d_x1",
    "rot6d_y1",
    "rot6d_z1",
    "rot6d_x2",
    "rot6d_y2",
    "rot6d_z2",
)


@dataclass(frozen=True)
class PreprocessConfig:
    dataset_root: str
    index_path: str
    output_root: str
    camera: str = "realsense"
    num_points: int = 1024
    fric_coef_thresh: float = 0.4
    outlier_method: str = "statistical"
    outlier_nb_neighbors: int = 20
    outlier_std_ratio: float = 2.0
    shard_size: int = 256
    random_seed: int = 0
    include_points_cam: bool = True
    include_colors: bool = True
    repeat_if_less: bool = True
    grasp_repr: str = "translation_rotation_6d"
    local_frame: str = "centroid_identity"
    skip_existing: bool = False
    num_workers: int = 1
    frames_per_task: int = 16


@dataclass(frozen=True)
class ProcessedSampleRecord:
    sample_id: str
    shard_id: int
    shard_path: str
    sample_offset: int
    scene_id: str
    split: str
    frame_id: str
    ann_id: int
    camera: str
    object_id: int
    num_points: int
    num_grasps: int
    valid_point_count: int
    num_points_after_workspace: int
    num_points_after_outlier: int
    center_cam: list[float]
    radius: float
    factor_depth: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "ProcessedSampleRecord":
        payload = json.loads(line)
        if "split" not in payload:
            from grasp6d_real.graspnet.splits import split_from_scene_id

            payload["split"] = split_from_scene_id(payload["scene_id"])
        return cls(**payload)


@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    scene_id: str
    frame_id: str
    ann_id: int
    camera: str
    object_id: int
    factor_depth: float
    points_local: np.ndarray
    points_cam: np.ndarray | None
    colors: np.ndarray | None
    grasps_local: np.ndarray
    grasp_widths: np.ndarray
    grasp_depths: np.ndarray
    grasp_heights: np.ndarray
    grasp_scores: np.ndarray
    grasps_raw_17d: np.ndarray
    T_local_to_cam: np.ndarray
    T_cam_to_local: np.ndarray
    center_cam: np.ndarray
    radius: float
    valid_point_count: int
    num_points_after_workspace: int
    num_points_after_outlier: int


def _rotation_matrix_to_6d(rotation: np.ndarray) -> np.ndarray:
    rotation_array = np.asarray(rotation, dtype=np.float32)
    if rotation_array.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have shape [..., 3, 3], got {rotation_array.shape}")
    return np.concatenate([rotation_array[..., :, 0], rotation_array[..., :, 1]], axis=-1).astype(
        np.float32,
        copy=False,
    )


def _local_grasps_to_repr(grasps_raw_17d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grasp_array = np.asarray(grasps_raw_17d, dtype=np.float32)
    if grasp_array.ndim != 2 or grasp_array.shape[1] != 17:
        raise ValueError(f"grasps_raw_17d must have shape [M, 17], got {grasp_array.shape}")

    rotations = grasp_array[:, 4:13].reshape(-1, 3, 3)
    translations = grasp_array[:, 13:16]
    rot6d = _rotation_matrix_to_6d(rotations)
    grasps_local = np.concatenate([translations, rot6d], axis=1).astype(np.float32, copy=False)
    widths = grasp_array[:, 1].astype(np.float32, copy=True)
    heights = grasp_array[:, 2].astype(np.float32, copy=True)
    depths = grasp_array[:, 3].astype(np.float32, copy=True)
    scores = grasp_array[:, 0].astype(np.float32, copy=True)
    return grasps_local, widths, depths, heights, scores


def _frame_record_from_row(row: dict[str, Any] | FrameRecord) -> FrameRecord:
    if isinstance(row, FrameRecord):
        return row
    if "split" not in row:
        from grasp6d_real.graspnet.splits import split_from_scene_id

        row = dict(row)
        row["split"] = split_from_scene_id(row["scene_id"])
    return FrameRecord(**row)


def load_frame_records(index_path: str | Path) -> list[FrameRecord]:
    return [_frame_record_from_row(row) for row in load_jsonl(index_path)]


def _sample_id(scene_id: str, frame_id: str, object_id: int) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}"


def _seed_for_sample(
    *,
    base_seed: int,
    scene_index: int,
    frame_index: int,
    object_id: int,
) -> int:
    mask = (1 << 64) - 1
    seed = int(base_seed) & mask
    seed ^= ((scene_index + 1) * 0x9E3779B185EBCA87) & mask
    seed ^= ((frame_index + 1) * 0xC2B2AE3D27D4EB4F) & mask
    seed ^= ((object_id + 1) * 0x165667B19E3779F9) & mask
    return seed & ((1 << 63) - 1)


def _iter_frame_record_chunks(frame_records: list[FrameRecord], frames_per_task: int) -> list[list[FrameRecord]]:
    chunk_size = max(int(frames_per_task), 1)
    return [frame_records[index : index + chunk_size] for index in range(0, len(frame_records), chunk_size)]


def _filter_existing_records(
    frame_records: list[FrameRecord],
    skipped_existing: set[str],
) -> list[FrameRecord]:
    if not skipped_existing:
        return frame_records

    filtered_records: list[FrameRecord] = []
    for frame_record in frame_records:
        object_ids = [
            object_id
            for object_id in frame_record.object_ids
            if _sample_id(frame_record.scene_id, frame_record.frame_id, object_id) not in skipped_existing
        ]
        if not object_ids:
            continue
        filtered_records.append(replace(frame_record, object_ids=object_ids, num_objects=len(object_ids)))
    return filtered_records


def build_preprocessed_sample(
    frame,
    *,
    object_id: int,
    graspnet_root: str | Path,
    num_points: int,
    fric_coef_thresh: float,
    outlier_method: str,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
    rng: np.random.Generator,
    object_crop: ObjectCrop | None = None,
    points_organized: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    local_grasp_labels=None,
    include_points_cam: bool = True,
    include_colors: bool = True,
    repeat_if_less: bool = True,
) -> PreparedSample:
    effective_object_crop = object_crop
    if effective_object_crop is None:
        effective_object_crop = crop_object_from_frame(
            frame,
            object_id=int(object_id),
            points=points_organized,
            valid_mask=valid_mask,
        )
    sampled = clean_and_sample_points(
        effective_object_crop.points_local,
        num_points=int(num_points),
        colors=effective_object_crop.colors,
        outlier_method=str(outlier_method),
        outlier_nb_neighbors=int(outlier_nb_neighbors),
        outlier_std_ratio=float(outlier_std_ratio),
        repeat_if_less=bool(repeat_if_less),
        rng=rng,
    )

    effective_local_grasp_labels = local_grasp_labels
    if effective_local_grasp_labels is None:
        effective_local_grasp_labels = load_object_local_grasp_labels(
            object_crop=effective_object_crop,
            graspnet_root=graspnet_root,
            fric_coef_thresh=float(fric_coef_thresh),
        )
    if not effective_local_grasp_labels:
        raise ValueError(
            f"no positive grasps found for {frame.scene_id}/{frame.frame_id} object={int(object_id)}"
        )

    grasps_raw_17d = np.stack(
        [label.as_grasp_array() for label in effective_local_grasp_labels],
        axis=0,
    ).astype(np.float32)
    grasps_local, grasp_widths, grasp_depths, grasp_heights, grasp_scores = _local_grasps_to_repr(grasps_raw_17d)

    points_cam = None
    if include_points_cam:
        points_cam = effective_object_crop.points_cam[sampled.kept_indices].astype(np.float32, copy=False)

    colors = None
    if include_colors and sampled.colors is not None:
        colors = np.asarray(sampled.colors).copy()

    return PreparedSample(
        sample_id=_sample_id(frame.scene_id, frame.frame_id, object_id),
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        ann_id=int(frame.frame_id),
        camera=frame.camera,
        object_id=int(object_id),
        factor_depth=float(frame.factor_depth),
        points_local=np.asarray(sampled.points, dtype=np.float32),
        points_cam=points_cam,
        colors=colors,
        grasps_local=grasps_local,
        grasp_widths=grasp_widths,
        grasp_depths=grasp_depths,
        grasp_heights=grasp_heights,
        grasp_scores=grasp_scores,
        grasps_raw_17d=grasps_raw_17d,
        T_local_to_cam=np.asarray(effective_object_crop.T_local_to_cam, dtype=np.float32),
        T_cam_to_local=np.asarray(effective_object_crop.T_cam_to_local, dtype=np.float32),
        center_cam=np.asarray(effective_object_crop.center_cam, dtype=np.float32),
        radius=float(effective_object_crop.radius),
        valid_point_count=int(effective_object_crop.num_points),
        num_points_after_workspace=int(sampled.num_points_after_workspace),
        num_points_after_outlier=int(sampled.num_points_after_outlier),
    )


def _stack_optional_array(samples: list[PreparedSample], attr_name: str, dtype: np.dtype) -> np.ndarray | None:
    values = [getattr(sample, attr_name) for sample in samples]
    if any(value is None for value in values):
        return None
    return np.stack([np.asarray(value, dtype=dtype) for value in values], axis=0)


def _pack_object_array(samples: list[PreparedSample], attr_name: str) -> np.ndarray:
    payload = np.empty((len(samples),), dtype=object)
    for index, sample in enumerate(samples):
        payload[index] = np.asarray(getattr(sample, attr_name))
    return payload


def _write_shard(output_root: Path, shard_id: int, samples: list[PreparedSample]) -> Path:
    shards_dir = output_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id:06d}.npz"

    payload: dict[str, Any] = {
        "sample_id": np.asarray([sample.sample_id for sample in samples], dtype="<U64"),
        "scene_id": np.asarray([sample.scene_id for sample in samples], dtype="<U16"),
        "frame_id": np.asarray([sample.frame_id for sample in samples], dtype="<U8"),
        "ann_id": np.asarray([sample.ann_id for sample in samples], dtype=np.int32),
        "camera": np.asarray([sample.camera for sample in samples], dtype="<U16"),
        "object_id": np.asarray([sample.object_id for sample in samples], dtype=np.int32),
        "factor_depth": np.asarray([sample.factor_depth for sample in samples], dtype=np.float32),
        "points_local": np.stack([sample.points_local for sample in samples], axis=0).astype(np.float32),
        "grasps_local": _pack_object_array(samples, "grasps_local"),
        "grasp_widths": _pack_object_array(samples, "grasp_widths"),
        "grasp_depths": _pack_object_array(samples, "grasp_depths"),
        "grasp_heights": _pack_object_array(samples, "grasp_heights"),
        "grasp_scores": _pack_object_array(samples, "grasp_scores"),
        "grasps_raw_17d": _pack_object_array(samples, "grasps_raw_17d"),
        "T_local_to_cam": np.stack([sample.T_local_to_cam for sample in samples], axis=0).astype(np.float32),
        "T_cam_to_local": np.stack([sample.T_cam_to_local for sample in samples], axis=0).astype(np.float32),
        "center_cam": np.stack([sample.center_cam for sample in samples], axis=0).astype(np.float32),
        "radius": np.asarray([sample.radius for sample in samples], dtype=np.float32),
        "valid_point_count": np.asarray([sample.valid_point_count for sample in samples], dtype=np.int32),
        "num_points_after_workspace": np.asarray(
            [sample.num_points_after_workspace for sample in samples], dtype=np.int32
        ),
        "num_points_after_outlier": np.asarray(
            [sample.num_points_after_outlier for sample in samples], dtype=np.int32
        ),
    }
    points_cam = _stack_optional_array(samples, "points_cam", np.float32)
    if points_cam is not None:
        payload["points_cam"] = points_cam.astype(np.float32, copy=False)
    colors = _stack_optional_array(samples, "colors", np.uint8)
    if colors is not None:
        payload["colors"] = colors.astype(np.uint8, copy=False)

    np.savez_compressed(shard_path, **payload)
    return shard_path


def _load_shard_payload(shard_path: Path) -> dict[str, np.ndarray]:
    with np.load(shard_path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _records_from_shard_file(output_root: Path, shard_path: Path) -> list[ProcessedSampleRecord]:
    payload = _load_shard_payload(shard_path)
    num_samples = int(payload["sample_id"].shape[0])
    relative_shard_path = str(shard_path.relative_to(output_root))
    shard_id = int(shard_path.stem.rsplit("_", 1)[-1])

    def _scalar(value: Any) -> Any:
        return value.item() if hasattr(value, "item") else value

    records: list[ProcessedSampleRecord] = []
    for index in range(num_samples):
        center_cam = np.asarray(payload["center_cam"][index], dtype=np.float32).astype(np.float32).tolist()
        grasps_local = np.asarray(payload["grasps_local"][index], dtype=np.float32)
        points_local = np.asarray(payload["points_local"][index], dtype=np.float32)
        records.append(
            ProcessedSampleRecord(
                sample_id=str(_scalar(payload["sample_id"][index])),
                shard_id=shard_id,
                shard_path=relative_shard_path,
                sample_offset=index,
                scene_id=str(_scalar(payload["scene_id"][index])),
                split=(
                    str(_scalar(payload["split"][index]))
                    if "split" in payload
                    else split_from_scene_id(str(_scalar(payload["scene_id"][index])))
                ),
                frame_id=str(_scalar(payload["frame_id"][index])),
                ann_id=int(_scalar(payload["ann_id"][index])),
                camera=str(_scalar(payload["camera"][index])),
                object_id=int(_scalar(payload["object_id"][index])),
                num_points=int(points_local.shape[0]),
                num_grasps=int(grasps_local.shape[0]),
                valid_point_count=int(_scalar(payload["valid_point_count"][index])),
                num_points_after_workspace=int(_scalar(payload["num_points_after_workspace"][index])),
                num_points_after_outlier=int(_scalar(payload["num_points_after_outlier"][index])),
                center_cam=center_cam,
                radius=float(_scalar(payload["radius"][index])),
                factor_depth=float(_scalar(payload["factor_depth"][index])),
            )
        )
    return records


def _list_shard_files(output_root: Path) -> list[Path]:
    shards_dir = output_root / "shards"
    if not shards_dir.exists():
        return []
    return sorted(shards_dir.glob("shard_*.npz"))


def _recover_existing_records(output_root: Path) -> tuple[list[ProcessedSampleRecord], bool]:
    index_path = output_root / "index.jsonl"
    existing_records = load_processed_index(index_path) if index_path.exists() else []
    shard_files = _list_shard_files(output_root)
    if not shard_files:
        return existing_records, False

    shard_ids_on_disk = {int(path.stem.rsplit("_", 1)[-1]) for path in shard_files}
    shard_ids_in_index = {record.shard_id for record in existing_records}
    if existing_records and shard_ids_in_index == shard_ids_on_disk:
        return existing_records, False

    recovered_records: list[ProcessedSampleRecord] = []
    for shard_path in shard_files:
        recovered_records.extend(_records_from_shard_file(output_root, shard_path))

    write_jsonl(index_path, [asdict(record) for record in recovered_records])
    LOGGER.warning(
        "Recovered processed index from %d shard files under %s",
        len(shard_files),
        output_root / "shards",
    )
    return recovered_records, True


def _records_for_shard(
    *,
    samples: list[PreparedSample],
    shard_id: int,
    shard_path: Path,
    output_root: Path,
) -> list[ProcessedSampleRecord]:
    relative_shard_path = str(shard_path.relative_to(output_root))
    return [
            ProcessedSampleRecord(
                sample_id=sample.sample_id,
                shard_id=int(shard_id),
                shard_path=relative_shard_path,
                sample_offset=int(index),
                scene_id=sample.scene_id,
                split=split_from_scene_id(sample.scene_id),
                frame_id=sample.frame_id,
                ann_id=sample.ann_id,
            camera=sample.camera,
            object_id=sample.object_id,
            num_points=int(sample.points_local.shape[0]),
            num_grasps=int(sample.grasps_local.shape[0]),
            valid_point_count=sample.valid_point_count,
            num_points_after_workspace=sample.num_points_after_workspace,
            num_points_after_outlier=sample.num_points_after_outlier,
            center_cam=sample.center_cam.astype(np.float32).tolist(),
            radius=float(sample.radius),
            factor_depth=float(sample.factor_depth),
        )
        for index, sample in enumerate(samples)
    ]


def write_processed_meta(output_root: str | Path, meta: dict[str, Any]) -> Path:
    root = resolve_path(output_root)
    assert root is not None
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    return meta_path


def build_processed_meta(
    config: PreprocessConfig,
    *,
    num_frames: int,
    num_samples: int,
    num_shards: int,
) -> dict[str, Any]:
    return {
        "camera": config.camera,
        "compatibility": {
            "all_samples_match_meta_camera": True,
            "backward_compatible_versions": [DATASET_FORMAT_VERSION],
            "camera_field": "meta.camera",
            "depth_scale_field": "meta.depth_scale",
            "grasp_repr_field": "meta.grasp_repr",
            "index_sample_locator": ["shard_path", "sample_offset"],
            "num_points_field": "meta.num_points",
            "per_sample_depth_scale_field": "index.factor_depth / shard.factor_depth",
            "sample_id_pattern": "scene_XXXX_YYYY_object_ZZZ",
        },
        "created_by": "grasp6d_real.scripts.preprocess_graspnet",
        "dataset_format_version": DATASET_FORMAT_VERSION,
        "dataset_root": str(resolve_path(config.dataset_root)),
        "depth_scale": 1000.0,
        "frames_per_task": int(config.frames_per_task),
        "num_frames": int(num_frames),
        "num_points": int(config.num_points),
        "num_samples": int(num_samples),
        "num_shards": int(num_shards),
        "fric_coef_thresh": float(config.fric_coef_thresh),
        "grasp_repr": config.grasp_repr,
        "grasp_repr_dim": len(GRASP_REPR_FIELD_NAMES),
        "grasp_repr_fields": list(GRASP_REPR_FIELD_NAMES),
        "grasp_repr_rotation_slice": [3, 9],
        "grasp_repr_translation_slice": [0, 3],
        "local_frame": config.local_frame,
        "include_colors": bool(config.include_colors),
        "include_points_cam": bool(config.include_points_cam),
        "index_schema": {
            "path": "index.jsonl",
            "record_fields": list(PROCESSED_INDEX_FIELD_NAMES),
            "record_type": "ProcessedSampleRecord",
            "sample_locator_fields": ["shard_path", "sample_offset"],
        },
        "metadata_complete": True,
        "num_workers": int(config.num_workers),
        "outlier_method": config.outlier_method,
        "outlier_nb_neighbors": int(config.outlier_nb_neighbors),
        "outlier_std_ratio": float(config.outlier_std_ratio),
        "repeat_if_less": bool(config.repeat_if_less),
        "shard_schema": {
            "directory": "shards",
            "file_extension": ".npz",
            "file_pattern": "shard_{shard_id:06d}.npz",
            "optional_keys": list(PROCESSED_SHARD_OPTIONAL_KEYS),
            "required_keys": list(PROCESSED_SHARD_REQUIRED_KEYS),
        },
        "shard_size": int(config.shard_size),
    }


def load_processed_meta(path: str | Path) -> dict[str, Any]:
    meta_path = resolve_path(path)
    assert meta_path is not None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_processed_index(path: str | Path) -> list[ProcessedSampleRecord]:
    rows = load_jsonl(path)
    records: list[ProcessedSampleRecord] = []
    for row in rows:
        payload = dict(row)
        if "split" not in payload:
            from grasp6d_real.graspnet.splits import split_from_scene_id

            payload["split"] = split_from_scene_id(payload["scene_id"])
        records.append(ProcessedSampleRecord(**payload))
    return records


class ProcessedShardReader:
    def __init__(self, output_root: str | Path, *, max_cached_shards: int | None = 2):
        root = resolve_path(output_root)
        assert root is not None
        self.output_root = root
        self.max_cached_shards = max_cached_shards
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def load_sample(
        self,
        record: ProcessedSampleRecord | dict[str, Any],
        *,
        keys: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if isinstance(record, ProcessedSampleRecord):
            shard_path_value = record.shard_path
            sample_offset = record.sample_offset
        elif isinstance(record, dict):
            shard_path_value = record["shard_path"]
            sample_offset = record["sample_offset"]
        else:
            shard_path_value = getattr(record, "shard_path")
            sample_offset = getattr(record, "sample_offset")
        shard_path = self.output_root / str(shard_path_value)
        requested_keys = set(keys) if keys is not None else None
        shard = self._cache.get(shard_path)
        if shard is None:
            with np.load(shard_path, allow_pickle=True) as data:
                data_keys = requested_keys if requested_keys is not None else data.files
                shard = {key: data[key] for key in data_keys}
            if self.max_cached_shards is None or self.max_cached_shards > 0:
                self._cache[shard_path] = shard
                self._cache.move_to_end(shard_path)
                if self.max_cached_shards is not None:
                    while len(self._cache) > self.max_cached_shards:
                        self._cache.popitem(last=False)
        else:
            if requested_keys is not None:
                missing_keys = requested_keys.difference(shard)
                if missing_keys:
                    with np.load(shard_path, allow_pickle=True) as data:
                        for key in missing_keys:
                            shard[key] = data[key]
            self._cache.move_to_end(shard_path)

        offset = int(sample_offset)
        sample: dict[str, Any] = {}
        output_keys = requested_keys if requested_keys is not None else shard.keys()
        for key in output_keys:
            value = shard[key]
            item = value[offset]
            if isinstance(item, np.ndarray):
                sample[key] = item.copy()
            else:
                sample[key] = item.item() if hasattr(item, "item") else item
        return sample


def _process_frame_record(
    frame_record: FrameRecord,
    *,
    config: PreprocessConfig,
    load_frame_fn,
) -> list[PreparedSample]:
    frame = load_frame_fn(
        dataset_root=config.dataset_root,
        scene_id=frame_record.scene_id,
        frame_id=frame_record.frame_id,
        camera=config.camera,
    )
    points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    scene_grasp_group = load_frame_grasp_labels(
        frame=frame,
        graspnet_root=config.dataset_root,
        fric_coef_thresh=config.fric_coef_thresh,
    ).grasp_group

    prepared_samples: list[PreparedSample] = []
    for object_id in frame_record.object_ids:
        try:
            object_crop = crop_object_from_frame(
                frame,
                object_id=int(object_id),
                points=points_organized,
                valid_mask=valid_mask,
            )
            camera_object_grasps = filter_grasps_by_object(scene_grasp_group, object_id=int(object_id))
            local_grasp_labels = grasp_group_to_local_grasp_labels(
                camera_object_grasps,
                object_crop.T_cam_to_local,
            )
            sample_rng = np.random.default_rng(
                _seed_for_sample(
                    base_seed=config.random_seed,
                    scene_index=frame_record.scene_index,
                    frame_index=frame_record.frame_index,
                    object_id=int(object_id),
                )
            )
            sample = build_preprocessed_sample(
                frame,
                object_id=object_id,
                graspnet_root=config.dataset_root,
                num_points=config.num_points,
                fric_coef_thresh=config.fric_coef_thresh,
                outlier_method=config.outlier_method,
                outlier_nb_neighbors=config.outlier_nb_neighbors,
                outlier_std_ratio=config.outlier_std_ratio,
                rng=sample_rng,
                object_crop=object_crop,
                points_organized=points_organized,
                valid_mask=valid_mask,
                local_grasp_labels=local_grasp_labels,
                include_points_cam=config.include_points_cam,
                include_colors=config.include_colors,
                repeat_if_less=config.repeat_if_less,
            )
        except Exception as exc:
            LOGGER.warning(
                "Skip sample %s/%s object=%d: %s",
                frame_record.scene_id,
                frame_record.frame_id,
                int(object_id),
                exc,
            )
            continue
        prepared_samples.append(sample)
    return prepared_samples


def _process_frame_record_chunk(
    frame_records: list[FrameRecord],
    *,
    config: PreprocessConfig,
    load_frame_fn,
) -> list[PreparedSample]:
    chunk_samples: list[PreparedSample] = []
    for frame_record in frame_records:
        chunk_samples.extend(_process_frame_record(frame_record, config=config, load_frame_fn=load_frame_fn))
    return chunk_samples


def _process_frame_record_chunk_entry(task: tuple[list[FrameRecord], PreprocessConfig, Any]) -> list[PreparedSample]:
    frame_records, config, load_frame_fn = task
    try:
        return _process_frame_record_chunk(frame_records, config=config, load_frame_fn=load_frame_fn)
    finally:
        clear_graspnet_caches()


def _flush_samples_to_shards(
    *,
    output_root: Path,
    index_path: Path,
    shard_id_start: int,
    shard_size: int,
    pending_samples: list[PreparedSample],
) -> tuple[int, list[ProcessedSampleRecord], list[PreparedSample]]:
    shard_id = int(shard_id_start)
    written_records: list[ProcessedSampleRecord] = []

    while len(pending_samples) >= int(shard_size):
        shard_samples = pending_samples[: int(shard_size)]
        shard_path = _write_shard(output_root, shard_id, shard_samples)
        written_records.extend(
            _records_for_shard(samples=shard_samples, shard_id=shard_id, shard_path=shard_path, output_root=output_root)
        )
        append_jsonl(index_path, [asdict(record) for record in written_records[-len(shard_samples) :]])
        LOGGER.info("Wrote shard %06d with %d samples to %s", shard_id, len(shard_samples), shard_path)
        pending_samples = pending_samples[int(shard_size) :]
        shard_id += 1
    return shard_id, written_records, pending_samples


def _process_chunk_results(
    *,
    chunk_results: Iterable[list[PreparedSample]],
    output_root: Path,
    index_path: Path,
    shard_id: int,
    shard_size: int,
    shard_samples: list[PreparedSample],
    written_records: list[ProcessedSampleRecord],
) -> tuple[int, list[ProcessedSampleRecord], list[PreparedSample], int]:
    completed_chunks = 0
    for chunk_samples in chunk_results:
        shard_samples.extend(chunk_samples)
        shard_id, new_records, shard_samples = _flush_samples_to_shards(
            output_root=output_root,
            index_path=index_path,
            shard_id_start=shard_id,
            shard_size=shard_size,
            pending_samples=shard_samples,
        )
        written_records.extend(new_records)
        completed_chunks += 1
    return shard_id, written_records, shard_samples, completed_chunks


def preprocess_graspnet_dataset(
    config: PreprocessConfig,
    *,
    load_frame_fn,
    frame_records: Iterable[FrameRecord] | None = None,
) -> tuple[Path, Path, list[ProcessedSampleRecord]]:
    output_root = resolve_path(config.output_root)
    assert output_root is not None
    output_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / "index.jsonl"

    records = list(frame_records if frame_records is not None else load_frame_records(config.index_path))

    shard_samples: list[PreparedSample] = []
    written_records: list[ProcessedSampleRecord] = []
    shard_id = 0
    skipped_existing = set()
    existing_records: list[ProcessedSampleRecord] = []
    existing_records, recovered_existing = _recover_existing_records(output_root)
    if existing_records:
        skipped_existing = {record.sample_id for record in existing_records}
        shard_id = max((record.shard_id for record in existing_records), default=-1) + 1
        if config.skip_existing or recovered_existing:
            LOGGER.info(
                "Resuming from %d existing processed samples across %d shards",
                len(existing_records),
                shard_id,
            )
    elif index_path.exists():
        index_path.unlink()

    should_skip_existing = bool(config.skip_existing or existing_records)
    records = _filter_existing_records(records, skipped_existing if should_skip_existing else set())
    if not records:
        all_records = existing_records
        index_path = write_jsonl(index_path, [asdict(record) for record in all_records])
        meta = build_processed_meta(
            config,
            num_frames=0,
            num_samples=len(all_records),
            num_shards=len(_list_shard_files(output_root)),
        )
        meta_path = write_processed_meta(output_root, meta)
        LOGGER.info("No new frame records to process.")
        return meta_path, index_path, all_records

    num_workers = max(int(config.num_workers), 1)
    if num_workers <= 1:
        for frame_record in records:
            shard_samples.extend(_process_frame_record(frame_record, config=config, load_frame_fn=load_frame_fn))
            shard_id, new_records, shard_samples = _flush_samples_to_shards(
                output_root=output_root,
                index_path=index_path,
                shard_id_start=shard_id,
                shard_size=int(config.shard_size),
                pending_samples=shard_samples,
            )
            written_records.extend(new_records)
    else:
        max_workers = min(num_workers, os.cpu_count() or num_workers, len(records))
        record_chunks = _iter_frame_record_chunks(records, int(config.frames_per_task))
        tasks = [(chunk, config, load_frame_fn) for chunk in record_chunks]
        completed_chunks = 0
        mp_context = mp.get_context("spawn")
        try:
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
                shard_id, written_records, shard_samples, completed_chunks = _process_chunk_results(
                    chunk_results=executor.map(_process_frame_record_chunk_entry, tasks),
                    output_root=output_root,
                    index_path=index_path,
                    shard_id=shard_id,
                    shard_size=int(config.shard_size),
                    shard_samples=shard_samples,
                    written_records=written_records,
                )
        except BrokenProcessPool:
            remaining_tasks = tasks[completed_chunks:]
            LOGGER.exception(
                "Process pool crashed after %d/%d chunks. Falling back to single-process for the remaining work.",
                completed_chunks,
                len(tasks),
            )
            for task in remaining_tasks:
                chunk_samples = _process_frame_record_chunk_entry(task)
                shard_samples.extend(chunk_samples)
                shard_id, new_records, shard_samples = _flush_samples_to_shards(
                    output_root=output_root,
                    index_path=index_path,
                    shard_id_start=shard_id,
                    shard_size=int(config.shard_size),
                    pending_samples=shard_samples,
                )
                written_records.extend(new_records)

    if shard_samples:
        shard_path = _write_shard(output_root, shard_id, shard_samples)
        final_records = _records_for_shard(samples=shard_samples, shard_id=shard_id, shard_path=shard_path, output_root=output_root)
        written_records.extend(final_records)
        append_jsonl(index_path, [asdict(record) for record in final_records])
        LOGGER.info("Wrote shard %06d with %d samples to %s", shard_id, len(shard_samples), shard_path)

    all_records = existing_records + written_records
    meta = build_processed_meta(
        config,
        num_frames=len(records),
        num_samples=len(all_records),
        num_shards=len(_list_shard_files(output_root)),
    )
    meta_path = write_processed_meta(output_root, meta)
    LOGGER.info("Wrote %d processed sample records to %s", len(all_records), index_path)
    LOGGER.info("Wrote preprocess metadata to %s", meta_path)
    return meta_path, index_path, all_records
