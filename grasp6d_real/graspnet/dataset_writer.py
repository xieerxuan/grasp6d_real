from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.logger import get_logger
from grasp6d_real.common.pointcloud import clean_and_sample_points
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import FrameRecord, load_jsonl, write_jsonl
from grasp6d_real.graspnet.label_adapter import (
    filter_grasps_by_object,
    grasp_group_to_local_grasp_labels,
    load_frame_grasp_labels,
    load_object_local_grasp_labels,
)
from grasp6d_real.graspnet.object_crop import ObjectCrop, crop_object_from_frame


LOGGER = get_logger(__name__)

DATASET_FORMAT_VERSION = 1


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


@dataclass(frozen=True)
class ProcessedSampleRecord:
    sample_id: str
    shard_id: int
    shard_path: str
    sample_offset: int
    scene_id: str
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
        return cls(**json.loads(line))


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
    return FrameRecord(**row)


def load_frame_records(index_path: str | Path) -> list[FrameRecord]:
    return [_frame_record_from_row(row) for row in load_jsonl(index_path)]


def _sample_id(scene_id: str, frame_id: str, object_id: int) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}"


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


def build_processed_meta(config: PreprocessConfig, *, num_frames: int, num_samples: int) -> dict[str, Any]:
    return {
        "camera": config.camera,
        "dataset_format_version": DATASET_FORMAT_VERSION,
        "dataset_root": str(resolve_path(config.dataset_root)),
        "depth_scale": 1000.0,
        "num_frames": int(num_frames),
        "num_points": int(config.num_points),
        "num_samples": int(num_samples),
        "fric_coef_thresh": float(config.fric_coef_thresh),
        "outlier_method": config.outlier_method,
        "outlier_nb_neighbors": int(config.outlier_nb_neighbors),
        "outlier_std_ratio": float(config.outlier_std_ratio),
        "grasp_repr": config.grasp_repr,
        "local_frame": config.local_frame,
        "repeat_if_less": bool(config.repeat_if_less),
        "include_points_cam": bool(config.include_points_cam),
        "include_colors": bool(config.include_colors),
        "shard_size": int(config.shard_size),
        "created_by": "grasp6d_real.scripts.preprocess_graspnet",
    }


def load_processed_meta(path: str | Path) -> dict[str, Any]:
    meta_path = resolve_path(path)
    assert meta_path is not None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_processed_index(path: str | Path) -> list[ProcessedSampleRecord]:
    rows = load_jsonl(path)
    return [ProcessedSampleRecord(**row) for row in rows]


class ProcessedShardReader:
    def __init__(self, output_root: str | Path):
        root = resolve_path(output_root)
        assert root is not None
        self.output_root = root
        self._cache: dict[Path, dict[str, np.ndarray]] = {}

    def load_sample(self, record: ProcessedSampleRecord | dict[str, Any]) -> dict[str, Any]:
        entry = record if isinstance(record, ProcessedSampleRecord) else ProcessedSampleRecord(**record)
        shard_path = self.output_root / entry.shard_path
        shard = self._cache.get(shard_path)
        if shard is None:
            with np.load(shard_path, allow_pickle=True) as data:
                shard = {key: data[key] for key in data.files}
            self._cache[shard_path] = shard

        offset = int(entry.sample_offset)
        sample: dict[str, Any] = {}
        for key, value in shard.items():
            item = value[offset]
            if isinstance(item, np.ndarray):
                sample[key] = item.copy()
            else:
                sample[key] = item.item() if hasattr(item, "item") else item
        return sample


def preprocess_graspnet_dataset(
    config: PreprocessConfig,
    *,
    load_frame_fn,
    frame_records: Iterable[FrameRecord] | None = None,
) -> tuple[Path, Path, list[ProcessedSampleRecord]]:
    output_root = resolve_path(config.output_root)
    assert output_root is not None
    output_root.mkdir(parents=True, exist_ok=True)

    records = list(frame_records if frame_records is not None else load_frame_records(config.index_path))
    rng = np.random.default_rng(int(config.random_seed))

    shard_samples: list[PreparedSample] = []
    written_records: list[ProcessedSampleRecord] = []
    shard_id = 0
    skipped_existing = set()
    existing_records: list[ProcessedSampleRecord] = []
    if config.skip_existing:
        existing_index_path = output_root / "index.jsonl"
        if existing_index_path.exists():
            existing_records = load_processed_index(existing_index_path)
            skipped_existing = {record.sample_id for record in existing_records}
            shard_id = max((record.shard_id for record in existing_records), default=-1) + 1

    for frame_record in records:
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
        for object_id in frame_record.object_ids:
            sample_id = _sample_id(frame_record.scene_id, frame_record.frame_id, object_id)
            if sample_id in skipped_existing:
                continue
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
                sample = build_preprocessed_sample(
                    frame,
                    object_id=object_id,
                    graspnet_root=config.dataset_root,
                    num_points=config.num_points,
                    fric_coef_thresh=config.fric_coef_thresh,
                    outlier_method=config.outlier_method,
                    outlier_nb_neighbors=config.outlier_nb_neighbors,
                    outlier_std_ratio=config.outlier_std_ratio,
                    rng=rng,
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
            shard_samples.append(sample)
            if len(shard_samples) >= int(config.shard_size):
                shard_path = _write_shard(output_root, shard_id, shard_samples)
                written_records.extend(
                    _records_for_shard(samples=shard_samples, shard_id=shard_id, shard_path=shard_path, output_root=output_root)
                )
                LOGGER.info("Wrote shard %06d with %d samples to %s", shard_id, len(shard_samples), shard_path)
                shard_samples = []
                shard_id += 1

    if shard_samples:
        shard_path = _write_shard(output_root, shard_id, shard_samples)
        written_records.extend(
            _records_for_shard(samples=shard_samples, shard_id=shard_id, shard_path=shard_path, output_root=output_root)
        )
        LOGGER.info("Wrote shard %06d with %d samples to %s", shard_id, len(shard_samples), shard_path)

    all_records = existing_records + written_records
    index_path = write_jsonl(output_root / "index.jsonl", [asdict(record) for record in all_records])
    meta = build_processed_meta(config, num_frames=len(records), num_samples=len(all_records))
    meta_path = write_processed_meta(output_root, meta)
    LOGGER.info("Wrote %d processed sample records to %s", len(all_records), index_path)
    LOGGER.info("Wrote preprocess metadata to %s", meta_path)
    return meta_path, index_path, all_records
