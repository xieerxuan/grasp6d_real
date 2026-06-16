from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.rotation import rotation_6d_to_matrix_np
from grasp6d_real.dataset._processed_dataset import ProcessedObjectDatasetBase
from grasp6d_real.dataset.generated_evaluator_dataset import (
    GENERATED_EVALUATOR_FORMAT_VERSION,
    GENERATED_EVALUATOR_REQUIRED_KEYS,
    GeneratedEvaluatorRecord,
)
from grasp6d_real.graspnet.collision_adapter import filter_collision_free_grasps
from grasp6d_real.graspnet.dataset_writer import load_processed_meta
from grasp6d_real.graspnet.splits import split_from_scene_id
from grasp6d_real.model.representation import grasp_repr_to_grasp17d_np
from grasp6d_real.policy.base_6dof_policy import DEFAULT_GRIPPER_HEIGHT, _transform_grasps_local_to_camera
from grasp6d_real.workspace.infer_cvae_workspace import instantiate_sampler_from_checkpoint


@dataclass(frozen=True)
class GeneratedEvaluatorSample:
    sample_id: str
    source_sample_id: str
    scene_id: str
    frame_id: str
    camera: str
    object_id: int
    points_local: np.ndarray
    grasp: np.ndarray
    label: float
    label_reason: str
    sampler_score: float
    collision: bool
    empty: bool
    inner_count: int
    nearest_gt_distance: float
    nearest_gt_rotation_error: float
    nearest_gt_width_error: float
    nearest_gt_score: float


class ProcessedObjectWithTransformsDataset(ProcessedObjectDatasetBase):
    OBJECT_SAMPLE_KEYS = (
        *ProcessedObjectDatasetBase.OBJECT_SAMPLE_KEYS,
        "T_local_to_cam",
        "points_cam",
    )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, sample, points, grasps, scores, widths, depths, heights = self._load_object_sample(index)
        return {
            "record": record,
            "sample": sample,
            "points": points,
            "grasps": grasps,
            "scores": scores,
            "widths": widths,
            "depths": depths,
            "heights": heights,
            "T_local_to_cam": np.asarray(sample["T_local_to_cam"], dtype=np.float32),
            "points_cam": np.asarray(sample["points_cam"], dtype=np.float32) if "points_cam" in sample else None,
        }


def _project_generated_grasps(grasps: torch.Tensor, *, width_min: float, width_max: float) -> torch.Tensor:
    if grasps.ndim < 2 or grasps.shape[-1] != 10:
        raise ValueError(f"sampler output must have shape [..., 10], got {tuple(grasps.shape)}")
    projected = torch.nan_to_num(grasps.detach())
    projected[..., 9] = torch.clamp(projected[..., 9], min=float(width_min), max=float(width_max))
    return projected


def _rotation_angle_errors(query_rot6d: np.ndarray, gt_rot6d: np.ndarray) -> np.ndarray:
    query_rot = rotation_6d_to_matrix_np(query_rot6d)
    gt_rot = rotation_6d_to_matrix_np(gt_rot6d)
    relative = np.matmul(gt_rot, np.swapaxes(query_rot, -1, -2))
    trace = np.trace(relative, axis1=-2, axis2=-1)
    cos_angle = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(cos_angle).astype(np.float32)


def _nearest_gt_diagnostics(generated: np.ndarray, gt_grasps: np.ndarray, gt_scores: np.ndarray) -> dict[str, np.ndarray]:
    if generated.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return {
            "distance": empty,
            "rotation_error": empty,
            "width_error": empty,
            "score": empty,
            "index": np.zeros((0,), dtype=np.int64),
        }
    if gt_grasps.shape[0] == 0:
        fill = np.full((generated.shape[0],), np.inf, dtype=np.float32)
        return {
            "distance": fill,
            "rotation_error": fill,
            "width_error": fill,
            "score": np.zeros((generated.shape[0],), dtype=np.float32),
            "index": np.full((generated.shape[0],), -1, dtype=np.int64),
        }

    translation_delta = generated[:, None, 0:3] - gt_grasps[None, :, 0:3]
    distances = np.linalg.norm(translation_delta, axis=-1).astype(np.float32)
    nearest = np.argmin(distances, axis=1).astype(np.int64)
    row = np.arange(generated.shape[0])
    matched = gt_grasps[nearest]
    rotation_error = _rotation_angle_errors(generated[:, 3:9], matched[:, 3:9])
    width_error = np.abs(generated[:, 9] - matched[:, 9]).astype(np.float32)
    return {
        "distance": distances[row, nearest].astype(np.float32),
        "rotation_error": rotation_error,
        "width_error": width_error,
        "score": np.asarray(gt_scores[nearest], dtype=np.float32),
        "index": nearest,
    }


def _label_generated_grasps(
    generated: np.ndarray,
    *,
    collision_mask: np.ndarray,
    empty_mask: np.ndarray,
    nearest: dict[str, np.ndarray],
    positive_distance: float,
    positive_rotation: float,
    positive_width: float,
    positive_score: float,
    negative_distance: float,
    negative_rotation: float,
    negative_width: float,
    keep_positives: bool,
) -> tuple[np.ndarray, list[str]]:
    labels = np.full((generated.shape[0],), -1.0, dtype=np.float32)
    reasons = ["ignore_ambiguous"] * generated.shape[0]
    for index in range(generated.shape[0]):
        dist = float(nearest["distance"][index])
        rot = float(nearest["rotation_error"][index])
        width = float(nearest["width_error"][index])
        score = float(nearest["score"][index])
        has_collision = bool(collision_mask[index])
        is_empty = bool(empty_mask[index])
        is_positive = (
            dist <= positive_distance
            and rot <= positive_rotation
            and width <= positive_width
            and score >= positive_score
            and not has_collision
        )
        if is_positive:
            if keep_positives:
                labels[index] = 1.0
                reasons[index] = "near_gt_positive"
            continue

        is_far_negative = (
            dist >= negative_distance
            or rot >= negative_rotation
            or width >= negative_width
        )
        if has_collision and is_far_negative:
            labels[index] = 0.0
            if has_collision and is_empty:
                reasons[index] = "collision_empty_far_from_gt"
            else:
                reasons[index] = "collision_far_from_gt"
    return labels, reasons


def _write_shard(output_root: Path, shard_id: int, samples: list[GeneratedEvaluatorSample]) -> Path:
    shards_dir = output_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id:06d}.npz"
    payload: dict[str, Any] = {
        "sample_id": np.asarray([sample.sample_id for sample in samples], dtype="<U96"),
        "source_sample_id": np.asarray([sample.source_sample_id for sample in samples], dtype="<U64"),
        "scene_id": np.asarray([sample.scene_id for sample in samples], dtype="<U16"),
        "frame_id": np.asarray([sample.frame_id for sample in samples], dtype="<U8"),
        "camera": np.asarray([sample.camera for sample in samples], dtype="<U16"),
        "object_id": np.asarray([sample.object_id for sample in samples], dtype=np.int32),
        "points_local": np.stack([sample.points_local for sample in samples], axis=0).astype(np.float32),
        "grasp": np.stack([sample.grasp for sample in samples], axis=0).astype(np.float32),
        "label": np.asarray([sample.label for sample in samples], dtype=np.float32),
        "label_reason": np.asarray([sample.label_reason for sample in samples], dtype="<U32"),
        "sampler_score": np.asarray([sample.sampler_score for sample in samples], dtype=np.float32),
        "collision": np.asarray([sample.collision for sample in samples], dtype=bool),
        "empty": np.asarray([sample.empty for sample in samples], dtype=bool),
        "inner_count": np.asarray([sample.inner_count for sample in samples], dtype=np.int32),
        "nearest_gt_distance": np.asarray([sample.nearest_gt_distance for sample in samples], dtype=np.float32),
        "nearest_gt_rotation_error": np.asarray(
            [sample.nearest_gt_rotation_error for sample in samples], dtype=np.float32
        ),
        "nearest_gt_width_error": np.asarray([sample.nearest_gt_width_error for sample in samples], dtype=np.float32),
        "nearest_gt_score": np.asarray([sample.nearest_gt_score for sample in samples], dtype=np.float32),
    }
    np.savez_compressed(shard_path, **payload)
    return shard_path


def _write_dataset(
    *,
    output_root: Path,
    samples: list[GeneratedEvaluatorSample],
    shard_size: int,
    camera: str,
    args: argparse.Namespace,
    source_meta: dict[str, Any],
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[GeneratedEvaluatorRecord] = []
    num_shards = int(math.ceil(len(samples) / max(int(shard_size), 1)))
    for shard_id in range(num_shards):
        start = shard_id * int(shard_size)
        shard_samples = samples[start : start + int(shard_size)]
        shard_path = _write_shard(output_root, shard_id, shard_samples)
        rel_shard = str(shard_path.relative_to(output_root))
        for offset, sample in enumerate(shard_samples):
            records.append(
                GeneratedEvaluatorRecord(
                    sample_id=sample.sample_id,
                    source_sample_id=sample.source_sample_id,
                    shard_id=shard_id,
                    shard_path=rel_shard,
                    sample_offset=offset,
                    scene_id=sample.scene_id,
                    split=split_from_scene_id(sample.scene_id),
                    frame_id=sample.frame_id,
                    camera=sample.camera,
                    object_id=int(sample.object_id),
                    label=float(sample.label),
                    label_reason=sample.label_reason,
                )
            )

    with (output_root / "index.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json() + "\n")

    label_counts: dict[str, int] = {}
    for sample in samples:
        label_counts[sample.label_reason] = label_counts.get(sample.label_reason, 0) + 1
    meta = {
        "created_by": "grasp6d_real.scripts.generate_evaluator_hard_negatives",
        "dataset_format_version": GENERATED_EVALUATOR_FORMAT_VERSION,
        "source_processed_root": str(resolve_path(args.processed_root)),
        "sampler_checkpoint": str(resolve_path(args.sampler_checkpoint)),
        "camera": camera,
        "num_points": int(source_meta.get("num_points", 1024)),
        "num_samples": len(samples),
        "num_shards": num_shards,
        "shard_size": int(shard_size),
        "gripper_depth": float(args.gripper_depth),
        "gripper_height": float(args.gripper_height),
        "label_counts": label_counts,
        "label_thresholds": {
            "positive_distance": float(args.positive_distance),
            "positive_rotation_deg": float(args.positive_rotation_deg),
            "positive_width": float(args.positive_width),
            "positive_score": float(args.positive_score),
            "negative_distance": float(args.negative_distance),
            "negative_rotation_deg": float(args.negative_rotation_deg),
            "negative_width": float(args.negative_width),
        },
        "keep_positives": bool(args.keep_positives),
        "shard_schema": {
            "directory": "shards",
            "file_pattern": "shard_{shard_id:06d}.npz",
            "required_keys": list(GENERATED_EVALUATOR_REQUIRED_KEYS),
        },
    }
    (output_root / "meta.json").write_text(json.dumps(meta, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def generate_dataset(args: argparse.Namespace) -> dict[str, Any]:
    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
        try:
            torch.set_num_interop_threads(max(1, min(4, int(args.torch_threads))))
        except RuntimeError:
            pass
    output_root = resolve_path(args.output_root)
    if output_root is None:
        raise ValueError(f"failed to resolve output_root={args.output_root!r}")
    if output_root.exists() and any(output_root.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"output_root already has content: {output_root}; pass --overwrite to replace it")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "shards").mkdir(parents=True, exist_ok=True)

    source_meta = load_processed_meta(Path(args.processed_root) / "meta.json")
    dataset = ProcessedObjectWithTransformsDataset(
        processed_root=args.processed_root,
        split=args.split,
        camera=args.camera,
        seed=int(args.seed),
        max_samples=args.max_objects,
        max_cached_shards=args.max_cached_shards,
    )
    device = torch.device(args.device)
    sampler = instantiate_sampler_from_checkpoint(args.sampler_checkpoint, device=device)
    sampler.eval()

    positive_rotation = math.radians(float(args.positive_rotation_deg))
    negative_rotation = math.radians(float(args.negative_rotation_deg))
    rng = np.random.default_rng(int(args.seed))
    shard_buffer: list[GeneratedEvaluatorSample] = []
    records: list[GeneratedEvaluatorRecord] = []
    label_counts: dict[str, int] = {}
    shard_id = 0
    kept_total = 0
    ignored = 0
    processed_objects = 0
    target_samples = int(args.target_samples)
    target_samples = None if target_samples <= 0 else target_samples
    max_kept_per_object = int(args.max_kept_per_object)
    max_kept_per_object = None if max_kept_per_object <= 0 else max_kept_per_object
    start_time = time.monotonic()

    print(
        "[generate] start "
        f"objects={len(dataset)} split={args.split} candidates_per_object={args.num_grasps_per_object} "
        f"max_kept_per_object={max_kept_per_object or 'unlimited'} "
        f"target_samples={target_samples or 'unlimited'} "
        f"object_batch_size={args.object_batch_size} torch_threads={torch.get_num_threads()} "
        f"output_root={output_root}",
        flush=True,
    )

    def flush_shard() -> None:
        nonlocal shard_id, shard_buffer, kept_total
        if not shard_buffer:
            return
        shard_path = _write_shard(output_root, shard_id, shard_buffer)
        rel_shard = str(shard_path.relative_to(output_root))
        for offset, sample in enumerate(shard_buffer):
            records.append(
                GeneratedEvaluatorRecord(
                    sample_id=sample.sample_id,
                    source_sample_id=sample.source_sample_id,
                    shard_id=shard_id,
                    shard_path=rel_shard,
                    sample_offset=offset,
                    scene_id=sample.scene_id,
                    split=split_from_scene_id(sample.scene_id),
                    frame_id=sample.frame_id,
                    camera=sample.camera,
                    object_id=int(sample.object_id),
                    label=float(sample.label),
                    label_reason=sample.label_reason,
                )
            )
        kept_total += len(shard_buffer)
        print(
            "[generate] wrote "
            f"{rel_shard} samples={len(shard_buffer)} total_kept={kept_total} ignored={ignored}",
            flush=True,
        )
        shard_id += 1
        shard_buffer = []

    object_batch_size = max(int(args.object_batch_size), 1)
    stop_generation = False
    for batch_start in range(0, len(dataset), object_batch_size):
        if stop_generation:
            break
        batch_end = min(batch_start + object_batch_size, len(dataset))
        batch_items = [dataset[index] for index in range(batch_start, batch_end)]
        points_batch = np.stack([np.asarray(item["points"], dtype=np.float32) for item in batch_items], axis=0)
        points_tensor = torch.from_numpy(points_batch)
        if device.type == "cuda":
            points_tensor = points_tensor.pin_memory().to(device=device, non_blocking=True)
        else:
            points_tensor = points_tensor.to(device=device)

        with torch.no_grad():
            generated_tensor = sampler.sample(points_tensor, num_samples=int(args.num_grasps_per_object))
            generated_tensor = _project_generated_grasps(
                generated_tensor,
                width_min=float(args.width_min),
                width_max=float(args.width_max),
            )
        generated_batch = generated_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

        for item_offset, item in enumerate(batch_items):
            object_index = batch_start + item_offset
            record = item["record"]
            points = points_batch[item_offset]
            gt_grasps = np.asarray(item["grasps"], dtype=np.float32)
            gt_scores = np.asarray(item["scores"], dtype=np.float32)
            generated = generated_batch[item_offset]
            sampler_scores = np.ones((generated.shape[0],), dtype=np.float32)

            if item["points_cam"] is None:
                raise ValueError(
                    "generated evaluator labeling requires points_cam in the processed dataset "
                    "so collision checks use the same camera frame as candidate grasps"
                )
            grasps_camera = _transform_grasps_local_to_camera(generated, item["T_local_to_cam"])
            candidate_group = grasp_repr_to_grasp17d_np(
                grasps_camera[:, :9],
                width=grasps_camera[:, 9],
                depth=float(args.gripper_depth),
                height=float(args.gripper_height),
                score=sampler_scores,
                object_id=int(record.object_id),
            )
            from graspnetAPI import GraspGroup

            collision_result = filter_collision_free_grasps(
                GraspGroup(candidate_group),
                np.asarray(item["points_cam"], dtype=np.float32),
                empty_thresh=int(args.collision_empty_thresh),
                finger_width=float(args.collision_finger_width),
                depth_base=float(args.collision_depth_base),
                height=float(args.gripper_height),
                workspace_margin=float(args.collision_workspace_margin),
                batch_size=int(args.collision_batch_size),
            )

            nearest = _nearest_gt_diagnostics(generated, gt_grasps, gt_scores)
            labels, reasons = _label_generated_grasps(
                generated,
                collision_mask=collision_result.collision_mask,
                empty_mask=collision_result.empty_mask,
                nearest=nearest,
                positive_distance=float(args.positive_distance),
                positive_rotation=positive_rotation,
                positive_width=float(args.positive_width),
                positive_score=float(args.positive_score),
                negative_distance=float(args.negative_distance),
                negative_rotation=negative_rotation,
                negative_width=float(args.negative_width),
                keep_positives=bool(args.keep_positives),
            )
            order = np.arange(generated.shape[0])
            rng.shuffle(order)
            kept_for_object = 0
            for candidate_index in order:
                if target_samples is not None and kept_total + len(shard_buffer) >= target_samples:
                    stop_generation = True
                    break
                if max_kept_per_object is not None and kept_for_object >= max_kept_per_object:
                    break
                label = float(labels[candidate_index])
                if label < 0.0:
                    ignored += 1
                    continue
                sample = GeneratedEvaluatorSample(
                    sample_id=f"{record.sample_id}_gen_{int(candidate_index):04d}",
                    source_sample_id=record.sample_id,
                    scene_id=record.scene_id,
                    frame_id=record.frame_id,
                    camera=record.camera,
                    object_id=int(record.object_id),
                    points_local=points,
                    grasp=generated[candidate_index].astype(np.float32, copy=True),
                    label=label,
                    label_reason=reasons[candidate_index],
                    sampler_score=float(sampler_scores[candidate_index]),
                    collision=bool(collision_result.collision_mask[candidate_index]),
                    empty=bool(collision_result.empty_mask[candidate_index]),
                    inner_count=int(collision_result.inner_counts[candidate_index]),
                    nearest_gt_distance=float(nearest["distance"][candidate_index]),
                    nearest_gt_rotation_error=float(nearest["rotation_error"][candidate_index]),
                    nearest_gt_width_error=float(nearest["width_error"][candidate_index]),
                    nearest_gt_score=float(nearest["score"][candidate_index]),
                )
                shard_buffer.append(sample)
                kept_for_object += 1
                label_counts[sample.label_reason] = label_counts.get(sample.label_reason, 0) + 1
                if len(shard_buffer) >= int(args.shard_size):
                    flush_shard()

            processed_objects = object_index + 1
            progress_interval = max(int(args.progress_interval), 1)
            if (
                processed_objects % progress_interval == 0
                or processed_objects == len(dataset)
                or stop_generation
            ):
                elapsed = max(time.monotonic() - start_time, 1.0e-6)
                rate = processed_objects / elapsed
                print(
                    "[generate] progress "
                    f"objects={processed_objects}/{len(dataset)} kept={kept_total + len(shard_buffer)} "
                    f"ignored={ignored} rate={rate:.2f} obj/s labels={label_counts}",
                    flush=True,
                )
            if stop_generation:
                break

    flush_shard()

    if not records:
        raise RuntimeError("no generated evaluator samples were kept; relax thresholds or enable --keep-positives")

    with (output_root / "index.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json() + "\n")

    meta = {
        "created_by": "grasp6d_real.scripts.generate_evaluator_hard_negatives",
        "dataset_format_version": GENERATED_EVALUATOR_FORMAT_VERSION,
        "source_processed_root": str(resolve_path(args.processed_root)),
        "sampler_checkpoint": str(resolve_path(args.sampler_checkpoint)),
        "camera": dataset.camera,
        "num_points": int(source_meta.get("num_points", 1024)),
        "num_samples": len(records),
        "num_shards": shard_id,
        "shard_size": int(args.shard_size),
        "gripper_depth": float(args.gripper_depth),
        "gripper_height": float(args.gripper_height),
        "label_counts": label_counts,
        "label_thresholds": {
            "positive_distance": float(args.positive_distance),
            "positive_rotation_deg": float(args.positive_rotation_deg),
            "positive_width": float(args.positive_width),
            "positive_score": float(args.positive_score),
            "negative_distance": float(args.negative_distance),
            "negative_rotation_deg": float(args.negative_rotation_deg),
            "negative_width": float(args.negative_width),
        },
        "keep_positives": bool(args.keep_positives),
        "generation_limits": {
            "target_samples": target_samples,
            "max_kept_per_object": max_kept_per_object,
            "num_grasps_per_object": int(args.num_grasps_per_object),
            "max_objects": args.max_objects,
            "processed_objects": processed_objects,
        },
        "shard_schema": {
            "directory": "shards",
            "file_pattern": "shard_{shard_id:06d}.npz",
            "required_keys": list(GENERATED_EVALUATOR_REQUIRED_KEYS),
        },
    }
    (output_root / "meta.json").write_text(json.dumps(meta, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")

    summary = {
        "output_root": str(output_root),
        "num_source_objects": len(dataset),
        "num_processed_objects": processed_objects,
        "num_kept": len(records),
        "num_ignored": ignored,
        "num_shards": shard_id,
        "label_counts": label_counts,
        "elapsed_sec": time.monotonic() - start_time,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"[generate] done {json.dumps(summary, ensure_ascii=True)}", flush=True)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate on-sampler evaluator hard negatives.")
    parser.add_argument("--processed-root", default="data/graspnet_pointcloud_width_0p003_0p08")
    parser.add_argument(
        "--sampler-checkpoint",
        default="outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt",
    )
    parser.add_argument("--output-root", default="data/graspnet_generated_evaluator_pointnet2_width_0p003_0p08")
    parser.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    parser.add_argument("--camera", default="realsense")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--object-batch-size", type=int, default=16)
    parser.add_argument("--target-samples", type=int, default=100000)
    parser.add_argument("--max-kept-per-object", type=int, default=4)
    parser.add_argument("--num-grasps-per-object", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--max-cached-shards", type=int, default=4)
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--torch-threads", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-positives", action="store_true")
    parser.add_argument("--positive-distance", type=float, default=0.015)
    parser.add_argument("--positive-rotation-deg", type=float, default=20.0)
    parser.add_argument("--positive-width", type=float, default=0.02)
    parser.add_argument("--positive-score", type=float, default=0.7)
    parser.add_argument("--negative-distance", type=float, default=0.03)
    parser.add_argument("--negative-rotation-deg", type=float, default=45.0)
    parser.add_argument("--negative-width", type=float, default=0.04)
    parser.add_argument("--width-min", type=float, default=0.003)
    parser.add_argument("--width-max", type=float, default=0.08)
    parser.add_argument("--gripper-depth", type=float, default=0.02)
    parser.add_argument("--gripper-height", type=float, default=DEFAULT_GRIPPER_HEIGHT)
    parser.add_argument("--collision-empty-thresh", type=int, default=0)
    parser.add_argument("--collision-finger-width", type=float, default=0.004)
    parser.add_argument("--collision-depth-base", type=float, default=0.02)
    parser.add_argument("--collision-workspace-margin", type=float, default=0.08)
    parser.add_argument("--collision-batch-size", type=int, default=256)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = generate_dataset(args)
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
