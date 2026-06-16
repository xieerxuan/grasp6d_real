from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from grasp6d_real.common.config import resolve_path
from grasp6d_real.graspnet.constants import (
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SAMPLER_PROCESSED_ROOT,
    REAL_GRIPPER_WIDTH_MAX,
    REAL_GRIPPER_WIDTH_MIN,
)
from grasp6d_real.graspnet.dataset_writer import (
    ProcessedSampleRecord,
    load_processed_index,
    load_processed_meta,
    write_processed_meta,
)
from grasp6d_real.graspnet.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a processed GraspNet pointcloud dataset and keep only sampler-positive grasps "
            "in a real gripper width range."
        )
    )
    parser.add_argument("--input-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_SAMPLER_PROCESSED_ROOT)
    parser.add_argument("--width-min", type=float, default=REAL_GRIPPER_WIDTH_MIN)
    parser.add_argument("--width-max", type=float, default=REAL_GRIPPER_WIDTH_MAX)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of shard worker processes. Use 0 for auto.",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Use np.savez instead of np.savez_compressed. This is much faster but writes larger shards.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable shard progress logging.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing non-empty output root.")
    return parser.parse_args()


@dataclass(frozen=True)
class _ShardFilterTask:
    source_order: int
    source_root: str
    target_tmp_root: str
    source_shard_path: str
    records: list[ProcessedSampleRecord]
    width_min: float
    width_max: float
    compress: bool


@dataclass(frozen=True)
class _ShardFilterResult:
    source_order: int
    tmp_shard_path: str | None
    records: list[ProcessedSampleRecord]
    dropped_samples: int
    total_source_grasps: int
    total_kept_grasps: int


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _copy_payload_sample(
    source_payload: dict[str, np.ndarray],
    *,
    source_offset: int,
    keep_mask: np.ndarray,
) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    variable_grasp_keys = {
        "grasps_local",
        "grasp_widths",
        "grasp_depths",
        "grasp_heights",
        "grasp_scores",
        "grasps_raw_17d",
    }
    for key, value in source_payload.items():
        item = value[int(source_offset)]
        if key in variable_grasp_keys:
            copied[key] = np.asarray(item)[keep_mask].copy()
        elif isinstance(item, np.ndarray):
            copied[key] = item.copy()
        else:
            copied[key] = item.item() if hasattr(item, "item") else item
    return copied


def _pack_shard(samples: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    first = samples[0]
    payload: dict[str, np.ndarray] = {}
    for key in first:
        values = [sample[key] for sample in samples]
        try:
            payload[key] = np.stack(values, axis=0)
        except ValueError:
            array = np.empty((len(values),), dtype=object)
            for index, value in enumerate(values):
                array[index] = np.asarray(value)
            payload[key] = array
    return payload


def _save_npz(path: Path, payload: dict[str, np.ndarray], *, compress: bool) -> None:
    if compress:
        np.savez_compressed(path, **payload)
    else:
        np.savez(path, **payload)


def _filter_shard_worker(task: _ShardFilterTask) -> _ShardFilterResult:
    source_root = Path(task.source_root)
    target_tmp_root = Path(task.target_tmp_root)
    source_payload = _load_shard(source_root / task.source_shard_path)
    shard_samples: list[dict[str, Any]] = []
    shard_records: list[ProcessedSampleRecord] = []
    dropped_samples = 0
    total_source_grasps = 0
    total_kept_grasps = 0
    tmp_relative_shard_path = f"shard_{task.source_order:06d}.npz"

    for source_record in sorted(task.records, key=lambda record: record.sample_offset):
        widths = np.asarray(source_payload["grasp_widths"][source_record.sample_offset], dtype=np.float32)
        keep_mask = (widths >= task.width_min) & (widths <= task.width_max)
        num_kept = int(keep_mask.sum())
        total_source_grasps += int(widths.shape[0])
        total_kept_grasps += num_kept
        if num_kept == 0:
            dropped_samples += 1
            continue

        shard_samples.append(
            _copy_payload_sample(
                source_payload,
                source_offset=source_record.sample_offset,
                keep_mask=keep_mask,
            )
        )
        shard_records.append(
            replace(
                source_record,
                shard_id=task.source_order,
                shard_path=tmp_relative_shard_path,
                sample_offset=len(shard_records),
                num_grasps=num_kept,
            )
        )

    if not shard_samples:
        return _ShardFilterResult(
            source_order=task.source_order,
            tmp_shard_path=None,
            records=[],
            dropped_samples=dropped_samples,
            total_source_grasps=total_source_grasps,
            total_kept_grasps=total_kept_grasps,
        )

    target_tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_shard_path = target_tmp_root / tmp_relative_shard_path
    _save_npz(tmp_shard_path, _pack_shard(shard_samples), compress=task.compress)
    return _ShardFilterResult(
        source_order=task.source_order,
        tmp_shard_path=tmp_relative_shard_path,
        records=shard_records,
        dropped_samples=dropped_samples,
        total_source_grasps=total_source_grasps,
        total_kept_grasps=total_kept_grasps,
    )


def _default_num_workers(num_shards: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(min(cpu_count // 2 if cpu_count > 1 else 1, int(num_shards), 16), 1)


def _run_filter_tasks(
    tasks: list[_ShardFilterTask],
    *,
    num_workers: int,
    progress: bool,
) -> list[_ShardFilterResult]:
    if not tasks:
        return []
    worker_count = int(num_workers)
    if worker_count <= 0:
        worker_count = _default_num_workers(len(tasks))
    worker_count = max(min(worker_count, len(tasks)), 1)
    if worker_count == 1:
        results: list[_ShardFilterResult] = []
        for index, task in enumerate(tasks, start=1):
            results.append(_filter_shard_worker(task))
            if progress:
                print(f"filtered shards {index}/{len(tasks)}", file=sys.stderr, flush=True)
        return results

    results = []
    completed = 0
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_task = {executor.submit(_filter_shard_worker, task): task for task in tasks}
        for future in as_completed(future_to_task):
            results.append(future.result())
            completed += 1
            if progress:
                print(f"filtered shards {completed}/{len(tasks)}", file=sys.stderr, flush=True)
    return results


def filter_processed_sampler_width_dataset(
    *,
    input_root: str | Path,
    output_root: str | Path,
    width_min: float = REAL_GRIPPER_WIDTH_MIN,
    width_max: float = REAL_GRIPPER_WIDTH_MAX,
    overwrite: bool = False,
    num_workers: int = 0,
    compress: bool = True,
    progress: bool = False,
) -> dict[str, Any]:
    if float(width_min) > float(width_max):
        raise ValueError(f"width_min must be <= width_max, got {(width_min, width_max)}")

    source_root = resolve_path(input_root)
    target_root = resolve_path(output_root)
    if source_root is None:
        raise ValueError(f"failed to resolve input_root={input_root!r}")
    if target_root is None:
        raise ValueError(f"failed to resolve output_root={output_root!r}")
    if source_root.resolve() == target_root.resolve():
        raise ValueError("input_root and output_root must be different so the original dataset is not modified")
    if target_root.exists() and any(target_root.iterdir()) and not overwrite:
        raise FileExistsError(f"output_root already has content: {target_root}; pass --overwrite to replace files")

    target_root.mkdir(parents=True, exist_ok=True)
    target_shards = target_root / "shards"
    target_shards.mkdir(parents=True, exist_ok=True)
    target_tmp_shards = target_root / "_filter_tmp_shards"
    if overwrite:
        for path in target_shards.glob("shard_*.npz"):
            path.unlink()
        if target_tmp_shards.exists():
            shutil.rmtree(target_tmp_shards)
    target_tmp_shards.mkdir(parents=True, exist_ok=True)

    source_meta = load_processed_meta(source_root / "meta.json")
    source_records = load_processed_index(source_root / "index.jsonl")

    records_by_shard: dict[str, list[ProcessedSampleRecord]] = {}
    for record in source_records:
        records_by_shard.setdefault(record.shard_path, []).append(record)

    tasks = [
        _ShardFilterTask(
            source_order=source_order,
            source_root=str(source_root),
            target_tmp_root=str(target_tmp_shards),
            source_shard_path=source_shard_path,
            records=records_by_shard[source_shard_path],
            width_min=float(width_min),
            width_max=float(width_max),
            compress=bool(compress),
        )
        for source_order, source_shard_path in enumerate(sorted(records_by_shard))
    ]
    results = sorted(
        _run_filter_tasks(tasks, num_workers=int(num_workers), progress=bool(progress)),
        key=lambda result: result.source_order,
    )

    output_records: list[ProcessedSampleRecord] = []
    dropped_samples = sum(result.dropped_samples for result in results)
    total_source_grasps = sum(result.total_source_grasps for result in results)
    total_kept_grasps = sum(result.total_kept_grasps for result in results)
    output_shard_id = 0
    for result in results:
        if result.tmp_shard_path is None:
            continue
        relative_shard_path = f"shards/shard_{output_shard_id:06d}.npz"
        shutil.move(str(target_tmp_shards / result.tmp_shard_path), str(target_root / relative_shard_path))
        output_records.extend(
            replace(record, shard_id=output_shard_id, shard_path=relative_shard_path)
            for record in result.records
        )
        output_shard_id += 1
    shutil.rmtree(target_tmp_shards, ignore_errors=True)

    meta = dict(source_meta)
    meta.update(
        {
            "created_by": "grasp6d_real.scripts.filter_sampler_width_dataset",
            "source_processed_root": str(source_root),
            "num_samples": int(len(output_records)),
            "num_shards": int(output_shard_id),
            "sampler_width_filter": {
                "width_min": float(width_min),
                "width_max": float(width_max),
                "total_source_samples": int(len(source_records)),
                "total_kept_samples": int(len(output_records)),
                "dropped_samples": int(dropped_samples),
                "total_source_grasps": int(total_source_grasps),
                "total_kept_grasps": int(total_kept_grasps),
                "compressed": bool(compress),
                "num_workers": int(num_workers) if int(num_workers) > 0 else _default_num_workers(len(tasks)),
            },
        }
    )
    write_processed_meta(target_root, meta)
    write_jsonl(target_root / "index.jsonl", [asdict(record) for record in output_records])
    return {
        "input_root": str(source_root),
        "output_root": str(target_root),
        "num_samples": int(len(output_records)),
        "num_shards": int(output_shard_id),
        "dropped_samples": int(dropped_samples),
        "total_source_grasps": int(total_source_grasps),
        "total_kept_grasps": int(total_kept_grasps),
        "width_min": float(width_min),
        "width_max": float(width_max),
        "compressed": bool(compress),
        "num_workers": int(num_workers) if int(num_workers) > 0 else _default_num_workers(len(tasks)),
    }


def main() -> None:
    args = parse_args()
    summary = filter_processed_sampler_width_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        width_min=args.width_min,
        width_max=args.width_max,
        overwrite=bool(args.overwrite),
        num_workers=int(args.num_workers),
        compress=not bool(args.no_compress),
        progress=not bool(args.quiet),
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
