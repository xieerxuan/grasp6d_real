from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grasp6d_real.common.logger import configure_logging
from grasp6d_real.graspnet.constants import (
    DEFAULT_CAMERA,
    DEFAULT_DATASET_ROOT,
    DEFAULT_INDEX_PATH,
    DEFAULT_PROCESSED_ROOT,
)
from grasp6d_real.graspnet.dataset_writer import (
    PreprocessConfig,
    ProcessedShardReader,
    build_preprocessed_sample,
    load_frame_records,
    load_processed_index,
    load_processed_meta,
    preprocess_graspnet_dataset,
)
from grasp6d_real.graspnet.io import load_rgbd_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess GraspNet object crops into static point cloud shards.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--index-path", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--output-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--fric-coef-thresh", type=float, default=0.4)
    parser.add_argument("--outlier-method", choices=("none", "statistical"), default="statistical")
    parser.add_argument("--outlier-nb-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.0)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--frames-per-task", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--verify-samples", type=int, default=0)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip samples already present under output-root. Existing outputs are also resumed automatically.",
    )
    parser.add_argument("--no-points-cam", action="store_true")
    parser.add_argument("--no-colors", action="store_true")
    parser.add_argument("--dump-meta", action="store_true", help="Print written meta.json after preprocess.")
    return parser.parse_args()


def _limit_records(records, *, max_frames: int | None, max_samples: int | None):
    if max_frames is not None:
        records = records[: int(max_frames)]
    if max_samples is None:
        return records

    limited = []
    remaining = int(max_samples)
    for record in records:
        if remaining <= 0:
            break
        object_ids = list(record.object_ids)[:remaining]
        if not object_ids:
            continue
        limited.append(
            type(record)(
                scene_index=record.scene_index,
                scene_id=record.scene_id,
                camera=record.camera,
                frame_index=record.frame_index,
                frame_id=record.frame_id,
                rgb_path=record.rgb_path,
                depth_path=record.depth_path,
                label_path=record.label_path,
                meta_path=record.meta_path,
                annotation_path=record.annotation_path,
                camera_pose_path=record.camera_pose_path,
                cam0_wrt_table_path=record.cam0_wrt_table_path,
                camK_path=record.camK_path,
                collision_label_path=record.collision_label_path,
                object_ids=object_ids,
                num_objects=len(object_ids),
                factor_depth=record.factor_depth,
            )
        )
        remaining -= len(object_ids)
    return limited


def verify_processed_dataset(output_root: str | Path, *, num_samples: int, random_seed: int = 0) -> dict[str, int]:
    records = load_processed_index(Path(output_root) / "index.jsonl")
    if not records:
        raise RuntimeError(f"no processed records found under {output_root}")

    reader = ProcessedShardReader(output_root)
    rng = np.random.default_rng(int(random_seed))
    verify_count = min(int(num_samples), len(records))
    sample_indices = rng.choice(len(records), size=verify_count, replace=False) if verify_count else np.array([], dtype=np.int64)

    nonempty_grasp_count = 0
    for index in sample_indices.tolist():
        sample = reader.load_sample(records[index])
        points_local = np.asarray(sample["points_local"], dtype=np.float32)
        grasps_local = np.asarray(sample["grasps_local"], dtype=np.float32)
        if points_local.shape != (records[index].num_points, 3):
            raise ValueError(
                f"points_local shape mismatch for {records[index].sample_id}: "
                f"expected {(records[index].num_points, 3)}, got {points_local.shape}"
            )
        if grasps_local.ndim != 2 or grasps_local.shape[1] != 9:
            raise ValueError(f"grasps_local shape mismatch for {records[index].sample_id}: got {grasps_local.shape}")
        if grasps_local.shape[0] > 0:
            nonempty_grasp_count += 1
    return {
        "checked_samples": int(verify_count),
        "total_samples": int(len(records)),
        "nonempty_grasp_samples": int(nonempty_grasp_count),
    }


def main() -> None:
    configure_logging()
    args = parse_args()
    config = PreprocessConfig(
        dataset_root=args.dataset_root,
        index_path=args.index_path,
        output_root=args.output_root,
        camera=args.camera,
        num_points=args.num_points,
        fric_coef_thresh=args.fric_coef_thresh,
        outlier_method=args.outlier_method,
        outlier_nb_neighbors=args.outlier_nb_neighbors,
        outlier_std_ratio=args.outlier_std_ratio,
        shard_size=args.shard_size,
        random_seed=args.random_seed,
        num_workers=args.num_workers,
        frames_per_task=args.frames_per_task,
        include_points_cam=not args.no_points_cam,
        include_colors=not args.no_colors,
        skip_existing=bool(args.skip_existing),
    )

    frame_records = load_frame_records(config.index_path)
    frame_records = _limit_records(frame_records, max_frames=args.max_frames, max_samples=args.max_samples)

    meta_path, index_path, records = preprocess_graspnet_dataset(
        config,
        load_frame_fn=load_rgbd_frame,
        frame_records=frame_records,
    )

    summary = {
        "meta_path": str(meta_path),
        "index_path": str(index_path),
        "num_records": int(len(records)),
        "num_workers": int(args.num_workers),
        "output_root": str(Path(args.output_root)),
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))

    if args.verify_samples > 0:
        verification = verify_processed_dataset(
            args.output_root,
            num_samples=args.verify_samples,
            random_seed=args.random_seed,
        )
        print(json.dumps({"verification": verification}, ensure_ascii=True, indent=2, sort_keys=True))

    if args.dump_meta:
        print(json.dumps(load_processed_meta(meta_path), ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
