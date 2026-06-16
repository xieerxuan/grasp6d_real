from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from graspnetAPI import GraspGroup, GraspNetEval
from graspnetAPI.graspnet_eval import create_table_points
from graspnetAPI.utils.eval_utils import collision_detection
from graspnetAPI.utils.utils import transform_points

from grasp6d_real.common.config import resolve_path
from grasp6d_real.dataset import GraspNetSceneDataset
from grasp6d_real.graspnet.io import normalize_scene_id


@dataclass(frozen=True)
class FrameApiStats:
    scene_id: str
    frame_id: str
    camera: str
    path: str
    num_grasps: int
    num_collision_or_empty: int
    num_empty: int
    num_valid: int
    collision_or_empty_rate: float
    empty_rate: float
    valid_grasp_rate: float


@dataclass(frozen=True)
class SplitApiStats:
    split: str
    dump_dir: str
    num_frames: int
    num_grasps: int
    num_collision_or_empty: int
    num_empty: int
    num_valid: int
    collision_or_empty_rate: float
    empty_rate: float
    valid_grasp_rate: float
    frames: list[FrameApiStats]


def _safe_rate(count: int, total: int) -> float:
    return 0.0 if total <= 0 else float(count) / float(total)


def _scene_index(scene_id: str) -> int:
    return int(normalize_scene_id(scene_id).split("_", maxsplit=1)[1])


def _group_grasps_by_object(grasp_array: np.ndarray, object_ids: Iterable[int]) -> list[np.ndarray]:
    grouped = []
    object_id_array = np.rint(grasp_array[:, 16]).astype(np.int32, copy=False) if grasp_array.size else np.zeros(0)
    for object_id in object_ids:
        grouped.append(grasp_array[object_id_array == int(object_id)])
    return grouped


def evaluate_frame_with_graspnet_api(
    *,
    evaluator: GraspNetEval,
    dump_dir: Path,
    scene_id: str,
    frame_id: str,
    camera: str,
    empty_thresh: int,
    outlier: float,
    include_table: bool,
    scene_model_cache: dict[int, tuple[list[np.ndarray], list[object], list[int]]],
) -> FrameApiStats:
    scene_index = _scene_index(scene_id)
    ann_id = int(frame_id)
    dump_path = dump_dir / normalize_scene_id(scene_id) / camera / f"{ann_id:04d}.npy"
    grasp_group = GraspGroup().from_npy(str(dump_path))
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)

    if scene_index not in scene_model_cache:
        scene_model_cache[scene_index] = evaluator.get_scene_models(scene_index, ann_id=0)
    model_list, dexmodel_list, model_object_ids = scene_model_cache[scene_index]
    _, pose_list, camera_pose, align_mat = evaluator.get_model_poses(scene_index, ann_id=ann_id)
    model_trans_list = [transform_points(model, pose) for model, pose in zip(model_list, pose_list)]
    scene_points = evaluator.loadScenePointCloud(scene_index, camera, ann_id, format="numpy")[0]
    if include_table:
        table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.008)
        table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))
        scene_points = np.concatenate([scene_points, table_trans], axis=0)

    grasp_list = _group_grasps_by_object(grasp_array, model_object_ids)
    collision_masks, empty_masks = collision_detection(
        grasp_list,
        model_trans_list,
        dexmodel_list,
        pose_list,
        scene_points,
        outlier=float(outlier),
        empty_thresh=int(empty_thresh),
        return_dexgrasps=False,
    )

    num_grasps = int(grasp_array.shape[0])
    num_collision_or_empty = int(sum(np.count_nonzero(mask) for mask in collision_masks))
    num_empty = int(sum(np.count_nonzero(mask) for mask in empty_masks))
    num_valid = int(num_grasps - num_collision_or_empty)
    return FrameApiStats(
        scene_id=normalize_scene_id(scene_id),
        frame_id=f"{ann_id:04d}",
        camera=str(camera),
        path=str(dump_path),
        num_grasps=num_grasps,
        num_collision_or_empty=num_collision_or_empty,
        num_empty=num_empty,
        num_valid=num_valid,
        collision_or_empty_rate=_safe_rate(num_collision_or_empty, num_grasps),
        empty_rate=_safe_rate(num_empty, num_grasps),
        valid_grasp_rate=_safe_rate(num_valid, num_grasps),
    )


def evaluate_split(args: argparse.Namespace) -> SplitApiStats:
    dataset_root = resolve_path(args.dataset_root)
    index_path = resolve_path(args.index_path)
    dump_dir = resolve_path(args.dump_dir)
    if dataset_root is None or index_path is None or dump_dir is None:
        raise ValueError("dataset_root, index_path, and dump_dir must not be None")

    dataset = GraspNetSceneDataset(
        dataset_root=dataset_root,
        index_path=index_path,
        split=args.split,
        camera=args.camera,
        scene_ids=args.scene_ids,
        frame_ids=args.frame_ids,
        max_frames=args.max_frames,
    )
    evaluator = GraspNetEval.__new__(GraspNetEval)
    evaluator.root = str(dataset_root)
    evaluator.camera = args.camera

    frames = []
    scene_model_cache: dict[int, tuple[list[np.ndarray], list[object], list[int]]] = {}
    for index, sample in enumerate(dataset):
        stats = evaluate_frame_with_graspnet_api(
            evaluator=evaluator,
            dump_dir=dump_dir,
            scene_id=sample.scene_id,
            frame_id=sample.frame_id,
            camera=sample.camera,
            empty_thresh=args.empty_thresh,
            outlier=args.outlier,
            include_table=not args.no_table,
            scene_model_cache=scene_model_cache,
        )
        frames.append(stats)
        if args.log_interval > 0 and ((index + 1) % args.log_interval == 0 or index == 0):
            print(
                f"[{index + 1}/{len(dataset)}] {stats.scene_id}/{stats.frame_id} "
                f"grasps={stats.num_grasps} valid_rate={stats.valid_grasp_rate:.6f}",
                flush=True,
            )

    num_grasps = sum(frame.num_grasps for frame in frames)
    num_collision_or_empty = sum(frame.num_collision_or_empty for frame in frames)
    num_empty = sum(frame.num_empty for frame in frames)
    num_valid = sum(frame.num_valid for frame in frames)
    return SplitApiStats(
        split=args.split,
        dump_dir=str(dump_dir),
        num_frames=len(frames),
        num_grasps=num_grasps,
        num_collision_or_empty=num_collision_or_empty,
        num_empty=num_empty,
        num_valid=num_valid,
        collision_or_empty_rate=_safe_rate(num_collision_or_empty, num_grasps),
        empty_rate=_safe_rate(num_empty, num_grasps),
        valid_grasp_rate=_safe_rate(num_valid, num_grasps),
        frames=frames,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/graspnet_raw")
    parser.add_argument("--index-path", default="data/index/graspnet_realsense_frames.jsonl")
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--camera", default="realsense")
    parser.add_argument("--scene-ids", nargs="*", type=int, default=None)
    parser.add_argument("--frame-ids", nargs="*", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--empty-thresh", type=int, default=10)
    parser.add_argument("--outlier", type=float, default=0.05)
    parser.add_argument("--no-table", action="store_true")
    parser.add_argument("--log-interval", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = evaluate_split(args)
    output_path = resolve_path(args.output)
    if output_path is None:
        raise ValueError("output must not be None")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(stats)
    output_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "frames"}, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
