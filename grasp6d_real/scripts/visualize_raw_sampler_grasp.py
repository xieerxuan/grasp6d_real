from __future__ import annotations

import argparse
import json

from grasp6d_real.visualization.raw_sampler_grasp_vis import inspect_raw_sampler_grasps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize raw object cloud and sampler source grasp poses for one GraspNet object."
    )
    parser.add_argument("--dataset-root", default="data/graspnet_raw")
    parser.add_argument("--output-dir", default="outputs/vis_raw_sampler_grasp")
    parser.add_argument("--camera", default="realsense")
    parser.add_argument("--scene-id", default="scene_0000")
    parser.add_argument("--frame-id", default="0000")
    parser.add_argument("--object-id", type=int, required=True)
    parser.add_argument("--fric-coef-thresh", type=float, default=0.4)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--max-grasps-to-show", type=int, default=20)
    parser.add_argument("--gripper-line-width", type=float, default=0.002)
    parser.add_argument("--no-window", action="store_true", help="Export artifacts without opening an Open3D window.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = inspect_raw_sampler_grasps(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        scene_id=args.scene_id,
        frame_id=args.frame_id,
        object_id=args.object_id,
        camera=args.camera,
        fric_coef_thresh=args.fric_coef_thresh,
        open_window=not args.no_window,
        point_size=args.point_size,
        max_grasps_to_show=args.max_grasps_to_show,
        gripper_line_width=args.gripper_line_width,
    )
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
