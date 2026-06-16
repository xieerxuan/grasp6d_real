from __future__ import annotations

import argparse
import json

from grasp6d_real.visualization.raw_sampler_grasp_vis import inspect_sampler_sampled_grasps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize raw object cloud and random sampler checkpoint grasp samples for one GraspNet object."
    )
    parser.add_argument("--dataset-root", default="data/graspnet_raw")
    parser.add_argument("--output-dir", default="outputs/vis_raw_sampler_grasp")
    parser.add_argument("--camera", default="realsense")
    parser.add_argument("--scene-id", default="scene_0000")
    parser.add_argument("--frame-id", default="0000")
    parser.add_argument("--object-id", type=int, required=True)
    parser.add_argument(
        "--sampler-checkpoint",
        default="outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt",
    )
    parser.add_argument("--sampler-type", choices=["cvae", "diffusion"], default="cvae")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--num-grasp-samples", type=int, default=20)
    parser.add_argument("--sampling-method", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--outlier-method", choices=["none", "statistical"], default="statistical")
    parser.add_argument("--outlier-nb-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.0)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--gripper-line-width", type=float, default=0.002)
    parser.add_argument("--no-window", action="store_true", help="Export artifacts without opening an Open3D window.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = inspect_sampler_sampled_grasps(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        scene_id=args.scene_id,
        frame_id=args.frame_id,
        object_id=args.object_id,
        sampler_checkpoint=args.sampler_checkpoint,
        sampler_type=args.sampler_type,
        device=args.device,
        camera=args.camera,
        num_points=args.num_points,
        num_grasp_samples=args.num_grasp_samples,
        sampling_method=args.sampling_method,
        num_inference_steps=args.num_inference_steps,
        eta=args.eta,
        outlier_method=args.outlier_method,
        outlier_nb_neighbors=args.outlier_nb_neighbors,
        outlier_std_ratio=args.outlier_std_ratio,
        open_window=not args.no_window,
        point_size=args.point_size,
        gripper_line_width=args.gripper_line_width,
    )
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
