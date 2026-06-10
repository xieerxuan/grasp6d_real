from __future__ import annotations

import argparse

from grasp6d_real.common.logger import configure_logging
from grasp6d_real.graspnet.constants import DEFAULT_CAMERA, DEFAULT_DATASET_ROOT, DEFAULT_INDEX_PATH
from grasp6d_real.graspnet.index_builder import build_frame_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reusable GraspNet frame index.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--output", default=DEFAULT_INDEX_PATH)
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    build_frame_index(dataset_root=args.dataset_root, camera=args.camera, output_path=args.output)


if __name__ == "__main__":
    main()
