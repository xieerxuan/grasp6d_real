from __future__ import annotations

import argparse
import json

from grasp6d_real.common.logger import configure_logging
from grasp6d_real.graspnet.constants import DEFAULT_CAMERA, DEFAULT_DATASET_ROOT
from grasp6d_real.graspnet.index_builder import inspect_graspnet_subset, summarize_integrity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check GraspNet subset integrity.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--json", action="store_true", help="Print full report as JSON.")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    report = inspect_graspnet_subset(dataset_root=args.dataset_root, camera=args.camera)
    if args.json:
        payload = {
            "dataset_root": report.dataset_root,
            "camera": report.camera,
            "scene_count": report.scene_count,
            "model_count": report.model_count,
            "total_frames": report.total_frames,
            "missing_count": report.missing_count,
            "warning_count": report.warning_count,
            "ok": report.ok,
            "issues": [issue.to_dict() for issue in report.issues],
        }
        print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
        return
    print(summarize_integrity(report))


if __name__ == "__main__":
    main()
