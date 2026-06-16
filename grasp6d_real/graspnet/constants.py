from __future__ import annotations

ROOT_REQUIRED_DIRS = ("scenes", "grasp_label", "collision_label", "models")
CAMERA_REQUIRED_DIRS = ("rgb", "depth", "label", "meta", "annotations")
CAMERA_REQUIRED_FILES = ("camera_poses.npy", "cam0_wrt_table.npy", "camK.npy")
FRAME_FILE_SUFFIXES = {
    "rgb": ".png",
    "depth": ".png",
    "label": ".png",
    "meta": ".mat",
    "annotations": ".xml",
}
MODEL_REQUIRED_FILES = ("nontextured.ply", "nontextured_simplified.ply")
COLLISION_LABEL_FILENAME = "collision_labels.npz"
DEFAULT_CAMERA = "realsense"
DEFAULT_DATASET_ROOT = "data/graspnet_raw"
DEFAULT_INDEX_PATH = "data/index/graspnet_realsense_frames.jsonl"
DEFAULT_PROCESSED_ROOT = "data/graspnet_pointcloud"
DEFAULT_SAMPLER_PROCESSED_ROOT = "data/graspnet_pointcloud_width_0p003_0p08"
REAL_GRIPPER_WIDTH_MIN = 0.003
REAL_GRIPPER_WIDTH_MAX = 0.08
