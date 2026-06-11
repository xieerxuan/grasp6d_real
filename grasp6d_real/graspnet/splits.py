from __future__ import annotations

from grasp6d_real.graspnet.io import normalize_scene_id


def scene_index_from_scene_id(scene_id: str | int) -> int:
    scene_name = normalize_scene_id(scene_id)
    return int(scene_name.split("_")[-1])


def split_from_scene_index(scene_index: int) -> str:
    index = int(scene_index)
    if 0 <= index <= 19:
        return "train"
    if 20 <= index <= 24:
        return "val"
    if 25 <= index <= 29:
        return "test"
    raise ValueError(f"scene_index={index} is outside the supported local split range [0, 29]")


def split_from_scene_id(scene_id: str | int) -> str:
    return split_from_scene_index(scene_index_from_scene_id(scene_id))
