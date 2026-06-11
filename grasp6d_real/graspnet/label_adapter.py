from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from graspnetAPI import GraspGroup, GraspNet

from grasp6d_real.common.config import resolve_path
from grasp6d_real.common.se3 import as_transform_matrix
from grasp6d_real.graspnet.io import RGBDFrame, load_rgbd_frame, normalize_scene_id
from grasp6d_real.graspnet.object_crop import ObjectCrop, crop_object_from_frame


@dataclass(frozen=True)
class SceneGraspLabels:
    scene_id: str
    frame_id: str
    camera: str
    grasp_group: GraspGroup

    @property
    def ann_id(self) -> int:
        return int(self.frame_id)


@dataclass(frozen=True)
class LocalGraspLabel:
    score: float
    width: float
    height: float
    depth: float
    R_local: np.ndarray
    t_local: np.ndarray
    object_id: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "R_local", np.asarray(self.R_local, dtype=np.float32).reshape(3, 3).copy())
        object.__setattr__(self, "t_local", np.asarray(self.t_local, dtype=np.float32).reshape(3).copy())
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "depth", float(self.depth))
        object.__setattr__(self, "object_id", int(self.object_id))

    def as_grasp_array(self) -> np.ndarray:
        grasp_array = np.zeros(17, dtype=np.float32)
        grasp_array[0] = self.score
        grasp_array[1] = self.width
        grasp_array[2] = self.height
        grasp_array[3] = self.depth
        grasp_array[4:13] = self.R_local.reshape(9)
        grasp_array[13:16] = self.t_local
        grasp_array[16] = float(self.object_id)
        return grasp_array


def grasp_api_object_id_to_dataset_object_id(object_id: int | np.integer) -> int:
    return int(object_id) + 1


def dataset_object_id_to_grasp_api_object_id(object_id: int | np.integer) -> int:
    return int(object_id) - 1


def _available_scene_ids(dataset_root: str | Path) -> list[int]:
    root = resolve_path(dataset_root)
    assert root is not None
    scenes_root = root / "scenes"
    if not scenes_root.exists():
        raise FileNotFoundError(f"dataset scenes directory not found: {scenes_root}")

    scene_ids = sorted(
        int(path.name.split("_", 1)[1])
        for path in scenes_root.iterdir()
        if path.is_dir() and path.name.startswith("scene_")
    )
    if not scene_ids:
        raise FileNotFoundError(f"no scene directories found under: {scenes_root}")
    return scene_ids


@lru_cache(maxsize=4)
def _get_graspnet_api(dataset_root: str, camera: str) -> GraspNet:
    root = resolve_path(dataset_root)
    assert root is not None
    scene_ids = _available_scene_ids(root)
    return GraspNet(root=str(root), camera=camera, split="custom", sceneIds=scene_ids)


@lru_cache(maxsize=256)
def _scene_grasp_api_object_ids(dataset_root: str, scene_id: int) -> tuple[int, ...]:
    root = resolve_path(dataset_root)
    assert root is not None
    object_id_list_path = root / "scenes" / f"scene_{scene_id:04d}" / "object_id_list.txt"
    if not object_id_list_path.exists():
        raise FileNotFoundError(f"scene object_id_list not found: {object_id_list_path}")

    object_ids = tuple(
        int(line.strip())
        for line in object_id_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not object_ids:
        raise ValueError(f"scene_{scene_id:04d} object_id_list.txt is empty")
    return object_ids


@lru_cache(maxsize=256)
def _scene_grasp_labels(dataset_root: str, camera: str, scene_id: int):
    api = _get_graspnet_api(dataset_root, camera)
    return api.loadGraspLabels(objIds=list(_scene_grasp_api_object_ids(dataset_root, scene_id)))


@lru_cache(maxsize=256)
def _scene_collision_labels(dataset_root: str, camera: str, scene_id: int):
    api = _get_graspnet_api(dataset_root, camera)
    return api.loadCollisionLabels(sceneIds=[scene_id])


def clear_graspnet_caches() -> None:
    _scene_collision_labels.cache_clear()
    _scene_grasp_labels.cache_clear()
    _scene_grasp_api_object_ids.cache_clear()
    _get_graspnet_api.cache_clear()


def _with_dataset_object_ids(grasp_group: GraspGroup) -> GraspGroup:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).copy()
    if grasp_array.size == 0:
        return GraspGroup(grasp_array.reshape(0, 17))
    grasp_array[:, 16] = np.round(grasp_array[:, 16]).astype(np.int32) + 1
    return GraspGroup(grasp_array)


def _as_grasp_group_array(grasp_group: GraspGroup) -> np.ndarray:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32)
    if grasp_array.ndim != 2 or grasp_array.shape[1] != 17:
        raise ValueError(f"grasp group array must have shape [N, 17], got {grasp_array.shape}")
    return grasp_array


def transform_grasp_group(grasp_group: GraspGroup, T: np.ndarray) -> GraspGroup:
    transform = as_transform_matrix(T)
    grasp_array = _as_grasp_group_array(grasp_group).copy()
    if grasp_array.size == 0:
        return GraspGroup(grasp_array.reshape(0, 17))

    frame_rotation = transform[:3, :3]
    frame_translation = transform[:3, 3]
    grasp_rotations = grasp_array[:, 4:13].reshape(-1, 3, 3)
    grasp_translations = grasp_array[:, 13:16]

    grasp_array[:, 4:13] = np.matmul(frame_rotation[None, :, :], grasp_rotations).reshape(-1, 9)
    grasp_array[:, 13:16] = grasp_translations @ frame_rotation.T + frame_translation[None, :]
    return GraspGroup(grasp_array)


def local_grasp_labels_to_grasp_group(local_grasp_labels: list[LocalGraspLabel] | tuple[LocalGraspLabel, ...]) -> GraspGroup:
    if not local_grasp_labels:
        return GraspGroup(np.zeros((0, 17), dtype=np.float32))
    grasp_array = np.stack([label.as_grasp_array() for label in local_grasp_labels], axis=0).astype(np.float32)
    return GraspGroup(grasp_array)


def grasp_group_to_local_grasp_labels(
    grasp_group: GraspGroup,
    T_cam_to_local: np.ndarray,
) -> list[LocalGraspLabel]:
    local_grasp_group = transform_grasp_group(grasp_group, T_cam_to_local)
    grasp_array = _as_grasp_group_array(local_grasp_group)
    return [
        LocalGraspLabel(
            score=float(grasp[0]),
            width=float(grasp[1]),
            height=float(grasp[2]),
            depth=float(grasp[3]),
            R_local=grasp[4:13].reshape(3, 3).copy(),
            t_local=grasp[13:16].copy(),
            object_id=int(round(float(grasp[16]))),
        )
        for grasp in grasp_array
    ]


def local_grasp_labels_to_camera_grasp_group(
    local_grasp_labels: list[LocalGraspLabel] | tuple[LocalGraspLabel, ...],
    T_local_to_cam: np.ndarray,
) -> GraspGroup:
    local_grasp_group = local_grasp_labels_to_grasp_group(local_grasp_labels)
    return transform_grasp_group(local_grasp_group, T_local_to_cam)


def load_scene_grasps(
    graspnet_root: str | Path,
    scene_id: str | int,
    ann_id: str | int,
    camera: str = "realsense",
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    root = resolve_path(graspnet_root)
    assert root is not None
    root_str = str(root)
    api = _get_graspnet_api(root_str, camera)
    scene_name = normalize_scene_id(scene_id)
    scene_index = int(scene_name.split("_", 1)[1])
    grasp_group = api.loadGrasp(
        sceneId=scene_index,
        annId=int(ann_id),
        format="6d",
        camera=camera,
        grasp_labels=_scene_grasp_labels(root_str, camera, scene_index),
        collision_labels=_scene_collision_labels(root_str, camera, scene_index),
        fric_coef_thresh=float(fric_coef_thresh),
    )
    return _with_dataset_object_ids(grasp_group)


def filter_grasps_by_object(
    gg: GraspGroup,
    object_id: int,
) -> GraspGroup:
    object_ids = np.round(np.asarray(gg.object_ids)).astype(np.int32)
    object_mask = object_ids == int(object_id)
    grasp_array = np.asarray(gg.grasp_group_array, dtype=np.float32)
    return GraspGroup(grasp_array[object_mask].copy())


def load_object_grasps(
    graspnet_root: str | Path,
    scene_id: str | int,
    ann_id: str | int,
    object_id: int,
    camera: str = "realsense",
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    grasp_group = load_scene_grasps(
        graspnet_root=graspnet_root,
        scene_id=scene_id,
        ann_id=ann_id,
        camera=camera,
        fric_coef_thresh=fric_coef_thresh,
    )
    return filter_grasps_by_object(grasp_group, object_id=object_id)


def localize_object_grasps(
    grasp_group: GraspGroup,
    object_crop: ObjectCrop,
) -> GraspGroup:
    return transform_grasp_group(grasp_group, object_crop.T_cam_to_local)


def load_object_local_grasp_labels(
    object_crop: ObjectCrop,
    graspnet_root: str | Path,
    *,
    fric_coef_thresh: float = 0.4,
) -> list[LocalGraspLabel]:
    grasp_group = load_object_grasps(
        graspnet_root=graspnet_root,
        scene_id=object_crop.scene_id,
        ann_id=object_crop.frame_id,
        object_id=object_crop.object_id,
        camera=object_crop.camera,
        fric_coef_thresh=fric_coef_thresh,
    )
    return grasp_group_to_local_grasp_labels(grasp_group, object_crop.T_cam_to_local)


def load_frame_grasp_labels(
    frame: RGBDFrame,
    graspnet_root: str | Path,
    *,
    fric_coef_thresh: float = 0.4,
) -> SceneGraspLabels:
    grasp_group = load_scene_grasps(
        graspnet_root=graspnet_root,
        scene_id=frame.scene_id,
        ann_id=frame.frame_id,
        camera=frame.camera,
        fric_coef_thresh=fric_coef_thresh,
    )
    return SceneGraspLabels(
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        camera=frame.camera,
        grasp_group=grasp_group,
    )


def load_object_grasps_for_frame(
    frame: RGBDFrame,
    object_id: int,
    graspnet_root: str | Path,
    *,
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    labels = load_frame_grasp_labels(
        frame=frame,
        graspnet_root=graspnet_root,
        fric_coef_thresh=fric_coef_thresh,
    )
    return filter_grasps_by_object(labels.grasp_group, object_id=object_id)


def load_object_local_grasps_for_frame(
    frame: RGBDFrame,
    object_id: int,
    graspnet_root: str | Path,
    *,
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    object_crop = crop_object_from_frame(frame, object_id=object_id)
    camera_grasp_group = load_object_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root=graspnet_root,
        fric_coef_thresh=fric_coef_thresh,
    )
    return localize_object_grasps(camera_grasp_group, object_crop)


def load_object_local_grasp_labels_for_frame(
    frame: RGBDFrame,
    object_id: int,
    graspnet_root: str | Path,
    *,
    fric_coef_thresh: float = 0.4,
) -> list[LocalGraspLabel]:
    local_grasp_group = load_object_local_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root=graspnet_root,
        fric_coef_thresh=fric_coef_thresh,
    )
    return grasp_group_to_local_grasp_labels(local_grasp_group, np.eye(4, dtype=np.float32))


def load_object_grasps_from_frame_id(
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str = "realsense",
    *,
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    return load_object_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root=dataset_root,
        fric_coef_thresh=fric_coef_thresh,
    )


def load_object_local_grasps_from_frame_id(
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str = "realsense",
    *,
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    return load_object_local_grasps_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root=dataset_root,
        fric_coef_thresh=fric_coef_thresh,
    )


def load_object_local_grasp_labels_from_frame_id(
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str = "realsense",
    *,
    fric_coef_thresh: float = 0.4,
) -> list[LocalGraspLabel]:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    return load_object_local_grasp_labels_for_frame(
        frame=frame,
        object_id=object_id,
        graspnet_root=dataset_root,
        fric_coef_thresh=fric_coef_thresh,
    )
