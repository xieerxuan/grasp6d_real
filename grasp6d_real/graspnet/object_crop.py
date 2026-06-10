from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import RGBDFrame, load_rgbd_frame


@dataclass
class ObjectCrop:
    scene_id: str
    frame_id: str
    camera: str
    object_id: int
    points_cam: np.ndarray
    colors: np.ndarray | None
    center_cam: np.ndarray
    radius: float
    T_local_to_cam: np.ndarray
    T_cam_to_local: np.ndarray
    points_local: np.ndarray

    @property
    def ann_id(self) -> int:
        return int(self.frame_id)

    @property
    def num_points(self) -> int:
        return int(self.points_cam.shape[0])


def _ensure_label_shape(label: np.ndarray) -> np.ndarray:
    label_array = np.asarray(label)
    if label_array.ndim != 2:
        raise ValueError(f"label must have shape [H, W], got {label_array.shape}")
    return label_array


def _ensure_valid_mask_shape(valid_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if valid_mask is None:
        return None
    valid_mask_array = np.asarray(valid_mask, dtype=bool)
    if valid_mask_array.shape != shape:
        raise ValueError(f"valid_mask must have shape {shape}, got {valid_mask_array.shape}")
    return valid_mask_array


def _ensure_organized_points(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    expected_shape = shape + (3,)
    if points_array.shape != expected_shape:
        raise ValueError(f"points must have shape {expected_shape}, got {points_array.shape}")
    return points_array


def _ensure_rgb_shape(rgb: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if rgb is None:
        return None
    rgb_array = np.asarray(rgb)
    expected_shape = shape + (3,)
    if rgb_array.shape != expected_shape:
        raise ValueError(f"rgb must have shape {expected_shape}, got {rgb_array.shape}")
    return rgb_array


def make_object_mask(
    label: np.ndarray,
    object_id: int,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    label_array = _ensure_label_shape(label)
    valid_mask_array = _ensure_valid_mask_shape(valid_mask, label_array.shape)
    object_mask = label_array == int(object_id)
    if valid_mask_array is not None:
        object_mask &= valid_mask_array
    return object_mask


def make_local_frame(center_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(center_cam, dtype=np.float32).reshape(3)
    T_local_to_cam = np.eye(4, dtype=np.float32)
    T_cam_to_local = np.eye(4, dtype=np.float32)
    T_local_to_cam[:3, 3] = center
    T_cam_to_local[:3, 3] = -center
    return T_local_to_cam, T_cam_to_local


def build_object_crop(
    scene_id: str,
    frame_id: str,
    camera: str,
    object_id: int,
    points_cam: np.ndarray,
    colors: np.ndarray | None = None,
) -> ObjectCrop:
    points_cam_array = np.asarray(points_cam, dtype=np.float32)
    if points_cam_array.ndim != 2 or points_cam_array.shape[1] != 3:
        raise ValueError(f"points_cam must have shape [N, 3], got {points_cam_array.shape}")
    if points_cam_array.shape[0] == 0:
        raise ValueError("points_cam must contain at least one point")

    colors_array = None
    if colors is not None:
        colors_array = np.asarray(colors)
        if colors_array.shape != (points_cam_array.shape[0], 3):
            raise ValueError(
                f"colors must have shape {(points_cam_array.shape[0], 3)}, got {colors_array.shape}"
            )

    center_cam = points_cam_array.mean(axis=0, dtype=np.float64).astype(np.float32)
    points_local = (points_cam_array - center_cam[None, :]).astype(np.float32)
    radius = float(np.linalg.norm(points_local, axis=1).max(initial=0.0))
    T_local_to_cam, T_cam_to_local = make_local_frame(center_cam)

    return ObjectCrop(
        scene_id=str(scene_id),
        frame_id=str(frame_id),
        camera=str(camera),
        object_id=int(object_id),
        points_cam=points_cam_array,
        colors=colors_array,
        center_cam=center_cam,
        radius=radius,
        T_local_to_cam=T_local_to_cam,
        T_cam_to_local=T_cam_to_local,
        points_local=points_local,
    )


def crop_object_from_arrays(
    *,
    scene_id: str,
    frame_id: str,
    camera: str,
    object_id: int,
    points: np.ndarray,
    label: np.ndarray,
    rgb: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> ObjectCrop:
    label_array = _ensure_label_shape(label)
    points_array = _ensure_organized_points(points, label_array.shape)
    rgb_array = _ensure_rgb_shape(rgb, label_array.shape)
    valid_mask_array = _ensure_valid_mask_shape(valid_mask, label_array.shape)

    object_mask = make_object_mask(label_array, object_id=object_id, valid_mask=valid_mask_array)
    if not np.any(label_array == int(object_id)):
        raise ValueError(f"object_id {object_id} not present in label for {scene_id}/{frame_id}")
    if not np.any(object_mask):
        raise ValueError(
            f"object_id {object_id} is present in label but has no valid depth points for {scene_id}/{frame_id}"
        )

    return build_object_crop(
        scene_id=scene_id,
        frame_id=frame_id,
        camera=camera,
        object_id=object_id,
        points_cam=points_array[object_mask],
        colors=rgb_array[object_mask] if rgb_array is not None else None,
    )


def crop_object_from_frame(
    frame: RGBDFrame,
    object_id: int,
    *,
    points: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> ObjectCrop:
    if points is None:
        points_array, valid_mask_array = depth_to_cloud(
            depth=frame.depth,
            camK=frame.camK,
            depth_scale=frame.factor_depth,
            organized=True,
        )
    else:
        points_array = _ensure_organized_points(points, frame.depth.shape)
        valid_mask_array = _ensure_valid_mask_shape(valid_mask, frame.depth.shape)
        if valid_mask_array is None:
            valid_mask_array = frame.depth > 0

    return crop_object_from_arrays(
        scene_id=frame.scene_id,
        frame_id=frame.frame_id,
        camera=frame.camera,
        object_id=object_id,
        points=points_array,
        label=frame.label,
        rgb=frame.rgb,
        valid_mask=valid_mask_array,
    )


def crop_objects_from_frame(
    frame: RGBDFrame,
    object_ids: Iterable[int] | None = None,
    *,
    points: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> list[ObjectCrop]:
    requested_object_ids = list(frame.object_ids if object_ids is None else object_ids)
    if points is None:
        points_array, valid_mask_array = depth_to_cloud(
            depth=frame.depth,
            camK=frame.camK,
            depth_scale=frame.factor_depth,
            organized=True,
        )
    else:
        points_array = _ensure_organized_points(points, frame.depth.shape)
        valid_mask_array = _ensure_valid_mask_shape(valid_mask, frame.depth.shape)
        if valid_mask_array is None:
            valid_mask_array = frame.depth > 0

    return [
        crop_object_from_arrays(
            scene_id=frame.scene_id,
            frame_id=frame.frame_id,
            camera=frame.camera,
            object_id=object_id,
            points=points_array,
            label=frame.label,
            rgb=frame.rgb,
            valid_mask=valid_mask_array,
        )
        for object_id in requested_object_ids
    ]


def load_object_crop(
    dataset_root: str,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str,
) -> ObjectCrop:
    frame = load_rgbd_frame(
        dataset_root=dataset_root,
        scene_id=scene_id,
        frame_id=frame_id,
        camera=camera,
    )
    return crop_object_from_frame(frame, object_id=object_id)


def load_object_crops(
    dataset_root: str,
    scene_id: str | int,
    frame_id: str | int,
    camera: str,
    object_ids: Iterable[int] | None = None,
) -> list[ObjectCrop]:
    frame = load_rgbd_frame(
        dataset_root=dataset_root,
        scene_id=scene_id,
        frame_id=frame_id,
        camera=camera,
    )
    return crop_objects_from_frame(frame, object_ids=object_ids)
