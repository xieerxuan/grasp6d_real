from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import subprocess
import sys
import torch
from graspnetAPI import GraspGroup
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from grasp6d_real.common.config import config_root, resolve_path
from grasp6d_real.common.pointcloud import PointCloudSamplingResult, clean_and_sample_points
from grasp6d_real.common.rotation import matrix_to_rotation_6d_np, rotation_6d_to_matrix_np
from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame, normalize_frame_id, normalize_scene_id
from grasp6d_real.graspnet.label_adapter import load_object_grasps_for_frame, localize_object_grasps
from grasp6d_real.graspnet.object_crop import crop_object_from_frame
from grasp6d_real.model.cvae import CVAESampler
from grasp6d_real.model.diffusion import DDPMNoiseSchedule, DiffusionGraspSampler, DiffusionLoss, GraspNormalizer
from grasp6d_real.model.evaluator import CVAEGraspEvaluator
from grasp6d_real.model.refiner import GradientGraspRefiner
from grasp6d_real.model.representation import DEFAULT_GRIPPER_HEIGHT, grasp_repr_to_grasp17d_np
from grasp6d_real.policy import CVAE6DGraspPolicy, Diffusion6DGraspPolicy, SixDoFGraspPolicyOutput
from grasp6d_real.visualization.debug_panels import (
    _ViewPanel,
    _estimate_axes_scale,
    _import_open3d,
    list_scene_to_frames,
)
from grasp6d_real.visualization.franka_gt_grasp_vis import create_franka_hand_mesh
from grasp6d_real.visualization.grasp_vis import grasp_group_to_open3d_geometries
from grasp6d_real.visualization.open3d_vis import make_open3d_point_cloud

DEFAULT_GRIPPER_DEPTH = 0.02
GRASPNET_ORACLE_MODES = {"graspnet_oracle", "oracle"}
RAW_SAMPLER_TOP_K = 10
RAW_SAMPLER_GRIPPER_LINE_WIDTH = 0.0015


def _can_create_open3d_window() -> tuple[bool, str]:
    probe = (
        "import open3d as o3d\n"
        "from open3d.visualization import gui\n"
        "gui.Application.instance.initialize()\n"
        "win = gui.Application.instance.create_window('probe', 64, 64)\n"
        "gui.Application.instance.post_to_main_thread(win, lambda: gui.Application.instance.quit())\n"
        "gui.Application.instance.run()\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        return False, f"failed to spawn Open3D probe: {exc}"

    if result.returncode == 0:
        return True, ""
    stderr = (result.stderr or "").strip()
    if result.returncode < 0:
        return False, f"Open3D GUI probe exited with signal {-result.returncode}. {stderr}".strip()
    return False, f"Open3D GUI probe exited with code {result.returncode}. {stderr}".strip()


def _load_train_config(config_name: str):
    with initialize_config_dir(version_base=None, config_dir=str(config_root())):
        return compose(config_name=config_name)


def _load_checkpoint_bundle(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    path = resolve_path(checkpoint_path)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    return torch.load(path, map_location=device)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(cfg, key, default)


def _cfg_section(cfg: Any, key: str, default: Any = None) -> Any:
    section = _cfg_get(cfg, key, default)
    return {} if section is None else section


def _instantiate_cvae_sampler_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
) -> CVAESampler:
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    cfg_dict = checkpoint.get("config")
    cfg = cfg_dict if isinstance(cfg_dict, dict) else _load_train_config("workspace/train_cvae_sampler_workspace")
    model_cfg = _cfg_section(cfg, "model")
    encoder = instantiate(_cfg_get(model_cfg, "encoder"))
    model = CVAESampler(
        encoder=encoder,
        latent_dim=int(_cfg_get(model_cfg, "latent_dim")),
        grasp_dim=int(_cfg_get(model_cfg, "grasp_dim")),
        posterior_hidden_dims=_cfg_get(model_cfg, "posterior_hidden_dims", [512, 256]),
        decoder_hidden_dims=_cfg_get(model_cfg, "decoder_hidden_dims", [512, 256]),
        width_min=float(_cfg_get(model_cfg, "width_min", REAL_GRIPPER_WIDTH_MIN)),
        width_max=float(_cfg_get(model_cfg, "width_max", REAL_GRIPPER_WIDTH_MAX)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _make_diffusion_normalizer(normalization_cfg: Any, *, dtype: torch.dtype = torch.float32) -> GraspNormalizer:
    translation_cfg = _cfg_section(normalization_cfg, "translation")
    rotation_cfg = _cfg_section(normalization_cfg, "rotation_6d")
    width_cfg = _cfg_section(normalization_cfg, "width")
    eps = float(_cfg_get(translation_cfg, "eps", _cfg_get(width_cfg, "eps", _cfg_get(normalization_cfg, "eps", 1.0e-6))))
    return GraspNormalizer(
        translation_mode=str(_cfg_get(translation_cfg, "mode", "dataset_std")),
        translation_scale=_cfg_get(translation_cfg, "scale", None),
        rotation_6d_mode=str(_cfg_get(rotation_cfg, "mode", "none")),
        width_mode=str(_cfg_get(width_cfg, "mode", "fixed_scale")),
        width_scale=_cfg_get(width_cfg, "scale", 0.08),
        eps=eps,
        dtype=dtype,
    )


def _instantiate_diffusion_sampler_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
) -> DiffusionGraspSampler:
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    cfg_dict = checkpoint.get("config")
    cfg = cfg_dict if isinstance(cfg_dict, dict) else _load_train_config("workspace/train_diffusion_sampler_workspace")
    model_cfg = _cfg_section(cfg, "model")
    algorithm_cfg = _cfg_section(cfg, "algorithm")
    diffusion_cfg = _cfg_section(algorithm_cfg, "diffusion")
    grasp_repr_cfg = _cfg_section(algorithm_cfg, "grasp_repr")
    normalization_cfg = _cfg_section(algorithm_cfg, "normalization")

    width_range = _cfg_get(grasp_repr_cfg, "width_range", [0.0, 0.08])
    gripper_depth = float(_cfg_get(grasp_repr_cfg, "gripper_depth", DEFAULT_GRIPPER_DEPTH))
    gripper_height = float(_cfg_get(grasp_repr_cfg, "gripper_height", DEFAULT_GRIPPER_HEIGHT))
    schedule = DDPMNoiseSchedule(
        num_train_timesteps=int(_cfg_get(diffusion_cfg, "num_train_timesteps", 1000)),
        beta_schedule=str(_cfg_get(diffusion_cfg, "beta_schedule", "cosine")),
    )
    normalizer = _make_diffusion_normalizer(normalization_cfg)
    criterion = DiffusionLoss(
        schedule=schedule,
        normalizer=normalizer,
        prediction_type=str(_cfg_get(diffusion_cfg, "prediction_type", "epsilon")),
        width_min=float(width_range[0]),
        width_max=float(width_range[1]),
        gripper_depth=gripper_depth,
        gripper_height=gripper_height,
    )
    model = DiffusionGraspSampler(
        encoder=instantiate(_cfg_get(model_cfg, "encoder")),
        schedule=schedule,
        normalizer=normalizer,
        criterion=criterion,
        grasp_dim=int(_cfg_get(model_cfg, "grasp_dim", 10)),
        time_embedding_dim=int(_cfg_get(model_cfg, "time_embedding_dim", 128)),
        grasp_embedding_dim=int(_cfg_get(model_cfg, "grasp_embedding_dim", 128)),
        denoiser_hidden_dims=_cfg_get(model_cfg, "denoiser_hidden_dims", [1024, 512, 512, 256]),
        dropout=float(_cfg_get(model_cfg, "dropout", 0.0)),
        width_min=float(width_range[0]),
        width_max=float(width_range[1]),
        gripper_depth=gripper_depth,
        gripper_height=gripper_height,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _instantiate_sampler_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    sampler_type: str,
    device: torch.device,
) -> CVAESampler | DiffusionGraspSampler:
    sampler_type_value = str(sampler_type).lower()
    if sampler_type_value == "cvae":
        return _instantiate_cvae_sampler_from_checkpoint(checkpoint_path, device=device)
    if sampler_type_value == "diffusion":
        return _instantiate_diffusion_sampler_from_checkpoint(checkpoint_path, device=device)
    raise ValueError(f"unsupported sampler_type={sampler_type!r}; expected 'cvae' or 'diffusion'")


def _default_diffusion_sampling_cfg(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    cfg = checkpoint.get("config")
    if cfg is None:
        cfg = _load_train_config("workspace/train_diffusion_sampler_workspace")
    algorithm_cfg = _cfg_section(cfg, "algorithm")
    sampler_cfg = _cfg_section(algorithm_cfg, "sampler")
    return {
        "sampling_method": str(_cfg_get(sampler_cfg, "sampling_method", "ddpm")),
        "num_inference_steps": _cfg_get(sampler_cfg, "num_inference_steps", None),
        "eta": float(_cfg_get(sampler_cfg, "eta", 0.0)),
    }


def _instantiate_evaluator_from_checkpoint(
    checkpoint_path: str | Path | None,
    *,
    device: torch.device,
) -> CVAEGraspEvaluator | None:
    if checkpoint_path is None:
        return None
    checkpoint = _load_checkpoint_bundle(checkpoint_path, device)
    cfg_dict = checkpoint.get("config")
    cfg = cfg_dict if isinstance(cfg_dict, dict) else _load_train_config("workspace/train_cvae_evaluator_workspace")
    model_cfg = _cfg_section(cfg, "model")
    encoder = instantiate(_cfg_get(model_cfg, "encoder"))
    model = CVAEGraspEvaluator(
        encoder=encoder,
        hidden_dims=_cfg_get(model_cfg, "hidden_dims", [256, 256, 128]),
        dropout=float(_cfg_get(model_cfg, "dropout", 0.1)),
        grasp_dim=int(_cfg_get(model_cfg, "grasp_dim", 10)),
        gripper_depth=float(_cfg_get(model_cfg, "gripper_depth", DEFAULT_GRIPPER_DEPTH)),
        gripper_height=float(_cfg_get(model_cfg, "gripper_height", DEFAULT_GRIPPER_HEIGHT)),
        gripper_num_points=int(_cfg_get(model_cfg, "gripper_num_points", 11)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _grasp_repr_local_to_camera(grasp_local: np.ndarray, T_local_to_cam: np.ndarray) -> np.ndarray:
    local = np.asarray(grasp_local, dtype=np.float32).reshape(-1, 10)
    transform = np.asarray(T_local_to_cam, dtype=np.float32).reshape(4, 4)
    frame_rotation = transform[:3, :3]
    frame_translation = transform[:3, 3]
    rotation_local = rotation_6d_to_matrix_np(local[:, 3:9])
    translation_camera = local[:, 0:3] @ frame_rotation.T + frame_translation[None, :]
    rotation_camera = np.matmul(frame_rotation[None, :, :], rotation_local)
    rot6d_camera = matrix_to_rotation_6d_np(rotation_camera)
    return np.concatenate([translation_camera, rot6d_camera, local[:, 9:10]], axis=-1).astype(np.float32, copy=False)


def _grasp_repr_to_grasp_group(
    grasp_repr: np.ndarray,
    *,
    score: float | np.ndarray,
    object_id: int,
    gripper_depth: float,
    gripper_height: float,
) -> GraspGroup:
    grasp_array = np.asarray(grasp_repr, dtype=np.float32).reshape(-1, 10)
    grasp_17d = grasp_repr_to_grasp17d_np(
        grasp_array[:, :9],
        width=grasp_array[:, 9],
        depth=float(gripper_depth),
        height=float(gripper_height),
        score=score,
        object_id=int(object_id),
    )
    return GraspGroup(grasp_17d.astype(np.float32, copy=False))


def _grasp_group_to_franka_geometries(
    grasp_group: GraspGroup,
    *,
    franka_urdf_path: str | Path = "assets/franka_hand_only/franka_hand.urdf",
) -> list[Any]:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
    if grasp_array.shape[0] == 0:
        return []
    return [create_franka_hand_mesh(grasp, urdf_path=franka_urdf_path) for grasp in grasp_array]


def _create_mesh_box(width: float, height: float, depth: float):
    o3d = _import_open3d()[0]
    box = o3d.geometry.TriangleMesh()
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [width, 0.0, 0.0],
            [0.0, 0.0, depth],
            [width, 0.0, depth],
            [0.0, height, 0.0],
            [width, height, 0.0],
            [0.0, height, depth],
            [width, height, depth],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ],
        dtype=np.int32,
    )
    box.vertices = o3d.utility.Vector3dVector(vertices)
    box.triangles = o3d.utility.Vector3iVector(triangles)
    return box


def _make_thin_gripper_mesh(grasp_row: np.ndarray, *, thickness: float):
    o3d = _import_open3d()[0]
    grasp = np.asarray(grasp_row, dtype=np.float32).reshape(17)
    score = float(grasp[0])
    width = float(grasp[1])
    depth = float(grasp[3])
    rotation = grasp[4:13].reshape(3, 3)
    center = grasp[13:16]
    color = np.asarray((float(np.clip(score, 0.0, 1.0)), 0.15, float(1.0 - np.clip(score, 0.0, 1.0))), dtype=np.float64)

    finger_width = max(float(thickness), 1.0e-4)
    height = finger_width
    tail_length = 0.04
    depth_base = 0.02

    left = _create_mesh_box(depth + depth_base + finger_width, finger_width, height)
    right = _create_mesh_box(depth + depth_base + finger_width, finger_width, height)
    bottom = _create_mesh_box(finger_width, width, height)
    tail = _create_mesh_box(tail_length, finger_width, height)

    left_points = np.asarray(left.vertices)
    right_points = np.asarray(right.vertices)
    bottom_points = np.asarray(bottom.vertices)
    tail_points = np.asarray(tail.vertices)

    left_points[:, 0] -= depth_base + finger_width
    left_points[:, 1] -= width / 2.0 + finger_width
    left_points[:, 2] -= height / 2.0

    right_points[:, 0] -= depth_base + finger_width
    right_points[:, 1] += width / 2.0
    right_points[:, 2] -= height / 2.0

    bottom_points[:, 0] -= finger_width + depth_base
    bottom_points[:, 1] -= width / 2.0
    bottom_points[:, 2] -= height / 2.0

    tail_points[:, 0] -= tail_length + finger_width + depth_base
    tail_points[:, 1] -= finger_width / 2.0
    tail_points[:, 2] -= height / 2.0

    vertices = np.concatenate([left_points, right_points, bottom_points, tail_points], axis=0)
    vertices = vertices @ rotation.T + center[None, :]
    triangles = np.concatenate(
        [
            np.asarray(left.triangles, dtype=np.int32),
            np.asarray(right.triangles, dtype=np.int32) + 8,
            np.asarray(bottom.triangles, dtype=np.int32) + 16,
            np.asarray(tail.triangles, dtype=np.int32) + 24,
        ],
        axis=0,
    )
    colors = np.tile(color.reshape(1, 3), (vertices.shape[0], 1))

    gripper = o3d.geometry.TriangleMesh()
    gripper.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    gripper.triangles = o3d.utility.Vector3iVector(triangles)
    gripper.vertex_colors = o3d.utility.Vector3dVector(colors)
    gripper.compute_vertex_normals()
    return gripper


def _grasp_group_to_thin_geometries(
    grasp_group: GraspGroup,
    *,
    gripper_line_width: float = RAW_SAMPLER_GRIPPER_LINE_WIDTH,
) -> list[Any]:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32).reshape(-1, 17)
    if grasp_array.shape[0] == 0:
        return []
    return [_make_thin_gripper_mesh(grasp_row, thickness=gripper_line_width) for grasp_row in grasp_array]


def _selection_stem(scene_id: str, frame_id: str, object_id: int, suffix: str) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}_{suffix}"


@dataclass(frozen=True)
class PredictionSelection:
    scene_id: str
    frame_id: str
    camera: str
    object_id: int


@dataclass
class PredictionVisualizationData:
    selection: PredictionSelection
    available_object_ids: list[int]
    rgb: np.ndarray
    scene_points: np.ndarray
    object_points_local_raw: np.ndarray
    object_points_local_sampled: np.ndarray
    object_points_camera_sampled: np.ndarray
    num_scene_points: int
    num_object_points_raw: int
    num_object_points_sampled: int
    scene_cloud_geometry: Any
    object_cloud_geometry: Any
    object_sampled_cloud_geometry: Any
    local_axes_geometry: Any
    raw_top_sampler_grasp_group_camera: GraspGroup
    raw_top_sampler_geometries_camera: list[Any]
    top_grasp_group_local: GraspGroup
    best_grasp_group_local: GraspGroup
    best_grasp_group_camera: GraspGroup
    top_grasp_geometries_local: list[Any]
    best_grasp_geometries_local: list[Any]
    best_grasp_geometries_camera: list[Any]
    best_franka_geometries_camera: list[Any]
    prediction: SixDoFGraspPolicyOutput
    sampling: PointCloudSamplingResult
    prediction_source: str
    selection_mode: str
    gripper_depth: float
    gripper_height: float


def prepare_prediction_visualization_data(
    *,
    dataset_root: str | Path,
    scene_id: str | int,
    frame_id: str | int,
    object_id: int,
    camera: str,
    sampler_checkpoint: str | Path,
    sampler_type: str = "cvae",
    evaluator_checkpoint: str | Path | None = None,
    device: str = "cpu",
    num_points: int = 1024,
    num_grasp_samples: int = 64,
    sampling_method: str | None = None,
    num_inference_steps: int | None = None,
    eta: float | None = None,
    top_k: int = 5,
    pre_refine_top_k: int = 30,
    final_top_k: int | None = None,
    use_gradient_refine: bool = False,
    outlier_method: str = "statistical",
    outlier_nb_neighbors: int = 20,
    outlier_std_ratio: float = 2.0,
    refiner_num_steps: int = 10,
    refiner_step_size: float = 0.005,
    refiner_translation_radius: float = 0.2,
    refiner_width_range: tuple[float, float] | list[float] = (REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX),
    selection_mode: str | None = None,
    oracle_fric_coef_thresh: float = 0.4,
    oracle_distance_weight: float = 20.0,
    oracle_score_weight: float = 1.0,
    use_graspnet_attribute_completion: bool = False,
    nms_enabled: bool = True,
    nms_translation_thresh: float = 0.03,
    nms_rotation_thresh: float = 0.5235987756,
    translation_filter_enabled: bool = True,
    translation_filter_margin: float = 0.08,
    collision_enabled: bool = True,
    collision_empty_thresh: int = 0,
    collision_finger_width: float = 0.004,
    collision_depth_base: float = 0.02,
    collision_workspace_margin: float = 0.08,
    collision_batch_size: int = 256,
    collision_post_refine_check: bool = True,
    pre_collision_filter: dict[str, object] | None = None,
    final_collision_filter: dict[str, object] | None = None,
    franka_urdf_path: str | Path = "assets/franka_hand_only/franka_hand.urdf",
) -> PredictionVisualizationData:
    frame = load_rgbd_frame(dataset_root=dataset_root, scene_id=scene_id, frame_id=frame_id, camera=camera)
    if int(object_id) not in frame.object_ids:
        raise ValueError(
            f"object_id {int(object_id)} not present in frame {frame.scene_id}/{frame.frame_id}; available={frame.object_ids}"
        )

    scene_points_organized, valid_mask = depth_to_cloud(
        depth=frame.depth,
        camK=frame.camK,
        depth_scale=frame.factor_depth,
        organized=True,
    )
    scene_points = np.asarray(scene_points_organized[valid_mask], dtype=np.float32)
    object_crop = crop_object_from_frame(
        frame=frame,
        object_id=int(object_id),
        points=scene_points_organized,
        valid_mask=valid_mask,
    )
    sampling = clean_and_sample_points(
        object_crop.points_local,
        num_points=int(num_points),
        colors=object_crop.colors,
        outlier_method=str(outlier_method),
        outlier_nb_neighbors=int(outlier_nb_neighbors),
        outlier_std_ratio=float(outlier_std_ratio),
        repeat_if_less=True,
    )
    sampled_points_local = np.asarray(sampling.points, dtype=np.float32)
    sampled_points_camera = object_crop.points_cam[np.asarray(sampling.kept_indices, dtype=np.int64)]

    selection_mode_value = str(
        selection_mode if selection_mode is not None else ("evaluator" if evaluator_checkpoint is not None else "uniform")
    )

    oracle_grasps_17d_local = None
    candidate_grasps_17d_camera = None
    if selection_mode_value.lower() in GRASPNET_ORACLE_MODES or bool(use_graspnet_attribute_completion):
        camera_gt_grasps = load_object_grasps_for_frame(
            frame=frame,
            object_id=int(object_id),
            graspnet_root=dataset_root,
            fric_coef_thresh=float(oracle_fric_coef_thresh),
        )
        local_gt_grasps = localize_object_grasps(camera_gt_grasps, object_crop)
        oracle_grasps_17d_local = np.asarray(local_gt_grasps.grasp_group_array, dtype=np.float32)
        candidate_grasps_17d_camera = np.asarray(camera_gt_grasps.grasp_group_array, dtype=np.float32)

    torch_device = torch.device(str(device))
    sampler_type_value = str(sampler_type).lower()
    sampler = _instantiate_sampler_from_checkpoint(sampler_checkpoint, sampler_type=sampler_type_value, device=torch_device)
    needs_evaluator = bool(use_gradient_refine) or selection_mode_value.lower() == "evaluator"
    evaluator = _instantiate_evaluator_from_checkpoint(evaluator_checkpoint if needs_evaluator else None, device=torch_device)
    refiner = None
    if bool(use_gradient_refine):
        if evaluator is None:
            raise ValueError("prediction.use_gradient_refine=true requires prediction.evaluator_checkpoint")
        refiner = GradientGraspRefiner(
            evaluator,
            num_steps=int(refiner_num_steps),
            step_size=float(refiner_step_size),
            translation_radius=float(refiner_translation_radius),
            width_range=refiner_width_range,
        )
    gripper_depth = float(
        getattr(
            evaluator,
            "gripper_depth",
            getattr(getattr(sampler, "criterion", None), "gripper_depth", DEFAULT_GRIPPER_DEPTH),
        )
    )
    gripper_height = float(
        getattr(
            evaluator,
            "gripper_height",
            getattr(getattr(sampler, "criterion", None), "gripper_height", DEFAULT_GRIPPER_HEIGHT),
        )
    )
    sampler_policy_cfg = {"num_grasps_per_object": int(num_grasp_samples)}
    if sampler_type_value == "diffusion":
        diffusion_sampling_cfg = _default_diffusion_sampling_cfg(sampler_checkpoint, torch_device)
        sampler_policy_cfg.update(
            {
                "sampling_method": str(
                    sampling_method if sampling_method is not None else diffusion_sampling_cfg["sampling_method"]
                ),
                "eta": float(eta if eta is not None else diffusion_sampling_cfg["eta"]),
            }
        )
        resolved_inference_steps = (
            num_inference_steps if num_inference_steps is not None else diffusion_sampling_cfg["num_inference_steps"]
        )
        if resolved_inference_steps is not None:
            sampler_policy_cfg["num_inference_steps"] = int(resolved_inference_steps)
    policy_cls = Diffusion6DGraspPolicy if sampler_type_value == "diffusion" else CVAE6DGraspPolicy
    policy = policy_cls(
        sampler=sampler,
        evaluator=evaluator,
        refiner=refiner,
        cfg={
            "sampler": sampler_policy_cfg,
            "inference": {
                "top_k": int(top_k),
                "pre_refine_top_k": int(pre_refine_top_k),
                "final_top_k": int(top_k if final_top_k is None else final_top_k),
                "selection_mode": selection_mode_value,
                "oracle": {
                    "distance_weight": float(oracle_distance_weight),
                    "score_weight": float(oracle_score_weight),
                },
                "nms": {
                    "enabled": bool(nms_enabled),
                    "translation_thresh": float(nms_translation_thresh),
                    "rotation_thresh": float(nms_rotation_thresh),
                },
                "translation_filter": {
                    "enabled": bool(translation_filter_enabled),
                    "margin": float(translation_filter_margin),
                },
                "collision": {
                    "enabled": bool(collision_enabled),
                    "empty_thresh": int(collision_empty_thresh),
                    "finger_width": float(collision_finger_width),
                    "depth_base": float(collision_depth_base),
                    "workspace_margin": float(collision_workspace_margin),
                    "batch_size": int(collision_batch_size),
                    "post_refine_check": bool(collision_post_refine_check),
                    "pre_filter": {} if pre_collision_filter is None else dict(pre_collision_filter),
                    "final_filter": {} if final_collision_filter is None else dict(final_collision_filter),
                },
            },
            "refiner": {"enabled": bool(use_gradient_refine), "width_range": list(refiner_width_range)},
            "model": {
                "gripper_depth": gripper_depth,
                "gripper_height": gripper_height,
            },
        },
    )
    points_tensor = torch.from_numpy(sampled_points_local).to(device=torch_device, dtype=torch.float32)
    prediction = policy.predict_object_grasps_full(
        points_local=points_tensor,
        T_local_to_cam=object_crop.T_local_to_cam,
        object_id=int(object_id),
        candidate_grasps_17d=candidate_grasps_17d_camera,
        oracle_grasps_17d_local=oracle_grasps_17d_local,
        collision_points=scene_points,
    )

    raw_sampler_scores = np.asarray(prediction.sampled_scores, dtype=np.float32).reshape(-1)
    raw_sampler_grasps_local = np.asarray(prediction.sampled_grasps_local, dtype=np.float32).reshape(-1, 10)
    raw_top_limit = min(RAW_SAMPLER_TOP_K, int(raw_sampler_grasps_local.shape[0]))
    if raw_top_limit > 0:
        raw_top_order = np.argsort(raw_sampler_scores)[::-1][:raw_top_limit]
        raw_top_sampler_grasps_local = raw_sampler_grasps_local[raw_top_order]
        raw_top_sampler_scores = raw_sampler_scores[raw_top_order]
    else:
        raw_top_sampler_grasps_local = np.zeros((0, 10), dtype=np.float32)
        raw_top_sampler_scores = np.zeros((0,), dtype=np.float32)
    raw_top_sampler_grasps_camera = _grasp_repr_local_to_camera(
        raw_top_sampler_grasps_local,
        object_crop.T_local_to_cam,
    )
    raw_top_sampler_grasp_group_camera = _grasp_repr_to_grasp_group(
        raw_top_sampler_grasps_camera,
        score=raw_top_sampler_scores,
        object_id=int(object_id),
        gripper_depth=policy.gripper_depth,
        gripper_height=policy.gripper_height,
    )

    top_limit = min(int(top_k), int(prediction.grasps_local.shape[0]))
    top_grasps_local = prediction.grasps_local[:top_limit]
    top_scores = prediction.scores[:top_limit]
    top_grasp_group_local = _grasp_repr_to_grasp_group(
        top_grasps_local,
        score=top_scores,
        object_id=int(object_id),
        gripper_depth=policy.gripper_depth,
        gripper_height=policy.gripper_height,
    )

    best_local = prediction.grasps_local[:1]
    best_scores = prediction.scores[:1]
    best_camera = (
        _grasp_repr_local_to_camera(best_local, object_crop.T_local_to_cam)
        if best_local.shape[0] > 0
        else np.zeros((0, 10), dtype=np.float32)
    )
    best_grasp_group_local = _grasp_repr_to_grasp_group(
        best_local,
        score=best_scores,
        object_id=int(object_id),
        gripper_depth=policy.gripper_depth,
        gripper_height=policy.gripper_height,
    )
    best_grasp_group_camera = _grasp_repr_to_grasp_group(
        best_camera,
        score=best_scores,
        object_id=int(object_id),
        gripper_depth=policy.gripper_depth,
        gripper_height=policy.gripper_height,
    )

    object_points_local_raw = np.asarray(object_crop.points_local, dtype=np.float32)
    axes_scale = _estimate_axes_scale(object_points_local_raw)

    return PredictionVisualizationData(
        selection=PredictionSelection(
            scene_id=frame.scene_id,
            frame_id=frame.frame_id,
            camera=frame.camera,
            object_id=int(object_id),
        ),
        available_object_ids=list(frame.object_ids),
        rgb=np.asarray(frame.rgb, dtype=np.uint8),
        scene_points=scene_points,
        object_points_local_raw=object_points_local_raw,
        object_points_local_sampled=sampled_points_local,
        object_points_camera_sampled=np.asarray(sampled_points_camera, dtype=np.float32),
        num_scene_points=int(valid_mask.sum()),
        num_object_points_raw=int(object_crop.num_points),
        num_object_points_sampled=int(sampled_points_local.shape[0]),
        scene_cloud_geometry=make_open3d_point_cloud(points=scene_points_organized, rgb=frame.rgb, valid_mask=valid_mask),
        object_cloud_geometry=make_open3d_point_cloud(points=object_crop.points_local, rgb=object_crop.colors),
        object_sampled_cloud_geometry=make_open3d_point_cloud(points=sampled_points_local, rgb=sampling.colors),
        local_axes_geometry=_import_open3d()[0].geometry.TriangleMesh.create_coordinate_frame(size=float(axes_scale), origin=[0.0, 0.0, 0.0]),
        raw_top_sampler_grasp_group_camera=raw_top_sampler_grasp_group_camera,
        raw_top_sampler_geometries_camera=_grasp_group_to_thin_geometries(raw_top_sampler_grasp_group_camera),
        top_grasp_group_local=top_grasp_group_local,
        best_grasp_group_local=best_grasp_group_local,
        best_grasp_group_camera=best_grasp_group_camera,
        top_grasp_geometries_local=grasp_group_to_open3d_geometries(top_grasp_group_local),
        best_grasp_geometries_local=grasp_group_to_open3d_geometries(best_grasp_group_local),
        best_grasp_geometries_camera=grasp_group_to_open3d_geometries(best_grasp_group_camera),
        best_franka_geometries_camera=_grasp_group_to_franka_geometries(
            best_grasp_group_camera,
            franka_urdf_path=franka_urdf_path,
        ),
        prediction=prediction,
        sampling=sampling,
        prediction_source="refined" if bool(use_gradient_refine) else "sampler",
        selection_mode=selection_mode_value,
        gripper_depth=float(policy.gripper_depth),
        gripper_height=float(policy.gripper_height),
    )


class PredictionPanelVisualizer:
    def __init__(
        self,
        *,
        dataset_root: str | Path,
        camera: str,
        scene_id: str | int,
        frame_id: str | int,
        object_id: int | None,
        output_dir: str | Path,
        sampler_checkpoint: str | Path,
        sampler_type: str = "cvae",
        evaluator_checkpoint: str | Path | None = None,
        device: str = "cpu",
        point_size: float = 2.0,
        num_points: int = 1024,
        num_grasp_samples: int = 64,
        sampling_method: str | None = None,
        num_inference_steps: int | None = None,
        eta: float | None = None,
        top_k: int = 5,
        pre_refine_top_k: int = 30,
        final_top_k: int | None = None,
        use_gradient_refine: bool = False,
        outlier_method: str = "statistical",
        outlier_nb_neighbors: int = 20,
        outlier_std_ratio: float = 2.0,
        refiner_num_steps: int = 10,
        refiner_step_size: float = 0.005,
        refiner_translation_radius: float = 0.2,
        refiner_width_range: tuple[float, float] | list[float] = (REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX),
        selection_mode: str | None = None,
        oracle_fric_coef_thresh: float = 0.4,
        oracle_distance_weight: float = 20.0,
        oracle_score_weight: float = 1.0,
        use_graspnet_attribute_completion: bool = False,
        nms_enabled: bool = True,
        nms_translation_thresh: float = 0.03,
        nms_rotation_thresh: float = 0.5235987756,
        translation_filter_enabled: bool = True,
        translation_filter_margin: float = 0.08,
        collision_enabled: bool = True,
        collision_empty_thresh: int = 0,
        collision_finger_width: float = 0.004,
        collision_depth_base: float = 0.02,
        collision_workspace_margin: float = 0.08,
        collision_batch_size: int = 256,
        collision_post_refine_check: bool = True,
        pre_collision_filter: dict[str, object] | None = None,
        final_collision_filter: dict[str, object] | None = None,
        franka_urdf_path: str | Path = "assets/franka_hand_only/franka_hand.urdf",
        scene_width: int = 1680,
        scene_height: int = 980,
        open_window: bool = False,
    ) -> None:
        _, gui, rendering = _import_open3d()
        self._gui = gui
        self._rendering = rendering
        self.dataset_root = str(resolve_path(dataset_root))
        self.camera = str(camera)
        self.output_dir = resolve_path(output_dir)
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sampler_checkpoint = str(resolve_path(sampler_checkpoint))
        self.sampler_type = str(sampler_type).lower()
        resolved_evaluator_checkpoint = resolve_path(evaluator_checkpoint)
        self.evaluator_checkpoint = None if resolved_evaluator_checkpoint is None else str(resolved_evaluator_checkpoint)
        self.device = str(device)
        self.point_size = float(point_size)
        self.num_points = int(num_points)
        self.num_grasp_samples = int(num_grasp_samples)
        self.sampling_method = sampling_method
        self.num_inference_steps = None if num_inference_steps is None else int(num_inference_steps)
        self.eta = eta
        self.top_k = int(top_k)
        self.pre_refine_top_k = int(pre_refine_top_k)
        self.final_top_k = None if final_top_k is None else int(final_top_k)
        self.use_gradient_refine = bool(use_gradient_refine)
        self.outlier_method = str(outlier_method)
        self.outlier_nb_neighbors = int(outlier_nb_neighbors)
        self.outlier_std_ratio = float(outlier_std_ratio)
        self.refiner_num_steps = int(refiner_num_steps)
        self.refiner_step_size = float(refiner_step_size)
        self.refiner_translation_radius = float(refiner_translation_radius)
        self.refiner_width_range = tuple(float(v) for v in refiner_width_range)
        self.selection_mode = selection_mode
        self.oracle_fric_coef_thresh = float(oracle_fric_coef_thresh)
        self.oracle_distance_weight = float(oracle_distance_weight)
        self.oracle_score_weight = float(oracle_score_weight)
        self.use_graspnet_attribute_completion = bool(use_graspnet_attribute_completion)
        self.nms_enabled = bool(nms_enabled)
        self.nms_translation_thresh = float(nms_translation_thresh)
        self.nms_rotation_thresh = float(nms_rotation_thresh)
        self.translation_filter_enabled = bool(translation_filter_enabled)
        self.translation_filter_margin = float(translation_filter_margin)
        self.collision_enabled = bool(collision_enabled)
        self.collision_empty_thresh = int(collision_empty_thresh)
        self.collision_finger_width = float(collision_finger_width)
        self.collision_depth_base = float(collision_depth_base)
        self.collision_workspace_margin = float(collision_workspace_margin)
        self.collision_batch_size = int(collision_batch_size)
        self.collision_post_refine_check = bool(collision_post_refine_check)
        self.pre_collision_filter = {} if pre_collision_filter is None else dict(pre_collision_filter)
        self.final_collision_filter = {} if final_collision_filter is None else dict(final_collision_filter)
        self.franka_urdf_path = str(resolve_path(franka_urdf_path))
        self.open_window = bool(open_window)
        self.scene_to_frames = list_scene_to_frames(self.dataset_root, self.camera)
        if not self.scene_to_frames:
            raise FileNotFoundError(f"no frames found for camera={self.camera} under dataset_root={self.dataset_root}")

        requested_scene_id = normalize_scene_id(scene_id)
        if requested_scene_id not in self.scene_to_frames:
            requested_scene_id = next(iter(self.scene_to_frames))
        requested_frame_id = normalize_frame_id(frame_id)
        if requested_frame_id not in self.scene_to_frames[requested_scene_id]:
            requested_frame_id = self.scene_to_frames[requested_scene_id][0]

        self._suspend_callbacks = False
        self.current_data: PredictionVisualizationData | None = None
        self.current_message = ""

        if not self.open_window:
            raise RuntimeError(
                "vis_prediction currently requires open_window=true to launch the interactive Open3D GUI. "
                "This machine crashes inside Open3D window creation, so the window is disabled by default."
            )
        ok, reason = _can_create_open3d_window()
        if not ok:
            raise RuntimeError(
                "Open3D GUI window creation is not available in the current environment. "
                f"{reason}"
            )

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window("Grasp6D Prediction Visualizer", int(scene_width), int(scene_height))
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)

        self._scene_material = self._make_point_material(point_size=self.point_size)
        self._object_material = self._make_point_material(point_size=max(self.point_size + 0.5, 2.5))
        self._mesh_material = self._make_mesh_material()

        self._build_ui()
        self._populate_scene_selector(requested_scene_id)
        self._populate_frame_selector(requested_scene_id, requested_frame_id)
        initial_object_id = self._resolve_initial_object_id(requested_scene_id, requested_frame_id, object_id)
        self._load_current_selection(requested_scene_id, requested_frame_id, initial_object_id)

    def _make_point_material(self, *, point_size: float):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = float(point_size)
        material.base_color = [1.0, 1.0, 1.0, 1.0]
        return material

    def _make_mesh_material(self):
        material = self._rendering.MaterialRecord()
        material.shader = "defaultLit"
        return material

    def _build_ui(self) -> None:
        gui = self._gui
        em = self.window.theme.font_size

        self.controls = gui.Vert(6, gui.Margins(int(0.5 * em), int(0.4 * em), int(0.5 * em), int(0.4 * em)))
        row = gui.Horiz(6)
        row.add_child(gui.Label("Scene"))
        self.scene_combo = gui.Combobox()
        self.scene_combo.set_on_selection_changed(self._on_scene_changed)
        row.add_child(self.scene_combo)
        row.add_child(gui.Label("Frame"))
        self.frame_combo = gui.Combobox()
        self.frame_combo.set_on_selection_changed(self._on_frame_changed)
        row.add_child(self.frame_combo)
        row.add_child(gui.Label("Object"))
        self.object_combo = gui.Combobox()
        self.object_combo.set_on_selection_changed(self._on_object_changed)
        row.add_child(self.object_combo)
        self.reload_button = gui.Button("Reload")
        self.reload_button.set_on_clicked(self._on_reload_clicked)
        row.add_child(self.reload_button)
        row.add_stretch()
        self.controls.add_child(row)

        self.info_label = gui.Label("")
        self.controls.add_child(self.info_label)
        self.window.add_child(self.controls)

        self.scene_panel = _ViewPanel(self.window, "Scene Cloud + Raw Sampler Top-10", is_3d=True)
        self.topk_panel = _ViewPanel(self.window, "Local Cloud + Top-K", is_3d=True)
        self.best_local_panel = _ViewPanel(self.window, "Local Cloud + Best", is_3d=True)
        self.best_scene_panel = _ViewPanel(self.window, "Scene Cloud + Best", is_3d=True)

        for panel in (self.scene_panel, self.topk_panel, self.best_local_panel, self.best_scene_panel):
            self.window.add_child(panel.header)
            self.window.add_child(panel.content)

        self.scene_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.scene_panel, "prediction_raw_sampler_top10_scene"))
        self.topk_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.topk_panel, "prediction_topk"))
        self.best_local_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.best_local_panel, "prediction_best_local"))
        self.best_scene_panel.capture_button.set_on_clicked(lambda: self._capture_3d_panel(self.best_scene_panel, "prediction_best_scene"))

    def _on_layout(self, ctx) -> None:
        gui = self._gui
        rect = self.window.content_rect
        em = ctx.theme.font_size
        controls_height = int(np.ceil(4.6 * em))
        self.controls.frame = gui.Rect(rect.x, rect.y, rect.width, min(controls_height, rect.height))

        content_top = self.controls.frame.get_bottom()
        content_height = max(0, rect.get_bottom() - content_top)
        gap = int(0.35 * em)
        left_width = max(0, (rect.width - gap) // 2)
        top_height = max(0, (content_height - gap) // 2)

        top_left = gui.Rect(rect.x, content_top, left_width, top_height)
        top_right = gui.Rect(rect.x + left_width + gap, content_top, rect.get_right() - (rect.x + left_width + gap), top_height)
        bottom_left = gui.Rect(rect.x, content_top + top_height + gap, left_width, rect.get_bottom() - (content_top + top_height + gap))
        bottom_right = gui.Rect(
            rect.x + left_width + gap,
            content_top + top_height + gap,
            rect.get_right() - (rect.x + left_width + gap),
            rect.get_bottom() - (content_top + top_height + gap),
        )

        self.scene_panel.set_frame(top_left)
        self.topk_panel.set_frame(top_right)
        self.best_local_panel.set_frame(bottom_left)
        self.best_scene_panel.set_frame(bottom_right)

    def _on_close(self) -> bool:
        self._gui.Application.instance.quit()
        return True

    def _populate_scene_selector(self, selected_scene_id: str) -> None:
        self._suspend_callbacks = True
        try:
            self.scene_combo.clear_items()
            for scene_name in self.scene_to_frames.keys():
                self.scene_combo.add_item(scene_name)
            self.scene_combo.selected_text = selected_scene_id
        finally:
            self._suspend_callbacks = False

    def _populate_frame_selector(self, scene_id: str, selected_frame_id: str) -> None:
        self._suspend_callbacks = True
        try:
            self.frame_combo.clear_items()
            for frame_name in self.scene_to_frames[scene_id]:
                self.frame_combo.add_item(frame_name)
            self.frame_combo.selected_text = selected_frame_id
        finally:
            self._suspend_callbacks = False

    def _populate_object_selector(self, object_ids: list[int], selected_object_id: int) -> None:
        self._suspend_callbacks = True
        try:
            self.object_combo.clear_items()
            for current_object_id in object_ids:
                self.object_combo.add_item(str(int(current_object_id)))
            self.object_combo.selected_text = str(int(selected_object_id))
        finally:
            self._suspend_callbacks = False

    def _resolve_initial_object_id(self, scene_id: str, frame_id: str, requested_object_id: int | None) -> int:
        frame = load_rgbd_frame(self.dataset_root, scene_id, frame_id, self.camera)
        if requested_object_id is not None and int(requested_object_id) in frame.object_ids:
            return int(requested_object_id)
        return int(frame.object_ids[0])

    def _set_info(self, text: str) -> None:
        self.current_message = text
        self.info_label.text = text

    def _get_selected_scene_id(self) -> str:
        return normalize_scene_id(self.scene_combo.selected_text)

    def _get_selected_frame_id(self) -> str:
        return normalize_frame_id(self.frame_combo.selected_text)

    def _get_selected_object_id(self) -> int:
        return int(self.object_combo.selected_text)

    def _load_current_selection(self, scene_id: str, frame_id: str, object_id: int) -> None:
        data = prepare_prediction_visualization_data(
            dataset_root=self.dataset_root,
            scene_id=scene_id,
            frame_id=frame_id,
            object_id=object_id,
            camera=self.camera,
            sampler_checkpoint=self.sampler_checkpoint,
            sampler_type=self.sampler_type,
            evaluator_checkpoint=self.evaluator_checkpoint,
            device=self.device,
            num_points=self.num_points,
            num_grasp_samples=self.num_grasp_samples,
            sampling_method=self.sampling_method,
            num_inference_steps=self.num_inference_steps,
            eta=self.eta,
            top_k=self.top_k,
            pre_refine_top_k=self.pre_refine_top_k,
            final_top_k=self.final_top_k,
            use_gradient_refine=self.use_gradient_refine,
            outlier_method=self.outlier_method,
            outlier_nb_neighbors=self.outlier_nb_neighbors,
            outlier_std_ratio=self.outlier_std_ratio,
            refiner_num_steps=self.refiner_num_steps,
            refiner_step_size=self.refiner_step_size,
            refiner_translation_radius=self.refiner_translation_radius,
            refiner_width_range=self.refiner_width_range,
            selection_mode=self.selection_mode,
            oracle_fric_coef_thresh=self.oracle_fric_coef_thresh,
            oracle_distance_weight=self.oracle_distance_weight,
            oracle_score_weight=self.oracle_score_weight,
            use_graspnet_attribute_completion=self.use_graspnet_attribute_completion,
            nms_enabled=self.nms_enabled,
            nms_translation_thresh=self.nms_translation_thresh,
            nms_rotation_thresh=self.nms_rotation_thresh,
            translation_filter_enabled=self.translation_filter_enabled,
            translation_filter_margin=self.translation_filter_margin,
            collision_enabled=self.collision_enabled,
            collision_empty_thresh=self.collision_empty_thresh,
            collision_finger_width=self.collision_finger_width,
            collision_depth_base=self.collision_depth_base,
            collision_workspace_margin=self.collision_workspace_margin,
            collision_batch_size=self.collision_batch_size,
            collision_post_refine_check=self.collision_post_refine_check,
            pre_collision_filter=self.pre_collision_filter,
            final_collision_filter=self.final_collision_filter,
            franka_urdf_path=self.franka_urdf_path,
        )
        self.current_data = data
        self._populate_object_selector(data.available_object_ids, data.selection.object_id)
        self._update_panels(data)
        best_score = "n/a" if data.prediction.scores.shape[0] == 0 else f"{float(data.prediction.scores[0]):.4f}"
        self._set_info(
            f"{data.selection.scene_id}/{data.selection.frame_id}  object={data.selection.object_id}  "
            f"scene_pts={data.num_scene_points}  raw_crop={data.num_object_points_raw}  sampled={data.num_object_points_sampled}  "
            f"grasp_samples={data.prediction.sampled_grasps_local.shape[0]}  "
            f"pre_collision={data.prediction.num_pre_collision_free}  "
            f"pre_refine={data.prediction.pre_refine_grasps_local.shape[0]}  "
            f"final_collision={data.prediction.num_final_collision_free}  "
            f"final={data.prediction.grasps_local.shape[0]}  "
            f"source={data.prediction_source}  selection={data.selection_mode}  best_score={best_score}"
        )

    def _on_scene_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks:
            return
        scene_id = normalize_scene_id(value)
        frame_id = self.scene_to_frames[scene_id][0]
        self._populate_frame_selector(scene_id, frame_id)
        self._load_current_selection(scene_id, frame_id, self._resolve_initial_object_id(scene_id, frame_id, None))

    def _on_frame_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks:
            return
        scene_id = self._get_selected_scene_id()
        frame_id = normalize_frame_id(value)
        self._load_current_selection(scene_id, frame_id, self._resolve_initial_object_id(scene_id, frame_id, None))

    def _on_object_changed(self, value: str, index: int) -> None:
        if self._suspend_callbacks or self.current_data is None:
            return
        self._load_current_selection(self._get_selected_scene_id(), self._get_selected_frame_id(), int(value))

    def _on_reload_clicked(self) -> None:
        self._load_current_selection(self._get_selected_scene_id(), self._get_selected_frame_id(), self._get_selected_object_id())

    def _update_panels(self, data: PredictionVisualizationData) -> None:
        self.scene_panel.clear_scene()
        self.scene_panel.add_geometry("scene_cloud", data.scene_cloud_geometry, self._scene_material)
        scene_points = [data.scene_points]
        for idx, geometry in enumerate(data.raw_top_sampler_geometries_camera):
            self.scene_panel.add_geometry(f"raw_sampler_grasp_{idx:03d}", geometry, self._mesh_material)
            scene_points.append(np.asarray(geometry.vertices, dtype=np.float32))
        self.scene_panel.setup_camera(np.concatenate(scene_points, axis=0))
        self.scene_panel.set_show_axes(False)
        self.scene_panel.set_title(
            f"Scene Cloud + Raw Sampler Top-10  shown={len(data.raw_top_sampler_geometries_camera)}"
        )

        self.topk_panel.clear_scene()
        self.topk_panel.add_geometry("topk_object_cloud", data.object_sampled_cloud_geometry, self._object_material)
        self.topk_panel.add_geometry("topk_axes", data.local_axes_geometry, self._mesh_material)
        topk_points = [data.object_points_local_sampled]
        for idx, geometry in enumerate(data.top_grasp_geometries_local):
            self.topk_panel.add_geometry(f"topk_grasp_{idx:03d}", geometry, self._mesh_material)
            topk_points.append(np.asarray(geometry.vertices, dtype=np.float32))
        self.topk_panel.setup_camera(np.concatenate(topk_points, axis=0), center=np.zeros(3, dtype=np.float32))
        self.topk_panel.set_show_axes(False)
        self.topk_panel.set_title(
            f"Local Cloud + Policy Top-K  shown={len(data.top_grasp_geometries_local)}"
        )

        self.best_local_panel.clear_scene()
        self.best_local_panel.add_geometry("best_local_cloud", data.object_sampled_cloud_geometry, self._object_material)
        self.best_local_panel.add_geometry("best_local_axes", data.local_axes_geometry, self._mesh_material)
        best_local_points = [data.object_points_local_sampled]
        for idx, geometry in enumerate(data.best_grasp_geometries_local):
            self.best_local_panel.add_geometry(f"best_local_grasp_{idx:03d}", geometry, self._mesh_material)
            best_local_points.append(np.asarray(geometry.vertices, dtype=np.float32))
        self.best_local_panel.setup_camera(np.concatenate(best_local_points, axis=0), center=np.zeros(3, dtype=np.float32))
        self.best_local_panel.set_show_axes(False)
        best_score = "n/a" if data.prediction.scores.shape[0] == 0 else f"{float(data.prediction.scores[0]):.4f}"
        self.best_local_panel.set_title(f"Local Cloud + Best {data.prediction_source}  score={best_score}")

        self.best_scene_panel.clear_scene()
        self.best_scene_panel.add_geometry("best_scene_cloud", data.scene_cloud_geometry, self._scene_material)
        best_scene_points = [data.scene_points]
        for idx, geometry in enumerate(data.best_franka_geometries_camera):
            self.best_scene_panel.add_geometry(f"best_scene_franka_grasp_{idx:03d}", geometry, self._mesh_material)
            best_scene_points.append(np.asarray(geometry.vertices, dtype=np.float32))
        self.best_scene_panel.setup_camera(np.concatenate(best_scene_points, axis=0))
        self.best_scene_panel.set_show_axes(False)
        self.best_scene_panel.set_title(f"Scene Cloud + Franka Best {data.prediction_source}  object={data.selection.object_id}")

    def _capture_3d_panel(self, panel: _ViewPanel, suffix: str) -> None:
        if self.current_data is None:
            return
        sel = self.current_data.selection
        output_path = self.output_dir / f"{_selection_stem(sel.scene_id, sel.frame_id, sel.object_id, suffix)}.png"
        panel.capture(output_path, self._on_capture_done)

    def _on_capture_done(self, saved_path: str) -> None:
        self._set_info(f"{self.current_message}  |  saved {Path(saved_path).name}")

    def run(self) -> None:
        self._gui.Application.instance.run()


__all__ = [
    "PredictionPanelVisualizer",
    "PredictionVisualizationData",
    "prepare_prediction_visualization_data",
]
