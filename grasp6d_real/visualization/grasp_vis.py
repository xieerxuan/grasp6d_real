from __future__ import annotations

import numpy as np
from graspnetAPI import GraspGroup
from graspnetAPI.grasp import Grasp


def score_to_rgb(score: float) -> tuple[float, float, float]:
    value = float(np.clip(score, 0.0, 1.0))
    return (value, 0.15, 1.0 - value)


def select_top_grasps(grasp_group: GraspGroup, max_grasps: int | None = None) -> GraspGroup:
    grasp_array = np.asarray(grasp_group.grasp_group_array, dtype=np.float32)
    if grasp_array.size == 0:
        return GraspGroup(np.zeros((0, 17), dtype=np.float32))

    selected = GraspGroup(grasp_array.copy())
    selected.sort_by_score()
    if max_grasps is not None:
        limit = max(0, int(max_grasps))
        selected = GraspGroup(np.asarray(selected.grasp_group_array[:limit], dtype=np.float32).copy())
    return selected


def grasp_group_to_open3d_geometries(
    grasp_group: GraspGroup,
    *,
    max_grasps: int | None = None,
) -> list:
    selected = select_top_grasps(grasp_group, max_grasps=max_grasps)
    grasp_array = np.asarray(selected.grasp_group_array, dtype=np.float32)
    if grasp_array.size == 0:
        return []

    geometries = []
    for grasp_row in grasp_array:
        grasp = Grasp(grasp_row)
        geometry = grasp.to_open3d_geometry(color=score_to_rgb(grasp.score))
        if hasattr(geometry, "compute_vertex_normals"):
            geometry.compute_vertex_normals()
        geometries.append(geometry)
    return geometries
