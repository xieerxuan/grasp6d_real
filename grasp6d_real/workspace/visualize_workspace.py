from __future__ import annotations

from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.visualization.debug_panels import MultiPanelGraspVisualizer
from grasp6d_real.visualization.open3d_vis import save_and_show_scene_cloud, save_rgb_depth_artifacts
from grasp6d_real.visualization.processed_sample_vis import inspect_processed_sample
from grasp6d_real.workspace.base_workspace import BaseWorkspace


class VisualizeWorkspace(BaseWorkspace):
    mode = "visualize"

    def _run(self) -> dict:
        if self.name == "vis_depth_cloud":
            return self._run_vis_depth_cloud()
        if self.name in {"vis_object_crop", "vis_gt_grasp", "vis_debug_panels"}:
            return self._run_vis_debug_panels()
        if self.name == "vis_processed_sample":
            return self._run_vis_processed_sample()

        self.logger.info("visualization workspace skeleton ready for name=%s", self.name)
        return self.summary()

    def _run_vis_depth_cloud(self) -> dict:
        frame = load_rgbd_frame(
            dataset_root=self.cfg.dataset_root,
            scene_id=self.cfg.scene_id,
            frame_id=self.cfg.frame_id,
            camera=self.cfg.camera,
        )
        points, valid_mask = depth_to_cloud(
            depth=frame.depth,
            camK=frame.camK,
            depth_scale=frame.factor_depth,
            organized=True,
        )

        artifacts: dict[str, str | int | bool] = {}
        if bool(self.cfg.get("show_rgb", True)) or bool(self.cfg.get("show_depth", True)):
            artifacts.update(
                save_rgb_depth_artifacts(
                    output_dir=self.output_dir,
                    scene_id=frame.scene_id,
                    frame_id=frame.frame_id,
                    rgb=frame.rgb,
                    depth=frame.depth,
                    valid_mask=valid_mask,
                    depth_scale=frame.factor_depth,
                    show_rgb=bool(self.cfg.get("show_rgb", True)),
                    show_depth=bool(self.cfg.get("show_depth", True)),
                )
            )

        if bool(self.cfg.get("show_cloud", True)):
            artifacts.update(
                save_and_show_scene_cloud(
                    output_dir=self.output_dir,
                    scene_id=frame.scene_id,
                    frame_id=frame.frame_id,
                    points=points,
                    rgb=frame.rgb,
                    valid_mask=valid_mask,
                    open_window=bool(self.cfg.get("open_window", True)),
                    point_size=float(self.cfg.get("point_size", 2.0)),
                )
            )

        valid_depth = frame.depth[valid_mask].astype("float32") / float(frame.factor_depth)
        self.logger.info(
            "loaded %s/%s valid_points=%d depth_range_m=(%.4f, %.4f)",
            frame.scene_id,
            frame.frame_id,
            int(valid_mask.sum()),
            float(valid_depth.min()) if valid_depth.size else 0.0,
            float(valid_depth.max()) if valid_depth.size else 0.0,
        )

        summary = self.summary()
        summary.update(
            {
                "scene_id": frame.scene_id,
                "frame_id": frame.frame_id,
                "camera": frame.camera,
                "image_shape": list(frame.depth.shape),
                "point_cloud_shape": list(points.shape),
                "valid_point_count": int(valid_mask.sum()),
                "artifacts": artifacts,
            }
        )
        return summary

    def _run_vis_debug_panels(self) -> dict:
        visualizer = MultiPanelGraspVisualizer(
            dataset_root=self.cfg.dataset_root,
            camera=self.cfg.camera,
            scene_id=self.cfg.scene_id,
            frame_id=self.cfg.frame_id,
            object_id=self.cfg.get("object_id"),
            output_dir=self.output_dir,
            fric_coef_thresh=float(self.cfg.get("fric_coef_thresh", 0.4)),
            point_size=float(self.cfg.get("point_size", 2.0)),
            max_grasps_to_show=int(self.cfg.get("max_grasps_to_show", 10)),
            scene_width=int(self.cfg.get("window_width", 1680)),
            scene_height=int(self.cfg.get("window_height", 980)),
        )
        visualizer.run()

        summary = self.summary()
        summary.update(
            {
                "scene_id": str(self.cfg.scene_id),
                "frame_id": str(self.cfg.frame_id),
                "camera": str(self.cfg.camera),
                "object_id": int(self.cfg.get("object_id", 0)),
                "output_dir": str(self.output_dir),
            }
        )
        return summary

    def _run_vis_processed_sample(self) -> dict:
        result = inspect_processed_sample(
            self.cfg.processed_root,
            output_dir=self.output_dir,
            sample_id=self.cfg.get("sample_id"),
            sample_index=self.cfg.get("sample_index"),
            scene_id=self.cfg.get("scene_id"),
            frame_id=self.cfg.get("frame_id"),
            object_id=self.cfg.get("object_id"),
            open_window=bool(self.cfg.get("open_window", True)),
            point_size=float(self.cfg.get("point_size", 2.0)),
            max_grasps_to_show=(
                None if self.cfg.get("max_grasps_to_show") is None else int(self.cfg.get("max_grasps_to_show"))
            ),
        )

        summary = self.summary()
        summary.update(
            {
                "processed_root": str(self.cfg.processed_root),
                "sample_id": str(result["record"]["sample_id"]),
                "scene_id": str(result["record"]["scene_id"]),
                "frame_id": str(result["record"]["frame_id"]),
                "object_id": int(result["record"]["object_id"]),
                "artifacts": result["artifacts"],
                "report_path": str(result["report_path"]),
            }
        )
        return summary
