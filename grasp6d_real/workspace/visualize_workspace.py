from __future__ import annotations

from grasp6d_real.graspnet.constants import REAL_GRIPPER_WIDTH_MAX, REAL_GRIPPER_WIDTH_MIN
from grasp6d_real.graspnet.depth_to_cloud import depth_to_cloud
from grasp6d_real.graspnet.io import load_rgbd_frame
from grasp6d_real.visualization.debug_panels import MultiPanelGraspVisualizer
from grasp6d_real.visualization.evaluator_combined_vis import inspect_evaluator_combined_sample
from grasp6d_real.visualization.franka_gt_grasp_vis import inspect_franka_gt_grasp
from grasp6d_real.visualization.open3d_vis import save_and_show_scene_cloud, save_rgb_depth_artifacts
from grasp6d_real.visualization.prediction_panels import PredictionPanelVisualizer, prepare_prediction_visualization_data
from grasp6d_real.visualization.processed_sample_vis import inspect_processed_sample
from grasp6d_real.visualization.raw_sampler_grasp_vis import inspect_sampler_sampled_grasps
from grasp6d_real.workspace.base_workspace import BaseWorkspace
import json


class VisualizeWorkspace(BaseWorkspace):
    mode = "visualize"

    def _run(self) -> dict:
        if self.name == "vis_depth_cloud":
            return self._run_vis_depth_cloud()
        if self.name in {"vis_object_crop", "vis_gt_grasp", "vis_debug_panels"}:
            return self._run_vis_debug_panels()
        if self.name == "vis_processed_sample":
            return self._run_vis_processed_sample()
        if self.name == "vis_raw_sampler_grasp":
            return self._run_vis_raw_sampler_grasp()
        if self.name == "vis_evaluator_combined":
            return self._run_vis_evaluator_combined()
        if self.name == "vis_franka_gt_grasp":
            return self._run_vis_franka_gt_grasp()
        if self.name == "vis_prediction":
            return self._run_vis_prediction()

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

    def _run_vis_evaluator_combined(self) -> dict:
        result = inspect_evaluator_combined_sample(
            processed_root=self.cfg.processed_root,
            output_dir=self.output_dir,
            split=str(self.cfg.get("split", "train")),
            camera=self.cfg.get("camera"),
            sample_index=int(self.cfg.get("sample_index", 0)),
            seed=int(self.cfg.get("seed", self.cfg.workspace.get("seed", 0))),
            max_samples=self.cfg.get("max_samples"),
            negative_ratio=float(self.cfg.get("negative_ratio", 0.0)),
            hard_negative_ratio=float(self.cfg.get("hard_negative_ratio", 0.5)),
            translation_noise_scale=float(self.cfg.get("translation_noise_scale", 0.015)),
            rotation_noise_scale=float(self.cfg.get("rotation_noise_scale", 0.35)),
            min_negative_translation=float(self.cfg.get("min_negative_translation", 0.01)),
            gripper_depth=float(self.cfg.get("gripper_depth", 0.02)),
            gripper_height=float(self.cfg.get("gripper_height", 0.02)),
            gripper_num_points=int(self.cfg.get("gripper_num_points", 128)),
            show_fork_gripper=bool(self.cfg.get("show_fork_gripper", True)),
            gripper_line_width=float(self.cfg.get("gripper_line_width", 0.002)),
            open_window=bool(self.cfg.get("open_window", True)),
            save_screenshot=bool(self.cfg.get("save_screenshot", True)),
            point_size=float(self.cfg.get("point_size", 3.0)),
            window_width=int(self.cfg.get("window_width", 1280)),
            window_height=int(self.cfg.get("window_height", 900)),
        )

        selection = result["report"]["selection"]
        geometry = result["report"]["geometry"]
        evaluator_sample = result["report"]["evaluator_sample"]
        summary = self.summary()
        summary.update(
            {
                "processed_root": str(self.cfg.processed_root),
                "sample_id": str(selection["sample_id"]),
                "scene_id": str(selection["scene_id"]),
                "frame_id": str(selection["frame_id"]),
                "object_id": int(selection["object_id"]),
                "label": float(evaluator_sample["label"]),
                "negative_kind": str(evaluator_sample["negative_kind"]),
                "object_point_count": int(geometry["object_point_count"]),
                "gripper_point_count": int(geometry["gripper_point_count"]),
                "combined_point_count": int(geometry["combined_point_count"]),
                "artifacts": result["artifacts"],
                "report_path": str(result["report_path"]),
            }
        )
        return summary

    def _run_vis_franka_gt_grasp(self) -> dict:
        result = inspect_franka_gt_grasp(
            dataset_root=self.cfg.dataset_root,
            output_dir=self.output_dir,
            scene_id=self.cfg.scene_id,
            frame_id=self.cfg.frame_id,
            object_id=int(self.cfg.get("object_id")),
            camera=self.cfg.camera,
            fric_coef_thresh=float(self.cfg.get("fric_coef_thresh", 0.4)),
            width_min=self.cfg.get("width_min"),
            width_max=self.cfg.get("width_max"),
            grasp_index=int(self.cfg.get("grasp_index", 0)),
            sort_by_score=bool(self.cfg.get("sort_by_score", True)),
            franka_urdf_path=str(self.cfg.get("franka_urdf_path", "assets/franka_hand_only/franka_hand.urdf")),
            open_window=bool(self.cfg.get("open_window", True)),
            save_screenshot=bool(self.cfg.get("save_screenshot", True)),
            save_matplotlib=bool(self.cfg.get("save_matplotlib", True)),
            point_size=float(self.cfg.get("point_size", 2.0)),
            window_width=int(self.cfg.get("window_width", 1280)),
            window_height=int(self.cfg.get("window_height", 900)),
        )

        selection = result["report"]["selection"]
        gt_grasp = result["report"]["gt_grasp"]
        summary = self.summary()
        summary.update(
            {
                "dataset_root": str(self.cfg.dataset_root),
                "scene_id": str(selection["scene_id"]),
                "frame_id": str(selection["frame_id"]),
                "camera": str(selection["camera"]),
                "object_id": int(selection["object_id"]),
                "num_gt_grasps": int(gt_grasp["num_total"]),
                "num_width_filtered_grasps": int(gt_grasp["num_width_filtered"]),
                "selected_width": float(gt_grasp["selected_width"]),
                "selected_score": float(gt_grasp["selected_score"]),
                "artifacts": result["artifacts"],
                "report_path": str(result["report_path"]),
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
            gripper_line_width=float(self.cfg.get("gripper_line_width", 0.002)),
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

    def _run_vis_raw_sampler_grasp(self) -> dict:
        sampler_cfg = self.cfg.get("sampler", {})
        result = inspect_sampler_sampled_grasps(
            dataset_root=self.cfg.dataset_root,
            output_dir=self.output_dir,
            scene_id=self.cfg.scene_id,
            frame_id=self.cfg.frame_id,
            object_id=int(self.cfg.get("object_id")),
            sampler_checkpoint=sampler_cfg.get("checkpoint", self.cfg.get("sampler_checkpoint")),
            sampler_type=str(sampler_cfg.get("type", self.cfg.get("sampler_type", "cvae"))),
            device=str(self.cfg.workspace.get("device", "cpu")),
            camera=self.cfg.camera,
            num_points=int(sampler_cfg.get("num_points", self.cfg.get("num_points", 1024))),
            num_grasp_samples=int(sampler_cfg.get("num_grasp_samples", self.cfg.get("num_grasp_samples", 20))),
            sampling_method=sampler_cfg.get("sampling_method", self.cfg.get("sampling_method")),
            num_inference_steps=sampler_cfg.get("num_inference_steps", self.cfg.get("num_inference_steps")),
            eta=sampler_cfg.get("eta", self.cfg.get("eta")),
            outlier_method=str(sampler_cfg.get("outlier_method", self.cfg.get("outlier_method", "statistical"))),
            outlier_nb_neighbors=int(
                sampler_cfg.get("outlier_nb_neighbors", self.cfg.get("outlier_nb_neighbors", 20))
            ),
            outlier_std_ratio=float(sampler_cfg.get("outlier_std_ratio", self.cfg.get("outlier_std_ratio", 2.0))),
            open_window=bool(self.cfg.get("open_window", True)),
            point_size=float(self.cfg.get("point_size", 2.0)),
            gripper_line_width=float(self.cfg.get("gripper_line_width", 0.002)),
        )

        selection = result["report"]["selection"]
        object_cloud = result["report"]["object_cloud"]
        sampler_grasps = result["report"]["sampler_grasps"]
        summary = self.summary()
        summary.update(
            {
                "dataset_root": str(self.cfg.dataset_root),
                "scene_id": str(selection["scene_id"]),
                "frame_id": str(selection["frame_id"]),
                "camera": str(selection["camera"]),
                "object_id": int(selection["object_id"]),
                "raw_object_points": int(object_cloud["num_points"]),
                "downsampled": bool(object_cloud["downsampled"]),
                "num_sampler_grasps": int(sampler_grasps["num_total"]),
                "num_grasps_shown": int(sampler_grasps["num_shown"]),
                "sampler_type": str(sampler_grasps["sampler_type"]),
                "sampler_checkpoint": str(sampler_grasps["sampler_checkpoint"]),
                "artifacts": result["artifacts"],
                "report_path": str(result["report_path"]),
            }
        )
        return summary

    def _run_vis_prediction(self) -> dict:
        prediction_cfg = self.cfg.prediction
        nms_cfg = prediction_cfg.get("nms", {})
        translation_filter_cfg = prediction_cfg.get("translation_filter", {})
        collision_cfg = prediction_cfg.get("collision", {})
        pre_collision_filter_cfg = collision_cfg.get("pre_filter", {})
        final_collision_filter_cfg = collision_cfg.get("final_filter", {})
        open_window = bool(self.cfg.get("open_window", False))
        if not open_window:
            data = prepare_prediction_visualization_data(
                dataset_root=self.cfg.dataset_root,
                scene_id=self.cfg.scene_id,
                frame_id=self.cfg.frame_id,
                object_id=int(self.cfg.get("object_id")),
                camera=self.cfg.camera,
                sampler_checkpoint=prediction_cfg.sampler_checkpoint,
                sampler_type=str(prediction_cfg.get("sampler_type", "cvae")),
                evaluator_checkpoint=prediction_cfg.get("evaluator_checkpoint"),
                device=str(self.cfg.workspace.get("device", "cpu")),
                num_points=int(prediction_cfg.get("num_points", 1024)),
                num_grasp_samples=int(prediction_cfg.get("num_grasp_samples", 64)),
                sampling_method=prediction_cfg.get("sampling_method"),
                num_inference_steps=prediction_cfg.get("num_inference_steps"),
                eta=prediction_cfg.get("eta"),
                top_k=int(prediction_cfg.get("top_k", 5)),
                pre_refine_top_k=int(prediction_cfg.get("pre_refine_top_k", 30)),
                final_top_k=int(prediction_cfg.get("final_top_k", prediction_cfg.get("top_k", 5))),
                use_gradient_refine=bool(prediction_cfg.get("use_gradient_refine", False)),
                outlier_method=str(prediction_cfg.get("outlier_method", "statistical")),
                outlier_nb_neighbors=int(prediction_cfg.get("outlier_nb_neighbors", 20)),
                outlier_std_ratio=float(prediction_cfg.get("outlier_std_ratio", 2.0)),
                refiner_num_steps=int(prediction_cfg.get("refiner_num_steps", 10)),
                refiner_step_size=float(prediction_cfg.get("refiner_step_size", 0.005)),
                refiner_translation_radius=float(prediction_cfg.get("refiner_translation_radius", 0.2)),
                refiner_width_range=list(
                    prediction_cfg.get("refiner_width_range", [REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX])
                ),
                selection_mode=prediction_cfg.get("selection_mode"),
                oracle_fric_coef_thresh=float(prediction_cfg.get("oracle_fric_coef_thresh", 0.4)),
                oracle_distance_weight=float(prediction_cfg.get("oracle_distance_weight", 20.0)),
                oracle_score_weight=float(prediction_cfg.get("oracle_score_weight", 1.0)),
                use_graspnet_attribute_completion=bool(
                    prediction_cfg.get("use_graspnet_attribute_completion", False)
                ),
                nms_enabled=bool(nms_cfg.get("enabled", True)),
                nms_translation_thresh=float(nms_cfg.get("translation_thresh", 0.03)),
                nms_rotation_thresh=float(nms_cfg.get("rotation_thresh", 0.5235987756)),
                translation_filter_enabled=bool(translation_filter_cfg.get("enabled", True)),
                translation_filter_margin=float(translation_filter_cfg.get("margin", 0.08)),
                collision_enabled=bool(collision_cfg.get("enabled", True)),
                collision_empty_thresh=int(collision_cfg.get("empty_thresh", 0)),
                collision_finger_width=float(collision_cfg.get("finger_width", 0.004)),
                collision_depth_base=float(collision_cfg.get("depth_base", 0.02)),
                collision_workspace_margin=float(collision_cfg.get("workspace_margin", 0.08)),
                collision_batch_size=int(collision_cfg.get("batch_size", 256)),
                collision_post_refine_check=bool(collision_cfg.get("post_refine_check", True)),
                pre_collision_filter=dict(pre_collision_filter_cfg),
                final_collision_filter=dict(final_collision_filter_cfg),
                franka_urdf_path=str(prediction_cfg.get("franka_urdf_path", "assets/franka_hand_only/franka_hand.urdf")),
            )
            report = {
                "selection": {
                    "scene_id": data.selection.scene_id,
                    "frame_id": data.selection.frame_id,
                    "camera": data.selection.camera,
                    "object_id": int(data.selection.object_id),
                },
                "prediction_mode": data.prediction_source,
                "sampler_type": str(prediction_cfg.get("sampler_type", "cvae")),
                "selection_mode": data.selection_mode,
                "sampler_checkpoint": str(prediction_cfg.sampler_checkpoint),
                "evaluator_checkpoint": (
                    None if prediction_cfg.get("evaluator_checkpoint") is None else str(prediction_cfg.evaluator_checkpoint)
                ),
                "num_scene_points": int(data.num_scene_points),
                "num_object_points_raw": int(data.num_object_points_raw),
                "num_object_points_sampled": int(data.num_object_points_sampled),
                "num_sampled_grasps": int(data.prediction.sampled_grasps_local.shape[0]),
                "num_collision_free_grasps": int(data.prediction.num_collision_free),
                "num_pre_collision_free_grasps": int(data.prediction.num_pre_collision_free),
                "num_pre_refine_candidate_grasps": int(data.prediction.pre_refine_grasps_local.shape[0]),
                "num_final_collision_free_grasps": int(data.prediction.num_final_collision_free),
                "num_final_grasps": int(data.prediction.grasps_local.shape[0]),
                "best_scores": [float(x) for x in data.prediction.scores[: min(5, len(data.prediction.scores))]],
                "best_grasp_local": data.prediction.grasps_local[0].astype(float).tolist()
                if len(data.prediction.grasps_local) > 0
                else None,
                "policy_grasps_local": data.prediction.grasps_local.astype(float).tolist(),
                "policy_scores": data.prediction.scores.astype(float).tolist(),
            }
            report_path = self.output_dir / (
                f"{data.selection.scene_id}_{data.selection.frame_id}_object_{int(data.selection.object_id):03d}_prediction_report.json"
            )
            report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

            summary = self.summary()
            summary.update(
                {
                    "scene_id": data.selection.scene_id,
                    "frame_id": data.selection.frame_id,
                    "camera": data.selection.camera,
                    "object_id": int(data.selection.object_id),
                    "prediction_mode": data.prediction_source,
                    "sampler_type": str(prediction_cfg.get("sampler_type", "cvae")),
                    "selection_mode": data.selection_mode,
                    "sampler_checkpoint": str(prediction_cfg.sampler_checkpoint),
                    "evaluator_checkpoint": (
                        None if prediction_cfg.get("evaluator_checkpoint") is None else str(prediction_cfg.evaluator_checkpoint)
                    ),
                    "open_window": False,
                    "report_path": str(report_path),
                }
            )
            return summary

        visualizer = PredictionPanelVisualizer(
            dataset_root=self.cfg.dataset_root,
            camera=self.cfg.camera,
            scene_id=self.cfg.scene_id,
            frame_id=self.cfg.frame_id,
            object_id=self.cfg.get("object_id"),
            output_dir=self.output_dir,
            sampler_checkpoint=prediction_cfg.sampler_checkpoint,
            sampler_type=str(prediction_cfg.get("sampler_type", "cvae")),
            evaluator_checkpoint=prediction_cfg.get("evaluator_checkpoint"),
            device=str(self.cfg.workspace.get("device", "cpu")),
            point_size=float(self.cfg.get("point_size", 2.0)),
            num_points=int(prediction_cfg.get("num_points", 1024)),
            num_grasp_samples=int(prediction_cfg.get("num_grasp_samples", 64)),
            sampling_method=prediction_cfg.get("sampling_method"),
            num_inference_steps=prediction_cfg.get("num_inference_steps"),
            eta=prediction_cfg.get("eta"),
            top_k=int(prediction_cfg.get("top_k", 5)),
            pre_refine_top_k=int(prediction_cfg.get("pre_refine_top_k", 30)),
            final_top_k=int(prediction_cfg.get("final_top_k", prediction_cfg.get("top_k", 5))),
            use_gradient_refine=bool(prediction_cfg.get("use_gradient_refine", False)),
            outlier_method=str(prediction_cfg.get("outlier_method", "statistical")),
            outlier_nb_neighbors=int(prediction_cfg.get("outlier_nb_neighbors", 20)),
            outlier_std_ratio=float(prediction_cfg.get("outlier_std_ratio", 2.0)),
            refiner_num_steps=int(prediction_cfg.get("refiner_num_steps", 10)),
            refiner_step_size=float(prediction_cfg.get("refiner_step_size", 0.005)),
            refiner_translation_radius=float(prediction_cfg.get("refiner_translation_radius", 0.2)),
            refiner_width_range=list(
                prediction_cfg.get("refiner_width_range", [REAL_GRIPPER_WIDTH_MIN, REAL_GRIPPER_WIDTH_MAX])
            ),
            selection_mode=prediction_cfg.get("selection_mode"),
            oracle_fric_coef_thresh=float(prediction_cfg.get("oracle_fric_coef_thresh", 0.4)),
            oracle_distance_weight=float(prediction_cfg.get("oracle_distance_weight", 20.0)),
            oracle_score_weight=float(prediction_cfg.get("oracle_score_weight", 1.0)),
            use_graspnet_attribute_completion=bool(prediction_cfg.get("use_graspnet_attribute_completion", False)),
            nms_enabled=bool(nms_cfg.get("enabled", True)),
            nms_translation_thresh=float(nms_cfg.get("translation_thresh", 0.03)),
            nms_rotation_thresh=float(nms_cfg.get("rotation_thresh", 0.5235987756)),
            translation_filter_enabled=bool(translation_filter_cfg.get("enabled", True)),
            translation_filter_margin=float(translation_filter_cfg.get("margin", 0.08)),
            collision_enabled=bool(collision_cfg.get("enabled", True)),
            collision_empty_thresh=int(collision_cfg.get("empty_thresh", 0)),
            collision_finger_width=float(collision_cfg.get("finger_width", 0.004)),
            collision_depth_base=float(collision_cfg.get("depth_base", 0.02)),
            collision_workspace_margin=float(collision_cfg.get("workspace_margin", 0.08)),
            collision_batch_size=int(collision_cfg.get("batch_size", 256)),
            collision_post_refine_check=bool(collision_cfg.get("post_refine_check", True)),
            pre_collision_filter=dict(pre_collision_filter_cfg),
            final_collision_filter=dict(final_collision_filter_cfg),
            franka_urdf_path=str(prediction_cfg.get("franka_urdf_path", "assets/franka_hand_only/franka_hand.urdf")),
            scene_width=int(self.cfg.get("window_width", 1680)),
            scene_height=int(self.cfg.get("window_height", 980)),
            open_window=open_window,
        )
        visualizer.run()

        summary = self.summary()
        summary.update(
            {
                "scene_id": str(self.cfg.scene_id),
                "frame_id": str(self.cfg.frame_id),
                "camera": str(self.cfg.camera),
                "object_id": int(self.cfg.get("object_id", 0)),
                "prediction_mode": "refine" if bool(prediction_cfg.get("use_gradient_refine", False)) else "sampler",
                "sampler_type": str(prediction_cfg.get("sampler_type", "cvae")),
                "selection_mode": str(prediction_cfg.get("selection_mode", "auto")),
                "sampler_checkpoint": str(prediction_cfg.sampler_checkpoint),
                "evaluator_checkpoint": (
                    None if prediction_cfg.get("evaluator_checkpoint") is None else str(prediction_cfg.evaluator_checkpoint)
                ),
                "open_window": True,
                "output_dir": str(self.output_dir),
            }
        )
        return summary
