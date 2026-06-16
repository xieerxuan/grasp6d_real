# Visualization Commands

本文档只保留当前推荐链路的可视化命令。默认链路为：

```text
PointNet++ CVAE sampler
data/graspnet_pointcloud_width_0p003_0p08
outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt
outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt
```

运行前先进入环境：

```bash
conda activate graspnet
```

原始 GraspNet 数据默认位于 `data/graspnet_raw`，相机默认是 `realsense`。如果 evaluator 还没训练完成，涉及 `evaluator_checkpoint` 的可视化命令需要等 checkpoint 存在后再运行；只看 sampler 随机采样时不需要 evaluator。

## 1. Raw RGB-D And Scene Cloud

查看单帧 RGB、depth 和场景点云：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud
```

指定帧：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud \
  scene_id=scene_0000 \
  frame_id=0000
```

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud \
  scene_id=scene_0000 \
  frame_id=0000 \
  show_rgb=true \
  show_depth=true \
  show_cloud=true \
  open_window=true \
  point_size=2.5
```

默认输出目录是 `outputs/vis_depth_cloud/`，会保存 RGB、depth colormap、预览图和 scene cloud `PLY`。

配置文件：[configs/visualization/vis_depth_cloud.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_depth_cloud.yaml:1)

## 2. Processed Object Sample

查看当前训练链路使用的 object-level processed 数据：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_processed_sample
```

默认读取：

```text
data/graspnet_pointcloud_width_0p003_0p08
```

按 `sample_id` 精确选择：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_processed_sample \
  sample_id=scene_0000_0000_object_015
```

按 `scene/frame/object` 过滤：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_processed_sample \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_processed_sample \
  sample_index=10 \
  max_grasps_to_show=20 \
  point_size=2.5 \
  open_window=true
```

默认输出目录是 `outputs/vis_processed_sample/`，会保存 sample report 和 local object cloud `PLY`，并可选打开叠加 GT grasps 的 Open3D 窗口。

配置文件：[configs/visualization/vis_processed_sample.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_processed_sample.yaml:1)

## 3. Evaluator Combined Points

查看 evaluator 输入中的物体点云和夹爪点云合并结果：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_evaluator_combined
```

默认读取 `data/graspnet_pointcloud_width_0p003_0p08`，并展示正样本。查看 synthetic hard negative：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_evaluator_combined \
  sample_index=10 \
  negative_ratio=1.0 \
  hard_negative_ratio=1.0
```

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_evaluator_combined \
  sample_index=10 \
  gripper_num_points=256 \
  show_fork_gripper=true \
  gripper_line_width=0.002 \
  point_size=3.0 \
  open_window=true \
  save_screenshot=true
```

默认输出目录是 `outputs/vis_evaluator_combined/`，会导出 object points、gripper points、combined points、来源标签文本、report 和渲染图。

配置文件：[configs/visualization/vis_evaluator_combined.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_evaluator_combined.yaml:1)

## 4. Raw Crop And GT Debug Panels

下面三个配置都走同一个四联调试窗口：

```text
visualization/vis_object_crop
visualization/vis_gt_grasp
visualization/vis_debug_panels
```

查看物体 crop：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_object_crop \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

查看 GT grasp：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_gt_grasp \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15 \
  max_grasps_to_show=20
```

打开完整 debug panels：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_debug_panels \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

窗口包含 `RGB`、`Scene Cloud`、`Local Object Cloud`、`Local Cloud + GT Grasps` 四个 panel，并支持切换 scene/frame/object、reload 和截图。

配置文件：

- [configs/visualization/vis_object_crop.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_object_crop.yaml:1)
- [configs/visualization/vis_gt_grasp.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_gt_grasp.yaml:1)
- [configs/visualization/vis_debug_panels.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_debug_panels.yaml:1)

## 5. Sampler Random Grasps

查看当前 PointNet++ sampler checkpoint 在某个 raw object crop 上随机采样出的抓取：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_raw_sampler_grasp \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

默认 sampler checkpoint：

```text
outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt
```

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_raw_sampler_grasp \
  scene_id=scene_0003 \
  frame_id=0000 \
  object_id=61 \
  sampler.type=cvae \
  sampler.num_grasp_samples=20 \
  sampler.num_points=1024 \
  gripper_line_width=0.002 \
  point_size=2.5 \
  open_window=true
```

独立脚本入口等价可用：

```bash
python -m grasp6d_real.scripts.visualize_raw_sampler_grasp \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-grasp-samples 20
```

无显示环境下只导出文件：

```bash
python -m grasp6d_real.scripts.visualize_raw_sampler_grasp \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --no-window
```

默认输出目录是 `outputs/vis_raw_sampler_grasp/`，会导出 raw object cloud `PLY`、sampler report 和可选 Open3D 截图。

配置文件：[configs/visualization/vis_raw_sampler_grasp.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_raw_sampler_grasp.yaml:1)

## 6. Prediction Panels

查看完整 policy 推理结果：sampler 生成候选、evaluator 排序、碰撞过滤、NMS，并展示 top-k/best 抓取。

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction
```

默认 checkpoint：

```text
sampler:   outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt
evaluator: outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt
```

指定样本：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=6
```

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=6 \
  prediction.num_grasp_samples=64 \
  prediction.top_k=5 \
  prediction.pre_refine_top_k=30 \
  prediction.final_top_k=5 \
  prediction.selection_mode=evaluator \
  prediction.use_gradient_refine=false \
  open_window=true
```

如果 evaluator 还没训练完，可以临时改成 uniform 排序，并把 evaluator checkpoint 置空：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=6 \
  prediction.selection_mode=uniform \
  prediction.evaluator_checkpoint=null
```

启用 gradient refine：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15 \
  prediction.use_gradient_refine=true
```

配置文件：[configs/visualization/vis_prediction.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_prediction.yaml:1)

## 7. Single Sample Debug

单样本调试入口用于检查 raw crop、点云清洗、固定点数采样和 local/camera 变换。

只输出数值摘要：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024
```

保存 JSON 报告：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024 \
  --dump-json
```

打开清洗前后对比窗口：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024 \
  --open-window
```

调整离群点剔除：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024 \
  --outlier-method statistical \
  --outlier-nb-neighbors 30 \
  --outlier-std-ratio 1.5 \
  --open-window
```

默认输出目录是 `outputs/debug_single_sample/`。

## 8. Common Overrides

Hydra 可视化入口常用覆盖项：

```text
scene_id=scene_0000
frame_id=0000
object_id=15
point_size=2.0
window_width=1680
window_height=980
workspace.output_dir=outputs/my_vis
```

单样本调试入口常用参数：

```text
--scene-id
--frame-id
--object-id
--num-points
--outlier-method
--outlier-nb-neighbors
--outlier-std-ratio
--dump-json
--open-window
--output-dir outputs/my_debug
```

## 9. Troubleshooting

没有弹出 Open3D 窗口时，先检查图形环境：

```bash
echo $DISPLAY
echo $WAYLAND_DISPLAY
```

无桌面环境时，多数命令仍可保存 report、图片和 `PLY`，只要把窗口相关参数关掉，例如 `open_window=false` 或 `--no-window`。

如果 `object_id` 不存在，先运行：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15
```

错误信息会列出当前帧可用的 object id。
