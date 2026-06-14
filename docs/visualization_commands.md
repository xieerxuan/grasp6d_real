# 可视化命令文档

本文档只描述当前代码中已经实现并可直接使用的可视化入口。

运行前提：

```bash
conda activate graspnet
```

数据默认位于 `data/graspnet_raw`，默认相机为 `realsense`。

## 1. 统一入口

当前有两类可视化入口：

1. `python -m grasp6d_real.scripts.visualize`
2. `python -m grasp6d_real.scripts.debug_single_sample`

前者走 Hydra 配置，适合复用已有配置文件；后者是单样本调试入口，适合查 crop、GT grasp、点云清洗和采样结果。

## 2. 深度图 / RGB / 场景点云

命令：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud
```

指定样本：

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

功能：

- 保存 RGB 图
- 保存 depth colormap
- 保存 RGB + depth 拼接预览图
- 保存场景点云 `PLY`
- 可选打开 Open3D 场景点云窗口

输出目录默认是：

```text
outputs/vis_depth_cloud/
```

典型输出文件：

- `scene_0000_0000_rgb.png`
- `scene_0000_0000_depth.png`
- `scene_0000_0000_preview.png`
- `scene_0000_0000_scene_cloud.ply`

对应配置文件：
[configs/visualization/vis_depth_cloud.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_depth_cloud.yaml:1)

## 3. 预处理样本 `graspnet_pointcloud`

当你要检查 `data/graspnet_pointcloud/` 里的静态样本，而不是 `data/graspnet_raw/` 的原始 RGB-D 帧时，使用：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_processed_sample
```

默认会读取：

```text
data/graspnet_pointcloud/
```

并选择 `index.jsonl` 中第 1 个样本，也就是：

```yaml
processed_root: data/graspnet_pointcloud
sample_index: 0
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
  open_window=true \
  point_size=2.5 \
  max_grasps_to_show=20
```

功能：

- 读取 `index.jsonl` 和对应 `shard_*.npz`
- 导出 sample report JSON
- 导出 local object point cloud 的 `PLY`
- 可选打开 Open3D 窗口，叠加显示 sample 点云和 GT grasps

默认输出目录：

```text
outputs/vis_processed_sample/
```

典型输出文件：

- `scene_0000_0000_object_015_report.json`
- `scene_0000_0000_object_015_point_cloud.ply`

对应配置文件：
[configs/visualization/vis_processed_sample.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_processed_sample.yaml:1)

## 4. Object Crop / GT Grasp 四联窗口

当前下面三个配置名都走同一个四联窗口实现：

- `visualization/vis_object_crop`
- `visualization/vis_gt_grasp`
- `visualization/vis_debug_panels`

它们底层都调用：
[grasp6d_real/visualization/debug_panels.py](/home/waterbear/User_XEX/Projects/grasp6d_real/grasp6d_real/visualization/debug_panels.py:1)

### 4.1 vis_object_crop

命令：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_object_crop \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

### 4.2 vis_gt_grasp

命令：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_gt_grasp \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15 \
  max_grasps_to_show=20
```

### 4.3 vis_debug_panels

命令：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_debug_panels \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

四联窗口内容：

1. `RGB`
2. `Scene Cloud`
3. `Local Object Cloud`
4. `Local Cloud + GT Grasps`

窗口内支持：

- 切换 `Scene`
- 切换 `Frame`
- 切换 `Object`
- `Reload`
- 对每个 panel 单独 `Capture`

截图保存到对应 `output_dir`。默认目录分别是：

- `outputs/vis_object_crop/`
- `outputs/vis_gt_grasp/`
- `outputs/vis_debug_panels/`

说明：

- 当前 `vis_object_crop` 和 `vis_gt_grasp` 不是两个完全不同的 UI。
- 它们现在都是同一个四联调试窗，只是配置名和默认输出目录不同。
- `vis_gt_grasp` 更适合配合 `max_grasps_to_show` 使用。

对应配置文件：

- [configs/visualization/vis_object_crop.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_object_crop.yaml:1)
- [configs/visualization/vis_gt_grasp.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_gt_grasp.yaml:1)
- [configs/visualization/vis_debug_panels.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_debug_panels.yaml:1)

## 5. Sampler 原始采样抓取位姿

如果要看指定物体给 sampler 使用的原始正样本抓取位姿，并且物体点云不使用预处理后的固定点数降采样结果，使用：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_raw_sampler_grasp \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15
```

功能：

- 直接从 `data/graspnet_raw` 的 RGB-D、label 重新生成该物体 crop
- 物体点云使用 raw crop 的全部有效深度点，不走 `data/graspnet_pointcloud` 的 1024 点采样
- 抓取位姿使用 sampler 训练同源的 GraspNet 17D local grasp 标签
- 抓取示意 mesh 默认厚度为 `0.002`，可通过 `gripper_line_width` 调整
- 导出 raw object cloud 的 `PLY`
- 导出 JSON report，记录点云数量、抓取数量和是否降采样
- 可选打开带 `Capture` 按钮的 Open3D 窗口，叠加 raw object cloud 和 sampler grasp

常用覆盖项：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_raw_sampler_grasp \
  scene_id=scene_0003 \
  frame_id=0000 \
  object_id=61 \
  max_grasps_to_show=50 \
  gripper_line_width=0.002 \
  point_size=2.5 \
  open_window=true
```

默认输出目录：

```text
outputs/vis_raw_sampler_grasp/
```

典型输出文件：

- `scene_0000_0000_object_015_raw_object_cloud.ply`
- `scene_0000_0000_object_015_raw_sampler_report.json`

对应配置文件：
[configs/visualization/vis_raw_sampler_grasp.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_raw_sampler_grasp.yaml:1)

也可以直接使用独立脚本入口：

```bash
python -m grasp6d_real.scripts.visualize_raw_sampler_grasp \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15
```

无显示环境下只导出文件：

```bash
python -m grasp6d_real.scripts.visualize_raw_sampler_grasp \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --no-window
```

## 6. 单样本调试：点云清洗 / 固定点数采样 / 变换检查

单样本调试入口：
[grasp6d_real/scripts/debug_single_sample.py](/home/waterbear/User_XEX/Projects/grasp6d_real/grasp6d_real/scripts/debug_single_sample.py:1)

### 6.1 仅输出数值摘要

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024
```

终端会打印：

- `raw_crop`
- `cleaned`
- `sampled`
- local/camera round-trip 误差

### 6.2 输出 JSON 调试报告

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

默认输出目录：

```text
outputs/debug_single_sample/
```

典型输出文件：

- `scene_0000_0000_object_015_report.json`

### 5.3 打开点云清洗前后对比窗口

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 1 \
  --num-points 1024 \
  --open-window
```

当前窗口是双面板：

1. `Raw Local Crop`
2. `Processed Local Crop`

其中右侧 `Processed Local Crop` 显示的是：

- 点云清洗后
- 固定点数采样后

两边窗口同步视角，支持同时比较：

- 旋转
- 平移
- 缩放

### 5.4 同时保存报告并打开窗口

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024 \
  --dump-json \
  --open-window
```

### 4.5 点云清洗参数

关闭离群点剔除：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --num-points 1024 \
  --outlier-method none \
  --open-window
```

调整统计离群点参数：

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

## 5. 常用参数说明

`visualize.py` 常用覆盖项：

- `scene_id=scene_0000`
- `frame_id=0000`
- `object_id=15`
- `point_size=2.0`
- `max_grasps_to_show=20`
- `window_width=1680`
- `window_height=980`

`debug_single_sample.py` 常用参数：

- `--scene-id`
- `--frame-id`
- `--object-id`
- `--num-points`
- `--outlier-method`
- `--outlier-nb-neighbors`
- `--outlier-std-ratio`
- `--dump-json`
- `--open-window`

## 6. 预测抓取四联窗口

`visualization/vis_prediction` 现在会打开预测抓取四联窗口，展示：

1. `Scene Cloud`
2. `Local Cloud + Top-K`
3. `Local Cloud + Best`
4. `Scene Cloud + Best`

默认命令会执行 prediction 推理并写出 report，不强制打开 Open3D 窗口：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction
```

当前默认是先看 `sampler` 直出的效果，也就是：

- 候选抓取由 `sampler` 生成
- 用 `evaluator` 做 `top-k` / `best` 排序
- 不启用 `gradient refine`

命令：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=6 \
  prediction.sampler_checkpoint=outputs/train_cvae_sampler_rs/checkpoints/best.pt \
  prediction.evaluator_checkpoint=outputs/train_cvae_evaluator_rs/checkpoints/best.pt
```

若后续要切到 `gradient refine` 路径，可继续通过命令行打开接口：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  scene_id=scene_0000 \
  frame_id=0000 \
  object_id=15 \
  prediction.sampler_checkpoint=outputs/train_cvae_sampler_rs/checkpoints/best.pt \
  prediction.evaluator_checkpoint=outputs/train_cvae_evaluator_rs/checkpoints/best.pt \
  prediction.use_gradient_refine=true
```

常用覆盖项：

- `prediction.num_points=1024`
- `prediction.num_grasp_samples=64`
- `prediction.top_k=10`
- `prediction.use_gradient_refine=false`
- `prediction.outlier_method=statistical`
- `prediction.outlier_nb_neighbors=20`
- `prediction.outlier_std_ratio=2.0`

对应配置文件：
[configs/visualization/vis_prediction.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/visualization/vis_prediction.yaml:1)

## 7. 常见问题

### 7.1 没有弹出 Open3D 窗口

检查图形环境变量：

```bash
echo $DISPLAY
echo $WAYLAND_DISPLAY
```

没有桌面环境时：

- `vis_depth_cloud` 仍然可以保存图片和 `PLY`
- `debug_single_sample --dump-json` 仍然可以输出报告

### 7.2 object_id 不存在

换成该帧中实际存在的物体 id。可以先运行：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15
```

若物体不存在，脚本会直接报错，并在错误信息里给出当前帧可用的 `object_id` 列表。

### 7.3 如何切换输出目录

Hydra 入口：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud \
  workspace.output_dir=outputs/my_vis
```

单样本调试入口：

```bash
python -m grasp6d_real.scripts.debug_single_sample \
  --scene-id scene_0000 \
  --frame-id 0000 \
  --object-id 15 \
  --output-dir outputs/my_debug
```
