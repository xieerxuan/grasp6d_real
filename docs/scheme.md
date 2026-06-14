# 基于点云的 6-DOF 物体级抓取位姿生成

[TOC]

## 0. 总体目标与边界

总体目标：NVlabs的6-DOF GraspNet算法框架思想在GraspNet-1Billion数据集的小规模子集上的重新复现和评估。

命名规范（为后续算法拓展留出空间）：

```text
algorithm: cvae_6dof
workspace: CVAEGraspWorkspace
policy: CVAE6DGraspPolicy
```

不要叫 `GraspNetWorkspace` 或 `SixDofWorkspace`，因为后面还可能会加 diffusion、flow matching 等方法。

当前 CVAE baseline 的目标是：

```text
真实 Realsense depth/rgb/mask
→ depth to point cloud
→ object-level / local-region crop
→ outlier removal
→ grasp label adapter
→ CVAE grasp sampler
→ evaluator
→ refinement
→ GraspNetAPI dump
→ GraspNetAPI local evaluation
→ 全阶段可视化
```

------

## 1. 推荐最终目录结构

建议从一开始就用可扩展结构。

```text
grasp6d_real/
  data/
  outputs/	
  configs/
    dataset/
      graspnet_realsense_object.yaml
      graspnet_realsense_scene.yaml
      graspnet_full_realsense_object.yaml

    algorithm/
      cvae_6dof.yaml

    model/
      pointnet_encoder.yaml
      cvae_sampler.yaml
      grasp_evaluator.yaml
      grasp_refiner.yaml

    workspace/
      train_cvae_sampler_workspace.yaml
      train_cvae_evaluator_workspace.yaml
      train_cvae_joint_workspace.yaml
      infer_cvae_workspace.yaml
      eval_graspnet_workspace.yaml

    visualization/
      vis_depth_cloud.yaml
      vis_object_crop.yaml
      vis_gt_grasp.yaml
      vis_prediction.yaml

  grasp6d_real/
    common/
      se3.py
      rotation.py
      pointcloud.py
      config.py
      logger.py
      seed.py
      timer.py

    graspnet/
      constants.py
      index_builder.py
      io.py
      depth_to_cloud.py
      object_crop.py
      label_adapter.py
      collision_adapter.py
      dump_adapter.py
      eval_adapter.py

    dataset/
      graspnet_object_dataset.py
      graspnet_scene_dataset.py
      cvae_sampler_dataset.py
      evaluator_dataset.py
      collate.py
      transforms.py

    model/
      encoder/
        pointnet_encoder.py
      cvae/
        cvae_sampler.py
        cvae_decoder.py
        cvae_loss.py
      evaluator/
        grasp_evaluator.py
        evaluator_loss.py
      refiner/
        gradient_refiner.py
      representation/
        grasp_repr.py
        rotation_6d.py

    policy/
      cvae_6dof_policy.py

    workspace/
      base_workspace.py
      train_cvae_sampler_workspace.py
      train_cvae_evaluator_workspace.py
      train_cvae_joint_workspace.py
      infer_cvae_workspace.py
      eval_graspnet_workspace.py
      visualize_workspace.py

    visualization/
      open3d_vis.py
      matplotlib_vis.py
      grasp_vis.py
      debug_panels.py

    scripts/
      check_graspnet.py
      build_index.py
      preprocess_graspnet.py
      train.py
      infer.py
      eval_graspnet.py
      visualize.py
      debug_single_sample.py

  tests/
    test_depth_to_cloud.py
    test_se3_transform.py
    test_rotation_6d.py
    test_grasp_format.py
    test_dataset_sample.py
```

------

## 2. 实现顺序总览

建议严格按下面顺序做，不要一开始就写模型。

```text
Phase 1: 工程骨架与配置系统
Phase 2: 数据完整性检查与 index 构建
Phase 3: depth → point cloud
Phase 4: object crop + local frame
Phase 5: grasp label adapter
Phase 6: outlier removal + point sampling
Phase 7: preprocess training dataset
Phase 8: dataset/dataloader
Phase 9: CVAE sampler
Phase 10: evaluator
Phase 11: gradient refiner
Phase 12: inference pipeline
Phase 13: GraspNetAPI dump/eval
Phase 14: 全阶段 visualization
Phase 15: 后续 diffusion 扩展
```

下面逐步展开。

------

## Phase 1：工程骨架与配置系统

### 1.1 配置管理

建议使用 `hydra + omegaconf`，风格接近 Diffusion Policy。

安装：

```bash
pip install hydra-core omegaconf
```

数据检查与索引构建：

```bash
python -m grasp6d_real.scripts.check_graspnet --dataset-root data/graspnet_raw --camera realsense
python -m grasp6d_real.scripts.build_index --dataset-root data/graspnet_raw --camera realsense --output data/index/graspnet_realsense_frames.jsonl
```

示例 `configs/workspace/train_cvae_sampler_workspace.yaml`：

```yaml
defaults:
  - /dataset: graspnet_realsense_object
  - /algorithm: cvae_6dof
  - /model: cvae_sampler
  - _self_

name: train_cvae_sampler_rs

workspace:
  _target_: grasp6d_real.workspace.train_cvae_sampler_workspace.TrainCVAESamplerWorkspace
  output_dir: outputs/${name}
  seed: 42
  device: cuda

train:
  batch_size: 32
  num_workers: 16
  max_epochs: 200
  grad_clip_norm: 1.0
  log_interval: 20
  val_interval: 1
  save_interval: 5
  overfit: false
  overfit_num_samples: 16

optimizer:
  name: adamw
  lr: 1.0e-4
  weight_decay: 1.0e-4

scheduler:
  name: cosine
  warmup_steps: 1000

checkpoint:
  monitor: val/loss
  mode: min
  save_top_k: 3
```

示例 `configs/algorithm/cvae_6dof.yaml`：

```yaml
name: cvae_6dof

grasp_repr:
  rotation: rot6d
  translation_frame: local
  predict_width: true
  width_range: [0.0, 0.08]
  predict_depth: false
  fixed_height: 0.02
  depth_source: nearest_gt_for_dump
  gripper_geometry: franka

sampler:
  latent_dim: 2
  num_grasp_samples_train: 16
  num_grasp_samples_infer: 256
  beta_kl: 0.01

evaluator:
  enabled: true
  positive_negative_ratio: 1.0
  hard_negative_ratio: 0.5

refiner:
  enabled: true
  method: gradient
  num_steps: 10
  step_size: 0.005
```

运行入口保持统一：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace
```

------

## Phase 2：数据完整性检查与 index 构建

### 2.1 前置数据

```textttt
data/
  graspnet_raw/
    scenes/
      scene_xxxx/
        realsense/
          rgb/
          depth/
          label/
          meta/
          camK.npy
          camera_poses.npy
          cam0_wrt_table.npy

    grasp_label/
    collision_label/
    models/               # 可视化与部分工具需要
```

GraspNet-1Billion 官方介绍中包含 Realsense D435 数据、RGB-D 图像和每张图的 6D object pose / dense grasp labels。([GraspNet](https://graspnet.net/?utm_source=chatgpt.com))

## 2.2 实现 `index_builder.py`

目标：不要在 dataset 里动态扫描文件；先构建一个稳定 index。

当前项目的数据划分直接基于本地已有的 30 个 scene 做自定义 scene-level split：

```text
train: scene_0000 - scene_0019   (20 scenes)
val:   scene_0020 - scene_0024   (5 scenes)
test:  scene_0025 - scene_0029   (5 scenes)
```

这里的 `test` 仅指本地 holdout test，用于开发期本地评估；不是 GraspNet 官方 benchmark split。

```python
@dataclass
class GraspNetFrameRecord:
    scene_id: int
    ann_id: int
    camera: str
    rgb_path: str
    depth_path: str
    label_path: str
    camK_path: str
    camera_poses_path: str | None
    split: str
```

生成：

```text
data/index/graspnet_realsense_frames.jsonl
```

每行：

```json
{
  "scene_id": 0,
  "ann_id": 12,
  "camera": "realsense",
  "rgb_path": ".../scene_0000/realsense/rgb/0012.png",
  "depth_path": ".../scene_0000/realsense/depth/0012.png",
  "label_path": ".../scene_0000/realsense/label/0012.png",
  "camK_path": ".../scene_0000/realsense/camK.npy",
  "split": "train"
}
```

其中 `split` 由 `scene_id` 决定，而不是沿用 GraspNet 官方 train/test 语义。

命令：

```bash
python -m grasp6d_real.scripts.build_index \
  dataset.root=/data/graspnet \
  dataset.camera=realsense \
  dataset.scene_range=[0,30] \
  dataset.output_index=data/index/graspnet_realsense_frames.jsonl
```

------

## Phase 3：深度图转点云

实现文件：

```text
grasp6d_real/graspnet/depth_to_cloud.py
```

核心函数：

```python
def depth_to_cloud(
    depth: np.ndarray,
    camK: np.ndarray,
    depth_scale: float = 1000.0,
    organized: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Args:
        depth: [H, W], uint16 or float
        camK: [3, 3]
        depth_scale: depth unit to meter
        organized: if True return [H, W, 3], else return [N, 3]

    Returns:
        points: [H, W, 3] or [N, 3], camera frame, meter
        valid_mask: [H, W]
    """
```

公式：

```text
z = depth / depth_scale
x = (u - cx) * z / fx
y = (v - cy) * z / fy
```

注意：

```text
1. 所有点统一为 camera frame
2. 单位统一为 meter
3. depth == 0 的点全部过滤
4. 不要一开始做 world/table frame，先把 camera frame 跑通
```

验收脚本：

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud \
  scene_id=0 ann_id=0 camera=realsense
```

验收标准：

```text
可视化人工验收
1. 点云形状与 RGB 基本一致
2. 桌面是连续平面
3. 物体不倒置、不镜像
4. 使用 graspnetAPI loadScenePointCloud 的结果做一次视觉对照
```

------

## Phase 4：object-level crop 与 local frame

实现文件：

```text
grasp6d_real/graspnet/object_crop.py
```

### 4.1 使用object label进行crop

从 `label/xxxx.png` 读取 instance/object label：

```python
obj_mask = label == object_label
```

每个 object crop 输出：

```python
@dataclass
class ObjectCrop:
    scene_id: str
    frame_id: str
    camera: str
    object_id: int
    points_cam: np.ndarray       # [N, 3]
    colors: np.ndarray | None    # [N, 3]
    center_cam: np.ndarray       # [3]
    radius: float
    T_local_to_cam: np.ndarray   # [4, 4]
    T_cam_to_local: np.ndarray   # [4, 4]
    points_local: np.ndarray     # [N, 3]
```

其中 `ann_id = int(frame_id)`，便于和 GraspNet API 的 `annId` 参数对接。

### 4.2 local frame 定义

建议第一版用最简单稳定的 local frame：

```text
origin = object point cloud centroid
rotation = identity
scale = none
```

也就是：

```text
p_local = p_cam - centroid
```

验收标准：

```text
1. 每个 crop 点云只包含一个物体
2. local 点云中心接近 [0,0,0]
3. object crop 与原场景叠加可视化对齐
```

------

## Phase 5：grasp label adapter

实现文件：

```text
grasp6d_real/graspnet/label_adapter.py
```

GraspNetAPI 的 `GraspGroup` 使用数组格式保存 6D grasp：`score, width, height, depth, rotation matrix, translation, object_id`。官方文档明确说明了 `Grasp` 和 `GraspGroup` 的内部 numpy 格式。([GraspnetAPI](https://graspnetapi.readthedocs.io/en/latest/grasp_format.html?utm_source=chatgpt.com))

### 5.1 加载 scene grasps

建议第一版直接通过 API：

```python
from graspnetAPI import GraspNet

g = GraspNet(root=graspnet_root, camera="realsense", split="custom", sceneIds=available_scene_ids)
gg = g.loadGrasp(
    sceneId=scene_id,
    annId=ann_id,
    format="6d",
    camera="realsense",
    fric_coef_thresh=0.4
)
```

封装：

```python
def load_scene_grasps(
    graspnet_root: str,
    scene_id: int,
    ann_id: int,
    camera: str = "realsense",
    fric_coef_thresh: float = 0.4,
) -> GraspGroup:
    ...
```

当前本地子集只有 `scene_0000` 到 `scene_0029`，因此适配层应使用 `split="custom"` 并根据 `scenes/` 目录自动收集可用 `sceneIds`，避免 `split="train"` 触发对缺失场景的扫描。

### 5.2 按 object 过滤

```python
def filter_grasps_by_object(
    gg: GraspGroup,
    object_id: int,
) -> GraspGroup:
    ...
```

注意 `loadGrasp` 生成的 `object_id` 来自场景 XML / `object_id_list.txt`，在当前子集里是 0-based；而 `label/*.png` 与 `meta["cls_indexes"]` 使用 1-based object id。因此进入训练数据流前需要做一次：

```text
object_id_dataset = object_id_api + 1
```

如果发现 `mask id` 和 `grasp object_id` 不一致，先不要硬猜，写可视化验证：

```text
object crop 点云 + 该 object_id 的 GT grasps
```

如果 grasp 全部漂移或不在物体附近，说明 id mapping 或 frame 错了。

### 5.3 转 local frame

假设 grasp pose 在 camera frame：

```text
T_grasp_cam = [R_cam, t_cam]
T_grasp_local = T_cam_to_local @ T_grasp_cam
```

存储训练标签：

```python
@dataclass
class LocalGraspLabel:
    score: float
    width: float
    height: float
    depth: float
    R_local: np.ndarray  # [3, 3]
    t_local: np.ndarray  # [3]
    object_id: int
```

模型内部表示建议：

```text
translation: 3
rotation_6d: 6
width: 1
total: 10D
```

即：

```python
grasp_vec = [tx, ty, tz, r6d_0, ..., r6d_5, width]
```

这里把问题场景固定为使用 Franka 平行夹爪。`width` 作为真实要执行的夹爪开口宽度，进入 sampler / evaluator / refiner / policy 的统一内部表示；`depth/height` 仍然作为标签属性保存，供 dump、可视化和 GraspNetAPI 评估使用，但不作为网络直接预测目标。`height` 可以先固定为 `0.02`，`depth` 在 dump 时按最近邻 GT。

验收标准：

```text
1. local grasp 转回 camera frame 后，与 API 原始 grasp 可视化重合
2. width/depth/height 标签与原始 API 一致，并能在 dump 时正确带回
3. 每个 object 至少能找到若干 positive grasps
4. 空 grasp object 会被跳过并记录日志
```

------

## Phase 6：outlier removal 与点采样

实现文件：

```text
grasp6d_real/common/pointcloud.py
```

建议顺序：

```text
valid depth filter
→ object mask filter
→ workspace range filter
→ voxel downsample
→ statistical outlier removal
→ radius outlier removal, optional
→ FPS/random sample to fixed N
```

第一版配置：

```yaml
dataset:
  pointcloud:
    depth_scale: 1000.0
    workspace:
      x: [-1.0, 1.0]
      y: [-1.0, 1.0]
      z: [0.1, 2.0]

    outlier:
      enabled: true
      method: statistical
      nb_neighbors: 20
      std_ratio: 2.0

    sampling:
      num_points: 1024
      method: random_then_fps
      repeat_if_less: true
```

`num_points=1024` 即可，和后续模型输入保持一致。建议先实现随机采样，再实现 FPS。因为 FPS 不是最关键瓶颈，先跑通更重要。

输出：

```python
points_local: [1024, 3]
valid_point_count: int
```

验收标准：

```text
1. 点数固定
2. 不足点数时不会报错
3. 离群点剔除前后可视化明显但不破坏主体
4. crop 不会被剔除空
```

------

## Phase 7：预处理训练数据落盘

把训练所需字段预处理后落盘到 `data/graspnet_pointcloud/`，后续训练从这里读取。

实现：

```text
grasp6d_real/graspnet/dataset_writer.py
```

第一版可用 `.npz` shard，重点是训练时直接读取这些预处理好的样本，不再回退到原始 png 和 GraspNetAPI。

目录：

```text
data/graspnet_pointcloud/
  meta.json
  index.jsonl
  shards/
    shard_000000.npz
    shard_000001.npz
```

`index.jsonl` 负责把训练 sample 映射到 shard 和 sample offset。每个 sample 至少保存：

```python
{
  "points_local": float32 [1024, 3],
  "points_cam": float32 [1024, 3],       # optional debug
  "colors": uint8 [1024, 3],             # optional
  "grasps_local": float32 [M, 9],
  "grasp_widths": float32 [M],
  "grasp_depths": float32 [M],
  "grasp_heights": float32 [M],
  "grasps_raw_17d": float32 [M, 17],
  "T_local_to_cam": float32 [4, 4],
  "center_cam": float32 [3],
  "scene_id": int,
  "ann_id": int,
  "camera": "realsense",
  "object_id": int,
}
```

命令：

```bash
python -m grasp6d_real.scripts.preprocess_graspnet \
  --config-name dataset/graspnet_realsense_object \
  dataset.processed_root=data/graspnet_pointcloud
```

建议 `meta.json` 写入：

```json
{
  "camera": "realsense",
  "depth_scale": 1000.0,
  "num_points": 1024,
  "local_frame": "centroid_identity",
  "grasp_repr": "translation_rot6d",
  "fric_coef_thresh": 0.4,
  "created_by": "preprocess_graspnet.py"
}
```

验收标准：

```text
1. 随机打开 100 个预处理 sample 不报错
2. points_local shape 固定
3. grasps_local 非空比例合理
4. `cvae_sampler_dataset.py` / `evaluator_dataset.py` 可直接从 `data/graspnet_pointcloud/` 读取
5. 可从预处理数据直接可视化 object point cloud + GT grasp
```

------

## Phase 8：dataset / dataloader

### 8.1 CVAE sampler dataset

文件：

```text
grasp6d_real/dataset/cvae_sampler_dataset.py
```

数据源：只读取 `data/graspnet_pointcloud/index.jsonl` 与对应 shard，不再动态访问 `data/graspnet_raw/` 和 GraspNetAPI。

单个训练样本返回：

```python
{
  "points": FloatTensor [N, 3],
  "grasp": FloatTensor [10],
  "all_grasps": FloatTensor [M, 10],
  "grasp_width": FloatTensor [],
  "grasp_depth": FloatTensor [],
  "scene_id": int,
  "ann_id": int,
  "object_id": int,
}
```

训练时每个 object crop 随机采一个 positive grasp：

```python
grasp = random_choice(all_grasps)
```

这样一个 object 可以在不同 epoch 贡献不同 positive grasp。

### 8.2 evaluator dataset

文件：

```text
grasp6d_real/dataset/evaluator_dataset.py
```

同样直接读取 `data/graspnet_pointcloud/` 中的预处理样本。

返回：

```python
{
  "points": FloatTensor [N, 3],
  "grasp": FloatTensor [10],
  "label": FloatTensor [],       # 1 positive, 0 negative
  "quality": FloatTensor [],     # optional
}
```

负样本来源：

```text
1. positive grasp SE(3) perturb
2. random surface point + random rotation
3. collision label / low-score grasp，如果 collision_label 可用
```

第一版负样本建议：

```text
50% positive perturb hard negatives
50% random negatives
```

验收标准：

```text
1. batch 里 points: [B, 1024, 3]
2. sampler batch 里 grasp: [B, 10]
3. evaluator batch 正负样本比例正确
4. 单 batch 可视化正负 grasp 有明显差异
```

------

## Phase 9：CVAE sampler 实现

文件：

```text
grasp6d_real/model/cvae/cvae_sampler.py
```

### 9.1 模型结构

```text
Posterior encoder:
  tile(gt_grasp, N) and concat with per-point xyz
  [points, grasp_pose] → posterior net → mu, logvar

Decoder:
  tile(z, N) and concat with per-point xyz
  [points, z] → decoder net → grasp prediction
```

```text
encoder:
  grasp pose 先扩展到每个点
  与 object point cloud 按点拼接
  再送入 backbone 得到后验分布参数

decoder:
  latent z 先扩展到每个点
  与 object point cloud 按点拼接
  再送入 backbone 回归 grasp pose
```

```python
class CVAEGraspSampler(nn.Module):
    def __init__(
        self,
        point_encoder: nn.Module,
        pc_feat_dim: int = 512,
        grasp_dim: int = 10,
        latent_dim: int = 2,
    ):
        ...
```

建议拆成与原版角色更接近的三个子模块：

```text
Recognition / posterior:
  q(z | point_cloud, grasp_pose, width)

Prior:
  p(z) = N(0, I)

Generator / decoder:
  p(grasp_pose, width | point_cloud, z)
```

如果写成张量形式，可以理解为：

```text
posterior input:
  points: [B, N, 3]
  grasp:  [B, 10] -> tile -> [B, N, 10]
  concat -> [B, N, 13]

decoder input:
  points: [B, N, 3]
  z:      [B, Dz] -> tile -> [B, N, Dz]
  concat -> [B, N, 3 + Dz]
```

输出：

```python
{
  "grasp_pred": [B, 10],
  "grasp_confidence": [B, 1],   # optional, closer to the original implementation
  "mu": [B, latent_dim],
  "logvar": [B, latent_dim],
}
```

### 9.2 PointNet encoder 第一版

原始 6-DOF GraspNet 使用的是 PointNet++ 风格编码器；这里为了工程简化，第一版先用 PointNet，不改数据接口，只替换 backbone。

```text
MLP(3→64→128→256)
global max pool
MLP(256→512)
```

优点：

```text
1. Torch 2.5.1 下无自定义 CUDA 编译问题
2. 容易 overfit debug
3. 后面可以无痛替换 pointnet2/dgcnn
```

### 9.3 rotation 表示

模型预测 6D rotation：

```python
rot6d: [B, 6]
R = rot6d_to_matrix(rot6d)
```

训练 rotation loss：

```text
L_rot = geodesic_distance(R_pred, R_gt)
```

### 9.4 Loss

```text
L_total = L_recon + beta_kl * L_kl

更接近原始 6-DOF GraspNet、同时适配 Franka 的做法：
先把预测 grasp 和 GT grasp 都转换成 gripper control points，
这里 control points 的构造显式依赖 `translation + rotation + width`，
再在 control points 上做重建损失。

L_recon = lambda_cp * L_control_point
```

注意：`width` 不单独再加一个 `L_width` 回归项；它通过 control points 几何进入 `L_control_point`。也就是说，只有当预测的 `width` 与位姿一起生成出的 Franka gripper 几何更接近 GT 时，loss 才会下降。

配置：

```yaml
loss:
  control_point_weight: 1.0
  kl_weight: 0.01
  control_point_gripper: franka
```

这里不要引入 `min-of-K reconstruction` 作为第一版核心训练目标。原始 6-DOF GraspNet 是训练单样本条件生成器，推理时再从先验中多次采样并交给 evaluator 排序。文档里如果把训练直接改成 `K` 个输出再做 `min-of-K`，已经不是同一个方法了。

训练时：

```text
每个 object crop 随机采一个 positive grasp
posterior 编码该 gt grasp 得到 z
decoder 重建该 grasp
```

推理时：

```text
从 N(0, I) 采样多个 z
decoder 生成多组 grasp pose + width
evaluator 打分并排序
```

验收标准：

```text
1. overfit 16 个 object crop，训练 loss 明显下降
2. GT 与 prediction 在可视化中逐渐接近
3. KL 不应迅速塌到极大或 NaN
4. control points 重合度明显提升
5. 推理采样出的 grasp 有多样性
```

------

## Phase 10：TrainCVAESamplerWorkspace

文件：

```text
grasp6d_real/workspace/train_cvae_sampler_workspace.py
```

类名：

```python
class TrainCVAESamplerWorkspace(BaseWorkspace):
    def __init__(self, cfg):
        ...

    def run(self):
        self.setup()
        for epoch in range(...):
            self.train_epoch()
            self.validate_epoch()
            self.save_checkpoint_if_needed()
```

日志建议：

```text
train/loss
train/recon_loss
train/t_loss
train/rot_loss
train/kl_loss
val/loss
val/min_dist_translation
val/min_dist_rotation
```

命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  name=cvae_sampler_rs_v1
```

先做 overfit：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  train.overfit=true \
  train.overfit_num_samples=16 \
  name=debug_overfit_cvae_sampler
```

验收标准：

```text
1. overfit loss 可以接近 0 或明显低于随机
2. checkpoint 可恢复
3. 可从 checkpoint 做单样本推理
4. visualization 每隔若干 epoch 保存一次
```

------

## Phase 11：grasp evaluator

文件：

```text
grasp6d_real/model/evaluator/grasp_evaluator.py
```

结构：

```text
object points [B,N,3]
+ transformed gripper points [B,Ng,3]
+ instance/binary point labels
→ shared point-cloud backbone
→ quality_logit
```

也就是说，evaluator 更接近原始 6-DOF GraspNet：不是单独编码一个 `10D` grasp 向量再和点云特征拼接，而是先根据候选 grasp 的 `pose + width` 生成 Franka gripper point cloud，把“物体点云 + 夹爪点云”合并后统一判别。这样 `width` 会直接影响 evaluator 看到的 closing region / finger spacing 几何，也与后续 gradient refinement 更一致。

类名：

```python
class CVAEGraspEvaluator(nn.Module):
    ...
```

虽然 evaluator 本身不一定是 CVAE，但建议带 `CVAE` 前缀，表示它属于当前 `cvae_6dof` algorithm family：

```text
CVAEGraspEvaluator
TrainCVAEEvaluatorWorkspace
```

Loss：

```text
BCEWithLogitsLoss
```

可选加 regression：

```text
score regression 到 GraspNet score
```

第一版不要做太复杂，只做二分类。

实现要求补充：

```text
1. evaluator 输入 grasp 的内部表示为 [t, rot6d, width]
2. gripper point cloud / control points 的几何必须使用预测 width 展开
3. depth/height 不作为 evaluator 输入中的可学习自由度，按 Franka 等效常量处理
```

训练命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  name=cvae_evaluator_rs_v1
```

验收标准：

```text
1. overfit 小样本 evaluator acc > 95%
2. validation AUC 明显高于随机
3. top-K rerank 后可视化明显优于未 rerank
```

------

## Phase 12：gradient refiner

文件：

```text
grasp6d_real/model/refiner/gradient_refiner.py
```

逻辑：

```text
输入 sampler 生成的 grasps
冻结 evaluator
对 grasp 参数做梯度上升
最大化 evaluator score
```

伪代码：

```python
class GradientGraspRefiner:
    def refine(self, points, grasps):
        grasps = grasps.clone().detach().requires_grad_(True)

        for _ in range(self.num_steps):
            score = self.evaluator(points, grasps)
            loss = -score.mean()
            grad = torch.autograd.grad(loss, grasps)[0]
            grasps = self.project(grasps - self.step_size * grad)

        return grasps.detach()
```

`project()` 负责：

```text
1. rotation_6d 重新归一化
2. translation clamp 到 crop radius 范围
3. width clamp 到 Franka 合法开口范围
```

配置：

```yaml
refiner:
  enabled: true
  method: gradient
  num_steps: 10
  step_size: 0.005
  clamp:
    translation_radius: 0.2
    width_range: [0.0, 0.08]
```

验收标准：

```text
1. refinement 后 evaluator score 上升
2. grasp 不应整体漂离物体
3. rotation 不产生 NaN
4. width 不越界且不会塌到非法值
5. 可视化 refinement 前/后
```

------

## Phase 13：CVAE6DGraspPolicy 推理封装

文件：

```text
grasp6d_real/policy/cvae_6dof_policy.py
```

统一接口：

```python
class CVAE6DGraspPolicy:
    def __init__(self, sampler, evaluator=None, refiner=None, cfg=None):
        ...

    @torch.no_grad()
    def predict_object_grasps(
        self,
        points_local: torch.Tensor,
        T_local_to_cam: np.ndarray,
        object_id: int,
    ) -> GraspGroup:
        ...
```

推理流程：

```text
object crop
→ sampler sample K grasps
→ evaluator score
→ top-K select
→ optional gradient refiner
→ local to camera transform
→ GraspGroup 17D
→ NMS
```

模型内部输出 10D：

```text
[t, rot6d, width]
```

转 GraspNetAPI 17D：

```text
[score, width, height, depth, R(9), t(3), object_id]
```

其中 `width` 由 sampler 直接预测；`depth/height` 不由 sampler 预测，而是在生成出的 `pose + width` 上做一次后处理补回。第一版建议：

```text
对同一 object 的 GT grasp 集合
按 pose + width 对应的 control-point distance 找最近邻 GT grasp
保留模型预测 width
继承该 GT 的 depth
height 固定 0.02
```

这样既保留了 Franka 执行真正需要的 width 输出，又不把 `depth/height` 误当成机器人控制量联合学习；同时最近邻匹配仍然能保证 dump 回 GraspNetAPI 时几何参数自洽。

官方 GraspGroup 正是这种包含 score、width、height、depth、rotation、translation、object_id 的结构。([GraspnetAPI](https://graspnetapi.readthedocs.io/en/latest/grasp_format.html?utm_source=chatgpt.com))

------

## Phase 14：scene-level inference

文件：

```text
grasp6d_real/workspace/infer_cvae_workspace.py
```

类名：

```python
class InferCVAEWorkspace(BaseWorkspace):
    ...
```

推理步骤：

```text
for scene_id, ann_id:
  read rgb/depth/label/camK
  depth_to_cloud
  find object ids from label
  for each object:
    crop object/local points
    run CVAE6DGraspPolicy
  merge all object grasps
  global NMS
  save dump
```

配置：

```yaml
inference:
  camera: realsense
  num_grasp_samples: 512
  topk_per_object: 50
  topk_per_frame: 200
  use_oracle_mask: true
  nms:
    enabled: true
    translation_thresh: 0.03
    rotation_thresh: 30.0
```

命令：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace \
  checkpoint.sampler=outputs/cvae_sampler_rs_v1/checkpoints/latest.pt \
  checkpoint.evaluator=outputs/cvae_evaluator_rs_v1/checkpoints/latest.pt \
  inference.dump_dir=outputs/cvae_rs_dump
```

输出结构：

```text
outputs/cvae_rs_dump/
  scene_0000/
    realsense/
      0000.npy
      0001.npy
      ...
```

------

## Phase 15：GraspNetAPI dump 与 evaluation

这里的目标是用 GraspNetAPI 做本地 scene-level 评估，而不是对接官方 benchmark。

文件：

```text
grasp6d_real/graspnet/dump_adapter.py
grasp6d_real/graspnet/eval_adapter.py
grasp6d_real/workspace/eval_graspnet_workspace.py
```

保存：

```python
from graspnetAPI import GraspGroup

gg = GraspGroup(grasp_array_17d)
gg.save_npy(path)
```

GraspNetAPI 评估要求 prediction dump 以 `scene_xxxx/camera/xxxx.npy` 形式组织，并使用 `GraspNetEval.eval_scene` 评估。`dump_adapter.py` 只保存 17D `GraspGroup` 数组，`width` 保留模型预测值；`height/depth` 由推理后处理补齐。

除了 scene-level AP / accuracy 这类汇总指标，本地评估还要保留每个测试样本中由模型生成的每个预测 grasp 的诊断信息，重点关注以下两项：

```text
1. collision: 该 grasp 是否与场景/物体发生碰撞
2. valid contact / non-empty closing region:
   该 grasp 的夹爪闭合区域内是否包含足够的物体点，
   用作“是否存在有效接触”的近似几何判定
```

这里第二项在实现层面不要表述成“必须返回精确物理接触点坐标”，第一版只要求输出一个逐 grasp 的布尔标记或等价 mask，表示：

```text
closing region non-empty == true  -> 认为存在有效接触
closing region non-empty == false -> 认为该 grasp 为空抓取/无有效接触
```

`eval_adapter.py` 同时提供官方 scene evaluation 封装和本地逐 grasp 诊断。诊断文件中每条 grasp 至少包含：

```python
{
  "scene_id": str,
  "frame_id": str,
  "camera": str,
  "grasp_index": int,
  "score": float,
  "width": float,
  "collision": bool,
  "valid_contact": bool,
  "non_empty_closing_region": bool,
  "collision_free_and_valid_contact": bool,
  "inner_count": int,
  "object_id": int,
}
```

其中：

```text
collision      由 scene 点云与 17D grasp 的 gripper solid volume 几何检测得到
valid_contact  由 closing region 内点数判断，默认 inner_count >= 1
```

评估命令：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace \
  evaluation.dump_dir=outputs/infer_cvae_rs \
  workspace.output_dir=outputs/eval_graspnet_rs
```

配置：

```yaml
dataset:
  split: test

evaluation:
  dump_dir: outputs/infer_cvae_rs
  scene_ids: [25, 26, 27, 28, 29]
  run_scene_eval: true
  export_diagnostics: true
  top_k: 50
  max_width: 0.1
  diagnostics:
    empty_thresh: 0
    finger_width: 0.004
    depth_base: 0.02
    height: 0.02
    workspace_margin: 0.08
    batch_size: 256
```

当前输出目录：

```text
outputs/eval_graspnet_rs/
  resolved_config.yaml
  summary.json
  scene_summary.json
  scene_eval/
    scene_0025_accuracy.npy
    ...
  diagnostics/
    dataset_summary.json
    grasps.jsonl
    summary.json
```

其中诊断 `summary.json` 包含：

```python
{
  "num_grasps": int,
  "num_collision": int,
  "num_valid_contact": int,
  "num_collision_free_and_valid_contact": int,
  "collision_grasp_ratio": float,
  "non_empty_closing_region_ratio": float,
  "collision_free_and_valid_contact_ratio": float,
}
```

口径统一按“预测 grasp 条数”统计：

```text
collision grasp ratio
  = (# collision == true) / (# predicted grasps)

non-empty closing region ratio
  = (# valid_contact == true) / (# predicted grasps)

collision-free and valid-contact ratio
  = (# collision == false and valid_contact == true) / (# predicted grasps)
```

实现上建议把 `valid_contact` 与 `non_empty_closing_region` 当作同一布尔量的两种命名：

```text
valid_contact == true
<=> non-empty closing region == true
```

这样训练集与测试集上的统计、可视化和后续分析都不需要维护两套字段名。

提醒：

```text
1. 本地训练/验证/测试按 scene 划分：20/5/5
2. 本地评估只在 `scene_0025` 到 `scene_0029` 上进行
3. 评估接口应支持 `eval_scene` / 自定义 `scene_ids` 批量评估
4. 不把这组结果称作 official benchmark AP
5. 评估结果除汇总指标外，还必须能回溯每个测试样本中每个预测 grasp 的 `collision` 与 `valid_contact`
6. 汇总统计中应至少额外报告：
   - collision grasp ratio
   - non-empty closing region ratio
   - collision-free and valid-contact ratio
7. 上述三个比例指标需要对 `train` 和 `test` 两个 split 分别输出，不能只保留混合总表
8. 逐 grasp 诊断建议同时落 `jsonl` 和 `csv`，便于后续脚本分析和人工抽查
```

------

## Phase 16：可视化实现顺序

可视化不要最后做，要伴随每个阶段。

### 16.1 depth cloud 可视化

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_depth_cloud \
  scene_id=0 ann_id=0
```

显示：

```text
RGB
Depth colormap
Scene point cloud
```

### 16.2 object crop 可视化

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_object_crop \
  scene_id=0 ann_id=0 object_id=3
```

显示：

```text
full scene cloud 灰色
object crop 彩色
local frame axes
```

### 16.3 GT grasp 可视化

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_gt_grasp \
  scene_id=0 ann_id=0 object_id=3
```

显示：

```text
object points
positive GT grasps
按 score/friction 着色
```

### 16.4 sampler prediction 可视化

```bash
python -m grasp6d_real.scripts.visualize \
  --config-name visualization/vis_prediction \
  checkpoint=...
```

第一版 `vis_prediction` 不再只停留在“看若干 sampled grasps”，而是要做成与现有 debug panel 风格一致的四联窗口。固定展示四个 panel：

```text
1. Scene Cloud
2. Local Object Cloud + top-K predicted grasps
3. Local Object Cloud + best predicted grasp
4. Scene Cloud + best predicted grasp for current object
```

含义要求：

```text
panel 1:
  使用整帧 scene point cloud，相机坐标系

panel 2:
  使用当前 object crop 的 local point cloud
  叠加 policy 输出的 top-K grasps
  夹爪几何由预测 `width` 和给定 `height/depth` 展开

panel 3:
  使用当前 object crop 的 local point cloud
  只显示排序后的最优预测 grasp
  便于检查单抓取姿态、开口宽度和手指间距

panel 4:
  使用整帧 scene point cloud
  只显示当前 object 的最优预测 grasp
  该抓取必须先从 local frame 通过 `T_local_to_cam` 变换到 camera frame 后再渲染
```

也就是说，`vis_prediction` 至少要同时走两套坐标：

```text
local/object frame:
  panel 2, panel 3

camera/scene frame:
  panel 1, panel 4
```

这里最后一个 panel 不能直接复用 local grasp 几何，必须显式做：

```python
T_grasp_cam = T_local_to_cam @ T_grasp_local
```

再按 `camera frame` 重新生成夹爪可视化几何，否则会出现“物体局部图里正确、场景图里漂移”的假阳性。

为了与当前实现保持一致，交互和排版风格建议直接复用已有 `debug_panels.py` 的模式：

```text
1. 顶部保留 Scene / Frame / Object 选择器与 Reload
2. 四个 panel 都支持独立 Capture
3. 标题栏显示 scene/frame/object、top-K 数量、best grasp 分数等摘要
4. 背景、点大小、mesh 材质风格与现有 GT/debug panel 一致
```

夹爪形状要求：

```text
1. 平移与旋转来自模型预测 grasp pose
2. finger spacing 来自模型预测 `width`
3. `height`、`depth` 由配置给定，不从网络预测
4. 所有 panel 使用同一组 `width/depth/height` 展开规则
```

如果没有可直接复用的 CAD 模型，第一版也至少要保证基于 Franka 参数化几何生成出的 mesh/line-set 与 evaluator/control-point 使用的几何定义一致。

### 16.5 Franka 夹爪 mesh 渲染可视化

除四联 panel 外，还需要一个更聚焦的渲染视图，用于看“物体点云 + Franka 夹爪模型”：

```text
object point cloud
+ rendered franka gripper mesh at predicted pose
```

目标不是只画 control points，而是要看到具备真实手指厚度/掌部结构的 Franka 夹爪形状。最少要求：

```text
1. 夹爪模型开口宽度由预测 `width` 控制
2. 夹爪朝向与平移由最优预测 grasp 决定
3. 渲染坐标系至少支持 local object frame
4. 如同时提供 scene frame 版本，必须复用同一 `local->camera` 变换
```

建议提供单独截图产物，例如：

```text
outputs/vis_prediction/
  scene_0000_0000_object_015_panel_scene_best.png
  scene_0000_0000_object_015_panel_object_topk.png
  scene_0000_0000_object_015_panel_object_best.png
  scene_0000_0000_object_015_panel_franka_mesh.png
```

建议每个训练 epoch 保存固定样本图：

```text
outputs/.../media/epoch_0001_sample_0000.png
outputs/.../media/epoch_0001_sample_0000.ply
```

------

## 17. 最推荐的实际实现顺序

最终按这个顺序写代码：

```text
1. configs + BaseWorkspace
2. build_index.py
3. depth_to_cloud.py
4. object_crop.py
5. open3d_vis.py
6. label_adapter.py
7. debug_single_sample.py
8. preprocess_graspnet.py
9. cvae_sampler_dataset.py
10. pointnet_encoder.py
11. rotation_6d.py
12. cvae_sampler.py
13. cvae_loss.py
14. train_cvae_sampler_workspace.py
15. evaluator_dataset.py
16. grasp_evaluator.py
17. train_cvae_evaluator_workspace.py
18. gradient_refiner.py
19. cvae_6dof_policy.py
20. infer_cvae_workspace.py
21. dump_adapter.py
22. eval_adapter.py
23. vis_prediction.py
```

我的建议是：**前 8 步没完全正确之前，不要开始训练模型。** 这个项目真正容易出错的地方不是网络结构，而是 depth scale、camera frame、object id mapping、grasp pose transform 和 GraspGroup dump 格式。
