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
→ GraspNet official evaluation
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
Phase 7: dataset cache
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
  num_workers: 8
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
  predict_width: false
  predict_depth: false
  fixed_height: 0.02
  width_source: graspnet_label
  depth_source: graspnet_label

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

至少需要：

```text
data/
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
    scene_id: int
    ann_id: int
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

g = GraspNet(root=graspnet_root, camera="realsense", split="train")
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

### 5.2 按 object 过滤

```python
def filter_grasps_by_object(
    gg: GraspGroup,
    object_id: int,
) -> GraspGroup:
    ...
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
total: 9D
```

即：

```python
grasp_vec = [tx, ty, tz, r6d_0, ..., r6d_5]
```

`width/depth/height` 仍然作为标签属性保存，供 dump、可视化和后处理使用；但 sampler/evaluator/refiner 的网络输入输出只使用 6-DOF 位姿本身。这样更接近原始 6-DOF GraspNet。`height` 可以先固定为 `0.02`，dump 时再补上。

验收标准：

```text
1. local grasp 转回 camera frame 后，与 API 原始 grasp 可视化重合
2. width/depth 标签与原始 API 一致，并能在 dump 时正确带回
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
      num_points: 2048
      method: random_then_fps
      repeat_if_less: true
```

建议先实现随机采样，再实现 FPS。因为 FPS 不是最关键瓶颈，先跑通更重要。

输出：

```python
points_local: [2048, 3]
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

## Phase 7：dataset cache

不要训练时每次从 png + API 动态生成。建议先预处理成 cache。

实现：

```text
grasp6d_real/graspnet/cache_writer.py
```

第一版可用 `.npz` shard，后面再换 zarr/hdf5。

目录：

```text
data/cache/
  graspnet_realsense_object_cvae_v1/
    meta.json
    index.jsonl
    shards/
      shard_000000.npz
      shard_000001.npz
```

每个 sample 保存：

```python
{
  "points_local": float32 [2048, 3],
  "points_cam": float32 [2048, 3],       # optional debug
  "colors": uint8 [2048, 3],             # optional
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
  dataset.cache.name=graspnet_realsense_object_cvae_v1
```

建议 `meta.json` 写入：

```json
{
  "camera": "realsense",
  "depth_scale": 1000.0,
  "num_points": 2048,
  "local_frame": "centroid_identity",
  "grasp_repr": "translation_rot6d",
  "fric_coef_thresh": 0.4,
  "created_by": "preprocess_graspnet.py"
}
```

验收标准：

```text
1. 随机打开 100 个 cache sample 不报错
2. points_local shape 固定
3. grasps_local 非空比例合理
4. 可从 cache 直接可视化 object point cloud + GT grasp
```

------

## Phase 8：dataset / dataloader

### 8.1 CVAE sampler dataset

文件：

```text
grasp6d_real/dataset/cvae_sampler_dataset.py
```

单个训练样本返回：

```python
{
  "points": FloatTensor [N, 3],
  "grasp": FloatTensor [9],
  "all_grasps": FloatTensor [M, 9],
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

返回：

```python
{
  "points": FloatTensor [N, 3],
  "grasp": FloatTensor [9],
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
1. batch 里 points: [B, 2048, 3]
2. sampler batch 里 grasp: [B, 11]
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
        grasp_dim: int = 9,
        latent_dim: int = 2,
    ):
        ...
```

建议拆成与原版角色更接近的三个子模块：

```text
Recognition / posterior:
  q(z | point_cloud, grasp_pose)

Prior:
  p(z) = N(0, I)

Generator / decoder:
  p(grasp_pose | point_cloud, z)
```

如果写成张量形式，可以理解为：

```text
posterior input:
  points: [B, N, 3]
  grasp:  [B, 9] -> tile -> [B, N, 9]
  concat -> [B, N, 12]

decoder input:
  points: [B, N, 3]
  z:      [B, Dz] -> tile -> [B, N, Dz]
  concat -> [B, N, 3 + Dz]
```

输出：

```python
{
  "grasp_pred": [B, 9],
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

更接近原始 6-DOF GraspNet 的做法：
先把预测 grasp 和 GT grasp 都转换成 gripper control points，
再在 control points 上做重建损失。

L_recon = lambda_cp * L_control_point
```

配置：

```yaml
loss:
  control_point_weight: 1.0
  kl_weight: 0.01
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
decoder 生成多组 grasp pose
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

也就是说，evaluator 更接近原始 6-DOF GraspNet：不是单独编码一个 9D grasp 向量再和点云特征拼接，而是先根据候选 grasp 位姿生成 gripper point cloud，把“物体点云 + 夹爪点云”合并后统一判别。这样与后续 gradient refinement 也更一致。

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
```

验收标准：

```text
1. refinement 后 evaluator score 上升
2. grasp 不应整体漂离物体
3. rotation 不产生 NaN
4. 可视化 refinement 前/后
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

模型内部输出 9D：

```text
[t, rot6d]
```

转 GraspNetAPI 17D：

```text
[score, width, height, depth, R(9), t(3), object_id]
```

其中 `width/depth/height` 不由 sampler 预测，而是在生成出的 6-DOF pose 上做一次后处理补回。第一版建议：

```text
对同一 object 的 GT grasp 集合
按 pose distance / control-point distance 找最近邻 GT grasp
继承该 GT 的 width、depth
height 固定 0.02
```

这样既不把网络改成联合回归，也比“直接继承某个采样候选的 width/depth”更自洽，因为推理时 sampler 生成的是新的 pose 样本。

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

文件：

```text
grasp6d_real/graspnet/dump_adapter.py
grasp6d_real/graspnet/eval_adapter.py
```

保存：

```python
from graspnetAPI import GraspGroup

gg = GraspGroup(grasp_array_17d)
gg.save_npy(path)
```

GraspNetAPI 评估文档要求 prediction dump 以 `scene_xxxx/camera/xxxx.npy` 形式组织，并使用 `GraspNetEval` 评估。([GraspnetAPI](https://graspnetapi.readthedocs.io/en/latest/index.html?utm_source=chatgpt.com))

评估命令：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace \
  eval.dump_dir=outputs/cvae_rs_dump \
  eval.camera=realsense
```

配置：

```yaml
eval:
  root: /data/graspnet
  camera: realsense
  split: test
  dump_dir: outputs/cvae_rs_dump
  proc: 8
  mode: seen
```

提醒：

```text
1. train1 内部评估只能作为 debug/validation
2. 官方 AP 需要 test split
3. 如果只对 train scenes dump，不要把结果称作 official test AP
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

显示：

```text
object points
GT grasps
sampled grasps
evaluator top-K
refined grasps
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
