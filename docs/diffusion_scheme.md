# Diffusion 支线方案：10D Conditional DDPM Grasp Sampler

[TOC]

## 0. 目标与边界

本支线目标是在现有 CVAE 代码基础上，尽快验证 diffusion sampler 是否能提升 object-level 6-DOF grasp 采样质量。

首版不追求完整复现 GraspGen / GDN 的 SE(3) manifold diffusion，而是先做最小可行版本：

```text
object crop points
→ PointNet condition encoder
→ 10D grasp-space conditional DDPM / DDIM
→ sample [t, rot6d, width]
→ 复用现有 evaluator / gradient refiner / NMS / dump
```

核心约束：

1. 不修改现有 CVAE 主线，新增 diffusion 支线模块。
2. 首版保持 grasp 内部表示为现有 10D `[translation, rot6d, width]`。
3. 首版保持推理接口兼容现有 policy 期望的 `sample(points, num_samples=...)`。
4. 首版复用现有 `CVAESamplerDataset`、PointNet encoder、evaluator、refiner、visualization。
5. 首版只回答一个问题：在同样数据、同样后处理下，diffusion 采样是否比 CVAE prior sampling 更好。

推荐命名：

```text
algorithm: diffusion_6dof
model: diffusion_sampler
workspace: TrainDiffusionSamplerWorkspace
policy: Diffusion6DGraspPolicy 或复用泛化后的 CVAE6DGraspPolicy
```

## 1. 参考论文

### 1.1 主参考：GraspGen

GraspGen: A Diffusion-based Framework for 6-DOF Grasping with On-Generator Training

- arXiv: https://arxiv.org/abs/2507.13097
- project: https://graspgen.github.io/

本支线主要参考它的系统形态：

- object-centric point cloud conditioned grasp generation
- diffusion generator + discriminator / evaluator ranking
- generated grasps 再经过 top-k selection
- on-generator negatives 用于后续 evaluator 强化训练

首版不直接实现它的 Diffusion Transformer 和完整 on-generator training，而是先复用当前 PointNet + MLP 骨架。

### 1.2 算法细节参考：GDN

Grasp Diffusion Network: Learning Grasp Generators from Partial Point Clouds with Diffusion Models in SO(3) x R3

- arXiv HTML: https://arxiv.org/html/2412.08398v1

本支线后续升级参考它的细节：

- partial point cloud conditioned diffusion
- translation diffusion in R3
- rotation diffusion on SO(3)
- DDIM acceleration
- low-temperature sampling
- optional collision guidance

首版暂不实现 SO(3) diffusion。只有当 10D DDPM 出现明显 rotation 不稳定、采样远离物体或 valid ratio 偏低时，再进入 manifold 版本。

### 1.3 支线参考：GraspLDM

GraspLDM: Generative 6-DoF Grasp Synthesis using Latent Diffusion Models

- arXiv: https://arxiv.org/abs/2312.11243
- code: https://github.com/kuldeepbrd1/graspldm

它适合回答另一个问题：如果当前 CVAE reconstruction 很好，但 prior sampling 差，是否可以保留 CVAE decoder，只把 prior 换成 latent diffusion。

本支线首版目标是替换 CVAE sampler，不优先做 latent diffusion。

### 1.4 Baseline 参考：6-DOF GraspNet

6-DOF GraspNet: Variational Grasp Generation for Object Manipulation

- NVIDIA page: https://research.nvidia.com/publication/2019-10_6-dof-graspnet-variational-grasp-generation-object-manipulation

现有代码整体更接近 6-DOF GraspNet 的 `sampler + evaluator + refiner` 结构。diffusion 实验必须和当前 CVAE 在同一 evaluator / refiner / dump / evaluation 条件下比较。

## 2. 当前代码可复用部分

现有主线已经具备 diffusion 支线需要的大部分基础设施。

可直接复用：

- `grasp6d_real/dataset/cvae_sampler_dataset.py`
  - 输出 `points`、`grasp`、`grasp_width`、`grasp_depth`、`grasp_height`、`quality`。
  - 首版 diffusion 仍然每个 object sample 随机取一个 positive grasp。
- `grasp6d_real/dataset/collate.py`
  - batch 组装逻辑可复用。
- `grasp6d_real/model/encoder/pointnet_encoder.py`
  - 作为 object condition encoder。
- `grasp6d_real/model/representation/grasp_repr.py`
  - control points、17D 转换、width/depth/height 几何逻辑可复用。
- `grasp6d_real/common/rotation.py`
  - `rot6d <-> matrix` 与 `project_rotation_6d` 可复用。
- `grasp6d_real/model/evaluator/`
  - diffusion 首版不重新训练 evaluator，先复用当前 evaluator。
- `grasp6d_real/model/refiner/`
  - diffusion 输出 10D 后可直接进入 refiner。
- `grasp6d_real/policy/cvae_6dof_policy.py`
  - 只要 sampler 暴露兼容 `sample()`，推理链路可以最小改动复用。
- `grasp6d_real/workspace/train_cvae_sampler_workspace.py`
  - 训练 loop、checkpoint、wandb、scheduler、ShardBatchSampler 结构可参考复制。

不建议首版复用或保留：

- CVAE posterior encoder。
- KL loss。
- CVAE decoder 的 latent 拼接逻辑。

## 3. 首版算法设计

### 3.1 表示

沿用现有 10D grasp：

```text
g = [tx, ty, tz, r1, r2, r3, r4, r5, r6, width]
```

其中：

- `translation`: object local frame 下的抓取平移。
- `rot6d`: rotation matrix 前两列的 6D 表示。
- `width`: gripper opening width。

首版 diffusion 在归一化后的 10D 欧氏空间中训练。

推理输出后必须做投影与裁剪：

```text
rot6d = project_rotation_6d(rot6d)
width = clamp(width, width_min, width_max)
nan / inf = nan_to_num
```

### 3.2 归一化

Diffusion 对不同维度尺度敏感，首版必须显式归一化。

推荐字段：

```yaml
normalization:
  translation:
    mode: dataset_std
    eps: 1.0e-6
  rotation_6d:
    mode: none
  width:
    mode: fixed_scale
    scale: 0.08
```

推荐实现：

- translation:
  - 从 train split 统计 `mean` 与 `std`。
  - 或首版使用 object local frame 下全局固定 scale，例如 `0.10`。
  - 更推荐先实现 dataset stats，避免不同数据尺度下 schedule 不稳定。
- rotation_6d:
  - 不做 z-score。
  - 扩散过程允许它 temporarily invalid，最终投影回合法 rotation。
- width:
  - `width_norm = width / 0.08` 或 `(width - mean) / std`。
  - 推理后反归一化并 clamp。

需要保存 normalization stats：

```text
outputs/train_diffusion_sampler_rs/normalization.json
```

checkpoint 内也应保存一份 stats，确保推理不依赖外部文件状态。

### 3.3 Forward diffusion

使用标准 DDPM：

```text
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
eps ~ N(0, I)
```

首版 objective：

```text
loss = mse(eps_pred, eps)
```

推荐 schedule：

```yaml
diffusion:
  num_train_timesteps: 1000
  beta_schedule: cosine
  prediction_type: epsilon
```

首版不加 classifier guidance、collision guidance、control-point auxiliary loss。等 baseline 跑通后再扩展。

### 3.4 Denoiser 结构

首版用 PointNet condition + MLP denoiser。

输入：

```text
points: [B, N, 3]
x_t: [B, 10]
timestep: [B]
```

流程：

```text
object_feature = PointNetEncoder(points)             # [B, F]
t_emb = SinusoidalTimeEmbedding(timestep)            # [B, T]
x_emb = MLP(x_t)                                     # [B, H]
hidden = concat(object_feature, t_emb, x_emb)
eps_pred = ResMLP(hidden)                            # [B, 10]
```

推荐首版配置：

```yaml
model:
  encoder:
    _target_: grasp6d_real.model.encoder.pointnet_encoder.PointNetEncoder
    hidden_dims: [64, 64, 64, 128]
    global_feature_dim: 1024
    use_batch_norm: true
    enable_input_transform: true
    enable_feature_transform: true
  grasp_dim: 10
  time_embedding_dim: 128
  grasp_embedding_dim: 128
  denoiser_hidden_dims: [1024, 512, 512, 256]
```

首版不需要 transformer。PointNet + MLP 足够验证 diffusion 是否值得继续推进。

### 3.5 Sampling

训练使用 `T=1000`，推理首版建议支持两种 sampler：

```yaml
sampling:
  method: ddim
  num_inference_steps: 50
  eta: 0.0
```

推荐执行顺序：

1. 先实现 DDPM full-step sampling，用于正确性验证。
2. 再实现 DDIM 50 steps，用于常规可视化。
3. 再试 DDIM 20 steps，看速度与质量折中。

采样接口保持：

```python
sampler.sample(points, num_samples=64) -> Tensor[num_samples, 10]
sampler.sample(points_batch, num_samples=64) -> Tensor[B, num_samples, 10]
```

这样 policy 后处理逻辑不用大改。

## 4. 推荐目录结构

新增文件建议：

```text
configs/
  algorithm/
    diffusion_6dof.yaml
  model/
    diffusion_sampler.yaml
  workspace/
    train_diffusion_sampler_workspace.yaml
    train_diffusion_sampler_overfit_workspace.yaml

grasp6d_real/
  model/
    diffusion/
      __init__.py
      noise_schedule.py
      time_embedding.py
      grasp_normalizer.py
      grasp_denoiser.py
      diffusion_sampler.py
      diffusion_loss.py
  workspace/
    train_diffusion_sampler_workspace.py
  policy/
    diffusion_6dof_policy.py  # 可选；也可先泛化现有 policy

tests/
  test_diffusion_schedule.py
  test_diffusion_grasp_normalizer.py
  test_diffusion_sampler.py
  test_train_diffusion_sampler_workspace.py
```

如果想更小改动，首版可以不新增 policy，只让现有 policy 接受 duck-typed sampler：

```text
任何 sampler 只要有 sample(points, num_samples) 就可接入 policy。
```

## 5. 训练 workspace 设计

`TrainDiffusionSamplerWorkspace` 建议复制 `TrainCVAESamplerWorkspace` 的工程结构，但替换 `_forward_batch()`。

CVAE 当前逻辑：

```text
output = model(points, grasp=grasp)
loss = reconstruction + kl
```

Diffusion 逻辑：

```text
x0 = normalizer.normalize(batch["grasp"])
t = randint(0, T, [B])
eps = randn_like(x0)
xt = q_sample(x0, t, eps)
eps_pred = model(points, xt, t)
loss = mse(eps_pred, eps)
```

建议日志：

```text
train/loss
train/eps_mse
train/x0_l1
train/translation_l1_x0
train/width_l1_x0
train/control_point_distance_x0
train/lr
val/loss
val/eps_mse
val/x0_l1
val/translation_l1_x0
val/width_l1_x0
val/control_point_distance_x0
```

其中 `x0_*` 是从 `eps_pred` 反推 `x0_pred` 后计算的监控指标，不一定参与 loss。

### 5.1 x0 监控指标

根据 DDPM 公式反推：

```text
x0_pred = (x_t - sqrt(1 - alpha_bar_t) * eps_pred) / sqrt(alpha_bar_t)
```

然后：

1. 反归一化 `x0_pred`。
2. project `rot6d`。
3. clamp `width`。
4. 与 batch GT grasp 计算：
   - translation L1
   - width L1
   - control-point distance

这些指标用于判断模型是否学到几何关系，比 raw eps MSE 更容易和 CVAE 训练日志对齐。

## 6. 推理与评估

### 6.1 推理路径

首版目标是复用当前 policy：

```text
diffusion sampler.sample(points, num_samples)
→ project rotation / clamp width
→ evaluator score
→ top-k
→ optional gradient refiner
→ local-to-camera
→ GraspGroup
→ NMS
```

关键点：

- diffusion sampler 自己应该输出已经反归一化、投影、clamp 后的 10D grasp。
- policy 仍可再次 `_project_grasps()`，双保险。
- evaluator/refiner 不需要知道 grasp 来自 CVAE 还是 diffusion。

### 6.2 采样数量

建议配置：

```yaml
sampler:
  num_grasps_per_object: 64
```

实验时逐步增加：

```text
64 → 128 → 256 → 512
```

Diffusion 的主要优势通常来自候选分布质量和多样性。只采样很少候选时，可能体现不出优势。

### 6.3 对比实验

最小对比矩阵：

| ID | Sampler | Evaluator | Refiner | num samples | 目的 |
| --- | --- | --- | --- | --- | --- |
| E01 | CVAE | off | off | 64 | 当前 sampler 直出 baseline |
| E02 | CVAE | on | off | 64 | 当前 evaluator 排序 baseline |
| E03 | CVAE | on | on | 64 | 当前完整 pipeline baseline |
| E04 | Diffusion DDIM 50 | off | off | 64 | diffusion 直出质量 |
| E05 | Diffusion DDIM 50 | on | off | 64 | evaluator 后 diffusion 质量 |
| E06 | Diffusion DDIM 50 | on | on | 64 | diffusion 完整 pipeline |
| E07 | Diffusion DDIM 20 | on | on | 64 | 加速采样质量 |
| E08 | Diffusion DDIM 50 | on | on | 256 | 多候选收益 |

推荐优先看：

- visualization panels
- evaluator top-k score
- GT nearest control-point distance
- GraspNet dump/eval 指标
- collision / valid-contact 诊断

不要用 diffusion training loss 和 CVAE training loss 直接比。

## 7. 验收标准

### 7.1 单元测试验收

必须满足：

1. noise schedule shape 正确，alpha / alpha_bar 单调合理。
2. normalizer normalize / unnormalize 往返误差小。
3. denoiser forward 输出 `[B, 10]`。
4. diffusion loss 可 backward，无 NaN。
5. sampler.sample 输出 shape 正确。
6. sample 输出 after projection:
   - finite ratio = 100%
   - width 在合法范围内
   - rotation matrix orthogonality error 可接受

### 7.2 Overfit 验收

在 16 个 object crop 上：

- `train/loss` 明显下降。
- `x0_control_point_distance` 明显下降。
- visualization 中预测 grasp 逐渐贴近 GT grasp。
- 采样输出不是所有 object 都塌缩到同一个 grasp。

### 7.3 Smoke train 验收

在小规模真实 shard 上：

- 训练和验证均可完整跑完。
- checkpoint 可保存和 resume。
- wandb / metrics.jsonl 正常。
- `sample()` 可加载 best checkpoint 做可视化。

### 7.4 Full train 验收

全量或目标子集训练后：

- diffusion 完整 pipeline 至少在以下一项超过 CVAE baseline：
  - evaluator top-k score
  - GT nearest control-point distance
  - GraspNet local eval AP
  - collision-free and valid-contact ratio
  - 人工可视化质量
- 如果没有超过，也必须能定位失败原因：
  - denoising 没学好
  - 归一化不合理
  - 采样步数不足
  - evaluator 对 diffusion 分布不适配
  - 10D 欧氏 rotation diffusion 不稳定

## 8. 后续升级路线

### 8.1 DDIM 与采样加速

首版 DDPM 跑通后，优先实现 DDIM。

目标：

```text
1000-step DDPM → 50-step DDIM → 20-step DDIM
```

比较速度、valid ratio、top-k score。

### 8.2 x0 auxiliary geometry loss

如果 eps MSE 下降但 grasp 几何质量不明显改善，可以加小权重辅助项：

```text
loss = eps_mse + lambda_cp * control_point_loss(x0_pred, x0_gt)
```

建议：

```yaml
loss:
  x0_control_point_weight: 0.05
```

注意：辅助项只作为第二轮实验，不要在 baseline 首版加入。

### 8.3 On-generator evaluator

如果 diffusion 采样多样但 evaluator 排序不可靠，参考 GraspGen 做 generated negatives：

```text
trained diffusion sampler
→ train objects 上每个 object 采样 K 个 generated grasps
→ 用 GT nearest / collision / oracle 打标签
→ 训练 evaluator
→ 再评估 diffusion + new evaluator
```

这是 diffusion 支线最重要的第二阶段。

### 8.4 SO(3) x R3 diffusion

如果 10D diffusion 的主要问题来自 rotation invalid、姿态抖动或投影后质量下降，再参考 GDN 做 manifold 版本：

```text
translation: R3 DDPM
rotation: SO(3) diffusion / tangent score
width: R1 DDPM or regression
```

这一步复杂度较高，应在 10D baseline 和 on-generator evaluator 后再做。

### 8.5 Latent diffusion prior

如果当前 CVAE reconstruction 明显好于 diffusion x0 reconstruction，但 CVAE prior sampling 差，可以开 GraspLDM 支线：

```text
freeze CVAE decoder
encode GT grasp to latent z
train diffusion prior p(z | points)
sample z by diffusion
decode grasp by existing decoder
```

这不是首选替换路线，但实现风险低，适合作为 fallback。

## 9. 推荐推进顺序

```text
Sprint D0: 文档、配置、任务板
Sprint D1: noise schedule、time embedding、normalizer、denoiser 单测
Sprint D2: diffusion sampler forward/loss/sample 单测
Sprint D3: TrainDiffusionSamplerWorkspace overfit
Sprint D4: visualization 接入 diffusion checkpoint
Sprint D5: CVAE vs diffusion 小规模对比
Sprint D6: DDIM 加速与 num_samples 扫描
Sprint D7: full train 与 GraspNet eval
Sprint D8: on-generator evaluator 或 SO(3) diffusion 升级
```

首个可验收结果应是：

```text
python -m grasp6d_real.scripts.train --config-name workspace/train_diffusion_sampler_overfit_workspace
```

能在 16 个 object crop 上稳定 overfit，并能用可视化面板看见 diffusion sample grasp。
