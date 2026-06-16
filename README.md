# grasp6d_real


## 1. 项目介绍   

项目输入为 GraspNet-1Billion 的 RGB-D 场景数据，主线流程如下：

1. 从原始 GraspNet 帧构建 frame index。
2. 将每个物体裁成 object-level 点云样本，并离线预处理为静态 shard 数据集。
3. 用 `PointNet++ + CVAE` 训练抓取生成器（sampler）。
4. 用 `PointNet++` 训练抓取判别器（evaluator）。
5. 在 scene-level 数据上做推理，导出 GraspNet dump。
6. 对导出的结果运行 GraspNet 评估。

当前抓取表示为 `10D = translation(3) + rotation_6d(6) + width(1)`。

## 2. 仓库结构

主线相关目录：

- `grasp6d_real/scripts/`：命令行入口
- `grasp6d_real/workspace/`：训练、推理、评估流程
- `grasp6d_real/model/encoder/pointnet2_encoder.py`：PointNet++ 编码器
- `grasp6d_real/model/cvae/`：CVAE sampler
- `grasp6d_real/model/evaluator/`：抓取 evaluator
- `grasp6d_real/dataset/`：训练/推理数据集封装
- `grasp6d_real/graspnet/`：GraspNet 数据读取、预处理、dump 和评估适配
- `configs/`：Hydra 配置

## 3. 环境依赖

仓库当前没有提供完整的环境文件，主线至少需要这些 Python 包：

- `python>=3.10`
- `torch`
- `numpy`
- `scipy`
- `hydra-core`
- `omegaconf`
- `graspnetAPI`
- `wandb`：可选，仅训练日志
- `open3d`：可选，仅可视化

建议先创建独立环境，再按你的 CUDA / PyTorch 版本安装。

## 4. 数据准备

### 4.1 原始数据默认位置

默认配置假设原始 GraspNet 数据在：

```text
data/graspnet_raw/
```

frame index 默认路径：

```text
data/index/graspnet_realsense_frames.jsonl
```

### 4.2 构建 frame index

```bash
python -m grasp6d_real.scripts.build_index \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --output data/index/graspnet_realsense_frames.jsonl
```

### 4.3 预处理 object-level 点云数据

这一步会把原始 RGB-D + 标注转成训练直接读取的静态数据集：

```bash
python -m grasp6d_real.scripts.preprocess_graspnet \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --index-path data/index/graspnet_realsense_frames.jsonl \
  --output-root data/graspnet_pointcloud \
  --num-points 1024 \
  --fric-coef-thresh 0.4 \
  --outlier-method statistical \
  --outlier-nb-neighbors 20 \
  --outlier-std-ratio 2.0 \
  --num-workers 8 \
  --verify-samples 32
```

输出目录结构：

```text
data/graspnet_pointcloud/
  meta.json
  index.jsonl
  shards/
```

更详细的数据格式说明见 [docs/graspnet_pointcloud_dataset_guide.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/graspnet_pointcloud_dataset_guide.md:1) 和 [docs/processed_dataset_format.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/processed_dataset_format.md:1)。

### 4.4 过滤真实夹爪宽度范围

主线默认训练使用经过宽度过滤的数据，只保留：

```text
0.003 <= width <= 0.08
```

生成命令：

```bash
python -m grasp6d_real.scripts.filter_sampler_width_dataset \
  --input-root data/graspnet_pointcloud \
  --output-root data/graspnet_pointcloud_width_0p003_0p08 \
  --width-min 0.003 \
  --width-max 0.08 \
  --num-workers 8 \
  --overwrite
```

后续 sampler / evaluator 默认都读取：

```text
data/graspnet_pointcloud_width_0p003_0p08/
```

## 5. 训练主线模型

所有入口都使用 Hydra。基本形式：

```bash
python -m grasp6d_real.scripts.train \
  --config-name <config_name> \
  key=value
```

如果想先检查最终配置：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace \
  --cfg job \
  --resolve
```

### 5.1 训练 PointNet++ CVAE sampler

默认训练命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace
```

对应配置：

- workspace: [configs/workspace/train_cvae_sampler_pointnet2_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_sampler_pointnet2_workspace.yaml:1)
- model: [configs/model/cvae_sampler_pointnet2.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/cvae_sampler_pointnet2.yaml:1)
- algorithm: [configs/algorithm/cvae_6dof.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/algorithm/cvae_6dof.yaml:1)

默认输出目录：

```text
outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/
```

常用覆盖：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_sampler_pointnet2_custom \
  logging.wandb.enabled=false
```

### 5.2 训练 PointNet++ evaluator

默认训练命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_pointnet2_workspace
```

对应配置：

- workspace: [configs/workspace/train_cvae_evaluator_pointnet2_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_evaluator_pointnet2_workspace.yaml:1)
- model: [configs/model/grasp_evaluator_pointnet2.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/grasp_evaluator_pointnet2.yaml:1)

默认输出目录：

```text
outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08/
```

常用覆盖：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_pointnet2_workspace \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_evaluator_pointnet2_custom \
  logging.wandb.enabled=false
```

### 5.3 训练输出内容

训练目录通常包含：

- `resolved_config.yaml`：本次运行的完整配置
- `metrics.jsonl`：每个 epoch 的训练/验证指标
- `checkpoints/latest.pt`
- `checkpoints/best.pt`
- `checkpoints/epoch_XXXX.pt`

如果 `workspace.output_dir/checkpoints/latest.pt` 已存在，训练会自动尝试恢复。若想强制从头开始：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace \
  checkpoint.overwrite=true
```

注意：`checkpoint.overwrite=true` 会删除已有输出目录。

## 6. 推理

主线推理入口：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace
```

默认配置文件：

- [configs/workspace/infer_cvae_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/infer_cvae_workspace.yaml:1)

默认会读取：

- sampler checkpoint:
  `outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt`
- evaluator checkpoint:
  `outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08/checkpoints/best.pt`

默认 `dataset.split=train`。如果你要为 GraspNet 测试集导出结果，记得显式覆盖：

```bash
dataset.split=test
```

常用推理命令：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace \
  workspace.device=cuda \
  dataset.split=test \
  inference.scene_ids=[25] \
  inference.max_frames=10 \
  inference.num_grasp_samples=64 \
  inference.top_k=5
```

默认输出目录：

```text
outputs/infer_cvae_pointnet2_rs_width_0p003_0p08/
```

主要输出：

- `frames/`：逐帧推理结果与统计
- `dump/`：GraspNet 评估所需导出结果

## 7. GraspNet 评估

评估入口：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace
```

默认配置文件：

- [configs/workspace/eval_graspnet_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/eval_graspnet_workspace.yaml:1)

评估阶段读取的是 GraspNet dump 目录。实际使用时，通常应显式指定你在推理阶段生成的 `dump/` 路径，而不是依赖配置文件里的预设路径。

评估输出包括：

- scene-level GraspNet 评估结果
- diagnostics 统计
- `summary.json`

如果要评估你自己指定的 dump 目录：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace \
  evaluation.dump_dir=outputs/infer_cvae_pointnet2_rs_width_0p003_0p08/dump \
  evaluation.splits=[test]
```

## 8. 一条最短可复现主线

如果你已经准备好 `data/graspnet_raw/`，主线最短命令链如下：

```bash
python -m grasp6d_real.scripts.build_index \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --output data/index/graspnet_realsense_frames.jsonl

python -m grasp6d_real.scripts.preprocess_graspnet \
  --dataset-root data/graspnet_raw \
  --camera realsense \
  --index-path data/index/graspnet_realsense_frames.jsonl \
  --output-root data/graspnet_pointcloud \
  --num-workers 8

python -m grasp6d_real.scripts.filter_sampler_width_dataset \
  --input-root data/graspnet_pointcloud \
  --output-root data/graspnet_pointcloud_width_0p003_0p08 \
  --width-min 0.003 \
  --width-max 0.08 \
  --num-workers 8 \
  --overwrite

python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace

python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_pointnet2_workspace

python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace

python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace \
  dataset.split=test

python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace \
  evaluation.dump_dir=outputs/infer_cvae_pointnet2_rs_width_0p003_0p08/dump \
  evaluation.splits=[test]
```

## 9. 常见问题

### 9.1 训练启动后报 output_dir 已存在

这是保护机制，避免覆盖旧实验。处理方式二选一：

- 指定新的 `workspace.output_dir`
- 显式设置 `checkpoint.overwrite=true`

### 9.2 不想用 wandb

训练时加：

```bash
logging.wandb.enabled=false
```

### 9.3 只想做小规模 smoke test

例如：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace \
  workspace.device=cpu \
  train.batch_size=4 \
  train.num_workers=0 \
  train.max_epochs=1 \
  logging.wandb.enabled=false \
  logging.progress_bar=false \
  workspace.output_dir=outputs/smoke_cvae_sampler
```

## 10. 相关入口

- 训练入口：`grasp6d_real/scripts/train.py`
- 推理入口：`grasp6d_real/scripts/infer.py`
- 评估入口：`grasp6d_real/scripts/eval_graspnet.py`
- 预处理入口：`grasp6d_real/scripts/preprocess_graspnet.py`
- frame index 构建：`grasp6d_real/scripts/build_index.py`
