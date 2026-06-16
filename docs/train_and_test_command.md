# Sampler / Evaluator 训练、推理与评估命令

本文档说明当前仓库中 sampler、evaluator 的训练入口，以及推理 / GraspNet 评估入口的运行方式和常用可传参数。

所有入口都使用 Hydra 配置系统。命令行中 `--config-name` 选择配置文件，后面的 `key=value` 用于覆盖配置项。

运行前建议先进入项目根目录并激活环境：

```bash
cd /home/waterbear/User_XEX/Projects/grasp6d_real
conda activate graspnet
```

默认训练数据来自预处理后的 object-level 数据。Sampler / evaluator 训练默认使用真实夹爪 width-clean 版本：

```text
data/graspnet_pointcloud_width_0p003_0p08/
```

该目录由 `data/graspnet_pointcloud/` 过滤得到，只保留 `0.003 <= width <= 0.08` 的正样本 grasp，不会修改原始 processed 数据。若该目录不存在，先生成：

```bash
python -m grasp6d_real.scripts.filter_sampler_width_dataset \
  --input-root data/graspnet_pointcloud \
  --output-root data/graspnet_pointcloud_width_0p003_0p08 \
  --width-min 0.003 \
  --width-max 0.08 \
  --num-workers 8 \
  --overwrite
```

如果磁盘空间充足并优先考虑生成速度，可关闭 npz 压缩：

```bash
python -m grasp6d_real.scripts.filter_sampler_width_dataset \
  --input-root data/graspnet_pointcloud \
  --output-root data/graspnet_pointcloud_width_0p003_0p08 \
  --width-min 0.003 \
  --width-max 0.08 \
  --num-workers 8 \
  --no-compress \
  --overwrite
```

如果 `data/graspnet_pointcloud/` 不存在，需要先完成预处理；数据格式见：

- [processed_dataset_format.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/processed_dataset_format.md:1)
- [graspnet_pointcloud_dataset_guide.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/graspnet_pointcloud_dataset_guide.md:1)
- [generated_evaluator_dataset.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/generated_evaluator_dataset.md:1)

## 1. Hydra 参数规则

脚本本身没有 argparse 参数，除 Hydra 的通用参数外，业务参数都来自配置覆盖。

基本格式：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  train.max_epochs=50 \
  workspace.device=cuda
```

常用 Hydra 参数：

- `--config-name <name>`：选择 `configs/` 下的配置。比如 `workspace/train_cvae_sampler_workspace` 对应 [configs/workspace/train_cvae_sampler_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_sampler_workspace.yaml:1)。
- `--cfg job`：只打印合成后的 job 配置，不真正运行。
- `--resolve`：和 `--cfg job` 配合使用，打印插值解析后的配置。
- `key=value`：覆盖已有配置项，例如 `train.batch_size=16`。
- `+key=value`：新增配置项。普通已有项不需要加 `+`。

建议在不确定配置是否正确时先运行：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  --cfg job \
  --resolve
```

Hydra 的 `hydra.run.dir` 在本项目配置中固定为 `.`，脚本不会自动切换到 Hydra 的时间戳目录；真实输出目录由 `workspace.output_dir` 控制。

## 2. 训练 CVAE Sampler

### 2.1 默认训练命令

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace
```

默认配置：

- workspace 配置：[configs/workspace/train_cvae_sampler_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_sampler_workspace.yaml:1)
- dataset 配置：[configs/dataset/graspnet_realsense_object.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_object.yaml:1)
- model 配置：[configs/model/cvae_sampler.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/cvae_sampler.yaml:1)
- algorithm 配置：[configs/algorithm/cvae_6dof.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/algorithm/cvae_6dof.yaml:1)

默认输出目录：

```text
outputs/train_cvae_sampler_rs/
```

默认 sampler 数据目录：

```text
data/graspnet_pointcloud_width_0p003_0p08/
```

默认 sampler width 处理：

- 训练正样本只从 `0.003 <= GT width <= 0.08` 的 grasp 中采样。
- `model.width_min=0.003`，`model.width_max=0.08`。
- Decoder 最后一维 raw width 经过 sigmoid 映射到 `[0.003, 0.08]`，训练和推理使用同一输出参数化。

默认会写出：

- `resolved_config.yaml`：本次运行解析后的完整配置。
- `metrics.jsonl`：每个 epoch 的 train / val 指标。
- `checkpoints/latest.pt`：最近一次 checkpoint。
- `checkpoints/best.pt`：按 `checkpoint.monitor` 判断出的最优 checkpoint。
- `checkpoints/epoch_XXXX.pt`：每隔 `train.save_interval` 个 epoch 保存一次。
- `wandb_run_id.txt`：仅 sampler 且启用 wandb 时写出，用于断点续接同一个 wandb run。

Sampler 训练当前计算的主要指标：

- `train/loss` / `val/loss`：总损失。
- `reconstruction_loss`：抓取表示重建损失。
- `kl_loss`：CVAE KL 项。
- `translation_l1`：预测平移与 GT 平移的 L1 距离。
- `width_l1`：预测夹爪开口宽度与 GT 宽度的 L1 距离。
- `control_point_distance`：由 pose + width 展开的夹爪控制点平均距离。
- `train/lr`：当前学习率。

### 2.2 常用训练命令

使用 width-clean 数据集从头训练当前真实夹爪 sampler：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  model.width_min=0.003 \
  model.width_max=0.08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_sampler_rs_width_0p003_0p08 \
  checkpoint.overwrite=true
```

关闭 wandb、关闭进度条，并指定输出目录：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  workspace.output_dir=outputs/train_cvae_sampler_no_wandb \
  logging.wandb.enabled=false \
  logging.progress_bar=false
```

使用 CPU 小规模试跑：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  workspace.device=cpu \
  train.batch_size=4 \
  train.num_workers=0 \
  train.max_epochs=1 \
  train.log_interval=1 \
  logging.wandb.enabled=false \
  logging.progress_bar=false \
  workspace.output_dir=outputs/smoke_cvae_sampler
```

从显式 checkpoint 恢复：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  checkpoint.resume_path=outputs/train_cvae_sampler_rs/checkpoints/latest.pt
```

Sampler workspace 还有自动恢复行为：如果 `workspace.output_dir/checkpoints/latest.pt` 已存在，且没有设置 `checkpoint.overwrite=true`，会自动从该 checkpoint 恢复。

重新覆盖同一个输出目录并从头训练：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  workspace.output_dir=outputs/train_cvae_sampler_rs \
  checkpoint.overwrite=true
```

注意：`checkpoint.overwrite=true` 会删除已有 `workspace.output_dir`。

### 2.3 Sampler overfit 验证命令

用于检查训练管线是否能在少量 object crop 上记住训练样本：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_overfit_workspace \
  workspace.output_dir=outputs/debug_overfit_cvae_sampler
```

overfit 配置文件：
[configs/workspace/train_cvae_sampler_overfit_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_sampler_overfit_workspace.yaml:1)

该配置的关键差异：

- `train.overfit=true`
- `train.overfit_num_samples=16`
- `train.overfit_split=train`
- `train.batch_size=4`
- `optimizer.lr=1.0e-3`
- `scheduler.name=none`
- `loss.kl_weight=0.0`
- 使用更小的 encoder / posterior / decoder hidden dims。

历史验证结果见：
[sampler_overfit_t24.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/sampler_overfit_t24.md:1)

## 3. 训练 Grasp Evaluator

### 3.1 默认训练命令

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace
```

默认配置：

- workspace 配置：[configs/workspace/train_cvae_evaluator_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_evaluator_workspace.yaml:1)
- dataset 配置：[configs/dataset/graspnet_realsense_object.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_object.yaml:1)
- model 配置：[configs/model/grasp_evaluator.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/grasp_evaluator.yaml:1)

默认输出目录：

```text
outputs/train_cvae_evaluator_rs_regularized/
```

默认 evaluator 数据目录：

```text
data/graspnet_pointcloud_width_0p003_0p08/
```

这会让 evaluator 的 GT positive 与 sampler 保持同一真实夹爪可执行 width 范围。Evaluator 仍会按 `dataset.negative_ratio` 和 `dataset.hard_negative_ratio` 构造 synthetic negatives。

默认会写出：

- `resolved_config.yaml`
- `metrics.jsonl`
- `checkpoints/latest.pt`
- `checkpoints/best.pt`
- `checkpoints/epoch_XXXX.pt`

Evaluator 训练当前计算的主要指标：

- `train/loss` / `val/loss`：总二分类损失。
- `bce_loss`：binary cross entropy loss。
- `accuracy`：以 score >= 0.5 为正类的准确率。
- `positive_rate`：当前 batch / epoch 中正样本比例。
- `auc`：正负样本 score 排序 AUC；若缺少正类或负类则为 `nan`。
- `score_mean`：预测 score 均值。
- `train/lr`：当前学习率。

### 3.2 常用训练命令

使用 width-clean 数据集从头训练当前真实夹爪 evaluator：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_evaluator_rs_width_0p003_0p08 \
  checkpoint.overwrite=true
```

GPU 训练并指定输出目录：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_evaluator_cuda
```

CPU 小规模试跑：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  workspace.device=cpu \
  train.batch_size=4 \
  train.num_workers=0 \
  train.max_epochs=1 \
  train.log_interval=1 \
  workspace.output_dir=outputs/smoke_cvae_evaluator
```

从 checkpoint 恢复：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  checkpoint.resume_path=outputs/train_cvae_evaluator_rs_regularized/checkpoints/latest.pt
```

Evaluator workspace 也支持自动恢复：如果 `workspace.output_dir/checkpoints/latest.pt` 已存在，且没有设置 `checkpoint.overwrite=true`，会自动从该 checkpoint 恢复。

### 3.3 Evaluator overfit 验证命令

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_overfit_workspace \
  workspace.output_dir=outputs/debug_overfit_cvae_evaluator
```

overfit 配置文件：
[configs/workspace/train_cvae_evaluator_overfit_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/train_cvae_evaluator_overfit_workspace.yaml:1)

该配置的关键差异：

- `train.overfit=true`
- `train.overfit_num_samples=8`
- `train.overfit_split=train`
- `train.batch_size=8`
- `optimizer.lr=1.0e-3`
- `scheduler.name=none`
- 使用更小的 encoder / evaluator hidden dims。
- `model.dropout=0.0`

历史验证结果见：
[evaluator_overfit_t27.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/evaluator_overfit_t27.md:1)

## 4. 推理脚本

当前推理入口：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace
```

配置文件：
[configs/workspace/infer_cvae_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/infer_cvae_workspace.yaml:1)

当前实现状态：`InferCVAEWorkspace` 会加载 sampler checkpoint，并按配置可选加载 evaluator / gradient refiner；workspace 遍历 scene-level dataset，对每帧内各物体做 crop、预测、合并和 NMS，然后保存逐帧报告、逐帧 grasp npy 和 GraspNetAPI 兼容 dump。

常用 smoke 命令：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace \
  workspace.output_dir=outputs/infer_cvae_smoke
```

常用推理参数：

- `workspace.output_dir`：推理 workspace 输出目录；默认 `outputs/infer_cvae_rs`。
- `workspace.seed`：随机种子。
- `workspace.device`：运行设备，常用 `cpu` 或 `cuda`。
- `inference.sampler_checkpoint`：CVAE sampler checkpoint。
- `inference.evaluator_checkpoint`：CVAE evaluator checkpoint；`selection_mode=evaluator` 或开启 refiner 时需要。
- `inference.scene_ids` / `inference.frame_ids` / `inference.object_ids` / `inference.max_frames`：推理范围过滤。
- `inference.num_grasp_samples`：每个物体采样的候选 grasp 数。
- `inference.top_k`：每个物体最终保留的 top-K grasp 数。
- `inference.save_grasp_npy`：是否保存 `frames/*_grasps.npy`。
- `inference.save_dump`：是否保存 GraspNetAPI 兼容 dump。
- `inference.dump_dir`：dump 输出目录；为 `null` 时写到 `${workspace.output_dir}/dump`。
- `dataset.*`：默认使用 scene-level 配置 [configs/dataset/graspnet_realsense_scene.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_scene.yaml:1)。

完整推理命令示例：

```bash
python -m grasp6d_real.scripts.infer \
  --config-name workspace/infer_cvae_workspace \
  workspace.device=cuda \
  workspace.output_dir=outputs/infer_cvae_rs_width_0p003_0p08 \
  inference.sampler_checkpoint=outputs/train_cvae_sampler_rs_width_0p003_0p08/checkpoints/best.pt \
  inference.evaluator_checkpoint=outputs/train_cvae_evaluator_rs_width_0p003_0p08/checkpoints/best.pt \
  inference.top_k=50 \
  inference.dump_dir=outputs/cvae_rs_width_0p003_0p08_dump
```

推理输出结构：

```text
outputs/infer_cvae_rs/
  resolved_config.yaml
  summary.json
  frames/
    scene_0025_realsense_0000_report.json
    scene_0025_realsense_0000_grasps.npy
  dump/
    scene_0025/
      realsense/
        0000.npy
```

## 5. GraspNet 评估脚本

当前评估入口：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace
```

配置文件：
[configs/workspace/eval_graspnet_workspace.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/workspace/eval_graspnet_workspace.yaml:1)

`EvalGraspNetWorkspace` 会读取 GraspNet dump 目录下的 `scene_xxxx/realsense/xxxx.npy` 预测结果。默认使用 `train_cvae_sampler_pointnet2_rs_width_0p003_0p08` 对应的 train/test 推理 dump，分别评估 `train` 和 `test` split，并把每个 split 的结果稳定落到 `splits/<split>/`。`test` split 默认对 `scene_0025` 到 `scene_0029` 调用 `GraspNetEval.eval_scene`，保存 scene-level accuracy 与 `scene_summary.json`；两个 split 都会基于 scene RGB-D 点云导出逐 grasp 的碰撞和 closing-region 诊断。

默认输出目录：

```text
outputs/eval_graspnet_pointnet2_rs_width_0p003_0p08/
  summary.json
  splits/
    train/
      summary.json
      diagnostics/
        dataset_summary.json
        grasps.jsonl
        summary.json
    test/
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

当前可运行的 smoke 命令：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace \
  workspace.output_dir=outputs/eval_graspnet_smoke \
  evaluation.splits=[test] \
  evaluation.dump_dir=outputs/infer_cvae_sampler_direct_pointnet2_rs_width_0p003_0p08_test/dump \
  evaluation.run_scene_eval=false \
  evaluation.export_diagnostics=true \
  evaluation.scene_ids=[25] \
  evaluation.max_frames=1 \
  evaluation.diagnostics.allow_missing=true
```

完整本地评估命令：

```bash
python -m grasp6d_real.scripts.eval_graspnet \
  --config-name workspace/eval_graspnet_workspace
```

常用评估参数：

- `workspace.output_dir`：评估 workspace 输出目录；默认 `outputs/eval_graspnet_pointnet2_rs_width_0p003_0p08`。
- `workspace.seed`：随机种子。
- `workspace.device`：运行设备；评估适配层主要使用 CPU 和 GraspNetAPI。
- `evaluation.splits`：批量评估的 split 列表；默认 `[train, test]`。
- `evaluation.dump_dirs`：按 split 指定预测 dump 目录；默认指向 `outputs/infer_cvae_sampler_direct_pointnet2_rs_width_0p003_0p08_train/dump` 和 `outputs/infer_cvae_sampler_direct_pointnet2_rs_width_0p003_0p08_test/dump`。
- `evaluation.dump_dir`：单一 dump 目录覆盖；设置后会作为所有 split 的 dump 根目录，适合 smoke 或只跑一个 split。
- `evaluation.scene_ids`：全局 scene 过滤；默认 `null`。
- `evaluation.scene_ids_by_split`：按 split 指定 scene 过滤；默认 train 为 `null`，test 为 `[25, 26, 27, 28, 29]`。
- `evaluation.run_scene_eval`：是否调用官方 `GraspNetEval.eval_scene`。
- `evaluation.export_diagnostics`：是否导出逐 grasp 诊断。
- `evaluation.top_k`：官方 scene evaluation 的 TOP_K，默认 `50`。
- `evaluation.max_width`：传给 `GraspNetEval.eval_scene` 的最大夹爪宽度，默认 `0.1`。
- `evaluation.max_frames` / `evaluation.max_frames_by_split`：诊断导出的最大 frame 数；只影响本地诊断，不改变官方 `eval_scene` 的 256 帧遍历。`max_frames=0` 会写出空诊断汇总，适合 smoke。
- `evaluation.diagnostics.empty_thresh`：closing region 最小点数阈值。`valid_contact` 使用 `inner_count >= max(1, empty_thresh)` 判断。
- `evaluation.diagnostics.allow_missing`：诊断阶段遇到缺失 dump 时是否按空预测处理。
- `dataset.*`：默认使用 scene-level 配置 [configs/dataset/graspnet_realsense_scene.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_scene.yaml:1)。

诊断汇总指标口径：

- `collision_grasp_ratio = num_collision / num_grasps`
- `non_empty_closing_region_ratio = num_valid_contact / num_grasps`
- `collision_free_and_valid_contact_ratio = num_collision_free_and_valid_contact / num_grasps`

训练集三项指标位于 `splits/train/diagnostics/summary.json`，逐 grasp 明细位于 `splits/train/diagnostics/grasps.jsonl`，frame 级汇总在同一个 summary 的 `frames` 字段中。

## 6. 通用参数说明

### 6.1 workspace

适用于 train / infer / eval。

- `name`：实验名。默认会参与 `workspace.output_dir: outputs/${name}` 的插值。
- `workspace._target_`：Hydra 实例化的 workspace 类。一般不要在命令行覆盖，除非你明确要替换运行逻辑。
- `workspace.output_dir`：输出目录。相对路径会按项目根目录解析。
- `workspace.seed`：随机种子。BaseWorkspace 会在 setup 阶段调用统一 seed 设置。
- `workspace.device`：PyTorch 设备字符串，常用 `cpu`、`cuda`、`cuda:0`。

### 6.2 dataset

object-level 训练默认来自 [configs/dataset/graspnet_realsense_object.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_object.yaml:1)。

- `dataset.name`：数据配置名。
- `dataset.dataset_root`：原始 GraspNet 数据根目录。训练 workspace 当前主要读取 `processed_root`，该项更多用于数据准备和可视化。
- `dataset.camera`：相机名，当前常用 `realsense`。
- `dataset.split`：配置中的默认 split；训练 workspace 实际会显式构造 `train` 和 `val` 两个 split。overfit validation 时会用 `train.overfit_split`。
- `dataset.index_path`：原始帧 index 文件路径。
- `dataset.processed_root`：预处理后的 object-level 数据目录。Sampler / evaluator workspace 都读取此项。当前默认训练目录为 `data/graspnet_pointcloud_width_0p003_0p08`。
- `dataset.sample_level`：样本粒度，训练 sampler / evaluator 使用 `object`，推理 / 评估配置使用 `scene`。

Evaluator 额外使用以下负样本相关参数：

- `dataset.negative_ratio`：构造 evaluator 样本时负样本比例。
- `dataset.hard_negative_ratio`：负样本中 hard negative 的比例。
- `dataset.translation_noise_scale`：扰动正抓取构造负样本时的平移噪声尺度，单位为米。
- `dataset.rotation_noise_scale`：扰动正抓取构造负样本时的旋转噪声尺度，单位按实现中的旋转扰动参数解释。
- `dataset.min_negative_translation`：负样本相对正样本的最小平移扰动。
- `dataset.score_positive_threshold`：GT grasp score 大于该阈值时视为正样本候选。

Evaluator 还可以混合 on-generator hard negatives。先用 sampler checkpoint 生成数据：

```bash
python -m grasp6d_real.scripts.generate_evaluator_hard_negatives \
  --processed-root data/graspnet_pointcloud_width_0p003_0p08 \
  --sampler-checkpoint outputs/train_cvae_sampler_rs_width_0p003_0p08/checkpoints/best.pt \
  --output-root data/graspnet_generated_evaluator \
  --split train \
  --object-batch-size 16 \
  --torch-threads 24 \
  --num-grasps-per-object 32 \
  --max-kept-per-object 4 \
  --target-samples 100000 \
  --shard-size 8192 \
  --max-cached-shards 64 \
  --overwrite
```

再训练 evaluator：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  dataset.generated.enabled=true \
  dataset.generated.root=data/graspnet_generated_evaluator
```

开启后默认不是按 generated 数据量 concat，而是使用 balanced sampler：

```text
50% original GT positive
25% original synthetic negative
25% generated hard negative
```

可调整负样本内部比例：

```bash
dataset.generated.balanced.synthetic_negative_fraction=0.25 \
dataset.generated.balanced.generated_negative_fraction=0.75
```

相关格式和阈值见 [generated_evaluator_dataset.md](/home/waterbear/User_XEX/Projects/grasp6d_real/docs/generated_evaluator_dataset.md:1)。

scene-level 推理 / 评估默认来自 [configs/dataset/graspnet_realsense_scene.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/dataset/graspnet_realsense_scene.yaml:1)。`InferCVAEWorkspace` 和 `EvalGraspNetWorkspace` 都通过该配置读取 frame index、camera、split、scene/frame 过滤参数。

### 6.3 train

适用于 sampler / evaluator 训练。

- `train.batch_size`：DataLoader batch size。
- `train.num_workers`：DataLoader worker 数量。调试时建议设为 `0`，正式训练可增大。
- `train.persistent_workers`：仅 sampler 默认配置中存在。`num_workers > 0` 时让 worker 跨 epoch 保持常驻。
- `train.max_cached_shards`：仅 sampler 当前使用。CVAESamplerDataset 最多缓存的 shard 数量。
- `train.shard_batch_sampler`：仅 sampler 当前使用。为 `true` 且非 overfit 时，按 shard 分组组 batch，减少跨 shard 随机读取。
- `train.max_epochs`：最大训练 epoch 数。
- `train.grad_clip_norm`：梯度裁剪最大范数。设为 `null` 或小于等于 `0` 可等价关闭。
- `train.log_interval`：训练时每隔多少个 batch 打印一次日志；sampler 开进度条时也影响 postfix 更新频率。
- `train.val_interval`：每隔多少个 epoch 跑一次 validation。内部会至少按 `1` 处理。
- `train.save_interval`：每隔多少个 epoch 额外保存 `epoch_XXXX.pt`。`latest.pt` 每个 epoch 都会保存。
- `train.overfit`：是否启用小样本 overfit 模式。开启后 train / val 都会被限制为前 `overfit_num_samples` 个样本；validation split 默认改为 `train.overfit_split`。
- `train.overfit_num_samples`：overfit 模式使用的样本数。
- `train.overfit_split`：overfit validation 使用的 split。默认代码 fallback 为 `train`；overfit 配置文件中显式写为 `train`。

### 6.4 optimizer

适用于 sampler / evaluator 训练。

- `optimizer.name`：优化器名。当前支持 `adamw` 和 `adam`。
- `optimizer.lr`：学习率。
- `optimizer.weight_decay`：权重衰减。

### 6.5 scheduler

适用于 sampler / evaluator 训练。

- `scheduler.name`：学习率调度器。当前支持 `cosine`、`none`、`null`。
- `scheduler.warmup_steps`：`cosine` 调度器的 warmup step 数。学习率先线性 warmup，再进入 cosine decay。

### 6.6 checkpoint

适用于 sampler / evaluator 训练。

- `checkpoint.monitor`：用于判断 best checkpoint 的指标名。默认 `val/loss`。
- `checkpoint.mode`：best 指标方向，支持 `min` 或 `max`。loss 用 `min`，accuracy / AUC 类指标可用 `max`。
- `checkpoint.save_top_k`：配置中存在，但当前训练实现没有真正维护 top-k 列表；当前实际保存 `latest.pt`、`best.pt` 和按间隔保存的 `epoch_XXXX.pt`。
- `checkpoint.resume_path`：显式恢复的 checkpoint 路径。
- `checkpoint.overwrite`：仅 sampler 默认配置中存在并已实现。为 `true` 时删除已有 `workspace.output_dir` 后从头训练。

Sampler checkpoint 行为：

- 有 `checkpoint.resume_path` 时从该路径恢复。
- 没有 `resume_path` 但 `workspace.output_dir/checkpoints/latest.pt` 存在时自动恢复。
- 输出目录已有内容但没有 `latest.pt` 时会报错，要求设置 `checkpoint.overwrite=true` 或显式设置 `checkpoint.resume_path`。

Evaluator checkpoint 行为与 sampler 对齐：

- 有 `checkpoint.resume_path` 时从该路径恢复。
- 没有 `resume_path` 但 `workspace.output_dir/checkpoints/latest.pt` 存在时自动恢复。
- 输出目录已有内容但没有 `latest.pt` 时会报错，要求设置 `checkpoint.overwrite=true` 或显式设置 `checkpoint.resume_path`。

### 6.7 Sampler loss

适用于 `workspace/train_cvae_sampler_workspace`。

- `loss.kl_weight`：KL loss 权重。overfit 验证中常设为 `0.0`，便于检查重建能力。
- `loss.reconstruction_loss_type`：重建损失类型。当前 CVAELoss 支持的值以实现为准，默认 `l1`。
- `loss.reconstruction_reduction`：重建损失 reduction，默认 `mean`。
- `loss.smooth_l1_beta`：使用 smooth L1 时的 beta 参数。

### 6.8 Evaluator loss

适用于 `workspace/train_cvae_evaluator_workspace`。

- `loss.pos_weight`：BCE 正样本权重。`null` 表示不额外加权。
- `loss.reduction`：BCE reduction，默认 `mean`。

### 6.9 Sampler model

来自 [configs/model/cvae_sampler.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/cvae_sampler.yaml:1)。

- `model.name`：模型名，默认 `cvae_sampler`。
- `model.encoder._target_`：encoder 类路径，默认 PointNetEncoder。
- `model.encoder.hidden_dims`：PointNet 每层 hidden dim。
- `model.encoder.global_feature_dim`：PointNet 全局特征维度。
- `model.encoder.use_batch_norm`：是否使用 batch norm。
- `model.encoder.enable_input_transform`：是否启用 PointNet input transform。
- `model.encoder.enable_feature_transform`：是否启用 PointNet feature transform。
- `model.latent_dim`：CVAE latent 维度。
- `model.grasp_dim`：内部 grasp 表示维度。当前为 `10`，对应 translation 3 + rotation_6d 6 + width 1。
- `model.width_min`：sampler 输出 width 下界，默认 `0.003` m。
- `model.width_max`：sampler 输出 width 上界，默认 `0.08` m。
- `model.posterior_hidden_dims`：posterior MLP hidden dims。
- `model.decoder_hidden_dims`：decoder MLP hidden dims。

### 6.10 Evaluator model

来自 [configs/model/grasp_evaluator.yaml](/home/waterbear/User_XEX/Projects/grasp6d_real/configs/model/grasp_evaluator.yaml:1)。

- `model.name`：模型名，默认 `grasp_evaluator`。
- `model.encoder._target_`：encoder 类路径，默认 PointNetEncoder。
- `model.encoder.input_dim`：encoder 输入点特征维度。Evaluator 默认为 `4`。
- `model.encoder.hidden_dims`：PointNet 每层 hidden dim。
- `model.encoder.global_feature_dim`：PointNet 全局特征维度。
- `model.encoder.use_batch_norm`：是否使用 batch norm。
- `model.encoder.enable_input_transform`：是否启用 PointNet input transform。
- `model.encoder.enable_feature_transform`：是否启用 PointNet feature transform。
- `model.grasp_dim`：内部 grasp 表示维度。当前为 `10`。
- `model.hidden_dims`：evaluator 分类 MLP hidden dims。
- `model.dropout`：evaluator MLP dropout。
- `model.gripper_depth`：将 grasp pose + width 展开为夹爪几何时使用的 depth。
- `model.gripper_height`：将 grasp pose + width 展开为夹爪几何时使用的 height。

### 6.11 Logging / wandb

Sampler / evaluator 默认训练配置都包含 `logging` 段并已实现 wandb。

- `logging.progress_bar`：是否使用 tqdm 进度条。
- `logging.wandb.enabled`：是否启用 wandb。
- `logging.wandb.project`：wandb project。
- `logging.wandb.entity`：wandb entity；`null` 表示使用默认账号 / entity。
- `logging.wandb.name`：wandb run 名。
- `logging.wandb.mode`：wandb 模式，常用 `online`、`offline`、`disabled`。
- `logging.wandb.id`：指定 wandb run id；为空时，如果输出目录已有 `wandb_run_id.txt`，会读取它续接。
- `logging.wandb.resume`：wandb resume 策略，默认 `allow`。
- `logging.wandb.console`：wandb console 捕获方式。支持 `auto`、`off`、`wrap`、`redirect`、`wrap_raw`、`wrap_emu`，也接受 boolean 风格值。
- `logging.wandb.tags`：wandb tags 列表。

## 7. 典型覆盖组合

### 7.1 真实夹爪 width-clean 数据集 + sampler + evaluator 全流程

先生成不破坏原始 `data/graspnet_pointcloud` 的 width-clean 数据集：

```bash
python -m grasp6d_real.scripts.filter_sampler_width_dataset \
  --input-root data/graspnet_pointcloud \
  --output-root data/graspnet_pointcloud_width_0p003_0p08 \
  --width-min 0.003 \
  --width-max 0.08 \
  --num-workers 8 \
  --overwrite
```

训练 sampler：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  model.width_min=0.003 \
  model.width_max=0.08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_sampler_rs_width_0p003_0p08 \
  checkpoint.overwrite=true
```

训练 evaluator：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_evaluator_rs_width_0p003_0p08 \
  checkpoint.overwrite=true
```

PointNet++ sampler / evaluator 使用同一数据集：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_pointnet2_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  model.width_min=0.003 \
  model.width_max=0.08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_sampler_pointnet2_rs_width_0p003_0p08 \
  checkpoint.overwrite=true

python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_pointnet2_workspace \
  dataset.processed_root=data/graspnet_pointcloud_width_0p003_0p08 \
  workspace.device=cuda \
  workspace.output_dir=outputs/train_cvae_evaluator_pointnet2_rs_width_0p003_0p08 \
  checkpoint.overwrite=true
```

### 7.2 快速检查 sampler 配置能否实例化并训练 1 个 epoch

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  workspace.device=cpu \
  train.batch_size=2 \
  train.num_workers=0 \
  train.max_epochs=1 \
  train.log_interval=1 \
  train.val_interval=1 \
  train.save_interval=1 \
  train.overfit=true \
  train.overfit_num_samples=4 \
  scheduler.name=none \
  logging.wandb.enabled=false \
  logging.progress_bar=false \
  workspace.output_dir=outputs/smoke_sampler
```

### 7.3 快速检查 evaluator 配置能否实例化并训练 1 个 epoch

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  workspace.device=cpu \
  train.batch_size=2 \
  train.num_workers=0 \
  train.max_epochs=1 \
  train.log_interval=1 \
  train.val_interval=1 \
  train.save_interval=1 \
  train.overfit=true \
  train.overfit_num_samples=4 \
  scheduler.name=none \
  workspace.output_dir=outputs/smoke_evaluator
```

### 7.4 只查看 sampler 最终配置

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_workspace \
  workspace.device=cuda \
  train.batch_size=64 \
  --cfg job \
  --resolve
```

### 7.5 只查看 evaluator 最终配置

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  workspace.device=cuda \
  train.batch_size=32 \
  --cfg job \
  --resolve
```

## 8. 常见问题

### 8.1 输出目录已有内容时报错

Sampler / evaluator 训练中，如果输出目录已有内容但没有 `checkpoints/latest.pt`，会报错。这是为了避免误把新实验写进旧目录。

处理方式：

- 想从头重跑：加 `checkpoint.overwrite=true`。
- 想恢复训练：加 `checkpoint.resume_path=<checkpoint>`。
- 想保留旧输出：换一个新的 `workspace.output_dir`。

### 8.2 wandb 未安装

Sampler / evaluator 默认 `logging.wandb.enabled=true`。如果环境中没有安装 wandb，会报错。

关闭方式：

```bash
logging.wandb.enabled=false
```

### 8.3 CUDA 不可用

如果配置了 `workspace.device=cuda` 但 PyTorch 环境没有可用 CUDA，会在模型或 tensor 移动到设备时报错。

可改为：

```bash
workspace.device=cpu
```

### 8.4 overfit 模式的 validation 为什么用 train split

overfit 验证的目标是确认模型和训练管线能否记住少量样本，所以 validation 应该复用同一批训练样本。当前实现中：

- train dataset 使用 `split=train`。
- val dataset 在 `train.overfit=true` 时使用 `train.overfit_split`，overfit 配置中显式设为 `train`。
- train / val 都取前 `train.overfit_num_samples` 个样本。

这样 `val/loss`、`val/accuracy`、`val/auc` 反映的是“小样本是否被记住”，不是泛化能力。
