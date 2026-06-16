# On-Generator Evaluator 数据集

`data/graspnet_pointcloud/` 只保存 GraspNet 正抓取标签。为了让 evaluator 学到 sampler 实际会产生的错误，本项目新增一个离线 hard-negative 数据集流程：

```text
trained sampler
  -> 对每个 object point cloud 生成 K 个候选抓取
  -> collision 与 nearest-GT oracle 联合打标签
  -> 写入 data/graspnet_generated_evaluator/
  -> evaluator 训练时可选混合读取
```

这个流程不是纯 GAN。sampler 输出不会被无条件标成负样本；只有被 oracle 明确判定为失败的候选才作为 `label=0`，可选地把接近 GT 的候选作为 `label=1`。

## 生成命令

先训练 sampler，然后运行：

```bash
python -m grasp6d_real.scripts.generate_evaluator_hard_negatives \
  --processed-root data/graspnet_pointcloud \
  --sampler-checkpoint outputs/train_cvae_sampler_pointnet2_rs/checkpoints/best.pt \
  --output-root data/graspnet_generated_evaluator \
  --split train \
  --camera realsense \
  --device cuda \
  --object-batch-size 16 \
  --torch-threads 24 \
  --num-grasps-per-object 32 \
  --max-kept-per-object 4 \
  --target-samples 100000 \
  --shard-size 8192 \
  --max-cached-shards 64 \
  --overwrite
```

小规模调试可以加：

```bash
  --max-objects 128 --progress-interval 1
```

全量 train split 约 4.7 万个 object。默认生成规模现在按 evaluator 训练实际使用量限流：

- 每个 object 采样 32 个 sampler candidates
- 每个 object 最多保留 4 条 oracle 明确标注的样本
- 全局达到 100000 条样本后提前停止

训练配置默认每个 epoch 大约只抽 2.4 万条 generated hard negatives，10 万条离线样本通常已经足够覆盖多个 epoch 的随机抽样，同时避免生成 300 万级候选导致训练 I/O 过慢。需要更大数据集时再显式提高 `--target-samples`、`--num-grasps-per-object` 或 `--max-kept-per-object`。

脚本启动后会立即创建 `--output-root`，并打印：

```text
[generate] start ...
[generate] progress ...
[generate] wrote shards/shard_000000.npz ...
```

`shards/*.npz` 会按 `--shard-size` 流式写入；`index.jsonl`、`meta.json`、`summary.json` 会在全部处理结束后写入。全量生成时建议先用 `--max-objects` 跑通小样本，确认速度和标签比例后再扩大。

当前脚本会把多个 object point cloud 合成一个 batch 调 sampler。你的 14900K / 125GiB 内存 / RTX 4090 可以从这些参数开始：

```bash
--object-batch-size 16 --torch-threads 24 --shard-size 8192 --max-cached-shards 64
```

如果 `nvidia-smi` 显示显存和 GPU 利用率仍然很空，可以把 `--object-batch-size` 提到 `32` 或 `64`。如果出现 CUDA OOM，就降回 `8` 或 `16`。

默认只保留明确负样本。负样本必须同时满足：

- collision: 夹爪几何与点云碰撞
- far_from_gt: 距离所有 GT positive 足够远，或旋转/宽度误差过大

也就是说，只碰撞但仍接近高分 GT 的候选会被忽略；只离 GT 很远但没有碰撞的候选也会被忽略。`empty` 仍会作为诊断字段写入 shard，但不再单独决定负样本。写入的负样本 reason 会是 `collision_far_from_gt`；如果同时满足 empty，reason 会是 `collision_empty_far_from_gt`。

如果要把接近 GT 的 generated grasp 也写成正样本，增加：

```bash
  --keep-positives
```

默认 oracle 阈值：

```text
positive:
  translation <= 0.015 m
  rotation <= 20 deg
  width <= 0.02 m
  nearest GT score >= 0.7

negative:
  collision
  and (
    translation >= 0.03 m
    or rotation >= 45 deg
    or width >= 0.04 m
  )
```

中间模糊区会被忽略，不写入训练集。

## 数据格式

输出目录：

```text
data/graspnet_generated_evaluator/
  meta.json
  index.jsonl
  summary.json
  shards/
    shard_000000.npz
    ...
```

每条 shard 记录是一个 generated candidate，不是一个 object：

```text
points_local [num_points, 3]
grasp [10]                 # tx,ty,tz,rot6d,width
label scalar               # 0/1
label_reason string
sampler_score scalar
collision bool
empty bool
inner_count int
nearest_gt_distance scalar
nearest_gt_rotation_error scalar  # radians
nearest_gt_width_error scalar
nearest_gt_score scalar
```

`index.jsonl` 保存定位字段：

```text
sample_id
source_sample_id
shard_id
shard_path
sample_offset
scene_id
split
frame_id
camera
object_id
label
label_reason
```

## 混合训练 evaluator

生成完成后，用配置开关混合读取：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_workspace \
  dataset.generated.enabled=true \
  dataset.generated.root=data/graspnet_generated_evaluator \
  checkpoint.overwrite=true
```

默认行为：

- `dataset.generated.enabled=false`，不影响原始 evaluator baseline
- `dataset.generated.enabled=true` 时，train 默认走 balanced sampler，不再按数据集长度直接 concat
- train batch 默认保持正负 1:1；`batch_size` 为偶数时每个 batch 严格一半正样本、一半负样本
- 默认负样本内部为 50% 原始 synthetic negative + 50% generated hard negative
- generated dataset 只作为 train negative 来源
- val split 仍使用原始 evaluator dataset，避免把 sampler hard negatives 泄漏进验证
- balanced 模式下不使用 shard-local batch sampler；每个 epoch 会通过 `set_epoch()` 重新采样具体 object / generated candidate

可用配置：

```yaml
dataset:
  generated:
    enabled: true
    root: data/graspnet_generated_evaluator
    split: train
    max_samples: null
    include_in_val: false
    val_max_samples: null
    balanced:
      enabled: true
      epoch_size: null
      positive_fraction: 0.5
      synthetic_negative_fraction: 0.5
      generated_negative_fraction: 0.5
```

默认 `epoch_size=null` 时，epoch size 为 `2 * len(original_train_dataset)`。当前 train split 约 4.7 万 object，因此每个 epoch 约 9.5 万 evaluator samples：

```text
50% original GT positive
25% original synthetic negative
25% generated hard negative
```

如果要更强调 generated hard negatives，可以设置：

```bash
dataset.generated.balanced.synthetic_negative_fraction=0.25 \
dataset.generated.balanced.generated_negative_fraction=0.75
```

建议第一轮先只生成 generated negatives，不开 `--keep-positives`。balanced 训练会自动以 `label_filter=negative` 读取 generated dataset，避免 generated positives 误混进负样本来源。
