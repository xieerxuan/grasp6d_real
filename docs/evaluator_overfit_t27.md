# T27 Evaluator Overfit 与 AUC 验证

日期：2026-06-12

## 目标

验证 `TrainCVAEEvaluatorWorkspace` 能在小样本 evaluator 数据上稳定 overfit，并确认二分类 accuracy 与 AUC 指标可用于后续 evaluator / refiner 验证。

这里将 overfit 定义为：

- `train.overfit=true`
- `train.overfit_num_samples=8`
- `train.overfit_split=train`
- train / val 都复用同一批 8 个训练样本

这样 `val/accuracy` 与 `val/auc` 反映的是 evaluator 是否已经记住这批正负 grasp，而不是正常泛化能力。

## 复现配置

配置文件：

- `configs/workspace/train_cvae_evaluator_overfit_workspace.yaml`

运行命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_evaluator_overfit_workspace \
  workspace.output_dir=outputs/debug_overfit_cvae_evaluator_t27_seed_a
```

本次实际运行输出：

- `outputs/debug_overfit_cvae_evaluator_t27_seed_a/`
- `outputs/debug_overfit_cvae_evaluator_t27_seed_b/`

关键配置：

- device: `cuda`
- batch size: `8`
- epochs: `500`
- overfit samples: `8`
- overfit split: `train`
- optimizer lr: `1e-3`
- scheduler: `none`
- encoder hidden dims: `[32, 32, 64, 64]`
- encoder global feature dim: `128`
- evaluator hidden dims: `[128, 64]`
- dropout: `0.0`

## 可重复性

T27 过程中补齐了 `grasp6d_real/common/seed.py` 的 PyTorch seed 设置。修正后，使用同一配置重复运行两次，`metrics.jsonl` 完全一致：

- `outputs/debug_overfit_cvae_evaluator_t27_seed_a/metrics.jsonl`
- `outputs/debug_overfit_cvae_evaluator_t27_seed_b/metrics.jsonl`
- sha256: `cf670b3d7ca4f46cf896f757e7efcd8b1d5c7b1d3e5a01fcb1479a53efdf3c17`

## 结果

结果来源：

- `outputs/debug_overfit_cvae_evaluator_t27_seed_a/metrics.jsonl`

### 起始指标

- epoch 1
- `train/loss = 0.697249`
- `train/accuracy = 0.3750`
- `train/auc = 0.6667`
- `val/loss = 0.694404`
- `val/accuracy = 0.3750`
- `val/auc = 0.6000`
- `val/positive_rate = 0.3750`

### 首次满足 acc > 95% 的指标

- epoch 218
- `train/loss = 0.154049`
- `train/accuracy = 0.8750`
- `train/auc = 1.0000`
- `val/loss = 0.152489`
- `val/accuracy = 1.0000`
- `val/auc = 1.0000`
- `val/positive_rate = 0.3750`

### 最终指标

- epoch 500
- `train/loss = 0.0000537`
- `train/accuracy = 1.0000`
- `train/auc = 1.0000`
- `val/loss = 0.0000529`
- `val/accuracy = 1.0000`
- `val/auc = 1.0000`
- `val/positive_rate = 0.3750`

## 结论

- 小样本 `val/accuracy` 从 `0.3750` 提升到 `1.0000`，满足 `acc > 95%`。
- 小样本 `val/auc` 从 `0.6000` 提升到 `1.0000`，明显高于随机排序的 `0.5`。
- `val/loss` 从 `0.694404` 降到 `0.0000529`，说明 evaluator 已经稳定 overfit 这批样本。
- 两次相同配置运行的 `metrics.jsonl` sha256 完全一致，训练结果可复现。

因此，T27 的验收标准“小样本 acc > 95%，validation AUC 明显高于随机”已满足。
