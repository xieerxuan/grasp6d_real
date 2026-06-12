# T24 Sampler Overfit 验证

日期：2026-06-12

## 目标

验证 `TrainCVAESamplerWorkspace` 能在 16 个 object crop 上稳定 overfit，并给出可复现配置与结果记录。

这里将 overfit 定义为：

- `train.overfit=true`
- `train.overfit_num_samples=16`
- `train.overfit_split=train`
- train / val 都复用同一批 16 个训练样本

这样 `val/loss` 才能真实反映“是否已经记住这 16 个样本”，而不是“小样本训练 + 正常验证”。

## 复现配置

配置文件：

- `configs/workspace/train_cvae_sampler_overfit_workspace.yaml`

运行命令：

```bash
python -m grasp6d_real.scripts.train \
  --config-name workspace/train_cvae_sampler_overfit_workspace \
  workspace.output_dir=outputs/debug_overfit_cvae_sampler_t24_clean
```

本次实际运行输出：

- `outputs/debug_overfit_cvae_sampler_t24_clean/`

关键配置：

- device: `cpu`
- batch size: `4`
- epochs: `200`
- overfit samples: `16`
- overfit split: `train`
- optimizer lr: `1e-3`
- scheduler: `none`
- `kl_weight=0.0`
- encoder hidden dims: `[32, 32, 64, 64]`
- latent dim: `1`

## 结果

结果来源：

- `outputs/debug_overfit_cvae_sampler_t24_clean/metrics.jsonl`

### 起始指标

- epoch 1
- `train/loss = 0.034205`
- `val/loss = 0.031363`
- `train/control_point_distance = 0.070867`
- `val/control_point_distance = 0.063092`
- `train/translation_l1 = 0.029712`
- `val/translation_l1 = 0.026954`

### 最优指标

- best epoch: `194`
- `train/loss = 0.014490`
- `val/loss = 0.014050`
- `train/control_point_distance = 0.032388`
- `val/control_point_distance = 0.031391`
- `train/translation_l1 = 0.011092`
- `val/translation_l1 = 0.010391`
- `train/width_l1 = 0.061994`
- `val/width_l1 = 0.061866`

### 最终指标

- epoch 200
- `train/loss = 0.016271`
- `val/loss = 0.014741`
- `train/control_point_distance = 0.035422`
- `val/control_point_distance = 0.032939`
- `train/translation_l1 = 0.012809`
- `val/translation_l1 = 0.011401`

## 结论

- `val/loss` 从 `0.031363` 下降到 `0.014050`，下降约 `55.2%`
- `val/control_point_distance` 从 `0.063092` 下降到 `0.031391`，下降约 `50.2%`
- `val/translation_l1` 从 `0.026954` 下降到 `0.010391`，下降约 `61.5%`
- 未出现 NaN，训练过程稳定

因此，T24 的核心验收“16 个 object crop 上 loss 明显下降，预测逐渐贴近 GT”已满足。这里“逐渐贴近 GT”用 control-point distance 与 translation L1 的持续下降作为量化代理。
