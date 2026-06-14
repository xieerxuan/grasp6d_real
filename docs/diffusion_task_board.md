# Diffusion 支线 Task Board

## 1. 使用规则

状态定义：

- `TODO`：未开始
- `DOING`：进行中
- `BLOCKED`：被依赖或问题阻塞
- `DONE`：完成并通过验收

执行原则：

1. 不破坏现有 CVAE 主线，所有 diffusion 模块独立新增。
2. 首版只做 10D `[translation, rot6d, width]` conditional DDPM / DDIM。
3. 每个阶段先补单元测试，再接 workspace。
4. diffusion 和 CVAE 的对比必须使用相同 evaluator、refiner、NMS、dump/eval 条件。
5. 不用 diffusion training loss 直接和 CVAE loss 比较，统一看采样质量和最终 pipeline 指标。

## 2. 里程碑

| Milestone | 目标 |
| --- | --- |
| DM1 | diffusion 支线配置、目录、基础模块与单测建立 |
| DM2 | 10D conditional DDPM sampler 可 forward、loss、sample |
| DM3 | diffusion sampler workspace 可 overfit、checkpoint、resume |
| DM4 | diffusion sampler 接入现有 policy / visualization |
| DM5 | CVAE vs diffusion 小规模对比完成 |
| DM6 | DDIM、采样数量扫描、full train 与 GraspNet eval |
| DM7 | on-generator evaluator 或 SO(3) x R3 diffusion 升级决策 |

## 3. Board

| ID | 状态 | 任务 | 依赖 | 主要产出 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| D01 | DONE | 新增 diffusion 支线配置骨架 | 无 | `configs/algorithm/diffusion_6dof.yaml`、`configs/model/diffusion_sampler.yaml`、`configs/workspace/train_diffusion_sampler_workspace.yaml` | Hydra 可解析 diffusion train config，不影响现有 CVAE config |
| D02 | DONE | 新增 diffusion model package | D01 | `grasp6d_real/model/diffusion/__init__.py` 与空模块骨架 | import 路径稳定，`pytest` 不因新增 package 报错 |
| D03 | DONE | 实现 DDPM noise schedule | D02 | `noise_schedule.py`、`test_diffusion_schedule.py` | beta、alpha、alpha_bar shape 正确，alpha_bar 单调下降，无 NaN |
| D04 | DONE | 实现 sinusoidal timestep embedding | D02 | `time_embedding.py`、单测 | 输入 `[B]` timestep 输出 `[B, D]`，CPU/CUDA dtype/device 正确 |
| D05 | DONE | 实现 10D grasp normalizer | D02 | `grasp_normalizer.py`、`test_diffusion_grasp_normalizer.py` | normalize/unnormalize 往返误差小，translation/width 统计可保存加载 |
| D06 | DONE | 实现 train split normalization stats 统计 | D05 | workspace/helper 中的 stats 构建逻辑、`normalization.json` | 首次训练可从 dataloader 统计 stats，resume/checkpoint 可复用同一 stats |
| D07 | DONE | 实现 grasp denoiser MLP | D03, D04 | `grasp_denoiser.py`、单测 | 输入 `points, x_t, timestep` 输出 `[B, 10]`，可 backward |
| D08 | DONE | 实现 diffusion loss 与 x0 反推监控 | D03, D05, D07 | `diffusion_loss.py`、单测 | 返回 `loss/eps_mse/x0_pred`，无 NaN，shape 与 batch 对齐 |
| D09 | DONE | 实现 `DiffusionGraspSampler.forward()` | D07, D08 | `diffusion_sampler.py`、`test_diffusion_sampler.py` | 训练 forward 可接收 `points, grasp` 并返回 loss 所需张量 |
| D10 | DONE | 实现 DDPM full-step sampling | D09 | `DiffusionGraspSampler.sample(..., method=ddpm)` | 输出 shape 为 `[N, 10]` 或 `[B, N, 10]`，finite ratio 100% |
| D11 | DONE | 实现 sample 后投影与合法化 | D10 | sampler 内部 `_postprocess_grasps` | `rot6d` 投影后 rotation 无 NaN，`width` clamp 到合法范围 |
| D12 | DONE | 实现 DDIM sampling | D10 | `DiffusionGraspSampler.sample(..., method=ddim)` | 50-step DDIM 可运行，输出接口与 DDPM 一致 |
| D13 | DONE | 新增 diffusion sampler 单元测试 | D09, D10, D11, D12 | `tests/test_diffusion_sampler.py` | forward/loss/sample/projection/seed smoke tests 通过 |
| D14 | DONE | 实现 `TrainDiffusionSamplerWorkspace` | D01, D06, D09 | `grasp6d_real/workspace/train_diffusion_sampler_workspace.py` | train/val/checkpoint/logging 基本流程与 CVAE workspace 对齐 |
| D15 | DONE | 新增 diffusion overfit workspace config | D14 | `configs/workspace/train_diffusion_sampler_overfit_workspace.yaml` | overfit 配置限制到小样本、低 epoch、可快速运行 |
| D16 | DONE | 实现 workspace 单测 | D14, D15 | `tests/test_train_diffusion_sampler_workspace.py` | tiny config 可跑完至少 1 epoch 并写出 checkpoint/metrics |
| D17 | TODO | 完成 16-sample overfit 验证 | D15, D16 | overfit 输出目录、metrics、可视化记录 | `train/loss` 与 `x0_control_point_distance` 明显下降，sample 不全是 NaN/同一 grasp |
| D18 | DONE | 泛化 policy sampler 类型或新增 diffusion policy | D10, D11 | `Base6DGraspPolicy`、`CVAE6DGraspPolicy`、`Diffusion6DGraspPolicy` | CVAE/diffusion 共用 sample/score/碰撞过滤/top-k/refine/NMS 链路 |
| D19 | TODO | 更新 visualization 支持 diffusion checkpoint | D18 | `vis_prediction` 配置或新增 diffusion visualization config | 可加载 diffusion checkpoint 展示 sampled/top/refined grasps |
| D20 | TODO | diffusion sampler smoke train | D14, D17 | 小规模训练输出 | 非 overfit 小数据训练可完成，val metrics 正常，checkpoint 可 resume |
| D21 | TODO | CVAE baseline 指标冻结 | 无 | CVAE baseline metrics / visualization / eval 记录 | 记录相同数据、相同 evaluator/refiner 下 CVAE 的采样质量指标 |
| D22 | TODO | diffusion vs CVAE 小规模直出对比 | D19, D20, D21 | 对比表、可视化截图/结果 | 比较 sampler 直出 valid ratio、diversity、GT nearest control-point distance |
| D23 | TODO | diffusion vs CVAE evaluator 后对比 | D18, D20, D21 | evaluator top-k 对比结果 | 同一 evaluator 下比较 top-k score 与可视化质量 |
| D24 | TODO | diffusion vs CVAE refiner 后对比 | D18, D20, D21 | 完整 pipeline 对比结果 | 同一 refiner/NMS 下比较最终 top grasps 与诊断指标 |
| D25 | TODO | 扫描 diffusion inference steps | D12, D23 | DDPM/ DDIM 100/50/20 steps 对比 | 输出速度、valid ratio、top-k score、视觉质量对比 |
| D26 | TODO | 扫描 num_grasps_per_object | D23 | 64/128/256/512 samples 对比 | 找到质量与速度折中点，记录 evaluator top-k 增益曲线 |
| D27 | TODO | 接入 dump/eval 对 diffusion 结果评估 | D18, D24 | diffusion inference dump、GraspNet eval summary | diffusion 可输出 GraspNetAPI 兼容结果，和 CVAE 在同一 split 对比 |
| D28 | TODO | 输出 collision / valid-contact 诊断 | D27 | 逐 grasp 诊断 jsonl/csv | 至少包含 collision ratio、non-empty closing region ratio、collision-free and valid-contact ratio |
| D29 | TODO | full train diffusion sampler | D20, D25, D26 | full train checkpoint 与 metrics | 全量或目标子集训练稳定完成，best checkpoint 可推理 |
| D30 | TODO | full train CVAE vs diffusion 汇总 | D27, D28, D29 | 对比报告 | 明确 diffusion 是否优于 CVAE，或定位失败原因 |
| D31 | TODO | 决策是否加入 x0 control-point auxiliary loss | D30 | 实验决策记录 | 若 eps MSE 下降但几何质量差，则开启 D32；否则跳过 |
| D32 | TODO | 实现 x0 control-point auxiliary loss | D31 | loss config 与实现 | 小权重辅助项可开关，训练无 NaN，几何监控改善 |
| D33 | TODO | 决策是否做 on-generator evaluator | D30 | 实验决策记录 | 若 diffusion 采样多样但 evaluator 排序差，则进入 D34 |
| D34 | TODO | 生成 diffusion on-generator evaluator 数据 | D33 | generated grasp dataset / labels | 每个 train object 可采样 K 个 generated grasps 并生成正负标签 |
| D35 | TODO | 训练 on-generator evaluator | D34 | evaluator checkpoint | 对 diffusion generated grasps 的排序优于原 evaluator |
| D36 | TODO | 评估 diffusion + on-generator evaluator | D35 | 对比结果 | 完整 pipeline 指标优于 diffusion + 原 evaluator |
| D37 | TODO | 决策是否升级 SO(3) x R3 diffusion | D30 | 实验决策记录 | 若主要失败来自 rotation 表示或投影损失，则进入 D38 |
| D38 | TODO | 设计 SO(3) x R3 diffusion 技术方案 | D37 | `docs/diffusion_so3_scheme.md` | 明确 rotation/translation/width 表示、loss、sampling、测试策略 |

## 4. 推荐推进顺序

### Sprint D1：基础模块

任务：

```text
D01-D08
```

目标：

```text
config 可解析，noise schedule / time embedding / normalizer / denoiser / loss 都有单测。
```

### Sprint D2：Sampler

任务：

```text
D09-D13
```

目标：

```text
DiffusionGraspSampler 可以训练 forward，也可以 sample，输出合法 10D grasp。
```

### Sprint D3：Workspace 与 Overfit

任务：

```text
D14-D17
```

目标：

```text
train_diffusion_sampler_overfit_workspace 能在 16 个样本上稳定 overfit。
```

### Sprint D4：Policy / Visualization 接入

任务：

```text
D18-D20
```

目标：

```text
diffusion checkpoint 能进入现有 sample/score/top-k/refine/NMS/visualization 链路。
```

### Sprint D5：小规模对比

任务：

```text
D21-D24
```

目标：

```text
在相同后处理条件下完成 CVAE vs diffusion 的直出、evaluator 后、refiner 后对比。
```

### Sprint D6：采样策略与 full train

任务：

```text
D25-D30
```

目标：

```text
确定 DDIM steps 和 num samples，完成 full train 和 GraspNet eval。
```

### Sprint D7：增强路线

任务：

```text
D31-D38
```

目标：

```text
根据 full train 结果选择 x0 auxiliary loss、on-generator evaluator 或 SO(3) x R3 diffusion。
```

## 5. 首个验收命令

首个阶段完成后，应能运行：

```bash
python -m grasp6d_real.scripts.train --config-name workspace/train_diffusion_sampler_overfit_workspace
```

并满足：

```text
1. 写出 outputs/debug_overfit_diffusion_sampler/checkpoints/latest.pt
2. 写出 outputs/debug_overfit_diffusion_sampler/metrics.jsonl
3. train/loss 下降
4. x0_control_point_distance 下降
5. sampler.sample() 输出 finite、width 合法、rotation 可投影
```

## 6. 对比报告模板

每次 diffusion 与 CVAE 对比建议记录：

| 字段 | 内容 |
| --- | --- |
| checkpoint | sampler/evaluator/refiner checkpoint 路径 |
| data split | train/val/test 或 scene 范围 |
| sampling method | ddpm / ddim |
| inference steps | 1000 / 100 / 50 / 20 |
| num samples | 64 / 128 / 256 / 512 |
| evaluator enabled | true / false |
| refiner enabled | true / false |
| valid ratio | finite + width legal + rotation projectable |
| top-k evaluator score | mean / median / p90 |
| GT nearest CP distance | mean / median |
| diversity | translation pairwise distance / rotation geodesic distance |
| collision ratio | GraspNet eval 或诊断输出 |
| valid-contact ratio | GraspNet eval 或诊断输出 |
| qualitative notes | 可视化中主要失败模式 |

结论必须写清楚：

```text
diffusion 是否比 CVAE 更好？
如果更好，是因为候选更多样、top-k 更准，还是 refiner 后更稳？
如果不好，是 denoising、normalization、evaluator mismatch，还是 10D rotation diffusion 本身的问题？
```
