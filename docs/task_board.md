# Task Board

## 1. 使用规则

状态定义：

- `TODO`：未开始
- `DOING`：进行中
- `BLOCKED`：被依赖或问题阻塞
- `DONE`：完成并通过验收

建议执行原则：

1. 严格按依赖顺序推进，前置阶段未验收不要跳过。
2. 先打通数据与坐标变换，再训练模型。
3. 每个阶段至少保留一个可重复运行的脚本入口。
4. 每个阶段完成时同步补齐可视化与最小测试。

## 2. 里程碑

| Milestone | 目标 |
| --- | --- |
| M1 | 工程骨架、配置系统、数据索引、点云生成打通 |
| M2 | object crop、grasp label adapter、预处理训练数据、dataset 打通 |
| M3 | CVAE sampler 可训练并完成 overfit 验证 |
| M4 | evaluator、refiner、policy、scene inference 打通 |
| M5 | dump、本地评估、全流程可视化打通 |

## 3. Board

| ID | 状态 | 任务 | 依赖 | 主要产出 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T01 | DONE | 建立工程骨架与目录结构 | 无 | `configs/`、`grasp6d_real/`、`tests/` 基础目录 | 目录结构与 `scheme.md` 一致，可承载后续模块 |
| T02 | DONE | 接入 `hydra + omegaconf` 配置系统 | T01 | dataset / algorithm / model / workspace / visualization 配置文件 | `python -m grasp6d_real.scripts.train --config-name workspace/train_cvae_sampler_workspace` 可解析配置 |
| T03 | DONE | 实现 `BaseWorkspace` 与统一脚本入口 | T02 | `base_workspace.py`、`train.py`、`infer.py`、`eval_graspnet.py`、`visualize.py` | train / infer / eval / vis 入口统一可运行 |
| T04 | DONE | 检查 GraspNet 子集数据完整性 | T01 | 数据检查脚本或检查逻辑 | `scenes/`、`grasp_label/`、`collision_label/`、`models/` 路径齐全，缺失项有日志 |
| T05 | DONE | 构建稳定 frame index | T04 | `grasp6d_real/graspnet/index_builder.py`、`data/index/graspnet_realsense_frames.jsonl` | dataset 不再动态扫描文件，index 可复用 |
| T06 | DONE | 实现 depth 到 point cloud 转换 | T05 | `grasp6d_real/graspnet/depth_to_cloud.py` | 点云与 RGB 对齐，桌面连续，坐标不镜像、不倒置 |
| T07 | DONE | 实现基础点云可视化 | T06 | `grasp6d_real/visualization/open3d_vis.py`、`vis_depth_cloud` 配置 | 可视化显示 RGB、Depth、Scene Cloud |
| T08 | DONE | 实现 object-level crop 与 local frame | T06 | `grasp6d_real/graspnet/object_crop.py` | 单个 crop 只含一个物体，`points_local` 中心接近原点 |
| T09 | DONE | 实现 GT grasp 加载与 object 过滤 | T08 | `grasp6d_real/graspnet/label_adapter.py` | 同一 object 的 GT grasp 可正确筛出并落在物体附近 |
| T10 | DONE | 实现 grasp pose 的 local/camera frame 转换 | T09 | `LocalGraspLabel` 与变换逻辑 | local 转回 camera 后与 API 原始 grasp 重合 |
| T11 | DONE | 实现点云清洗与固定点数采样 | T08 | `grasp6d_real/common/pointcloud.py` | 输出点数固定，不会将主体裁空 |
| T12 | DONE | 建立单样本调试脚本 | T09, T11 | `debug_single_sample.py` | 可一键查看 crop、GT grasp、变换结果 |
| T13 | DONE | 实现预处理训练数据写盘 | T10, T11, T12 | `grasp6d_real/graspnet/dataset_writer.py`、`preprocess_graspnet.py` | 随机抽查 100 个预处理 sample 不报错，数据落在 `data/graspnet_pointcloud/` |
| T14 | DONE | 基于现有预处理产物收口 metadata、索引与版本说明 | T13 | 当前 `data/graspnet_pointcloud/` 的 `meta.json`、`index.jsonl`、shard 约定与兼容说明 | 能基于现有产物明确追踪 camera、depth_scale、num_points、grasp_repr |
| T15 | DONE | 实现 CVAE sampler dataset | T13 | `grasp6d_real/dataset/cvae_sampler_dataset.py` | 单 batch `points` 为 `[B, 1024, 3]`，`grasp` 为 `[B, 9]`；但需按新方案回查是否升级为 `[B, 10]` 并纳入 `width` |
| T16 | DONE | 实现 evaluator dataset 与负样本采样 | T13 | `grasp6d_real/dataset/evaluator_dataset.py` | 正负样本比例正确，负样本可视化合理；但需按新方案回查 evaluator 样本是否统一使用 `pose + width` |
| T17 | DONE | 实现数据增强、collate、基础 transforms | T15, T16 | `collate.py`、`transforms.py` | dataloader 稳定，batch 组装无 shape 错误 |
| T18 | DONE | 实现 `rotation_6d` 表示与变换工具 | T01 | `grasp6d_real/model/representation/rotation_6d.py` | `rot6d -> R` 数值稳定，无 NaN |
| T19 | DONE | 实现 PointNet encoder baseline | T15 | `grasp6d_real/model/encoder/pointnet_encoder.py` | 可用于 overfit，后续可替换 backbone |
| T20 | DONE | 实现 grasp 表示与 control points 工具 | T18 | `grasp_repr.py` | GT 与预测 grasp 可统一转成 control points；但需回查 control points 是否已显式使用 `width` 和 Franka 几何 |
| T21 | DONE | 实现 CVAE sampler 网络 | T18, T19, T20 | `cvae_sampler.py`、`cvae_decoder.py` | 输出 `grasp_pred`、`mu`、`logvar`，前向可跑通；内部 grasp 表示为 `[t, rot6d, width]` |
| T22 | DONE | 实现 CVAE loss | T21 | `cvae_loss.py` | 包含 control-point reconstruction 与 KL loss，`width` 通过 control points 进入重建损失，不单列独立回归项 |
| T23 | DONE | 实现 sampler 训练 workspace | T03, T15, T21, T22 | `train_cvae_sampler_workspace.py` | 支持 train/val/checkpoint/logging |
| T24 | DONE | 完成 sampler overfit 验证 | T23 | overfit 配置与结果记录 | 16 个 object crop 上 loss 明显下降，预测逐渐贴近 GT |
| T25 | DONE | 实现 grasp evaluator 网络 | T16, T19, T20 | `grasp_evaluator.py`、`evaluator_loss.py` | 可对候选 grasp 输出二分类分数，gripper geometry 必须使用 `pose + width` 展开 |
| T26 | DONE | 实现 evaluator 训练 workspace | T03, T16, T25 | `train_cvae_evaluator_workspace.py` | 训练、验证、checkpoint 完整 |
| T27 | DONE | 完成 evaluator overfit 与 AUC 验证 | T26 | 训练结果记录 | 小样本 acc > 95%，validation AUC 明显高于随机 |
| T28 | DONE | 实现 gradient refiner | T25 | `gradient_refiner.py` | refinement 后 evaluator score 上升，rotation 不出现 NaN，且 `width` 在 Franka 合法范围内可优化 |
| T29 | DONE | 实现 `CVAE6DGraspPolicy` | T21, T25, T28 | `cvae_6dof_policy.py` | 完成 sample、score、top-K、refine、NMS、17D 转换；内部输出为 `pose + width` |
| T30 | DONE | 实现 depth 最近邻继承与 17D 补全策略 | T29 | `pose + width` 到 GT attribute 的后处理逻辑 | 输出 `GraspGroup` 时保留模型预测 `width`，并补全合法 `depth/height` |
| T31 | DONE | 实现 scene-level inference workspace | T03, T29, T30 | `infer_cvae_workspace.py` | 可遍历 scene、逐物体预测并合并 grasp |
| T32 | DONE | 实现 dump adapter | T31 | `dump_adapter.py` | 输出目录与 `scene_xxxx/camera/xxxx.npy` 规范一致 |
| T33 | DONE | 实现本地评估封装 | T32 | `eval_adapter.py`、`eval_graspnet_workspace.py` | 可对 `scene_0025` 到 `scene_0029` 调用 `GraspNetEval` 完成本地评估，并输出 scene-level 汇总指标；需确认 dump 的 `width` 来自模型预测而非 GT 继承 |
| T33A | DONE | 导出逐 grasp 碰撞与有效接触诊断 | T33 | `eval_adapter.py` 逐样本诊断输出、统计汇总 | 对每个测试样本中每个预测 grasp 保留 `score`、`collision`、`valid_contact`，并汇总 `collision grasp ratio`、`non-empty closing region ratio`、`collision-free and valid-contact ratio` |
| T34 | DONE | 扩展评估工作区支持按 split 批量评估与统一落盘 | T31, T32, T33, T33A | `eval_graspnet_workspace.py`、评估配置与输出目录规范 | 可分别对 `train`、`test` split 运行评估，输出顶层 `summary.json`、`splits/<split>/summary.json`、逐样本诊断文件和日志，且结果目录可稳定复用 |
| T35 | DONE | 输出训练集三项评估指标 | T34 | train split 评估汇总产物 | 对训练集预测结果额外输出 `collision grasp ratio`、`non-empty closing region ratio`、`collision-free and valid-contact ratio`，并可通过 `splits/train/diagnostics/grasps.jsonl` 和 frame 汇总追溯到 scene/frame 级明细 |
| T36 | TODO | 输出测试集三项评估指标 | T34 | test split 评估汇总产物 | 对测试集预测结果额外输出 `collision grasp ratio`、`non-empty closing region ratio`、`collision-free and valid-contact ratio`，并与 scene-level 汇总一起保存 |
| T37 | TODO | 导出评估诊断明细与可消费格式 | T34 | `json/csv/jsonl` 诊断文件约定 | 每个预测 grasp 至少保留 `scene_id`、`frame_id`、`object_id`、`grasp_index`、`score`、`collision`、`valid_contact`，并支持后续可视化直接读取 |
| T38 | DONE | 实现预测抓取四联可视化面板 | T29 | `vis_prediction` 工作区/UI | 同一界面同时展示：场景点云、物体点云+top-k 抓取、物体点云+最优预测抓取、场景点云+当前物体最优预测抓取；支持命令行切换 `sampler` 直出 / `gradient refine` 接口（当前默认先看 sampler 效果） |
| T39 | TODO | 补齐最优预测抓取的坐标变换与面板风格对齐 | T38 | `local->camera` 抓取变换与 panel 复用逻辑 | 最后一幅图中的夹爪位姿正确使用 `T_local_to_cam` 变换，交互与截图风格对齐现有 debug panel |
| T40 | TODO | 实现 Franka 夹爪模型渲染可视化 | T29, T30, T38 | `Franka` mesh/geometry 渲染视图 | 可视化 `物体点云 + 模型预测位姿的 Franka 夹爪`，夹爪开口由预测 `width` 决定，`height/depth` 由配置提供 |

## 4. 推荐推进顺序

### Sprint A：数据与几何基础

- T01-T12

目标：确认 depth scale、camera frame、object id mapping、grasp pose transform 全部正确。

### Sprint B：预处理训练数据与 dataset

- T13-T17

目标：训练前数据准备完全静态化，预处理结果直接写入 `data/graspnet_pointcloud/`，训练时只读这里，不再动态读 PNG 和 API。

### Sprint C：sampler

- T18-T24

目标：CVAE sampler 可训练、可 overfit、可视化结果合理。

### Sprint D：evaluator 与 refiner

- T25-T30

目标：候选 grasp 可排序、可优化，并能补全 GraspNet 17D 输出。

### Sprint E：inference、本地评估、可视化

- T31-T40, T33A

目标：完成 object-level 推理、面向本地 5 个 test scenes 的 dump/eval、逐 grasp 碰撞/有效接触诊断，以及全链路验证。
