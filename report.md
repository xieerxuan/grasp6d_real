# 基于局部点云的 6 自由度抓取位姿估计

## 0. 摘要

本项目面向真实 RGB-D 感知条件下的机器人平行夹爪抓取位姿估计问题，输入由单帧深度图反投影并按物体实例裁剪得到的局部三维点云，输出夹爪在三维空间中的平移、旋转和开口宽度，并给出抓取质量评分。项目基于 GraspNet-1Billion 的 Realsense 数据构建物体级局部点云数据集，完成相机内参反投影、实例掩码裁剪、局部坐标系构建、点云降采样、统计离群点剔除和抓取标签适配。模型采用 PointNet++ 层次化集合抽象网络提取无序点云特征，以条件变分自编码器（Conditional Variational Auto-Encoder, CVAE）生成多模态抓取候选，并使用抓取评价器对候选位姿进行可行性评分。推理阶段进一步结合夹爪几何碰撞检测、评分排序与非极大值抑制，得到最终抓取结果。实验部分以重建误差、控制点距离、评价器分类指标、碰撞率、有效接触率和 GraspNet API 指标为主要评价标准，并通过 Open3D/Matplotlib 可视化验证预测夹爪与局部点云之间的空间关系。

> 【图 0-1 占位：项目整体流程图，从 RGB-D 输入到局部点云、CVAE 生成、evaluator 评分、碰撞过滤、可视化/评估输出。】

## 1. 引言

### 1.1 问题描述

本项目解决单视角 RGB-D 场景中的物体级 6 自由度抓取位姿估计问题。给定一帧 RGB-D 图像、相机内参和物体实例掩码，首先将深度图转换为相机坐标系下的点云，并裁剪出目标物体的局部点云。模型需要在该局部点云上预测一组平行夹爪抓取候选，每个候选由三维平移向量、三维旋转矩阵和夹爪宽度组成，同时通过评价器输出抓取可行性评分。最终系统应筛除与场景点云发生几何干涉或闭合区域缺少有效点的候选，并保留高质量、低冗余的抓取位姿用于可视化和离线评估。

形式化地，输入局部点云记为

$$
\mathcal{P}=\{\mathbf{p}_i\in\mathbb{R}^3\}_{i=1}^{N},
$$

输出抓取集合记为

$$
\mathcal{G}=\{(\mathbf{t}_j,\mathbf{R}_j,w_j,s_j)\}_{j=1}^{M},
$$

其中 $\mathbf{t}_j\in\mathbb{R}^3$ 为夹爪中心平移，$\mathbf{R}_j\in SO(3)$ 为夹爪姿态，$w_j$ 为夹爪开口宽度，$s_j\in[0,1]$ 为抓取质量评分。

### 1.2 相关工作

NVlabs 提出的 6-DOF GraspNet 是本项目最主要的方法参考。Mousavian 等人将未知物体抓取建模为从深度相机观测到的局部点云中生成多组 6 自由度抓取位姿的问题，并提出由 grasp sampler、grasp evaluator 和 refinement 组成的学习式框架 [1]。其中 sampler 使用变分自编码器从部分点云条件下采样多模态抓取候选，evaluator 则对物体点云与夹爪几何共同编码，评估候选抓取的可行性。该工作的重要启发在于将“候选生成”和“质量评估”分离：生成器负责覆盖尽可能多的可行抓取模式，评价器负责从候选集合中筛除低质量位姿。本项目沿用这一核心思想，围绕 PointNet++ 点云特征、CVAE sampler 与 evaluator 构建物体级抓取生成流程。

GraspNet-1Billion 是本项目的数据来源。Fang 等人构建了面向通用物体抓取的大规模 RGB-D 抓取基准，提供多场景、多物体、多相机视角下的 RGB-D 图像、物体标注、相机参数以及稠密 6 自由度抓取标注，并配套统一的抓取评估协议 [2]。该数据集包含真实传感器采集的深度噪声、遮挡和杂乱场景信息，因此适合作为从真实 RGB-D 输入学习局部点云抓取生成模型的训练和验证基础。本项目选取其中 Realsense 子集，进一步加工为物体级局部点云样本，使模型训练直接面向局部几何而非原始图像文件。

无序点云的特征提取要求网络满足输入点排列不变性，并能够聚合局部几何上下文。PointNet++ 通过最远点采样、球查询和局部共享 MLP 逐级抽象点云结构，在保持集合不变性的同时显式建模局部邻域特征 [3]。相较于仅使用全局池化的点集编码方式，PointNet++ 更适合处理非均匀采样、局部遮挡和视角缺失条件下的三维点云。本项目采用 PointNet++ 单尺度集合抽象结构作为点云编码器，对物体局部点云和夹爪条件点云进行统一特征提取。

抓取候选生成具有显著多模态性：同一物体通常存在多个可行夹取方向和接触区域。CVAE 通过在条件输入下引入潜变量 $\mathbf{z}$，将抓取生成建模为条件分布 $p_\theta(\mathbf{g}\mid\mathcal{P})$，能够从同一点云中采样多个不同但合理的抓取位姿。随后使用独立评价器对生成候选进行二分类评分，可将“生成多样性”和“可执行性判断”解耦，提高推理阶段对低质量候选的筛选能力。这一生成-评价范式与 6-DOF GraspNet [1] 一致，也是本项目模型设计的中心依据。

### 1.3 整体思路

项目整体采用“局部点云预处理 + CVAE 候选生成 + evaluator 筛选 + 几何后处理”的流水线，方法框架参考 NVlabs 6-DOF GraspNet 的 sampler-evaluator 思路 [1]。与原工作主要在仿真数据中训练并强调 sim-to-real 泛化不同，本项目面向 GraspNet-1Billion 的真实 Realsense RGB-D 子集 [2]，将原始数据预先加工为物体级局部点云数据集；同时使用 PointNet++ 作为主干特征提取器，并在训练与推理中显式保留夹爪宽度约束、GraspNet 格式转换、碰撞诊断和可视化接口。

首先根据相机内参将深度图反投影为三维点云，再利用实例标签提取每个目标物体的局部点云，并以物体点云质心建立局部坐标系。预处理阶段将点云统一采样为固定数量的点，同时去除统计离群点，使训练输入尺寸稳定且减少深度噪声影响。

模型训练分为两个核心部分。第一部分训练 CVAE sampler：PointNet++ 编码局部点云，后验网络在训练时同时接收点云和真实抓取，学习潜变量分布；解码器在点云和潜变量条件下重建抓取表示。第二部分训练 evaluator：将物体点云与候选夹爪几何点云合并，利用 PointNet++ 提取联合几何特征，并预测该候选是否可行。

推理时，sampler 从标准正态潜变量中采样多个抓取候选，evaluator 为候选打分。随后系统将局部坐标系下的候选变换回相机坐标系，根据夹爪实体几何检测碰撞和空抓取，最后通过非极大值抑制去除平移和旋转上高度重复的候选，输出 top-k 抓取结果。

## 2. 数据准备

### 2.1 点云转换与预处理

本项目使用 GraspNet-1Billion Realsense RGB-D 数据。原始深度图中的像素坐标为 $(u,v)$，深度原始值为 $d(u,v)$，深度缩放因子为 $s$。相机内参矩阵记为

$$
\mathbf{K}=
\begin{bmatrix}
f_x & 0 & c_x\\
0 & f_y & c_y\\
0 & 0 & 1
\end{bmatrix},
$$

其中 $f_x,f_y$ 为焦距，$c_x,c_y$ 为主点坐标。深度值首先转换到米制单位：

$$
z=\frac{d(u,v)}{s}.
$$

针孔相机模型满足

$$
\lambda
\begin{bmatrix}
u\\v\\1
\end{bmatrix}
=
\mathbf{K}
\begin{bmatrix}
x\\y\\z
\end{bmatrix},
$$

其中 $\lambda=z$。因此像素点反投影到相机坐标系的三维点为

$$
\begin{aligned}
x &= \frac{(u-c_x)z}{f_x},\\
y &= \frac{(v-c_y)z}{f_y},\\
z &= \frac{d(u,v)}{s}.
\end{aligned}
$$

等价地，可写为齐次形式：

$$
\mathbf{p}_{cam}
=
z\mathbf{K}^{-1}
\begin{bmatrix}
u\\v\\1
\end{bmatrix}.
$$

实现中仅保留有限且深度大于零的像素。得到组织化点云后，利用物体实例标签 $L(u,v)$ 构建目标物体掩码：

$$
\mathcal{M}_o=\{(u,v)\mid L(u,v)=o,\ d(u,v)>0\},
$$

并裁剪出相机坐标系下的物体点云 $\mathcal{P}^{cam}_o$。为降低绝对相机位置对学习的影响，项目以该物体点云质心建立局部坐标系：

$$
\mathbf{c}=\frac{1}{|\mathcal{P}^{cam}_o|}\sum_{\mathbf{p}\in\mathcal{P}^{cam}_o}\mathbf{p},
\qquad
\mathbf{p}^{local}=\mathbf{p}^{cam}-\mathbf{c}.
$$

局部坐标系不额外旋转，其坐标轴方向与相机坐标系保持一致。对应变换矩阵为

$$
\mathbf{T}_{local\rightarrow cam}=
\begin{bmatrix}
\mathbf{I}_{3} & \mathbf{c}\\
\mathbf{0}^{\top} & 1
\end{bmatrix},
\qquad
\mathbf{T}_{cam\rightarrow local}=
\begin{bmatrix}
\mathbf{I}_{3} & -\mathbf{c}\\
\mathbf{0}^{\top} & 1
\end{bmatrix}.
$$

点云清洗包含三步。第一，工作空间过滤保留满足坐标边界约束且数值有限的点；若过滤后为空，则回退到原始局部点云，避免样本失效。第二，统计离群点剔除：对每个点计算其 $k$ 近邻平均距离 $\bar{d}_i$，再计算全局均值 $\mu_d$ 和标准差 $\sigma_d$，保留满足

$$
\bar{d}_i \le \mu_d+\alpha\sigma_d
$$

的点。当前配置使用 $k=20,\alpha=2.0$。第三，随机降采样到固定点数 $N=1024$；当有效点不足 1024 时使用有放回采样补齐。该策略保证后续 batch 内张量形状一致，同时保留了局部点云的随机覆盖性。

> 【图 2-1 占位：深度图反投影与物体局部点云裁剪示意图。】
>
> 【图 2-2 占位：预处理前后点云对比，包括原始点云、离群点剔除结果和 1024 点采样结果。】

### 2.2 数据集结构

项目使用 GraspNet-1Billion 的小规模 Realsense 子集，并将原始 RGB-D、实例标签和抓取标注加工为静态物体级点云数据集。一个样本对应

$$
\text{scene}+\text{frame}+\text{object\_id},
$$

即同一帧中的不同物体被拆分为不同 object-level sample。当前预处理数据位于 `data/graspnet_pointcloud/`，结构为：

```text
data/graspnet_pointcloud/
  meta.json
  index.jsonl
  shards/
    shard_000000.npz
    shard_000001.npz
    ...
```

`meta.json` 保存全局配置和格式约定，包括相机类型、深度缩放、点数、抓取表示方式、离群点参数、shard 大小等。当前数据集使用 Realsense 相机、深度缩放因子 1000.0、每样本 1024 点、抓取表示 `translation_rotation_6d`，共 5,746 帧、71,957 个物体级样本、282 个 shard。

`index.jsonl` 是轻量样本索引，每行记录一个样本所在 shard、偏移、场景、帧号、物体 ID、点云统计和抓取数量等。`shard_*.npz` 存储实际数组，包括：

- `points_local`：局部坐标系下的点云，形状为 `[1024, 3]`。
- `points_cam`：相机坐标系下的对应点云，可用于可视化和碰撞检测追溯。
- `colors`：点颜色，可选。
- `grasps_local`：局部坐标系下的抓取位姿，基础维度为 9，即三维平移加 6D 旋转。
- `grasp_widths`、`grasp_depths`、`grasp_heights`、`grasp_scores`：夹爪几何属性和标注质量。
- `grasps_raw_17d`：保留 GraspNet 原始 17D 抓取格式，便于评估和可视化。
- `T_local_to_cam`、`T_cam_to_local`：局部坐标系与相机坐标系之间的变换。

训练、验证和测试划分按 scene id 完成：`scene_0000` 至 `scene_0019` 为训练集，`scene_0020` 至 `scene_0024` 为验证集，`scene_0025` 至 `scene_0029` 为测试集。当前预处理样本数量为：训练集 47,621，验证集 12,401，测试集 11,935。

抓取标签在训练时采用 10 维表示：

$$
\mathbf{g}=[t_x,t_y,t_z,r_1^x,r_1^y,r_1^z,r_2^x,r_2^y,r_2^z,w]\in\mathbb{R}^{10},
$$

其中 $\mathbf{t}=(t_x,t_y,t_z)$ 为夹爪中心位置，$(\mathbf{r}_1,\mathbf{r}_2)$ 是旋转矩阵前两列构成的 6D 旋转表示，$w$ 为夹爪宽度。旋转矩阵恢复使用 Gram-Schmidt 正交化：

$$
\mathbf{x}=\frac{\mathbf{r}_1}{\|\mathbf{r}_1\|_2},\qquad
\mathbf{y}=\frac{\mathbf{r}_2-(\mathbf{x}^{\top}\mathbf{r}_2)\mathbf{x}}
{\|\mathbf{r}_2-(\mathbf{x}^{\top}\mathbf{r}_2)\mathbf{x}\|_2},
\qquad
\mathbf{z}=\mathbf{x}\times\mathbf{y},
$$

并令

$$
\mathbf{R}=[\mathbf{x},\mathbf{y},\mathbf{z}]\in SO(3).
$$

训练和推理均将夹爪宽度限制在真实夹爪可执行范围 $[0.01,0.08]$ 米内，数据加载阶段也过滤不满足该范围的抓取标签。

### 2.3 数据加载

数据加载由物体级预处理数据集封装完成。基础读取器根据 `index.jsonl` 定位样本，再从对应 shard 中读取 `points_local`、`grasps_local`、`grasp_widths`、`grasp_depths`、`grasp_heights` 和 `grasp_scores`。读取侧会检查点云维度、抓取维度和属性数组长度，保证样本结构与 `meta.json` 一致。

CVAE sampler 训练使用 `CVAESamplerDataset`。每个 item 返回一个物体局部点云和该物体随机选取的一个正抓取样本：

```text
{
  points: FloatTensor [1024, 3],
  grasp: FloatTensor [10],
  grasp_width: FloatTensor [],
  grasp_depth: FloatTensor [],
  grasp_height: FloatTensor [],
  quality: FloatTensor [],
  sample_id, scene_id, frame_id, object_id, ...
}
```

其中 `grasp` 已拼接宽度，形成 `[translation, rotation_6d, width]`。随机选取正样本可使同一物体在不同 epoch 中暴露不同抓取模式，提高 CVAE 对多模态抓取分布的覆盖能力。

evaluator 训练使用 `EvaluatorDataset`。正样本直接来自 GraspNet 标注；负样本由两类方式构造：一类是在正样本附近加入平移和旋转扰动形成 hard negative，另一类是在点云附近随机采样平移、随机生成旋转并赋予候选宽度。训练标签为二分类标记，正样本标签为 1，负样本标签为 0。为了增强评价器对生成器输出的判别能力，项目还支持从 sampler 生成的候选中构建静态负样本集，并通过平衡数据集控制正负样本比例。

batch 组装使用自定义 collate 函数。对于形状一致的张量直接堆叠，对于字符串、变长数组和可选字段保持列表形式，从而兼容固定点云输入、变长抓取集合和调试元信息。

## 3. 基于点云的 CVAE 抓取生成模型

### 3.1 模型架构

项目的核心模型由 PointNet++ backbone、CVAE sampler 和 grasp evaluator 组成。

#### PointNet++ Backbone

PointNet++ 编码器输入为 $N=1024$ 个局部点，前三维为坐标。编码器采用三层集合抽象结构：

```text
SA1: npoint=128, radius=0.02, nsample=64,  MLP=[64, 64, 128]
SA2: npoint=32,  radius=0.04, nsample=128, MLP=[128, 128, 256]
SA3: group_all=True,                       MLP=[256, 256, 512]
FC : [1024, 1024]
```

每个集合抽象层先使用最远点采样选择局部中心，再用球查询收集邻域点。对邻域内点使用相对坐标 $\mathbf{p}_i-\mathbf{p}_{center}$ 与点特征拼接，经共享 MLP 提取局部特征，并通过最大池化得到局部区域描述。最后一层对全部局部特征进行全局聚合，并经全连接层输出 1024 维全局特征。该过程满足点顺序不变性，并显式建模局部几何结构。

#### CVAE Sampler

sampler 将抓取生成建模为条件分布：

$$
p_\theta(\mathbf{g}\mid\mathcal{P})
=
\int p_\theta(\mathbf{g}\mid\mathcal{P},\mathbf{z})p(\mathbf{z})d\mathbf{z},
\qquad
\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

训练时，后验网络近似

$$
q_\phi(\mathbf{z}\mid\mathcal{P},\mathbf{g})
=
\mathcal{N}(\boldsymbol{\mu}_\phi,\operatorname{diag}(\boldsymbol{\sigma}_\phi^2)).
$$

实现中，后验编码器将真实抓取 $\mathbf{g}$ 平铺到每个点上，并与点坐标拼接为 `[points, tiled_grasp]`，再经过 PointNet++ 和 MLP 输出 $\boldsymbol{\mu}$ 与 $\log\boldsymbol{\sigma}^2$。潜变量通过重参数化采样：

$$
\mathbf{z}=\boldsymbol{\mu}+\boldsymbol{\epsilon}\odot\boldsymbol{\sigma},
\qquad
\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

解码器将潜变量 $\mathbf{z}$ 平铺到每个点上，与点云拼接为 `[points, tiled_latent]`，经 PointNet++ 和 MLP 输出 10 维抓取向量。宽度输出通过 sigmoid 映射到真实夹爪范围：

$$
w=w_{\min}+(w_{\max}-w_{\min})\sigma(a_w),
\qquad
w_{\min}=0.01,\quad w_{\max}=0.08.
$$

当前 sampler 配置为潜变量维度 2，后验 MLP 为 `[512, 256]`，解码器 MLP 为 `[512, 256]`。

#### Grasp Evaluator

evaluator 对候选抓取进行二分类评分。给定物体点云 $\mathcal{P}$ 和候选抓取 $\mathbf{g}$，首先根据候选位姿、宽度、夹爪深度和高度生成平行夹爪几何点云。然后将物体点和夹爪点合并，并额外加入一维指示变量区分点来源：

$$
\tilde{\mathbf{p}}=
\begin{cases}
[x,y,z,0], & \mathbf{p}\in\mathcal{P},\\
[x,y,z,1], & \mathbf{p}\in\mathcal{P}_{gripper}.
\end{cases}
$$

合并后的点云输入 PointNet++ 编码器，输出全局特征后经 MLP `[256, 256, 128]` 和 sigmoid 得到抓取可行性评分。该设计使评价器能够直接观察夹爪几何与物体表面之间的空间关系，而不是仅依赖抽象位姿向量。

> 【图 3-1 占位：PointNet++ 集合抽象结构图。】
>
> 【图 3-2 占位：CVAE sampler 的训练与推理结构图。】
>
> 【图 3-3 占位：evaluator 中物体点云与夹爪点云合并示意图。】

### 3.2 损失函数

CVAE sampler 的训练目标由重建损失和 KL 正则项组成：

$$
\mathcal{L}_{CVAE}
=
\mathcal{L}_{rec}
+
\beta\mathcal{L}_{KL}.
$$

KL 项约束后验分布接近标准正态先验：

$$
\mathcal{L}_{KL}
=
-\frac{1}{2}
\sum_{k=1}^{d_z}
\left(1+\log\sigma_k^2-\mu_k^2-\sigma_k^2\right).
$$

重建损失不直接对 10 维向量逐项回归，而是将预测抓取和真实抓取均转换为夹爪控制点集合。设预测控制点为 $\hat{\mathcal{C}}=\{\hat{\mathbf{c}}_m\}_{m=1}^{K}$，真实控制点为 $\mathcal{C}=\{\mathbf{c}_m\}_{m=1}^{K}$，则可使用 L1、MSE、Smooth L1 或欧氏距离形式。当前主配置使用 L1 控制点重建损失：

$$
\mathcal{L}_{rec}
=
\frac{1}{K}\sum_{m=1}^{K}
\|\hat{\mathbf{c}}_m-\mathbf{c}_m\|_1.
$$

控制点由夹爪坐标系中的规范夹爪几何经过旋转和平移得到：

$$
\mathbf{c}_m=\mathbf{R}\mathbf{c}^{local}_m(w,d,h)+\mathbf{t}.
$$

其中 $w,d,h$ 分别表示夹爪宽度、深度和高度。使用控制点损失可以把平移、旋转和宽度误差统一到物理几何空间中度量，避免单独回归旋转参数时与实际夹爪几何偏差不一致。

evaluator 使用二元交叉熵损失。设标签 $y\in\{0,1\}$，模型输出 logit 为 $a$，预测概率为 $s=\sigma(a)$，则

$$
\mathcal{L}_{eval}
=
-y\log s-(1-y)\log(1-s).
$$

训练日志同时记录 loss、accuracy、AUC、positive rate 和 score mean，用于判断分类器是否存在正负样本偏置或过拟合。

### 3.3 生成策略

推理阶段对每个物体局部点云执行以下步骤：

1. 从标准正态分布采样 $M$ 个潜变量 $\mathbf{z}_j$，由 CVAE decoder 得到候选抓取 $\mathbf{g}_j$。
2. 对 6D 旋转部分做正交化投影，保证恢复出的旋转矩阵属于 $SO(3)$；对宽度做范围裁剪，保证候选可由真实夹爪执行。
3. 使用 evaluator 对候选抓取评分，得到 $s_j$。
4. 将候选从局部坐标系变换到相机坐标系：

$$
\mathbf{t}^{cam}=\mathbf{R}_{frame}\mathbf{t}^{local}+\mathbf{c},
\qquad
\mathbf{R}^{cam}=\mathbf{R}_{frame}\mathbf{R}^{local}.
$$

当前局部坐标系与相机坐标系方向一致，因此 $\mathbf{R}_{frame}=\mathbf{I}$，平移主要由局部质心 $\mathbf{c}$ 补回。

5. 碰撞过滤：将场景点云变换到每个候选夹爪坐标系，检测点是否落入左指、右指或掌部实体体素区域。如果存在实体碰撞，则剔除该候选。若启用空抓取检测，还会统计闭合区域内点数 `inner_count`，少于阈值的候选视为空抓取。
6. 根据 evaluator 分数排序并取候选 top-k。
7. 对相机坐标系下的候选执行 NMS。若两个候选的平移距离小于阈值且旋转距离小于阈值，则保留分数更高者，减少重复抓取输出。
8. 将最终候选写出为 GraspNet 17D 格式，用于可视化和 GraspNet API 离线评估。

> 【图 3-4 占位：候选抓取生成、碰撞过滤、NMS 前后对比可视化。】

## 4. 实验结果

### 4.1 主要结果

本节保留正式实验结果占位。建议最终报告中至少补充以下三类结果。

#### 训练收敛指标

| 模型 | epoch | train loss | val loss | 其他指标 | 备注 |
| --- | ---: | ---: | ---: | --- | --- |
| CVAE sampler | 待补充 | 待补充 | 待补充 | translation L1 / width L1 / control point distance | 使用 PointNet++ backbone |
| grasp evaluator | 待补充 | 待补充 | 待补充 | accuracy / AUC / positive rate | 使用合并物体-夹爪点云输入 |

> 【图 4-1 占位：CVAE sampler 训练曲线，包括 loss、reconstruction loss、KL loss、control point distance。】
>
> 【图 4-2 占位：evaluator 训练曲线，包括 BCE loss、accuracy、AUC。】

#### 离线抓取评估指标

| 指标 | 定义 | 当前结果 |
| --- | --- | --- |
| AP / scene AP | GraspNet API 对预测 dump 的官方离线评估结果 | 待补充 |
| mean AP | 多个测试 scene 的 AP 平均值 | 待补充 |
| collision grasp ratio | 预测抓取中发生夹爪实体碰撞的比例 | 待补充 |
| non-empty closing region ratio | 闭合区域包含有效点的抓取比例 | 待补充 |
| collision-free and valid-contact ratio | 同时无碰撞且闭合区域有效的抓取比例 | 待补充 |
| average top-k score | top-k 抓取的 evaluator 平均评分 | 待补充 |

#### 预测抓取可视化

> 【图 4-3 占位：测试集中单物体局部点云与 top-k 预测抓取可视化。】
>
> 【图 4-4 占位：同一物体的多模态抓取结果，展示不同接近方向和夹取位置。】
>
> 【图 4-5 占位：碰撞过滤前后的抓取结果对比。】
>
> 【图 4-6 占位：失败案例，包括深度缺失、严重遮挡、点云噪声或物体局部点过少导致的错误抓取。】

### 4.2 结果分析

从方法设计上看，局部点云输入能够将学习重点集中在目标物体附近，降低背景点和其他物体对生成模型的干扰。以物体质心为原点的局部坐标系进一步减小了绝对相机位置变化带来的分布差异，使 sampler 主要学习物体局部几何与夹爪相对位姿之间的关系。统计离群点剔除和固定点数采样提高了输入稳定性，但在物体可见点极少或深度图边界噪声明显时，也可能损失部分细小结构。

CVAE sampler 的优势在于能够从同一局部点云中采样多个候选，适合描述抓取问题的一对多性质。若仅观察单个最优抓取，模型容易偏向训练集中频率较高的接近方向；而潜变量采样可以覆盖多个可能的夹取区域。控制点重建损失把位姿误差映射到夹爪几何空间中度量，因此宽度、旋转和平移的误差都会反映为夹爪控制点位置偏差，更贴近真实抓取执行需求。

evaluator 的作用是抑制 sampler 生成的低质量候选。由于 evaluator 的输入显式包含夹爪几何点和物体点，模型可以学习夹爪与物体表面的空间相交、接近和包络关系。实际结果中需要重点检查 AUC 与正负样本比例：若 accuracy 较高但 AUC 较低，可能说明评分排序能力不足；若 score mean 长期偏向 0 或 1，可能存在类别不平衡或负样本构造过强/过弱。

碰撞过滤和 NMS 是推理阶段稳定输出的重要后处理。碰撞过滤直接根据夹爪实体盒和场景点云判断几何干涉，可弥补网络评分对局部噪声或未见几何的误判。NMS 则减少空间上高度重复的抓取，使最终 top-k 结果覆盖更多候选接触区域。若正式实验中出现 AP 不高但可视化结果部分合理的情况，应进一步分析候选是否因宽度、深度、物体 ID 或 GraspNet 17D 属性补全不一致而在官方评估中被惩罚。

典型失败原因预计包括：第一，单视角深度缺失导致背面几何不可见，模型只能基于局部可见表面推断，容易生成与真实完整物体相冲突的抓取；第二，透明、反光或细长物体会产生深度孔洞和边缘噪声，影响点云质心和局部几何；第三，局部点云过少时重复采样比例升高，PointNet++ 的局部邻域统计不稳定；第四，evaluator 的负样本分布若与 sampler 推理输出分布不一致，评分可能无法有效区分可执行候选。

### 4.3 研究展望

后续可从数据、模型和工程接口三个层面改进。

数据层面，可以引入更精细的点云质量控制。例如按物体可见点数量、离群点比例和局部半径筛选低质量样本；对深度边缘区域加入噪声增强，使模型适应真实 RGB-D 传感器的孔洞和抖动；在 evaluator 训练中增加由当前 sampler 生成的在线 hard negative，使负样本分布更贴近推理阶段。

模型层面，可以进一步强化评价器的几何判别能力。例如增加闭合区域点数、最近物体表面距离等显式几何特征，或在 scorer 中加入更密集的夹爪点云采样，使模型更准确地区分接触、穿模和空抓取。sampler 侧可探索更合理的潜变量维度和 KL 权重调度，以平衡候选多样性与重建精度。

后处理层面，可以将碰撞检测阈值、NMS 阈值和 top-k 策略与验证集指标联动调参。当前系统已经保留了局部坐标系与相机坐标系变换、GraspNet 17D dump、Open3D/Matplotlib 可视化、GraspNet API 评估和诊断 JSON 导出的接口，后续可以较方便地替换数据子集、增加新的候选筛选指标，或接入真实机械臂执行前的仿真验证。

> 【表 4-1 占位：最终消融实验，可比较是否使用 evaluator、是否使用碰撞过滤、是否使用 NMS 对指标的影响。】
>
> 【表 4-2 占位：不同失败类型的数量统计与原因分析。】

## 参考文献

[1] A. Mousavian, C. Eppner, and D. Fox. 6-DOF GraspNet: Variational Grasp Generation for Object Manipulation. ICCV, 2019.

[2] H.-S. Fang, C. Wang, M. Gou, and C. Lu. GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping. CVPR, 2020.

[3] C. R. Qi, L. Yi, H. Su, and L. J. Guibas. PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space. NeurIPS, 2017.
