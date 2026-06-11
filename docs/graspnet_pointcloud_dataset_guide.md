# graspnet_pointcloud 数据集说明

这份文档回答两个问题：

1. 现在仓库里的 `data/graspnet_pointcloud/`，每个样本到底包含什么信息。
2. 这些样本是怎么从原始 GraspNet RGB-D 数据和抓取标注构建出来的。

相关实现以当前仓库代码为准，核心入口在：

- `grasp6d_real/graspnet/index_builder.py`
- `grasp6d_real/graspnet/dataset_writer.py`
- `grasp6d_real/graspnet/object_crop.py`
- `grasp6d_real/graspnet/label_adapter.py`
- `grasp6d_real/dataset/_processed_dataset.py`

## 1. 数据集定位

`graspnet_pointcloud` 不是原始 GraspNet 数据集，而是本项目面向训练阶段产出的静态预处理数据。

它把原始每帧 RGB-D 数据切成 object-level sample，再把点云、抓取标签和局部坐标系一起落盘，供后续：

- `CVAESamplerDataset`
- `EvaluatorDataset`
- 可视化 / debug

直接读取，不再训练时动态解析 PNG、MAT 和 GraspNetAPI。

目录结构如下：

```text
data/graspnet_pointcloud/
  meta.json
  index.jsonl
  shards/
    shard_000000.npz
    shard_000001.npz
    ...
```

其中：

- `meta.json` 是全局配置和格式声明
- `index.jsonl` 是 sample 级索引
- `shard_*.npz` 才是真正存放样本数组的地方

## 2. 一个 sample 的粒度是什么

当前一个 sample 对应：

`一个场景(scene) + 一帧(frame) + 该帧中的一个 object_id`

也就是 object-level sample，而不是 scene-level sample。

`sample_id` 规则在 `grasp6d_real/graspnet/dataset_writer.py` 里固定为：

```python
def _sample_id(scene_id: str, frame_id: str, object_id: int) -> str:
    return f"{scene_id}_{frame_id}_object_{int(object_id):03d}"
```

例如：

```text
scene_0031_0127_object_005
```

## 3. 每个 sample 包含什么信息

从代码上看，样本的完整内存结构由 `PreparedSample` 定义。

核心定义在 `grasp6d_real/graspnet/dataset_writer.py`：

```python
@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    scene_id: str
    frame_id: str
    ann_id: int
    camera: str
    object_id: int
    factor_depth: float
    points_local: np.ndarray
    points_cam: np.ndarray | None
    colors: np.ndarray | None
    grasps_local: np.ndarray
    grasp_widths: np.ndarray
    grasp_depths: np.ndarray
    grasp_heights: np.ndarray
    grasp_scores: np.ndarray
    grasps_raw_17d: np.ndarray
    T_local_to_cam: np.ndarray
    T_cam_to_local: np.ndarray
    center_cam: np.ndarray
    radius: float
    valid_point_count: int
    num_points_after_workspace: int
    num_points_after_outlier: int
```

可以把这些字段分成 5 类理解。

### 3.1 样本身份信息

- `sample_id`: 唯一字符串 ID
- `scene_id`: 场景 ID，例如 `scene_0031`
- `frame_id`: 帧 ID，例如 `0127`
- `ann_id`: 等于 `int(frame_id)`，用于对接 GraspNet API
- `camera`: 当前数据集约定里通常是 `realsense`
- `object_id`: 该 sample 对应的物体 ID
- `factor_depth`: 该帧深度缩放因子

### 3.2 点云信息

- `points_local`: 必需字段，shape 为 `[num_points, 3]`
  - 这是训练真正使用的物体局部点云
  - 坐标系不是相机系，而是该物体 crop 的局部坐标系
- `points_cam`: 可选字段，shape 为 `[num_points, 3]`
  - 与 `points_local` 一一对应，但保留在相机坐标系下
- `colors`: 可选字段，shape 为 `[num_points, 3]`
  - 每个点对应的 RGB 颜色

当前默认配置下，`num_points=1024`。

### 3.3 抓取标签信息

- `grasps_local`: shape `[M, 9]`
  - 当前训练使用的抓取表示
  - 由 `3D translation + 6D rotation` 组成
- `grasp_widths`: shape `[M]`
- `grasp_depths`: shape `[M]`
- `grasp_heights`: shape `[M]`
- `grasp_scores`: shape `[M]`
- `grasps_raw_17d`: shape `[M, 17]`
  - 保留原始 GraspNet 风格抓取表示，便于追溯和可视化

其中 `M` 是该物体对应的正样本抓取数量，不固定。

当前 9D 抓取表示字段顺序固定为：

```text
tx, ty, tz, rot6d_x1, rot6d_y1, rot6d_z1, rot6d_x2, rot6d_y2, rot6d_z2
```

生成逻辑在 `dataset_writer.py`：

```python
rotations = grasp_array[:, 4:13].reshape(-1, 3, 3)
translations = grasp_array[:, 13:16]
rot6d = _rotation_matrix_to_6d(rotations)
grasps_local = np.concatenate([translations, rot6d], axis=1).astype(np.float32, copy=False)
```

也就是说：

- `grasps_raw_17d` 保留了原始旋转矩阵和平移
- `grasps_local` 是训练侧直接消费的压缩表示

### 3.4 局部坐标系与几何统计

- `T_local_to_cam`: `[4, 4]`
- `T_cam_to_local`: `[4, 4]`
- `center_cam`: `[3]`
- `radius`: 标量

这里的局部坐标系定义很简单：以物体 crop 点云的质心为原点，方向与相机系保持一致，不额外旋转。

对应实现位于 `grasp6d_real/graspnet/object_crop.py`：

```python
center_cam = points_cam_array.mean(axis=0, dtype=np.float64).astype(np.float32)
points_local = (points_cam_array - center_cam[None, :]).astype(np.float32)
radius = float(np.linalg.norm(points_local, axis=1).max(initial=0.0))
T_local_to_cam, T_cam_to_local = make_local_frame(center_cam)
```

因此：

- `points_local = points_cam - center_cam`
- `T_local_to_cam[:3, 3] = center_cam`
- `T_cam_to_local[:3, 3] = -center_cam`

### 3.5 预处理统计信息

- `valid_point_count`: object mask 下、深度有效的原始点数
- `num_points_after_workspace`: workspace 过滤后的点数
- `num_points_after_outlier`: 离群点过滤后的点数

这些字段主要用于：

- 检查 sample 质量
- debug 预处理是否过度裁剪
- 追踪为什么某些样本有效点很少

## 4. 样本实际如何落盘

单个 sample 不会单独一个文件，而是先写进 shard。

### 4.1 `index.jsonl` 里有什么

`index.jsonl` 中每一行是一个 `ProcessedSampleRecord`，只保留定位 sample 所需的轻量信息：

```python
@dataclass(frozen=True)
class ProcessedSampleRecord:
    sample_id: str
    shard_id: int
    shard_path: str
    sample_offset: int
    scene_id: str
    frame_id: str
    ann_id: int
    camera: str
    object_id: int
    num_points: int
    num_grasps: int
    valid_point_count: int
    num_points_after_workspace: int
    num_points_after_outlier: int
    center_cam: list[float]
    radius: float
    factor_depth: float
```

它回答的是：

- 这个 sample 在哪个 shard
- 在 shard 里的第几个槽位
- 这个 sample 的基本统计是什么

### 4.2 shard 文件里有什么

真正的数组落盘在 `shard_*.npz`。

写盘逻辑在 `grasp6d_real/graspnet/dataset_writer.py::_write_shard`：

```python
payload: dict[str, Any] = {
    "sample_id": ...,
    "scene_id": ...,
    "frame_id": ...,
    "ann_id": ...,
    "camera": ...,
    "object_id": ...,
    "factor_depth": ...,
    "points_local": ...,
    "grasps_local": ...,
    "grasp_widths": ...,
    "grasp_depths": ...,
    "grasp_heights": ...,
    "grasp_scores": ...,
    "grasps_raw_17d": ...,
    "T_local_to_cam": ...,
    "T_cam_to_local": ...,
    "center_cam": ...,
    "radius": ...,
    "valid_point_count": ...,
    "num_points_after_workspace": ...,
    "num_points_after_outlier": ...,
}
```

可选补充字段：

- `points_cam`
- `colors`

shape 约定可概括为：

- `points_local`: `[B, 1024, 3]`
- `points_cam`: `[B, 1024, 3]`，可选
- `colors`: `[B, 1024, 3]`，可选
- `T_local_to_cam`, `T_cam_to_local`: `[B, 4, 4]`
- `center_cam`: `[B, 3]`
- `radius`: `[B]`
- `grasps_local`: `object[B]`，每项 `[M, 9]`
- `grasps_raw_17d`: `object[B]`，每项 `[M, 17]`
- `grasp_widths/depths/heights/scores`: `object[B]`，每项 `[M]`

这里 `B` 是一个 shard 内含的 sample 数，默认上限由 `shard_size=256` 控制。

## 5. 原始数据是怎么变成一个 sample 的

整体流程是：

`原始 GraspNet 子集 -> frame index -> per-frame 逐物体裁剪 -> 点云清洗/采样 -> 抓取标签转局部系 -> shard 落盘`

下面按代码链路拆开。

### 5.1 第一步：构建 frame 级索引

入口在 `grasp6d_real/graspnet/index_builder.py::build_frame_index`。

它先做数据完整性检查，再遍历：

- `scenes/scene_xxxx/<camera>/rgb`
- `depth`
- `label`
- `meta`
- `annotations`

然后把每一帧写成一个 `FrameRecord`。

核心代码：

```python
record = FrameRecord(
    scene_index=int(scene_dir.name.split("_")[-1]),
    scene_id=scene_dir.name,
    camera=camera,
    frame_index=int(frame_id),
    frame_id=frame_id,
    rgb_path=...,
    depth_path=...,
    label_path=...,
    meta_path=...,
    annotation_path=...,
    camera_pose_path=...,
    cam0_wrt_table_path=...,
    camK_path=...,
    collision_label_path=...,
    object_ids=meta["object_ids"],
    num_objects=meta["num_objects"],
    factor_depth=meta["factor_depth"],
)
```

这里已经把每帧中有哪些 `object_ids` 记录好了，后面预处理会按 object 展开成多个 sample。

### 5.2 第二步：读取一帧 RGB-D，并转成 organized 点云

预处理主入口是 `grasp6d_real/scripts/preprocess_graspnet.py`，它最终调用：

```python
preprocess_graspnet_dataset(
    config,
    load_frame_fn=load_rgbd_frame,
    frame_records=frame_records,
)
```

真正的 per-frame 逻辑在 `grasp6d_real/graspnet/dataset_writer.py::_process_frame_record`：

```python
frame = load_frame_fn(
    dataset_root=config.dataset_root,
    scene_id=frame_record.scene_id,
    frame_id=frame_record.frame_id,
    camera=config.camera,
)
points_organized, valid_mask = depth_to_cloud(
    depth=frame.depth,
    camK=frame.camK,
    depth_scale=frame.factor_depth,
    organized=True,
)
scene_grasp_group = load_frame_grasp_labels(
    frame=frame,
    graspnet_root=config.dataset_root,
    fric_coef_thresh=config.fric_coef_thresh,
).grasp_group
```

这里得到三样东西：

- 当前帧的 RGB / depth / label / 内参
- 与像素对齐的 organized 点云 `points_organized`
- 当前帧全部正抓取 `scene_grasp_group`

### 5.3 第三步：从 frame 中裁出单个物体

同一个 `_process_frame_record` 会遍历该帧所有 `object_id`：

```python
object_crop = crop_object_from_frame(
    frame,
    object_id=int(object_id),
    points=points_organized,
    valid_mask=valid_mask,
)
```

`crop_object_from_frame` 的逻辑是：

1. 用 `label == object_id` 形成物体 mask
2. 和有效深度 mask 相交
3. 取出该物体的 `points_cam`
4. 用质心构建局部坐标系
5. 生成 `points_local`

也就是说，一个 object sample 的点云来源是：

- 只保留该物体分割 mask 内的点
- 只保留深度有效点
- 再平移到以物体质心为原点的局部系

### 5.4 第四步：把该物体的抓取标签变到局部坐标系

代码仍在 `_process_frame_record`：

```python
camera_object_grasps = filter_grasps_by_object(scene_grasp_group, object_id=int(object_id))
local_grasp_labels = grasp_group_to_local_grasp_labels(
    camera_object_grasps,
    object_crop.T_cam_to_local,
)
```

这里完成两件事：

1. 从当前 frame 的全部抓取里筛出属于该 `object_id` 的抓取
2. 把这些抓取从相机系变换到 object local 系

坐标变换底层在 `grasp6d_real/graspnet/label_adapter.py::transform_grasp_group`：

```python
grasp_array[:, 4:13] = np.matmul(frame_rotation[None, :, :], grasp_rotations).reshape(-1, 9)
grasp_array[:, 13:16] = grasp_translations @ frame_rotation.T + frame_translation[None, :]
```

这保证了后面 `grasps_local` 和 `points_local` 处在同一个坐标系里。

### 5.5 第五步：清洗点云并固定采样到 `num_points`

真正组装 sample 的函数是 `build_preprocessed_sample(...)`。

里面首先调用：

```python
sampled = clean_and_sample_points(
    effective_object_crop.points_local,
    num_points=int(num_points),
    colors=effective_object_crop.colors,
    outlier_method=str(outlier_method),
    outlier_nb_neighbors=int(outlier_nb_neighbors),
    outlier_std_ratio=float(outlier_std_ratio),
    repeat_if_less=bool(repeat_if_less),
    rng=rng,
)
```

`clean_and_sample_points` 的处理顺序是：

1. workspace 过滤
2. statistical outlier removal
3. 随机采样到固定点数
4. 如果点不够且 `repeat_if_less=True`，允许重复采样补足

当前默认配置下通常启用：

- `outlier_method="statistical"`
- `num_points=1024`

所以训练看到的每个 sample 点云都是固定大小的 `[1024, 3]`。

### 5.6 第六步：把抓取从原始 17D 表示转换为训练使用的 9D 表示

在 `build_preprocessed_sample(...)` 中：

```python
grasps_raw_17d = np.stack(
    [label.as_grasp_array() for label in effective_local_grasp_labels],
    axis=0,
).astype(np.float32)
grasps_local, grasp_widths, grasp_depths, grasp_heights, grasp_scores = _local_grasps_to_repr(grasps_raw_17d)
```

其中 `_local_grasps_to_repr(...)` 完成：

- 从 17D 中取出旋转矩阵和平移
- 旋转矩阵转成 6D rotation representation
- 拼成 `[tx, ty, tz, rot6d...]`
- 另外把 `width/depth/height/score` 单独拆出来

因此一个 sample 同时保留：

- 训练直接用的 `grasps_local`
- 可追溯原始语义的 `grasps_raw_17d`

### 5.7 第七步：按 shard 写盘，并生成索引和 meta

预处理主循环在 `preprocess_graspnet_dataset(...)` 中完成：

1. 不断累计 `PreparedSample`
2. 每达到 `shard_size` 个 sample 就调用 `_write_shard(...)`
3. 为每个 sample 生成 `ProcessedSampleRecord`
4. 追加写入 `index.jsonl`
5. 最后写 `meta.json`

核心落盘逻辑：

```python
shard_path = _write_shard(output_root, shard_id, shard_samples)
final_records = _records_for_shard(
    samples=shard_samples,
    shard_id=shard_id,
    shard_path=shard_path,
    output_root=output_root,
)
append_jsonl(index_path, [asdict(record) for record in final_records])
meta = build_processed_meta(...)
meta_path = write_processed_meta(output_root, meta)
```

## 6. 训练读取时，真正消费哪些字段

训练不是直接用 shard 全字段，而是通过 `ProcessedObjectDatasetBase` 统一读取。

关键代码在 `grasp6d_real/dataset/_processed_dataset.py`：

```python
sample = self.reader.load_sample(record)
points = np.asarray(sample["points_local"], dtype=np.float32)
grasps = np.asarray(sample["grasps_local"], dtype=np.float32)
scores = np.asarray(sample["grasp_scores"], dtype=np.float32)
```

也就是说，训练主路径最核心依赖的是：

- `points_local`
- `grasps_local`
- `grasp_scores`

其余字段更多用于：

- 元信息回传
- 构造负样本
- 调试和可视化

### 6.1 `CVAESamplerDataset` 返回什么

`grasp6d_real/dataset/cvae_sampler_dataset.py` 会从一个 sample 的全部正抓取里随机抽一个：

- `points`: `[1024, 3]`
- `grasp`: `[9]`
- `quality`: 标量

可选还会返回：

- `grasps`: `[M, 9]`
- `qualities`: `[M]`

### 6.2 `EvaluatorDataset` 返回什么

`grasp6d_real/dataset/evaluator_dataset.py` 会基于正抓取再构造负样本，输出：

- `points`: `[1024, 3]`
- `grasp`: `[9]`
- `label`: `0/1`
- `quality`
- `positive_grasp`
- `positive_quality`
- `is_negative`
- `negative_kind`

所以从任务角度看：

- sampler 数据集把一个 object sample 视作 “点云 + 一个正抓取”
- evaluator 数据集把一个 object sample 视作 “点云 + 一个待判别抓取”

## 7. 可以把当前 sample 简化理解成什么

一句话概括：

> `graspnet_pointcloud` 的一个 sample，就是“某一帧里的某个物体”的固定大小局部点云，以及该物体在同一局部坐标系下的全部正抓取标签。

再展开一点：

- 点云已经从 scene 点云裁成 object crop
- 点数已经固定到 `1024`
- 抓取已经从相机系转换到物体局部系
- 抓取表示已经从原始 17D 转成训练使用的 9D
- 同时保留了足够多的辅助字段，方便回到相机系、可视化和 debug

## 8. 最值得记住的几个字段

如果只关心“训练最核心的数据是什么”，可以只记这几项：

- `points_local [1024, 3]`
- `grasps_local [M, 9]`
- `grasp_scores [M]`
- `T_local_to_cam [4, 4]`
- `center_cam [3]`
- `sample_id / scene_id / frame_id / object_id`

如果只关心“这个 sample 如何从原始数据来”，记这条链路就够：

`RGB-D frame -> object mask crop -> local frame by centroid -> sample 1024 points -> transform GT grasps to local -> write shard`

## 9. 相关补充文档

如果你还想看磁盘字段约定本身，可以继续看：

- `docs/processed_dataset_format.md`

那份文档更偏格式契约；本文更偏“样本语义 + 构建过程 + 关键代码”。
