# Processed Dataset Format

`data/graspnet_pointcloud/` 是 T13 产出的静态训练数据目录，T14 对它的 metadata、索引和 shard 约定做收口，供后续 dataset / visualization / debug 直接复用。

## 目录结构

```text
data/graspnet_pointcloud/
  meta.json
  index.jsonl
  shards/
    shard_000000.npz
    shard_000001.npz
    ...
```

## `meta.json`

`meta.json` 描述整套产物的全局配置与兼容约定。当前版本：

- `dataset_format_version`: `1`
- `camera`: 当前产物固定为 `realsense`
- `depth_scale`: 当前产物固定为 `1000.0`
- `num_points`: 预处理后每个 object crop 的固定点数
- `grasp_repr`: 当前为 `translation_rotation_6d`

关键字段说明：

- `compatibility.backward_compatible_versions`
  表示读取侧可按当前 schema 兼容的版本列表。
- `index_schema.record_fields`
  表示 `index.jsonl` 每条记录的字段集合。
- `index_schema.sample_locator_fields`
  表示读取某个 sample 至少依赖 `shard_path` 与 `sample_offset`。
- `shard_schema.required_keys`
  表示每个 `shard_*.npz` 必须包含的 key。
- `shard_schema.optional_keys`
  表示可选 key，当前只允许 `points_cam` 和 `colors`。
- `grasp_repr_fields`
  显式说明 9D 抓取表示的字段顺序：
  `tx, ty, tz, rot6d_x1, rot6d_y1, rot6d_z1, rot6d_x2, rot6d_y2, rot6d_z2`

## `index.jsonl`

`index.jsonl` 是 sample 级索引，每行一条 JSON 记录，对应 `ProcessedSampleRecord`。

当前固定字段：

```text
sample_id
shard_id
shard_path
sample_offset
scene_id
frame_id
ann_id
camera
object_id
num_points
num_grasps
valid_point_count
num_points_after_workspace
num_points_after_outlier
center_cam
radius
factor_depth
```

约定：

- `sample_id` 格式为 `scene_XXXX_YYYY_object_ZZZ`
- `shard_path` 为相对 `data/graspnet_pointcloud/` 的路径
- `sample_offset` 为 sample 在对应 shard 内的行偏移
- `camera` 应与 `meta.json.camera` 一致
- `factor_depth` 是 sample 级深度缩放，当前数据应与 `meta.json.depth_scale` 一致
- `num_points` 应与 `meta.json.num_points` 一致

## `shard_*.npz`

每个 shard 文件名固定为：

```text
shards/shard_{shard_id:06d}.npz
```

必需 key：

```text
sample_id
scene_id
frame_id
ann_id
camera
object_id
factor_depth
points_local
grasps_local
grasp_widths
grasp_depths
grasp_heights
grasp_scores
grasps_raw_17d
T_local_to_cam
T_cam_to_local
center_cam
radius
valid_point_count
num_points_after_workspace
num_points_after_outlier
```

可选 key：

```text
points_cam
colors
```

当前 dtype / shape 约定：

- `points_local`: `float32 [B, num_points, 3]`
- `points_cam`: `float32 [B, num_points, 3]`，可选
- `colors`: `uint8 [B, num_points, 3]`，可选
- `grasps_local`: `object[B]`，每项为 `float32 [M, 9]`
- `grasps_raw_17d`: `object[B]`，每项为 `float32 [M, 17]`
- `grasp_widths/depths/heights/scores`: `object[B]`，每项为 `float32 [M]`
- `T_local_to_cam`, `T_cam_to_local`: `float32 [B, 4, 4]`
- `center_cam`: `float32 [B, 3]`
- `radius`: `float32 [B]`
- `factor_depth`: `float32 [B]`

## 读取兼容原则

- 训练和可视化入口只依赖 `meta.json`、`index.jsonl` 和对应 shard，不再回退读取 `data/graspnet_raw/`
- 读取侧先检查 `dataset_format_version`
- 若未来扩展字段，应只追加新字段，不改写已有字段语义
- 若未来引入新 `grasp_repr`，必须同步更新 `meta.json.grasp_repr*` 字段和读取侧分支
