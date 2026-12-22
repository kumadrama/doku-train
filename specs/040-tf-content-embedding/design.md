# Spec 040：TF 精排内容理解 Embedding 接入设计（阶段 1）

## 1. 架构概览

本设计在 `recommend_tf/train` 内以最小侵入方式接入 `drama-fyp-content-delivery/v2` 与 `v3`：

```text
delivery.json (S3 / local, 校验 SHA-256)
  ├─ vectors/<sha>.parquet ──► prepared/content_vectors/<name>.npy + metadata.json
  ├─ (可选) test delivery  ──► prepared/content_vectors_test/<name>.npy + metadata.json
  └─ runs/<plan>/date=<D>/manifest.json + indices.parquet
        │ (按 slices 对齐原 FYP 分片, 逐行校验 i_drama_id)
        ▼
  prepared/<split>/*.parquet  (仅新增 int32 content_index + 0/1 标量, 无大向量膨胀)
        │
        ▼ (TF Session 初始化加载冻结字典到独立 collection "pretrained_vectors")
  rerank_model.py:
    content_index ──► tf.gather(frozen_table) ──► tf.stop_gradient()
                  ──► projection dnn_layer (Dense + LN + ReLU + Dropout)
                  ──► × (content_index > 0)
                  ──► concat into dnn_inputs
```

## 2. 配置契约设计

### 2.1 可选顶层块 `content_delivery`
```yaml
content_delivery:
  uri: s3://.../content-backfill/cu49-cu495-20261215-v3/delivery.json
  sha256: <64-hex>
  # 可选：独立 forward_validation 作为 test split
  test_uri: s3://.../content-backfill/cu49-cu495-20261215-forward-20261217-v3/delivery.json
  test_sha256: <64-hex>
```
- `uri` 与 `sha256` 必须成对出现；`test_uri` 与 `test_sha256` 必须成对出现。
- `baseline` 组只需配置 `content_delivery` 而不声明 `pretrained_vector` 组，即可严格复用同一份 v3 `slices`（自动排除 `2026-12-02 [00:00, 09:00)`）。

### 2.2 模型层 `config.schema.yml` 与 `model_params.py`
- `input_features.<group>.input_type` 扩展为 `enum: [scalar, embed, pretrained_vector]`。
- 当 `input_type == "pretrained_vector"` 时：
  - `features`：非空列表，元素为 `delivery.json` 中的字典名（如 `["cu4plus9"]`、`["cu4plus9plus5"]` 或 `["cu4plus9", "cu4plus9plus5"]`）；
  - `projection`：可选字典，直接复用 `model_params.layer()` 校验（`dims`、`acts`、`norms`、`layer_dropout`、`regs`）；不填则直接输出原始拼接向量；
  - `combiner`：仅允许 `concat`；不允许与 `history_pooling` 混用。
- 缺失/降级标量（`content_present`、`has_episode_outlines`）直接通过现有 `input_type: scalar` 引用，无需新配置概念。

## 3. 模块划分与数据流

### 3.1 新增 `recommend_tf/train/comm/datasvr/content_delivery.py`
职责：
1. **清单加载与完整性校验**（支持 `file://` 本地路径与 `s3://`，复用缓存目录 `execution.cache_dir`）：
   - 校验 `delivery.json` SHA-256 与版本（`drama-fyp-content-delivery/v2` / `v3`）；
   - 解析 `dictionaries`（v3 读取 `cu4plus9` / `cu4plus9plus5`；v2 映射为 `{"cu4plus9": {"uri": vectors_uri, "sha256": vectors_sha256}}`）；
   - 校验 `train`/`validation` 或 `forward_validation` 的 `manifest.json`、每日 `manifest.json`（含 `content_sha256` 签名）、`indices.parquet` 与 `vectors/<sha>.parquet` 的 SHA-256。
2. **向量字典固化**：
   - 校验每个字典第 0 行为 `i_drama_id == 0` 且全 0 向量，其余 `content_vector` 为 `float32[dim]`；
   - 将本次实验所需的字典矩阵（`shape=(N, dim), dtype=float32`）写入 `prepared/content_vectors/<dict_name>.npy`，并写 `prepared/content_vectors/metadata.json`（记录 `sha256`、`shape`、`delivery_sha256`、`outline_flags`）；
   - 若配置了 `test_uri`，单独校验并写入 `prepared/content_vectors_test/`。
3. **分片对齐与列注入**：
   - 对 `train`、`validation`（以及 `test`）每个 split，严格按交付日清单的 `slices` 列表定位原始 FYP 分片，校验分片 `uri` 与 `sha256` 与 `PublishedDataset` 分片一致（v3 自然只读取 `slices` 中保留的分片，跳过 `excluded_windows`）；
   - 按 `start` 与 `rows` 切片 `indices.parquet`，校验批内 `i_drama_id` 与原始样本分片逐行相等；
   - 注入 `content_index`（`int32`）、`content_present`（`float32`）、`has_episode_outlines`（`float32`）。

### 3.2 `training_input.py` 与 `prepared.py`
- 当配置包含 `content_delivery` 时：
  - 将 `content_index` 自动纳入 `dtypes`（`int32`），若有 `pretrained_vector` 组则确保 `content_index` 在 `prepared` 中保留；若 `content_present` / `has_episode_outlines` 在 `input_features` 或 `dtypes` 中被引用，自动按 `float32` 注入；
  - 将 `content_delivery` 元数据（交付 SHA-256、所选字典 SHA-256）写入 `prepared_identity` 与 `resolved-config.json`（不保留大矩阵，只存轻量元数据）；
  - `training_input.py` 走 `ContentDelivery` 对齐迭代器替代原始 `dataset.iter_batches()`。

### 3.3 `rerank_model.py` 与 `training_pipeline.py`
- **冻结变量与零梯度**：
  - 新增 `pretrained_vector_features(features, mode, params)`：
    - 为每个选中的字典名创建 `tf.get_variable(f"pretrained_vector/{name}", shape=(rows, dim), dtype=tf.float32, trainable=False, collections=["pretrained_vectors"])`（不在 `TRAINABLE_VARIABLES` 也不在 `GLOBAL_VARIABLES`），并记录其 `(var, assign_placeholder, assign_op)`；
    - 用 `content_index = features["item"]["content_index"]` 执行 `vec = tf.stop_gradient(tf.gather(table, content_index))`；
    - 若组内配置多个字典，沿 `axis=-1` 拼接后进入可选 `dnn_layer(projection, ...)`；
    - 输出乘以 `present = tf.cast(tf.greater(content_index, 0), tf.float32)[:, tf.newaxis]`，缺失行严格归零。
- **会话初始化与 Checkpoint 隔离**：
  - `training_pipeline.py` 的 `run()` 和 `evaluate_checkpoint()` 在 `sess.run([tf.global_variables_initializer(), tf.tables_initializer()])`（以及 `saver.restore()`）之后，显式加载对应 split 的 `.npy` 字典矩阵并运行 `assign_op`；
  - 因为冻结字典不在 `GLOBAL_VARIABLES` 中，`tf.train.Saver()` 自动跳过它们：
    1. Checkpoint 零体积膨胀；
    2. `evaluate_checkpoint(..., split="test")` 可无缝加载 `forward_validation` 的独立词典矩阵（即使行数 `N_test != N_train`）。
- **`fit_vocabulary` 兼容**：
  - `fit_vocabulary` 只扫描 `input_type == "embed"` 的特征组，天然跳过 `pretrained_vector` 组，无需扫描向量。

## 4. 边界与安全约束
- 不在 `doku-train` 中硬编码任何 S3 路径、日期或生产凭据；所有 URI 与 SHA-256 均由实验 YAML 显式传入。
- `data_sources` 混训模式暂不叠加 `content_delivery`（同时配置时直接报错 fail-closed，避免静默忽略）。
- `export_model.py` 若遇到含 `pretrained_vector` 的配置显式报错提示“阶段 1 暂未开放导出”，避免静默产出不兼容签名。
