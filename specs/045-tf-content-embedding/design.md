# Spec 045：TF 精排内容理解 Embedding 接入设计

## 1. 架构概览

本设计在 `recommend_tf/train` 内以最小侵入方式接入 `drama-fyp-content-delivery/v2`、`v3` 以及每日纯字典 `drama-content-embedding-daily/v1`，并支持 `PREDICT` 直传向量导出：

```text
[离线训练 / 评估]
delivery.json (v2/v3) 或 daily_root_uri/dt=YYYY-MM-DD/manifest.json (daily v1)
  ├─ 字典 Parquet ──► (daily v1 跨天去重) prepared/content_vectors/<name>.npy + metadata.json
  └─ prepare 阶段按 slices 对齐或按 dt 查表 day_lookup[dt][i_drama_id]
        ▼
  prepared/<split>/*.parquet  (仅新增 int32 content_index + 0/1 标量, 无大向量膨胀)
        ▼ (TF Session 初始化加载冻结字典到独立 collection "pretrained_vectors")
  rerank_model.py (TRAIN / EVAL):
    content_index ──► tf.gather(frozen_table) ──► tf.stop_gradient()
                  ──► projection dnn_layer ──► × (content_index > 0) ──► dnn_inputs

[在线推理导出 (PREDICT / SavedModel)]
线上 Ranker 从 Redis 读取 {has_episode_outlines, vector[D]} ──► 直传 SavedModel
  rerank_model.py (PREDICT):
    item__<dict_name> (float32[B, D]) ──► 同名 projection dnn_layer
                                      ──► × (item__content_present > 0) ──► dnn_inputs
  (无 frozen_table、无 StaticHashTable、签名中无 item__content_index)
```

## 2. 配置契约设计

### 2.1 可选顶层块 `content_delivery`（声明于 `recommend_tf/train/comm/config.schema.json`）
支持两种互斥形态（`oneOf`，`additionalProperties: false`）：
```yaml
# 形态 A：不可变 v2/v3 回刷交付
content_delivery:
  uri: s3://.../content-backfill/cu49-cu495-20261215-v3/delivery.json
  sha256: <64-hex>
  # 可选：独立 forward_validation 作为 test split
  test_uri: s3://.../content-backfill/cu49-cu495-20261215-forward-20261217-v3/delivery.json
  test_sha256: <64-hex>

# 形态 B：每日纯字典（drama-content-embedding-daily/v1）
content_delivery:
  daily_root_uri: s3://.../content-embeddings/v1
  # 可选：若显式提供则须覆盖本次运行 splits 及样本 i_cu_emb_version 引用的全部日期并逐日校验 SHA-256
  daily_sha256:
    "2026-12-15": <64-hex>
  # 可选：默认 true；分片含 i_cu_emb_version 时按样本版本查表（"" -> 0，NULL/缺列回退 dt）；false 时强制按分区 dt 查表
  use_sample_version: true
```
- 形态 A 中 `uri`/`sha256` 必选，`test_uri`/`test_sha256` 必须成对出现；`baseline` 组只需配置 `content_delivery` 而不声明 `pretrained_vector` 组，即可严格复用同一份 v3 `slices`。
- 形态 B 中在 `ContentDelivery.__init__` 预扫描分片合同与 `i_cu_emb_version` 唯一值，自动加载包含跨零点 `dt-1` 在内的全部必需日期字典，校验自签名 `content_sha256`（含 `content_sha256[:12]` 版本前缀匹配）与字典 Parquet SHA-256，并在 `_iter_daily_batches` 中仅消费 `i_cu_emb_version` 派生 `content_index` / `content_present` / `has_episode_outlines`（不进入模型张量或在线签名）。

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

### 3.4 `export_model.py` 与 `export_adapter.py`（`PREDICT` 直传向量导出）
- **密封元数据与 `prepared_identity` 验证**：
  - `training_input.py` 将 `content.identity_payload()` 写入 `input/content-delivery.json` 并纳入 `prepared_identity`；`export_model.py` 强制校验该密封文件存在、包含于 run 证据清单且 `prepared_identity` 匹配，同时校验各所需字典名存在于 `primary.dictionaries` 并提取其向量维度 `pretrained_vector_dims`。
  - `training_input.py` 与 `export_model.py` 共用 `inject_content_dtypes()` 推导 `expected_dtypes`，确保 `resolved-config.json` 与 `experiment-config.json` 严格一致。
- **双图 Parity 校验与 SavedModel 签名**：
  - `export_adapter.py` 生成确定性合成单位向量小表（`row 0 = 全 0`，`row 1/2 = 单位向量`）：
    1. 在 `EVAL` 图恢复 checkpoint 权重并给 `PRETRAINED_VECTOR_COLLECTION` 赋值后，运行 `content_index + tf.gather` 得到参考预测；
    2. 将合成 batch 经 `expand_pretrained_batches()` 展开为直传 `float32[B, D]` 向量 + `content_present` 标量，构建 `PREDICT` 图并导出 SavedModel（签名不含 `item__content_index`、不含冻结大表）；
    3. 重新加载 SavedModel 执行推理，与 `EVAL` 参考预测执行 `rtol=1e-6, atol=1e-7` 逐位一致性校验。
- **`doku-tf-inference/v1` & `v2` 契约输出**：
  - `feature-config.json` 记录 `pretrained_vectors: {dict_name: dim}`，并在 `dtypes` 中补全标量派生列（含 `content_present` 及被引用的 `has_episode_outlines`）；
  - `input_layout` 非空（`v2` / `padded-struct`）时，`synthetic-probes.json` 使用展开后的 `predict_batches` 生成直传向量探针。

## 4. 边界与安全约束
- 不在 `doku-train` 中硬编码任何 S3 路径、日期或生产凭据；所有 URI 与 SHA-256 均由配置显式传入。
- `data_sources` 混训模式暂不叠加 `content_delivery`（同时配置时直接报错 fail-closed，避免静默忽略）。
- 仅在 `daily_v1` 为 `False` 且未配置 `test_uri` 时允许 `test` split 为空；`daily_v1` 模式下 `test` split 严格 fail-closed。
