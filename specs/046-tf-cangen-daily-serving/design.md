# Spec 046：TF Cangen 离线日更、全量向量导出与 SageMaker 发布设计

状态：阶段一设计已确认并完成本地实施与验证（见 [verification.md](verification.md)），阶段二云端 `doku-iac` 变更见 §8。

Source: 2026-12-23 会话确认需求、现网 `recommend_tf/platforms/{model_management,sagemaker}/` 与 `recommend_tf/inference/` 代码实证、PROD 数据湖 `dt=2026-12-23` 实测对账结果。

## 1. 端到端架构总览

完整复用现网 TF 3 段式日更底座，仅在 **选模、独立导出、制品加载与推理** 四个边界为 `model_type: "cangen"` 增加隔离分支：

```text
EventBridge ("TF Dataset Ready", FYP 29+1)
  └─▶ ECS worker.py + daily_pipeline.py  [复用：冻结29+1、状态机、AppConfig、幂等]
        ├─ Stage 1: SageMaker Training Job (Cangen exp5, 15 epochs)
        │     ├─ [新增] selection.recall_metrics (3任务等权 ndcg@50, mode=max)
        │     └─ 写出 sealed COMMITTED.json (doku-tf-run/v1) + selected-model-metrics.json
        │
        ├─ Stage 2: SageMaker Processing Job (isolated_export.py → cloud_export.py)
        │     ├─ [新增] item_catalog.py:
        │     │     S3 DDB drama_features (dt<=cutoff 最新 _SUCCESS, status=1)
        │     │     LEFT JOIN S3 prepared/reco-offline/<env>/base-feature (drama_base READY quality.score)
        │     ├─ [新增] models/cangen/export_adapter.py:
        │     │     ├─ Graph 1: 导出纯 User 侧 saved_model/ (3 × 64d L2)
        │     │     ├─ Graph 2: 同 checkpoint + 同 feature-state 跑全量 Item 塔 → item_embeddings.npz
        │     │     └─ 6 道工程完整性硬门禁 + 写出 doku-tf-cangen-inference/v1
        │     └─ 写出 sealed export COMMITTED.json (doku-tf-export/v1)
        │
        └─ Stage 3: publish_model.py  [复用蓝绿滚动与自动回滚，扩展 Cangen 制品/探针]
              ├─ 打包确定性 model.tar.gz (saved_model/ + item_embeddings.npz + metadata) → S3
              ├─ 更新 SageMaker Endpoint (doku-prod-tf-cangen)
              │     └─ [新增] inference/cangen_adapter.py:
              │           启动加载 item_embeddings.npz (~3.8MB) + TF Serving(user_tower)
              │           /invocations → User Emb @ Item Emb^T → 每任务独立 Top-K
              └─ verify_probe 探活 → 失败自动回滚 / 成功上报监控
```

## 2. 模块变更矩阵与依赖方向

遵循 `doku-train/AGENTS.md` 依赖约束（`comm` 不反向依赖具体模型，`inference` 不 import `train`）：

| 层次 | 文件路径 | 变更类型 | 职责说明 |
| :--- | :--- | :---: | :--- |
| Schema & 选模 | `recommend_tf/train/comm/config.schema.json` | 修改 | 顶层训练信封声明 `selection`（`recall_metrics` 与 `task_losses` 互斥二选一） |
| Schema & 选模 | `recommend_tf/train/comm/selection.py` | **新增** | `selection` 校验与 epoch 聚合评分（兼容 `task_losses` 与 `recall_metrics`） |
| Schema & 选模 | `recommend_tf/train/comm/training_pipeline.py` | 修改 | 按 `selection.recall_metrics` 聚合 `validation_recall_metrics` 选最优 epoch，并在 `resume` 时校验并持久化既有最优 `selection.json` |
| 选模记录 | `recommend_tf/train/comm/epoch_metrics.py` | 修改 | `read_selected_metrics` 保留所选 epoch 的 `validation_recall_metrics` |
| 全量剧目源 | `recommend_tf/train/models/cangen/item_catalog.py` | **新增** | S3 只读解析 DDB `drama_features` + `drama_base` 并做 `LEFT JOIN`、校验与 lineage 归档 |
| Cangen 导出 | `recommend_tf/train/models/cangen/export_adapter.py` | **新增** | User 塔 SavedModel 导出、同 checkpoint Item 塔批量推理、6 道工程门禁与产物写出 |
| 导出分发 | `recommend_tf/train/export_model.py` | 修改 | 按 `config["model_type"]` 分发 `"rerank"`（原样不变）与 `"cangen"`（调用 `models/cangen/export_adapter.py`） |
| 云导出封装 | `recommend_tf/train/cloud_export.py` | 修改 | 支持可选 `item_catalog` 绑定透传给 Cangen 导出，不破坏既有 Rerank `doku-model-export-request/v1` |
| 编排与发布 | `recommend_tf/platforms/sagemaker/daily_pipeline.py` | 修改 | 统一经 `_resolve_protocol` 解析发布与探活协议；Cangen 协议免二次 `serving_signature` 探活（主探活已验 `model_version`） |
| 编排与发布 | `recommend_tf/platforms/sagemaker/isolated_export.py` | 修改 | 透传绑定中的 `item_catalog`（存在时）到导出请求与 `service` |
| 编排与发布 | `recommend_tf/platforms/sagemaker/publish_model.py` | 修改 | 接受 `doku-tf-cangen-inference/v1` 打包发布，扩展 `verify_probe` 支持 Cangen Top-K 校验 |
| 编排与发布 | `recommend_tf/platforms/sagemaker/runtime_binding.py` | 修改 | 校验 Cangen `artifact_contract`、`item_catalog`、8 项 `DOKU_*` 推理预算环境变量及 `probe.request` |
| 编排与发布 | `recommend_tf/platforms/model_management/{model_runtime,contracts}.py` | 修改 | 注册 `service.item_catalog` 托管槽位，为 Cangen 推理放行白名单 8 项 `DOKU_*` 预算变量（保持禁止 `DOKU_MODEL_VERSION` / `DOKU_MODEL_ROOT`） |
| 在线推理 | `recommend_tf/inference/artifact_loader.py` | 修改 | 支持校验并加载 `doku-tf-cangen-inference/v1`（从 `manifest.json` 校验 `item_count` 与 `item_embeddings.npz` 形状/范数） |
| 在线推理 | `recommend_tf/inference/cangen_adapter.py` | **新增** | 解析 `doku-tf-cangen-request/v1`、复用 `request_adapter` 整理 User 特征、精确矩阵点积 + 阈值分区确定性 Top-K、格式化 `doku-tf-cangen-response/v1` |
| 在线推理 | `recommend_tf/inference/app.py` | 修改 | 仅在加载 Cangen 制品时惰性导入 `cangen_adapter`（保证 Rerank v1 保持纯 stdlib 零 `numpy` 依赖）；读取 `DOKU_MAX_TOP_K`（Cangen 必填） |
| 监控上报 | `recommend_tf/platforms/monitoring/report_metrics.py` | 修改 | 支持将 `validation_recall_metrics`（如 `hitrate@50`、`ndcg@50`）映射到 CloudWatch 指标 |

> **零变更保护清单**：`recommend_tf/train/models/rerank/*`、`recommend_tf/train/comm/early_stop.py`、`recommend_tf/inference/official.py` 均不做任何修改。

## 3. 训练选模扩展（`selection.recall_metrics`）

### 3.1 配置 Schema

在顶层训练配置 schema `recommend_tf/train/comm/config.schema.json` 的 `selection` 节点中，允许以下两种互斥声明之一：
- **既有模式**：`task_losses`（按验证集 loss 加权选模，保持兼容）；
- **新增模式（Cangen 日更默认）**：
  ```yaml
  selection:
    mode: max
    aggregation: weighted_sum
    recall_metrics:
      metric: ndcg@50
      tasks:
        cangen_complete: 1.0
        cangen_immersive_click: 1.0
        cangen_watch: 1.0
  ```
- 校验规则：
  - `recall_metrics.metric` 必须属于该配置 `recall_eval` 会产出的指标集合（`hitrate@<k>`、`ndcg@<k>`、`mrr`、`in_pool_hitrate@<k>`）；
  - `recall_metrics.tasks` 必须非空、全部为 `model.recall_eval.tasks` 的子集，权重均为有限正数；
  - 启用 `selection.recall_metrics` 时要求 `model.recall_eval.enabled == true`，否则在静态配置校验阶段 fail closed。

### 3.2 选模执行与持久化

- 在 `training_pipeline.py` 每个 epoch 结束、完成 `evaluate_recall` 后：
  - 当 `early is None` 且 `selection` 含 `recall_metrics` 时，读取 `record.get("validation_recall_metrics", {})`；
  - 提取每个目标任务的 `metrics[task][metric_name]["value"]`，要求全部非 `None` 且 `math.isfinite`；
  - 计算 `score = sum(val * w) / sum(w)`（或 `weighted_sum`，在等权 `1.0/1.0/1.0` 下单调等价，文档约定用加权均值便于人读，范围 `[0, 1]`）；
  - 按 `selection["mode"]`（`"max"`）更新 `best`，写入 `training/selection.json`：
    ```json
    {
      "epoch": 8,
      "score": 0.312058,
      "checkpoint": "/opt/ml/work/run/training/epoch-0008",
      "metric": "ndcg@50",
      "mode": "max",
      "tasks": {"cangen_complete": 1.0, "cangen_immersive_click": 1.0, "cangen_watch": 1.0}
    }
    ```
  - 同时在 `epoch_metrics.py:read_selected_metrics` 中保留 `record["validation_recall_metrics"]` 到 `selected-model-metrics.json` 的 `recall_metrics` 字段（仅当存在时写入，不破坏既有 Rerank `doku-selected-epoch/v1` 合同）。

## 4. 全量剧目画像表拉取设计（`item_catalog.py`）

### 4.1 绑定配置结构（`item_catalog`）

在导出绑定中显式声明双源路径与安全参数（零硬编码桶名）：

```json
{
  "schema_version": "doku-cangen-item-catalog/v1",
  "ddb_drama_features": {
    "bucket": "prod-data-lake-20260901071345278900000001",
    "prefix": "oltp/ddb/doku-ddb-feature/drama_features/",
    "lookback_days": 3,
    "status_published_value": 1
  },
  "reco_offline_base_feature": {
    "bucket": "prod-data-lake-20260901071345278900000001",
    "prefix": "prepared/reco-offline/prod/base-feature/",
    "lookback_days": 3
  },
  "min_item_count": 1000,
  "max_drop_ratio": 0.2,
  "previous_item_count": null,
  "max_download_bytes": 268435456
}
```

> `[INFERRED]` 为方便本地单元测试和离线回放，`item_catalog.py` 同时支持本地文件系统 fixture（`local_ddb_dir` / `local_base_feature_dir` 或注入 stub S3 client），确保全部单测与本地端到端烟测无需网络即可运行。

### 4.2 双源发现、校验与拼接算法

1. **主源：DDB `drama_features` 发现与读取**
   - 给定 `cutoff`（UTC 日期 `YYYY-MM-DD`，亦可由调用方显式指定 `as_of_date`），按 `[as_of_date, as_of_date - 1d, ..., as_of_date - lookback_days]` 顺序查找 `<prefix>dt=<D>/_SUCCESS`；
   - 解析 `_SUCCESS` JSON（要求存在 `date == D`、`data_root`、`finished_at`，且 `data_root` 严格落在 `<prefix>dt=<D>/` 内无 `..` 路径穿越），读取 `<data_root>/manifest-files.json`（每行一个分片对象，必填 `dataFileS3Key` 且落在 `<data_root>/` 内、必填 AWS 原生 Base64 编码 `md5Checksum`、可选 `itemCount`）与 `manifest-summary.json`（含 `exportTime`、`itemCount`）；
   - 按 `max_download_bytes` 限流读取每个 `.json.gz` 分片并强制校验 Base64 MD5，随后以 `gzip.GzipFile` 流式解压并受 `max_decompressed_bytes` 上限约束，校验总行数等于 `manifest-summary.json` 的 `itemCount`；
   - 逐行解析 DynamoDB JSON `Item`（对可选字段的 DynamoDB `{"NULL": true}` 按缺席/默认值处理）：
     - `drama_id`: `int(Item["drama_id"]["N"])`（必须 `> 0` 且全局无重复，否则 fail closed）；
     - `status`: `int(Item["status"]["N"])`（缺失则视为非 published 过滤掉）；仅保留 `status == status_published_value`（`1`）；
     - `i_genre_v2_ids`: `[int(x["N"]) for x in Item["genre_v2_ids"]["L"]]`（缺席按训练默认值 `[]`）；
     - `i_ep_cnt`: `int(Item["ep_cnt"]["N"])`（缺席按默认值 `0`）；
     - `i_typ`: `str(Item["typ"]["S"])`（缺席按默认值 `""`）；
     - `i_author_id`: `int(Item["author_id"]["N"])`（缺席按默认值 `0`）。
2. **质量分左连接源：`reco-offline` `drama_base` 发现与读取**
   - 在 `[as_of_date, ..., as_of_date - lookback_days]` 顺序下，列出 `<prefix>dt=<D>/` 中所有 `bundle_id=*/manifest.json`，按 `LastModified` 降序选最新一份（同秒按 `bundle_id` 字典序确定性打破平局）；
   - 校验 `manifest.json` 的 `schema_version == "prepared-base-feature-manifest/v1"`，定位 `datasets` 中 `dataset == "DRAMA_BASE"` 的描述符，校验 `key` 严格位于当前 `bundle_id` 目录内无路径穿越，下载并校验其 SHA256 严格等于 `object_checksum`；
   - 用 `pyarrow.parquet` 仅投影两列 `["metadata", "quality"]`：
     - 提取 `drama_id = int(metadata["entity_id"])`；
     - 当 `quality["status"] == "READY"` 且 `quality["score"]` 非空且有限时，记录 `quality_map[drama_id] = float(quality["score"])`；其余（`INSUFFICIENT_SAMPLE` 或 `score is None`）不写入 `quality_map`。
3. **确定性 `LEFT JOIN` 与输出**
   - 按 `drama_id` 严格升序输出剧目列表；每条记录补齐 `i_quality_score = quality_map.get(drama_id, default_quality_score)`（`0.0`）；
   - 产出完整 `item_catalog_lineage`：
     ```json
     {
       "ddb_source": {
         "dt": "2026-12-23",
         "success_uri": "s3://.../dt=2026-12-23/_SUCCESS",
         "export_time": "2026-12-23T07:00:00.000Z",
         "finished_at": "2026-12-23T08:32:22Z",
         "total_rows": 5408,
         "published_rows": 5160,
         "manifest_sha256": "..."
       },
       "base_feature_source": {
         "dt": "2026-12-23",
         "manifest_uri": "s3://.../bundle_id=.../manifest.json",
         "bundle_id": "prepared-...",
         "drama_base_sha256": "...",
         "total_rows": 7329,
         "ready_quality_matched_rows": 4926,
         "ready_quality_match_rate": 0.95465
       }
     }
     ```

## 5. 同 Checkpoint 双塔导出与门禁（`models/cangen/export_adapter.py`）

### 5.1 为什么 User 塔与 Item 塔必须拆成两个子图导出？

`cangen_model.py:model_fn` 在 `PREDICT` 模式下默认同时构建 User 与 Item 两个塔。若直接导出整图，SavedModel 会把 `i_*` 特征也挂进签名输入，违背双塔解耦。因此 `models/cangen/export_adapter.py` 按如下方式干净拆图：

1. **共享变量作用域复用**：仍通过 `with tf.variable_scope("model", reuse=tf.AUTO_REUSE):` 调用 `cangen_model` 的底层构件（`_subset_params`、`_build_group_inputs`、`dense_utils.user_tower` / `item_tower`、`dense_utils.dnn_layer`），确保变量名（`model/.../core_user_model/...`、`model/.../core_item_model/...`、`model/.../target_layer_<task>/{user,item}/...`、`model/.../embedding_tables/...`）与训练 checkpoint **100% 逐一对应**，无需重命名或权重拷贝。
2. **User 塔 SavedModel（Graph 1）**：
   - 仅构造 User 侧 placeholder（`user_tower_inputs` 涉及的组及派生变换，不含 `item_tower_inputs` 与任何 `label` 特征）；
   - `outputs = {task: user_emb_tensor}`（shape `[None, D]`，`float32`），签名 `serving_default`；
   - 运行 `reachable_inputs(outputs, inputs)` 强校验：确认所有可达输入均为 User/Context 特征，**0 个 `i_*` 或 label 输入**，且全图 **0 个 `PyFunc*` 算子**；
   - 数值一致性校验：用同一批合成 User 样本分别在原完整 `cangen_model.model_fn(..., EVAL)` 图和导出的 `saved_model/` 上运行，断言 `max(|u_saved - u_eval|) <= 1e-5`。
3. **Item 塔离线批量推理（Graph 2）**：
   - 在独立 `tf.Graph()` 中仅构造 Item 侧 placeholder（`item_tower_inputs`：`i_drama_id`、`i_genre_v2_ids`、`i_typ`、`i_author_id`、`i_ep_cnt`、`i_quality_score` 及 `i_ep_cnt_bucket` 变换），从**同一份最佳 checkpoint** 恢复变量，并用**同一份 `feature-state`**（`vocabs`、默认值）对全量剧目表按 `batch_size=2048` 分批前向推理；
   - 同样在合成 Item 样本上核对与完整 `cangen_model.model_fn(..., EVAL)` 的数值一致性（`<= 1e-5`）；
   - 写出无压缩或轻量压缩的 `item_embeddings.npz`（`np.savez` 无压缩以保证确定性字节与极速加载；5,160 × 3 × 64 × 4B ≈ **3.96 MB**）：
     - `drama_ids`: `np.ndarray[int64, (N,)]`（严格升序）
     - `emb_<task>`: `np.ndarray[float32, (N, D)]`（按配置导出任务列表逐一存储）

### 5.2 6 道工程完整性硬门禁（Fail Closed）

导出落盘 `manifest.json` 前依次执行，任一失败立即抛错并清理临时目录，不产出 `COMMITTED.json`：

| # | 门禁名 | 验收条件 |
| :-: | :--- | :--- |
| G1 | `FINITE_VALUES` | `item_embeddings.npz` 所有任务矩阵及合成探针 `user_embeddings` 均 `np.isfinite(...).all()` |
| G2 | `L2_NORM_BOUND` | 对配置 `norms` 末层为 `l2` 的任务，`max(|‖v‖_2 - 1.0|) <= 1e-4`（Item 全库 + 合成 User） |
| G3 | `FULL_CATALOG_COVERAGE` | `drama_ids` 正整数、严格递增无重复，且集合 100% 等于 DDB `status == 1` 全量剧目集合 |
| G4 | `ITEM_COUNT_FLOOR_AND_DROP` | `N >= min_item_count`；若提供 `previous_item_count`，要求 `N >= previous_item_count * (1 - max_drop_ratio)` |
| G5 | `SAVED_MODEL_PARITY` | `user_tower` SavedModel 与 EVAL 图在合成 User 批次上 `max_abs_diff <= 1e-5`；且零 `i_*`/label 可达输入、零 PyFunc |
| G6 | `END_TO_END_RETRIEVAL_PROBE` | 用加载器加载刚产出的目录 + 合成 User 跑 `cangen_adapter` 精确点积 Top-K，与直接用 EVAL 图算出的 Top-K `(drama_id, score)` 误差 `<= 1e-5` |

### 5.3 制品合同 `doku-tf-cangen-inference/v1`

导出目录文件清单：
```text
<package_root>/
├── manifest.json           # version="doku-tf-cangen-inference/v1", model_version, item_count, files(sha256), item_catalog_lineage, recall_eval_summary
├── signature.json          # version="doku-tf-cangen-signature/v1", model_type="cangen", inputs(user-only), outputs(per-task 64d), tasks, embedding_dim（不含每日变动的 item_count，保证 ManagedPublication 跨日契约稳定）
├── feature-config.json     # 仅 user-side input_features, defaults, dtypes, histories, user_transformations, required_raw_fields
├── export-report.json      # 6 道门禁逐项结果、双源统计、selected epoch recall_eval 指标
├── item_embeddings.npz     # drama_ids (int64[N]) + emb_<task> (float32[N, D])
└── saved_model/            # user_tower TensorFlow SavedModel (saved_model.pb + variables/)
```

## 6. 在线推理容器设计（`recommend_tf/inference/`）

### 6.1 启动与加载（`artifact_loader.py` + `app.py`）

- `artifact_loader.load(root)` 校验全文件 SHA256（拒绝软链接与未登记文件）：
  - 若 `manifest["version"] in {"doku-tf-inference/v1", "doku-tf-inference/v2"}` → 走既有 Rerank 返回结构（零变更）；
  - 若 `manifest["version"] == "doku-tf-cangen-inference/v1"`：
    1. 校验 `signature.json`（`version == "doku-tf-cangen-signature/v1"`、`model_type == "cangen"`、`tasks` 非空）；
    2. 校验 `saved_model/saved_model.pb` 与 `item_embeddings.npz` 存在；
    3. 一次性加载 `item_embeddings.npz` 为只读连续 `np.ascontiguousarray(..., dtype=np.float32)` 矩阵，复检 `drama_ids` 严格升序、`N == manifest["item_count"]`、无 NaN/Inf、各任务维度等于 `signature["embedding_dim"]`；
    4. `app.py` 启动 `tensorflow_model_server` 加载 `saved_model/`（沿用现有进程监督、`/ping` 就绪探活、并发信号量与超时预算，新增必填环境变量 `DOKU_MAX_TOP_K`，仅 Cangen 制品校验）；`app.py` 仅在 `contract == "doku-tf-cangen-inference/v1"` 时惰性导入 `cangen_adapter`，保证既有 Rerank v1 容器零 `numpy` 依赖，而阶段二构建的 Cangen 专用推理镜像需安装锁定版本的 `numpy` wheel。

### 6.2 `/invocations` 线协议与检索实现（`cangen_adapter.py`）

**请求（`doku-tf-cangen-request/v1`）**：
```json
{
  "schema_version": "doku-tf-cangen-request/v1",
  "top_k": 100,
  "tasks": ["cangen_complete", "cangen_immersive_click", "cangen_watch"],
  "instances": [
    {
      "ctx_platform": "ios",
      "ctx_ip_country": "US",
      "u_finished__drama_id": [101, 205],
      "...": "..."
    }
  ]
}
```
- `tasks` 可选，缺省为 `signature["tasks"]` 全部任务；传入未知任务名或空列表返回 `400`；
- `top_k` 必须为 `1 <= top_k <= DOKU_MAX_TOP_K`，实际截断 `k = min(top_k, item_count)`；
- `instances` 复用 `request_adapter.py` 的 User 特征校验、默认值补齐、历史截断/加权合并与张量打包逻辑（因为 `feature-config.json` 与 `signature.json` 沿用同构描述），输入仅包含 User 侧字段，传未知字段返回 `400`。

**容器内精确 Top-K 计算**：
1. 调用本地 TF Serving `POST /v1/models/rerank/versions/1:predict`（保持内部进程路径一致）拿到 `{task: float32[B, D]}`；
2. 对每个请求的 `task`：
   - 算 `scores = user_emb @ item_emb.T`（`float32[B, N]`；对 `B=1, N=5160, D=64`，单任务仅 `~330K` FLOPs，单核 CPU **< 0.15 ms**，3 任务合计 **< 0.5 ms**）；
   - 当 `k < N` 时先通过 `thr = np.partition(row_scores, N - k)[N - k]` 找到精确第 `k` 大阈值，收集严格大于 `thr` 的索引按 `(-score, drama_id)` 排序，再从已按 `drama_id` 严格升序排列的等于 `thr` 索引中取前 `k - len(above)` 项，在 O(N + k log k) 复杂度内保证边界并列分数严格按 `drama_id` 升序稳定打破平局；
   - 校验输出分数全部有限，无 NaN/Inf。

**响应（`doku-tf-cangen-response/v1`）**：
```json
{
  "schema_version": "doku-tf-cangen-response/v1",
  "model_version": "fyp_cangen_recall_v1-20261223-...",
  "item_count": 5160,
  "results": [
    {
      "cangen_complete": [{"drama_id": 1001, "score": 0.6421}, "..."],
      "cangen_immersive_click": [{"drama_id": 2048, "score": 0.7013}, "..."],
      "cangen_watch": [{"drama_id": 1001, "score": 0.6188}, "..."]
    }
  ]
}
```

## 7. 编排与发布集成（`isolated_export.py` / `cloud_export.py` / `publish_model.py`）

- **`isolated_export.py` & `cloud_export.py`**：
  - 在 `doku-model-export-request/v1` 中增加向后兼容的可选字段 `item_catalog`（仅当 `binding` 中配置了 `item_catalog` 时透传；`cloud_export.py` 对存在该字段的请求保留精确 schema 校验，对 Rerank 请求行为零变化）；
  - `cloud_export.py` 校验 `manifest["version"] == runtime["inference"]["artifact_contract"]`（Cangen 绑定为 `"doku-tf-cangen-inference/v1"`）；
  - `cloud_export.py` 校验选模结果时，对 `selection.recall_metrics` 走对应一致性核对，不触发 `early_stop` 路径。
- **`publish_model.py`**：
  - `publish_package` 支持 `doku-tf-cangen-inference/v1`，沿用确定性 `tar.gz` 打包逻辑将 `saved_model/` + `item_embeddings.npz` + 元数据一起打入不可变 S3 `model.tar.gz`；
  - `verify_probe` 按 `artifact_contract` 分发：对 Cangen Endpoint 发送合成 `doku-tf-cangen-request/v1`，断言返回 `doku-tf-cangen-response/v1`、`model_version` 精确匹配、`item_count >= min_item_count`、每任务返回 `min(top_k, item_count)` 条且严格降序、分数有限、`drama_id > 0`；失败直接走现有自动回滚。

## 8. 阶段二云端部署蓝图（`doku-iac`，阶段一不实施）

阶段一本地代码与端到端烟测验收通过后，阶段二按最小变更接入 `doku-iac`（需另行提 PR 审查并授权 apply）：
1. **独立 Endpoint & 告警**：在 `doku-iac/envs/prod/tf_endpoint/main.tf` 的 `local.endpoints` 增加 `"tf-cangen"` 条目，自动生成：
   - Endpoint：`doku-prod-tf-cangen` + 独立 5xx / p95 Latency CloudWatch 告警；
   - 推理角色：`doku-prod-role-tf-cangen-inference`（仅读 `ml/tf-inference/environment=prod/cangen/models/*`）；
   - 日训/导出角色：`doku-prod-role-tf-cangen-training`（在既有训练/工作前缀权限基础上，**仅对该角色**追加只读 `oltp/ddb/doku-ddb-feature/drama_features/*` 与 `prepared/reco-offline/prod/base-feature/*`）。
2. **灰度启用**：在 `model_management` 中注册 `tf-cangen` 模型组（复用 FYP `TF Dataset Ready` 事件源），初始 AppConfig 设为 `training.enabled=true`、`publication.enabled=false`，完成首轮真实日训与独立导出校验（核对 `export-report.json`、覆盖率与离线指标）后，再经审批开启 `publication.enabled=true` 滚动上线 Endpoint。
3. **线上召回调用边界（`doku-mono/content-rec-svc`，独立项目）**：在 Go 召回并行新增 `u2i_cangen_recall` Step 调 `doku-prod-tf-cangen`，拿到 3 路 Top-K 后由 Go 侧负责配额融合、实时下架过滤、地区屏蔽（`regiondeny`）与已看去重。

## 9. 可执行验证计划

阶段一完成代码后必须产出 `verification.md` 并附以下可执行证据：
1. **选模单测**：覆盖 `selection.recall_metrics`（`ndcg@50` max 选模、缺失指标/NaN 保护、全不可用写 `unavailable`、`selected-model-metrics.json` 留存、与旧 `task_losses` 兼容）。
2. **剧目画像源单测**：覆盖 DDB `_SUCCESS` + `manifest-files.json` + JSON.GZ 解析、回溯多日选择、`drama_base` `prepared-base-feature-manifest/v1` SHA256 校验与 `READY` vs `INSUFFICIENT_SAMPLE` 过滤、重复/非法主键 fail closed、`LEFT JOIN` 升序确定性与 lineage 完整性。
3. **Cangen 导出与门禁单测**：覆盖 `user_tower` SavedModel 导出与 EVAL 数值对齐（`<= 1e-5`）、零 `i_*`/label 可达输入断言、同 checkpoint 全量 `item_embeddings.npz` 生成，以及 G1–G6 每道门禁的正向通过与反向阻断用例（注入 NaN、破坏 L2 范数、缺剧、跌破下限、篡改文件校验和）。
4. **推理容器与发布链路集成测试**：覆盖 `artifact_loader` 加载 `doku-tf-cangen-inference/v1`、`cangen_adapter` 精确点积与确定性排序、非法请求返回 400、真实/mock TF Serving 端到端 `/invocations`、以及 `cloud_export` → `publish_package` → `verify_probe` 全链路模拟测试。
5. **全量回归与代码检查**：既有 `recommend_tf/train/tests/`（含 `rerank`、`cangen`、`early_stop`、`export`）与 `recommend_tf/inference/tests/` 100% 通过，`ruff` / `mypy` 无新增告警。
