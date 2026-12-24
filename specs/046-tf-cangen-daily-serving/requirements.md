# Spec 046：TF Cangen 离线日更、全量向量导出与 SageMaker 发布需求

状态：阶段一需求已确认并完成本地实施与全量验收（见 [verification.md](verification.md)）；阶段二云操作与 `doku-iac` 变更待另行授权。

Source: 2026-12-23 会话 Grill-Me 逐项确认的 6 项核心决策（编排复用 `model_management` + `isolated_export`、Endpoint 返回每任务独立 Top-K、固定 15 epoch 按 3 任务等权 `NDCG@50` 选模、DDB `drama_features` LEFT JOIN `drama_base` 取全量 6 字段、全量工程完整性门禁 + 无离线 recall 下限阻断、按 `tf-cangen` 独立建云上资源且分两阶段交付）。

## 1. 目标与范围边界

- **R1（阶段一交付边界）**：本 Spec 阶段一仅交付 `doku-train` 仓库内的完整代码实现、配置 schema、合同测试、本地端到端导出与推理烟测（以及对应 `verification.md` 证据）；**不修改 `doku-iac`、不构建/推送 ECR 镜像、不提交云训练或更新线上 Endpoint**。
- **R2（复用现网 3 段式日更底座）**：接入现有 `recommend_tf/platforms/model_management/` 与 `recommend_tf/platforms/sagemaker/`（`daily_pipeline.py`、`isolated_export.py`、`publish_model.py`）的 3 段式日更流水线（`TF Dataset Ready` 触发冻结 29+1 数据集 → SageMaker Training Job → 独立 Processing Export Job → S3 不可变 `model.tar.gz` → SageMaker Endpoint 蓝绿滚动更新 + `verify_probe` + 自动回滚），不另起独立调度系统。
- **R3（严格隔离既有模型）**：不得修改 `recommend_tf/train/models/rerank/`、`recommend_tf/train/comm/early_stop.py` 及既有 `doku-tf-inference/v1`、`doku-tf-inference/v2` 的 Rerank 导出与在线推理行为；所有现有 FYP / Idea / Discovery 精排回归测试必须零回归通过。
- **R4（CPU-first 与数据边界）**：训练、导出、离线全量 Item 推理及在线推理容器均保持单机 CPU 执行；严禁直连线上 PostgreSQL、DynamoDB、Redis 或业务 RPC，所有离线输入仅消费 S3 不可变带完成标记的数据源。

## 2. 日更训练与选模需求

- **R5（基线训练配置）**：FYP Cangen 日更以已验证最优配置 `exp5` 为基线（29+1 滚动窗口、LN 塔结构、`batch_size=4096`、`lr=0.0015`、`candidate_batch_count=4096`、`random_candidate_cnt=1024`、共享 `adamw(wd=1e-4)`、固定 `max_epochs=15`、三目标 `cangen_complete` / `cangen_immersive_click` / `cangen_watch`），具体参数全部通过 YAML 声明，不写死为框架常量。
- **R6（按 `recall_eval` 选最优 Epoch）**：在 `recommend_tf/train` 配置 schema 与训练选模器中新增可选 `selection.recall_metrics` 分支，支持按指定离线召回指标（日更默认 3 任务等权 **`ndcg@50`**、`mode: max`）从全部 epoch 中选择最佳 checkpoint 写入 `training/selection.json`。
  - 既有 `selection.task_losses` 行为保持 100% 向后兼容；
  - 若某个 epoch 缺少选模所需任务的 `recall_eval` 指标或值为非有限数，该 epoch 不得参与胜出比较；全部 epoch 均不可用时显式写 `{"status": "unavailable", ...}`，不得静默回退到 `val_loss` 或末轮。
- **R7（指标留存与监控上报）**：`training/selected-model-metrics.json` 与监控事件需保留所选 epoch 的各任务 `validation_recall_metrics`（含 `hitrate@10/20/50/100`、`ndcg@10/20/50/100`、`mrr`、`corpus_size`），供后续监控看板消费。

## 3. 全量剧目画像表拉取需求

- **R8（双源不可变 S3 拼接合同）**：在独立导出阶段（Processing Job）读取以下两个 PROD 数据湖 S3 不可变源构建全量剧目 6 字段画像表（均位于同一数据湖桶，具体桶名与前缀由绑定配置显式声明，禁止硬编码）：
  1. **主表（5 个字段 + 全量已发布剧目宇宙）**：`oltp/ddb/doku-ddb-feature/drama_features/dt=<YYYY-MM-DD>/_SUCCESS` 指向的 DynamoDB PITR 导出 JSON.GZ 分片。仅消费带合法 `_SUCCESS`（且校验 `manifest-files.json` / `manifest-summary.json` 完整性）的分区，筛选 `status == 1`（已发布）的全部剧目，提取 `i_drama_id`、`i_genre_v2_ids`、`i_ep_cnt`、`i_typ`、`i_author_id`。
  2. **质量分左连接源（1 个字段）**：`doku-mono/reco-offline/` 产出的 `prepared/reco-offline/<env>/base-feature/dt=<YYYY-MM-DD>/bundle_id=<id>/manifest.json`（合同版本 `prepared-base-feature-manifest/v1`），校验 `drama_base/part-00000.parquet` 的 `object_checksum` 后读取 `metadata.entity_id` 与 `quality`；当且仅当 `quality.status == "READY"` 且 `quality.score` 有限时取值，否则按训练配置 `feature_default_values.i_quality_score`（`0.0`）填充。
- **R9（快照选择与防穿越规则）**：
  - 导出默认按配置 `cutoff`（或显式绑定日期）向前在受控回溯窗口（默认 3 天）内选择最新一份已完成的 DDB `_SUCCESS` 与 `base-feature` `manifest.json`；
  - 未找到合法已完成快照、存在重复 `drama_id`、主键非法（`<= 0`）或校验和不匹配时必须 **fail closed**，阻断导出；
  - 所有剧目按 `drama_id` 严格升序排列，保证跨次重试导出产物确定性一致；
  - 两个源的 S3 URI、日期、摘要、行数、`status == 1` 剧数及 `i_quality_score` READY 命中率全部记入导出 lineage 与 `export-report.json`。

## 4. 同 Checkpoint 双塔导出与工程门禁需求

- **R10（纯 User 塔 SavedModel 导出）**：从最佳 checkpoint 导出仅包含 User 侧计算图（共享底座 + 各任务 `user_projection`）的 `saved_model/`，输出各任务 64 维 L2 归一化向量。
  - 必须校验 `reachable_inputs`：严禁任何 Item 侧特征（`i_*`）、label 或审计字段进入 serving 签名输入；
  - 严禁导出图包含 `PyFunc` / `PyFuncStateless` / `EagerPyFunc` 算子；
  - 必须使用合成 User 样本校验导出的 SavedModel 与同 checkpoint EVAL 图数值一致性（最大绝对误差 `<= 1e-5`）。
- **R11（同 Checkpoint 离线 Item 向量生成）**：在同一次导出任务中，加载**同一份最佳 checkpoint** 与**同一份冻结 `feature-state`**（词表、默认值、`i_ep_cnt_bucket` 等表达式变换），对 R8 构建的全量已发布剧目表批量前向推理，产出 `item_embeddings.npz`（含 `drama_ids: int64[N]` 与每个导出任务的 `emb_<task>: float32[N, D]`）。
- **R12（工程完整性硬门禁，不设离线 Recall 下限阻断）**：导出提交 `COMMITTED.json` 前必须全部通过以下硬门禁，任一失败即阻断发布：
  1. **有限性**：所有 `item_embeddings` 与合成 `user_embeddings` 无 `NaN` / `Inf`；
  2. **L2 范数**：对声明了 `l2` 归一化的任务，全量 Item 向量与合成 User 向量均满足 `max(|‖v‖_2 - 1.0|) <= 1e-4`；
  3. **全量覆盖**：`item_embeddings.npz` 中的 `drama_ids` 严格唯一、升序、正整数，且与 DDB `status == 1` 剧目集合 100% 相等；
  4. **规模下限与骤降防护**：`N >= min_item_count`（由绑定显式配置，默认如 `1000`）；若绑定提供前一次线上剧目数基线，覆盖数不得低于配置比例（防上游异常空表/截断）；
  5. **端到端检索探针一致**：使用导出包内的 `saved_model/` + `item_embeddings.npz` 执行合成 User 检索，其 Top-K `(drama_id, score)` 与直接 TF 图点积结果一致；
  6. **遵循无指标质量门禁原则**：不因离线 `recall_eval`（如 `HR@50` / `NDCG@50`）数值高低阻断训练或导出，所有指标如实写入 `export-report.json` 并上报监控。

## 5. 推理制品合同与 SageMaker Endpoint 协议需求

- **R13（不可变制品合同 `doku-tf-cangen-inference/v1`）**：导出产出版本化不可变目录，包含 `saved_model/`、`item_embeddings.npz`、`feature-config.json`、`signature.json`、`export-report.json` 与最后写入的 `manifest.json`（含全文件 SHA256 清单、模型版本、`item_catalog_lineage` 与 `recall_eval_summary`）。`publish_model.py` 将其打成确定性 `model.tar.gz` 上传至 S3 不可变路径。
- **R14（在线推理容器扩展）**：`recommend_tf/inference/` 根据 `manifest.json` 的 `version` 分发加载器与处理器：
  - `doku-tf-inference/v1` / `v2` 保持原有 Rerank 逻辑不变；
  - `doku-tf-cangen-inference/v1` 启动时校验全文件 SHA256、常驻加载 `item_embeddings.npz` 到内存，并拉起本地 `tensorflow_model_server` 加载 `saved_model/`（User 塔）。
- **R15（`/invocations` 请求/响应协议）**：
  - 请求合同 `doku-tf-cangen-request/v1`：接收 `top_k`（受显式上限 `DOKU_MAX_TOP_K` 约束）、可选 `tasks`（缺省返回全部导出任务）及 `instances`（User 侧原始特征，复用 `request_adapter.py` 的历史截断/去重/加权归并与类型校验逻辑）；
  - 容器内对每个请求调 TF Serving 计算 3 个 64d User 向量，与内存中的全量 `item_embeddings` 做精确矩阵点积，返回**每个任务独立的 Top-K `[{"drama_id": int, "score": float}, ...]`**（按 `score` 降序、同分按 `drama_id` 升序确定性打破平局）；
  - 响应合同 `doku-tf-cangen-response/v1`：包含 `schema_version`、`model_version`、`item_count` 与按请求顺序排列的 `results`。
  - 日志严禁打印原始用户特征、请求体或凭据。
- **R16（发布探活与自动回滚）**：`publish_model.py` 的 `verify_probe` 支持对 Cangen Endpoint 发送合成 `doku-tf-cangen-request/v1` 探针，校验 200 状态、返回 `model_version` 精确匹配、每任务 Top-K 数量与单调降序、所有分数有限且 `drama_id` 为正整数；探活失败自动触发原有回滚链路。

## 6. 二期云端部署边界（本 Spec 仅定契约，阶段一不实施）

- **R17（独立资源与最小权限隔离）**：二期在 `doku-iac/envs/prod/tf_endpoint/` 中按 `tf-cangen` 新增独立 Endpoint（`doku-prod-tf-cangen`）、独立推理角色（`doku-prod-role-tf-cangen-inference`）与独立日训/导出角色（`doku-prod-role-tf-cangen-training`），仅向该角色额外授予 `oltp/ddb/doku-ddb-feature/drama_features/*` 与 `prepared/reco-offline/prod/base-feature/*` 的只读 S3 权限，不污染现有 `tf-rerank` 角色与 Endpoint。
- **R18（灰度上线开关）**：二期上线初期通过 AppConfig 设置 `training.enabled=true`、`publication.enabled=false`，先完成真实云端日训与独立导出验收，待人工评审通过后再开启自动发布与蓝绿切换；线上过滤（实时下架、地区屏蔽、已看去重）仍由 `doku-mono/content-rec-svc` 承担。
