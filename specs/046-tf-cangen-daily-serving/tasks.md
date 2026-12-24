# Spec 046：TF Cangen 离线日更、全量向量导出与 SageMaker 发布任务清单

状态：阶段一 M1–M6 已全部完成并通过全量回归验证（见 [verification.md](verification.md)）；阶段二云端部署待另行授权。

## 实施顺序与里程碑

### M1：按 `recall_eval`（`ndcg@50`）选最优 Epoch 与指标留存
- **文件范围**：
  - `recommend_tf/train/models/cangen/config.schema.yml`
  - `recommend_tf/train/comm/training_pipeline.py`
  - `recommend_tf/train/comm/epoch_metrics.py`
  - `recommend_tf/platforms/monitoring/report_metrics.py`
  - `recommend_tf/train/tests/test_cangen_selection.py`（新增）
- **TDD 步骤**：
  1. 先写单测覆盖：`selection.recall_metrics` 静态 schema 校验（互斥约束、合法指标名、开启 `recall_eval` 前置校验）；按 3 任务等权 `ndcg@50` 选出正确 epoch（即使该 epoch `val_loss` 非最低）；缺失指标跳过与全部不可用时显式写 `unavailable`；`selected-model-metrics.json` 携带 `recall_metrics`；旧 `task_losses` 配置零回归。
  2. 实现 schema、选模逻辑、`read_selected_metrics` 与监控映射。
  3. 跑通新增测试及既有 `test_cangen*.py`、`test_migration.py`。

### M2：全量剧目画像双源 S3 读取器（`item_catalog.py`）
- **文件范围**：
  - `recommend_tf/train/models/cangen/item_catalog.py`（新增）
  - `recommend_tf/train/tests/test_cangen_item_catalog.py`（新增）
- **TDD 步骤**：
  1. 用合成 DDB JSON.GZ（含 `_SUCCESS`、`manifest-files.json`、`manifest-summary.json`、`status=1/2` 混合）与合成 `drama_base` Parquet（含 `prepared-base-feature-manifest/v1`、`READY`/`INSUFFICIENT_SAMPLE`、SHA256 摘要）写全量单测，覆盖：
     - 正常双源 `LEFT JOIN`、按 `drama_id` 升序排序、缺失字段默认填充与 lineage 完整记录；
     - 多日回溯查找最新 `_SUCCESS` 与最新 `manifest.json`；
     - 异常场景 fail closed（缺 `_SUCCESS`、checksum 不匹配、重复或非正 `drama_id`、超出下载字节上限、`drama_base` schema 版本错误）。
  2. 实现 `item_catalog.py`（支持 S3 client 与本地 fixture 两种后端，零硬编码桶名）。
  3. 跑通 `test_cangen_item_catalog.py`。

### M3：同 Checkpoint `user_tower` SavedModel + `item_embeddings.npz` 导出与 6 道硬门禁
- **文件范围**：
  - `recommend_tf/train/models/cangen/export_adapter.py`（新增）
  - `recommend_tf/train/export_model.py`
  - `recommend_tf/train/tests/test_cangen_export.py`（新增）
- **TDD 步骤**：
  1. 基于合成数据跑 2-epoch 最小 Cangen 训练生成真实 sealed run，写导出与门禁单测覆盖：
     - 导出 `saved_model/` 仅含 User 侧输入（强断言零 `i_*`/label 可达输入、零 PyFunc），与同 checkpoint EVAL 图数值误差 `<= 1e-5`；
     - 同 checkpoint + 同冻结 `feature-state` 对全量剧目表推理产出 `item_embeddings.npz`（`drama_ids` 与 3 任务 `emb_<task>`），与 EVAL 图误差 `<= 1e-5`；
     - 校验目录合同 `doku-tf-cangen-inference/v1`（`manifest.json`、`signature.json`、`feature-config.json`、`export-report.json`、`item_embeddings.npz`、`saved_model/`）；
     - 6 道硬门禁正向通过与反向失败用例（NaN/Inf、L2 范数漂移、覆盖率不全、低于 `min_item_count` / 超过 `max_drop_ratio`、探针不一致）；
     - 确认 Rerank 既有导出测试 `test_struct_export.py` 零回归。
  2. 实现 `models/cangen/export_adapter.py` 并在 `export_model.py` 按 `model_type` 分发。
  3. 跑通 `test_cangen_export.py` 与既有导出测试。

### M4：在线推理容器 Cangen 协议与精确 Top-K 检索（`recommend_tf/inference/`）
- **文件范围**：
  - `recommend_tf/inference/artifact_loader.py`
  - `recommend_tf/inference/cangen_adapter.py`（新增）
  - `recommend_tf/inference/app.py`
  - `recommend_tf/inference/tests/test_cangen_inference.py`（新增）
- **TDD 步骤**：
  1. 先写单测覆盖：
     - `artifact_loader.load` 加载 `doku-tf-cangen-inference/v1` 与全文件 SHA256/形状/有限性/升序校验（篡改 `.npz` 或缺文件必拒绝）；
     - `cangen_adapter` 解析 `doku-tf-cangen-request/v1`、复用历史截断与加权合并、`top_k` 边界与 `tasks` 过滤、非法字段/越界返回 400；
     - 精确矩阵点积 + `argpartition` + `(-score, drama_id)` 确定性排序，结果与全量精确排序逐条一致；
     - HTTP `/ping` 与 `/invocations`（使用 stub TF Serving 后端）端到端测试；
     - 既有 `recommend_tf/inference/tests/` Rerank 测试零回归。
  2. 实现加载器、检索适配器与 `app.py` 分发。
  3. 跑通全部 `recommend_tf/inference/tests/`。

### M5：云导出、不可变打包、探活与日更编排接线
- **文件范围**：
  - `recommend_tf/train/cloud_export.py`
  - `recommend_tf/platforms/sagemaker/isolated_export.py`
  - `recommend_tf/platforms/sagemaker/publish_model.py`
  - `recommend_tf/platforms/sagemaker/runtime_binding.py`
  - `recommend_tf/train/tests/test_cangen_daily_pipeline.py`（新增）
- **TDD 步骤**：
  1. 写端到端编排单测（mock S3 / SageMaker / Runtime client）：
     - `isolated_export.prepare` 透传 `item_catalog` → `cloud_export.execute` 完成双源拉取 + Cangen 导出 + 落盘 `doku-tf-export/v1` `COMMITTED.json`；
     - `publish_package` 确定性打包 `doku-tf-cangen-inference/v1` 为 `model.tar.gz`；
     - `verify_probe` 验证 Cangen Top-K 响应（正常通过 + 版本错/乱序/NaN 触发回滚）。
  2. 实现上述编排与发布接线，保持 Rerank 合同零破坏。
  3. 跑通全链路编排测试。

### M6：全量回归验证与验收证据归档
- **范围**：
  1. 执行本地端到端烟测：2-epoch 合成 Cangen 训练 → `ndcg@50` 选模 → `export_model` 双源导出 → `artifact_loader` + `cangen_adapter` 检索校验；
  2. 运行 `recommend_tf/train/tests/` 与 `recommend_tf/inference/tests/` 全量回归测试、`ruff` 静态检查与 `git diff` 审查（确认 `models/rerank/`、`comm/early_stop.py` 零改动）；
  3. 编写 `specs/046-tf-cangen-daily-serving/verification.md` 并同步更新 `AGENTS.md` 状态。

## 显式延后至阶段二（不在本清单执行）
- `doku-iac/envs/prod/tf_endpoint/` 新增 `tf-cangen` Endpoint、最小权限 IAM 角色与 CloudWatch 告警；
- 构建并推送包含 Spec 046 的 `linux/amd64` ECR 镜像；
- 云端 `publication.enabled=false` 灰度首训与独立导出验收；
- `doku-mono/content-rec-svc` 新增 `u2i_cangen_recall` 在线召回调用。
