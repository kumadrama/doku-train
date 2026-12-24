# Spec 046：TF Cangen 离线日更、全量向量导出与 SageMaker 发布验证记录

日期：2026-12-24（含对抗式 Code Review 17 项缺陷修复与全量复测）  
分支：`codex/cangen-resume-20261126`（本地实现与验收；未推送远端、未修改 `doku-iac`、未构建/推送 ECR 镜像或触发云端训练/发布）

## 1. 需求到实现与自动化测试追踪

| 需求 | 实现文件 | 自动化验证用例 | 结果 |
| :--- | :--- | :--- | :---: |
| R6–R7（按 `recall_eval` `ndcg@50` 选最优 epoch、`resume` 保留与校验、混合 `auc`/`mse` 监控上报） | `recommend_tf/train/comm/selection.py`、`comm/config.schema.json`、`training_pipeline.py`、`epoch_metrics.py`、`platforms/monitoring/report_metrics.py` | `recommend_tf/train/tests/test_cangen_selection.py`（6 项） | PASS |
| R8–R9（DDB `drama_features` `LEFT JOIN` `reco-offline` `DRAMA_BASE`、Base64 `md5Checksum`、前缀/路径穿越防线、`{"NULL": true}`、流式解压字节上限） | `recommend_tf/train/models/cangen/item_catalog.py` | `recommend_tf/train/tests/test_cangen_item_catalog.py`（4 项） | PASS |
| R10–R12（同 checkpoint `user_tower` SavedModel + 全量 `item_embeddings.npz` 导出、`user_transformations` 隔离、纯 User `feature-config.json`、`item_count` 移至 `manifest.json`、G1–G6 硬门禁与边界并列确定性 Top-K） | `recommend_tf/train/models/cangen/export_adapter.py`、`model_params.py`、`recommend_tf/train/export_model.py` | `recommend_tf/train/tests/test_cangen_export.py`（4 项） | PASS |
| R13–R15（`doku-tf-cangen-inference/v1` 加载器、`app.py` 惰性导入保证 Rerank 纯 stdlib、阈值分区确定性 Top-K、HTTP `/ping` 与 `/invocations`） | `recommend_tf/inference/artifact_loader.py`、`cangen_adapter.py`、`app.py` | `recommend_tf/inference/tests/test_cangen_inference.py`（5 项） | PASS |
| R2、R16（6 特征正向 `cloud_export`、`ManagedPublication` 跨日 `item_count` 变更兼容、`daily_pipeline.advance_release` 探活、`model_runtime` 8 项 Cangen `DOKU_*` 预算白名单与 `service.item_catalog`、`runtime_binding` 校验） | `recommend_tf/train/cloud_export.py`、`runtime_validation.py`、`platforms/sagemaker/{daily_pipeline,isolated_export,publish_model,runtime_binding}.py`、`platforms/model_management/{model_runtime,contracts}.py` | `recommend_tf/train/tests/test_cangen_daily_pipeline.py`（4 项） | PASS |
| R3（严禁改动 `models/rerank/`、`comm/early_stop.py`、`inference/official.py`；既有 Rerank 零回归） | `git diff` 隔离审计 + 既有回归套件 | 下表全量回归测试与隔离审计 | PASS |

## 2. 对抗式 Code Review 缺陷闭环（17/17 已修复并覆盖测试）

- **Critical（5/5）**：C1（`DRAMA_BASE` 大写匹配）、C2（`daily_pipeline` `_resolve_protocol` + Cangen 免二次 `serving_signature` 探活）、C3（动态 `item_count` 移出 `signature.json` 至 `manifest.json` 保障 `ManagedPublication` 跨日契约稳定）、C4（`app.py` 惰性导入 `cangen_adapter` 保持 Rerank v1 纯 stdlib 镜像零 `numpy` 依赖）、C5（`model_runtime` 为 Cangen 放行 8 项 `DOKU_*` 预算白名单且继续禁 `DOKU_MODEL_VERSION`/`DOKU_MODEL_ROOT` 与 Rerank `DOKU_*`）。
- **High（5/5）**：H1（强制校验 AWS DDB Base64 `md5Checksum`）、H2（阈值分区 O(N + k log k) 稳定打破 Top-K 边界并列分数）、H3（S3 前缀包含与 `..` 路径穿越拦截）、H4（`training_pipeline` `resume` 持久化与校验恢复的 `best`）、H5（`model_runtime`/`contracts`/`isolated_export`/`runtime_binding` 完整接入 `item_catalog` 与 Cangen `probe.request` 校验）。
- **Medium & Low（7/7）**：M1（`model_params._validate_feature_roles` 统一计算 `user_transformations`）、M2（`report_metrics` 对 `recall_top_k`/`embedding` 兼容 `auc`/`mse` 混合任务）、M3（`gzip.GzipFile` 流式解压上限与 DDB `{"NULL": true}` 兼容）、M4（`comm/config.schema.json` 与 `design.md` 同步）、M5（补齐 10 项缺失单测/集成测试）、L1（Cangen `feature-config.json` 仅保留 User 侧组与变换）、L2（`cloud_export` `verify_selection` 补齐 `mode` 与 `aggregation` 核对）。

## 3. 可执行命令与运行证据（修复后全量复测）

在工作树 `/Users/yujiatang/doku/doku-train/.worktrees/cangen-resume-20261126` 下执行：

| 检查项 | 执行命令 | 结果 |
| :--- | :--- | :--- |
| Spec 046 全套新增测试（含 6 特征 `cloud_export`、`ManagedPublication` 跨日、`advance_release`、stdlib 导入检查等） | `PYTHONPATH=. recommend_tf/.venv/bin/pytest -q recommend_tf/train/tests/test_cangen_selection.py recommend_tf/train/tests/test_cangen_item_catalog.py recommend_tf/train/tests/test_cangen_export.py recommend_tf/train/tests/test_cangen_daily_pipeline.py recommend_tf/inference/tests/test_cangen_inference.py` | **23 passed** (`60.44s`) |
| 推理容器全量测试（Rerank + Cangen + AppConfig + Executor） | `PYTHONPATH=. recommend_tf/.venv/bin/pytest -q recommend_tf/inference/tests/` | **52 passed** (`1.84s`) |
| 既有 Cangen 训练测试（Spec 029 + Spec 045） | `PYTHONPATH=. recommend_tf/.venv/bin/pytest -q recommend_tf/train/tests/test_cangen.py recommend_tf/train/tests/test_cangen_recall.py` | **77 passed** (`87.26s`) |
| Rerank 核心训练与导出回归 | `PYTHONPATH=. recommend_tf/.venv/bin/pytest -q recommend_tf/train/tests/test_early_stop.py recommend_tf/train/tests/test_inference_contract.py recommend_tf/train/tests/test_selected_metrics.py recommend_tf/train/tests/test_struct_export.py recommend_tf/train/tests/test_migration.py` | **76 passed** (`94.67s`) |
| 日更发布、监控、模型管理与运行时隔离回归 | `PYTHONPATH=. recommend_tf/.venv/bin/pytest -q recommend_tf/train/tests/test_monitoring_reports.py recommend_tf/train/tests/test_monitoring_context.py recommend_tf/train/tests/test_daily_publication.py recommend_tf/train/tests/test_daily_recovery.py recommend_tf/train/tests/test_model_management.py recommend_tf/train/tests/test_runtime_isolation.py recommend_tf/train/tests/test_rollout.py` | **110 passed** (`40.99s`) |
| 静态代码检查（全部 24 个新增与改动 Python 文件） | `.venv/bin/ruff check <24 files>` | **All checks passed!** (`0` errors) |
| Schema 结构校验 | `recommend_tf/train/comm/config.schema.json` JSON + `selection.oneOf` 校验 | **schema valid OK** |
| 零变更保护边界审计 | `git diff --stat -- recommend_tf/train/models/rerank/ recommend_tf/train/comm/early_stop.py recommend_tf/inference/official.py` | **空 diff（0 行改动）** |

## 4. 阶段二待办（明确未在阶段一执行）
- `doku-iac/envs/prod/tf_endpoint/` 新增 `tf-cangen` Endpoint、最小权限 IAM 角色（`doku-prod-role-tf-cangen-{training,inference}`）与告警；
- 构建并推送包含 Spec 046 的 `linux/amd64` ECR 镜像；
- 云端以 `publication.enabled=false` 完成首轮真实日训与独立导出验收，确认后再开启蓝绿自动发布；
- `doku-mono/content-rec-svc` 新增 `u2i_cangen_recall` 在线调用。
