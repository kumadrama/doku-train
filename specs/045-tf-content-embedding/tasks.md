# Spec 045：实施任务清单

## 任务顺序

1. **配置 Schema 与参数校验**
   - 更新 `recommend_tf/train/comm/config.schema.json`，声明顶层 `content_delivery`（v2/v3 与 `daily_root_uri` 两种 `oneOf` 形态，`additionalProperties: false`）。
   - 更新 `recommend_tf/train/models/rerank/config.schema.yml`，允许 `input_type: pretrained_vector` 与可选 `projection`。
   - 更新 `recommend_tf/train/models/rerank/model_params.py` 与 `recommend_tf/train/models/rerank/data_utils.py`，校验 `pretrained_vector` 组配置并复用 `layer()` 校验 `projection`。
2. **不可变 `content_delivery` 读取器与准备层接入**
   - 新增 `recommend_tf/train/comm/datasvr/content_delivery.py`，实现 v2/v3 `delivery.json` 校验、`drama-content-embedding-daily/v1` 每日纯字典跨天去重与 `prepare` 阶段按日查表，以及公共 `inject_content_dtypes()`。
   - 更新 `recommend_tf/train/comm/training_input.py`，接入 `ContentDelivery`（透传 `splits`）、固化字典到 `prepared/`、密封写出 `input/content-delivery.json` 并纳入 `prepared_identity`。
3. **TF 静态向量查表、投影层与 `PREDICT` 直传向量导出**
   - 更新 `recommend_tf/train/models/rerank/rerank_model.py`，实现 `pretrained_vector_features()`：`TRAIN`/`EVAL` 走独立 collection `pretrained_vectors` 冻结查表 + `tf.stop_gradient` + 投影 + `(content_index > 0)` 零掩码；`PREDICT` 走直传 `float32[B, D]` + 同名投影 + `(content_present > 0)` 零掩码。
   - 更新 `recommend_tf/train/comm/training_pipeline.py`、`recommend_tf/train/models/rerank/export_adapter.py` 与 `recommend_tf/train/export_model.py`，支持 `doku-tf-inference/v1` 与 `v2` 导出及 `EVAL` vs `SavedModel` parity 校验。
4. **自动化测试与验证**
   - 新增 `recommend_tf/train/tests/test_content_delivery.py`：覆盖 `config.schema.json` 校验、v3/v2 与 daily v1 端到端训练、SHA-256/缺失日期/行对齐 fail-closed、零梯度不变量、独立 `forward_validation`、以及 `v1`/`v2`（`padded-struct`）SavedModel 导出与 `content_present == 0` 掩码验证。
   - 运行 `recommend_tf` 全量测试、lint/format 与 `git diff --check`，记录 `specs/045-tf-content-embedding/verification.md` 并更新 `specs/README.md` 文档索引。
