# Spec 040：实施任务清单

## 任务顺序

1. **配置 Schema 与参数校验**
   - 更新 `recommend_tf/train/models/rerank/config.schema.yml`，允许 `input_type: pretrained_vector` 与可选 `projection`。
   - 更新 `recommend_tf/train/models/rerank/model_params.py` 与 `recommend_tf/train/models/rerank/data_utils.py`，校验 `pretrained_vector` 组配置并复用 `layer()` 校验 `projection`。
2. **不可变 `content_delivery` 读取器与准备层接入**
   - 新增 `recommend_tf/train/comm/datasvr/content_delivery.py`，实现 v2/v3 `delivery.json` 校验、字典固化（含可选 `test_uri` 前向验证字典）与按 `slices` 逐行对齐注入 `content_index` / `content_present` / `has_episode_outlines`。
   - 更新 `recommend_tf/train/comm/training_input.py`，在配置 `content_delivery` 时接入对齐读取、固化字典到 `prepared/` 并纳入 `prepared_identity`。
3. **TF 静态向量查表、投影层与评估隔离**
   - 更新 `recommend_tf/train/models/rerank/rerank_model.py`，实现 `pretrained_vector_features()`（独立 collection `pretrained_vectors`、`trainable=False` + `tf.stop_gradient`、`dnn_layer` 投影、缺失行 `× (content_index > 0)` 零掩码）。
   - 更新 `recommend_tf/train/comm/training_pipeline.py`，在 `run()` 与 `evaluate_checkpoint()` 中加载对应 split 的验证字典矩阵并初始化冻结变量；在 `export_model.py` 中对 `pretrained_vector` 显式 fail-closed。
4. **自动化测试与验证**
   - 新增 `recommend_tf/train/tests/test_content_delivery.py`：覆盖 v3/v2 校验、SHA-256/行对齐 fail-closed、`baseline` / `baseline+4+9` / `baseline+4+9+5` / 双向量端到端训练、零梯度不变量、缺失行零掩码、以及独立 `forward_validation` 不同行数词典评估。
   - 运行 `recommend_tf` 全量测试、lint/format 检查，记录 `specs/040-tf-content-embedding/verification.md` 并更新 `AGENTS.md` 文档索引。
