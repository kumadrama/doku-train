# Spec 045：TF 精排内容理解 Embedding 接入验证记录

## 1. 验收标准追踪

| 验收项 | 覆盖测试 / 检查 | 结果 |
| :--- | :--- | :--- |
| AC-1：旧有 `recommend_tf` 兼容无回归 | `test_regularization.py`、`test_migration.py`、`test_experiment.py`、`test_input_pipeline.py`、`test_inference_contract.py` | 通过（64/64） |
| AC-2：`baseline`、`baseline+4+9`、`baseline+4+9+5` 及双向量端到端训练与评估，且 `baseline` 严格复用 v3 `slices` | `test_content_delivery.py::test_baseline_cu49_cu495_dual_and_forward_validation` | 通过 |
| AC-3：冻结向量不在 `trainable_variables` / `global_variables`、训练前后逐位不变、缺失行投影输出严格归零 | `test_content_delivery.py::test_pretrained_vectors_frozen_and_missing_rows_zeroed` | 通过 |
| AC-4：SHA-256 不匹配、缺 `content_delivery`、`i_drama_id` 错位、未配对 `test_uri` fail-closed；v2 兼容；阶段 1 `export_model` fail-closed | `test_content_delivery.py::test_content_delivery_fail_closed_and_v2_support` + `test_baseline_cu49_cu495_dual_and_forward_validation` | 通过 |
| AC-5：独立 `forward_validation`（不同词典行数与物理下标）`test` split 评估 | `test_content_delivery.py::test_baseline_cu49_cu495_dual_and_forward_validation` | 通过 |

## 2. 执行命令与结果

1. 新增测试与输入/推理合同回归：
   ```bash
   recommend_tf/.venv/bin/pytest recommend_tf/train/tests/test_content_delivery.py \
     recommend_tf/train/tests/test_input_pipeline.py \
     recommend_tf/train/tests/test_inference_contract.py -q
   ```
   结果：`28 passed in 70.27s`。

2. 正则、迁移与实验入口回归：
   ```bash
   recommend_tf/.venv/bin/pytest recommend_tf/train/tests/test_regularization.py \
     recommend_tf/train/tests/test_migration.py \
     recommend_tf/train/tests/test_experiment.py -q
   ```
   结果：`39 passed in 28.51s`。

3. 代码规范与格式检查：
   ```bash
   uvx --offline ruff check ... && uvx --offline ruff format --check ...
   ```
   结果：`All checks passed! 8 files already formatted`。

## 3. 阶段 2 扩展验证（每日纯字典 v1 + `PREDICT` 直传向量导出）

- **2026-12-22 每日字典 v1（`drama-content-embedding-daily/v1`）**：
  - `content_delivery.py` 支持 `daily_root_uri` + 可选 `daily_sha256` 读取每日 `dt=YYYY-MM-DD/{manifest.json, cu4plus9.parquet, cu4plus9plus5.parquet}`，按 `(i_drama_id, vector_hash, outline_flag)` 跨天去重合并成单张 `.npy` 并在 `prepare` 阶段按分片日期 `dt` 直接查表（零 `indices_*.parquet` 依赖、防跨天穿越）。
  - 实测 7 天 S3 回刷数据（`2026-12-15..2026-12-21`）去重合并为 `(5312, 1024)`，真实 S3 样本分片查表验证通过（`12-15` 97.46%、`12-16` 98.05%、`12-17` 97.75%）。
- **2026-12-22 `PREDICT` 直传向量导出与 Parity 校验（含 Code Review 与新规范加固）**：
  - `recommend_tf/train/comm/config.schema.json` 正式声明顶层 `content_delivery`（v2/v3 回刷与 `daily_root_uri` 两种 `oneOf` 形态，`additionalProperties: false`）；`specs/README.md` 完成 Spec 045 登记。
  - `training_input.py` 密封写出 `input/content-delivery.json`、透传 `splits` 给 `ContentDelivery`、修复 `daily_v1` `test` split `allow_empty` 与 `daily_sha256` 缺日期 fail-closed；与 `export_model.py` 共用 `inject_content_dtypes()`。
  - `rerank_model.py` 在 `mode == PREDICT` 下跳过 `frozen_table` / `tf.gather`，直接接收 `float32[B, D]`（如 `item__cu4plus9plus5`）和 `item__content_present`（+ 可选 `item__has_episode_outlines`）走同名 `Projection MLP` 与置零 mask，签名中彻底移除 `item__content_index`。
  - `export_adapter.py` / `export_model.py` 支持 `doku-tf-inference/v1` 与 `v2`（`padded-struct` + `synthetic-probes.json`），补全 `feature-config.json` 派生标量 `dtypes` 与 `prepared_identity` struct 兼容，并执行 `EVAL (content_index + tf.gather)` vs `SavedModel (直传 float32[B, D])` 的 `rtol=1e-6, atol=1e-7` 逐位一致性校验。
  - 全量测试：`recommend_tf/.venv/bin/pytest recommend_tf/train/tests -q -W ignore` → **`404 passed in 313.33s`**；`ruff check`、`ruff format --check` 与 `git diff --check` 全部通过。
