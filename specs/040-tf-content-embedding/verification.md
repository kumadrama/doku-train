# Spec 040：TF 精排内容理解 Embedding 接入（阶段 1）验证记录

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

## 3. 未执行范围说明
- 本次仅完成本地实现与合成数据自动化验收，未执行云端 SageMaker 训练提交，也未修改线上推理导出与部署。
