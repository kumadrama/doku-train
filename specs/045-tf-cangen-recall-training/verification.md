# Spec 045：TF Cangen 召回负采样、塔增强与离线召回评估验证记录

状态：本地实现与全量回归验收通过；未执行云训练、未上传远端或变更生产环境。

对应文档：[requirements.md](requirements.md)、[design.md](design.md)、[tasks.md](tasks.md)。

## 1. 运行环境

- 工作区：`/Users/yujiatang/doku/doku-train/.worktrees/cangen-resume-20261126`（分支 `codex/cangen-resume-20261126`，基线 `82a9d11` / `origin/main` `7e36a9b`）
- Python / TensorFlow：Python 3.10.20（`recommend_tf/.venv/bin/python`），TensorFlow 2.11 CPU-only（`TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1`）
- 验证日期：2026-12-16

## 2. 需求到测试追踪

| 需求 | 覆盖测试与代码路径 | 结果 |
| :--- | :--- | :--- |
| R1–R4（向后兼容、零 rerank 影响、不改 early_stop） | `recommend_tf/train/tests/test_cangen.py`（全部 22 项，含 Spec 029 四任务早停/恢复/独立进程复现/Finder 参考函数对照）；`test_spec029_pointwise_omits_logq_and_recall_metrics`（显式断言旧 pointwise 不产出 `__cangen_logq__` 与 `recall_metrics`）；全量 `recommend_tf/train/tests`（445 项含全部 `rerank`/LHUC/struct/daily 回归）；`recommend_tf/inference/tests`（40 项） | PASS |
| R5–R7（multiclass 混训、正例门控、双塔共享模式） | `test_cangen_recall.py::test_sparse_bpos_multiclass_loss_exact_equivalence_to_full_bx_c`、`test_shared_vs_independent_item_towers`、`test_user_share_bottom_false_creates_per_task_user_towers`、`test_end_to_end_recall_train_resume_and_evaluate_checkpoint` | PASS |
| R8–R11（Raw Feature FIFO 队列、源头抽样、去重、二次子采样、零损 `B_pos × C`） | `test_candidate_queue_fifo_source_subsampling_and_epoch_reset`、`test_process_candidate_item_and_secondary_subsampling`、`test_sample_candidate_random_no_self_collision_and_full_fallback`（验证 `random` 无正例自碰撞及 `C <= K` 自动退回全量矩阵乘）、`test_sparse_bpos_multiclass_loss_exact_equivalence_to_full_bx_c`（覆盖 3 种 multiclass loss × `loss_by_weight` × 全零正例 batch）、`test_string_candidate_key_and_sparse_candidate_feature_end_to_end`（覆盖 `string` key 与 `SparseTensor` 候选特征）、`test_item_transformations_ignore_unused_and_user_history_transforms` | PASS |
| R12（离线静态 LogQ 与 OOV 兜底） | `test_offline_static_logq_lookup_oov_and_train_only`、`test_end_to_end_recall_train_resume_and_evaluate_checkpoint`、`test_string_candidate_key_and_sparse_candidate_feature_end_to_end`（验证 `int64` / `string` 键 `feature-state.json` 固化 `__cangen_logq__` 与 OOV `-10.0` 截断） | PASS |
| R13–R15（现代 MLP 顺序 `bn`/`ln`/`bnr`/`l2`/`dropout`、`UPDATE_OPS`、`logits_tao`） | `test_tower_norms_dropouts_modern_mlp_order_and_bn_update_ops`（独立 NumPy 对照 LN/BN/BNR/L2、TRAIN/EVAL dropout 切换、BN `moving_mean` 随 `train_op` 更新）、`test_spec045_fail_closed_validation`（验证 `l2 + dropout > 0` fail-closed） | PASS |
| R16（`eval_only` 全库精确 Top-K 与池内 `in_top_k`） | `test_recall_eval_hand_calculated_and_pessimistic_ties`、`test_recall_eval_non_finite_fails_closed`、`test_recall_eval_scalar_true_filter_and_non_bool_fail_closed`、`test_input_pipeline_columns_prefetch_and_query_sample_ratio_and_timing`（验证 `columns` + `prefetch_batches=2`、`query_sample_ratio` 下 `in_pool_hitrate@K` 统计口径一致、`recall_eval/compute` timing span 记录）、`test_end_to_end_recall_train_resume_and_evaluate_checkpoint` | PASS |
| R17–R18（schema fail-closed、复现与 epoch 边界恢复） | `test_schema_declares_spec045_fields_and_parses_cleanly`、`test_spec045_fail_closed_validation`（14 项）、`test_review_fail_closed_schema_and_candidate_key_overwrite`（15 项，含 `candidate_key` 被 transform 覆写、非法 filter 语法及各类 `null`/空列表/类型越界）、`test_parameters_validates_dtypes_for_candidate_key_and_features`、`test_end_to_end_recall_train_resume_and_evaluate_checkpoint` | PASS |

## 3. 可执行命令与输出摘要

1. **Spec 029 & Spec 045 专项回归（22 + 52 = 74 项）**
   - 命令：`PYTHONPATH=$PWD TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_cangen.py recommend_tf/train/tests/test_cangen_recall.py -v -p no:cacheprovider --disable-warnings`
   - 结果：全部 74 项通过（`test_cangen.py` 22 项 + `test_cangen_recall.py` 52 项）

2. **代码格式、静态检查、锁文件与推理回归**
   - `.venv/bin/ruff format --check .` → PASS
   - `.venv/bin/ruff check .` → `All checks passed!`（PASS）
   - `.venv/bin/mypy recommend` → `Success: no issues found in 70 source files`（PASS）
   - `UV_OFFLINE=1 uv lock --check && env -u UV_PROJECT_ENVIRONMENT UV_OFFLINE=1 uv lock --project recommend_tf --check` → `Resolved 69 packages / Resolved 59 packages`（PASS）
   - `.venv/bin/python -m unittest discover -s recommend_tf/inference/tests -p 'test_*.py' -v` → `Ran 40 tests in 0.628s | OK`（PASS）

3. **TF 训练全量回归测试（445 项，Review 修复与补测后重跑）**
   - 命令：`PYTHONPATH=$PWD TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests -p no:cacheprovider --disable-warnings`
   - 结果：`445 passed, 301 warnings in 369.56s (0:06:09)`（PASS）

## 4. 代码审查与修复闭环

- 独立对抗性 Code Review 共识别 10 项问题（5 High / 4 Medium / 1 Low）及缺失测试项，均已完成修复并回归验收：
  - `item_transformations` 改为基于 `item_tower_inputs` 的 SSA 传递闭包过滤，避免未使用的 item 派生特征或用户历史组常量 transform 引发 `KeyError`；
  - `candidate_key` 被 `feature_transformations` 覆写时 fail-closed 拒绝，消除 LogQ 与队列/去重/召回评估的键不一致风险；
  - `sample_candidate_indices(method="random")` 排除正例自身下标防止自碰撞，`get_multiclass_loss` 仅在 `C > sample_candidate_cnt` 时启用子采样，且在 `K * 2 > C` 时采用 `matmul + batch_gather` 避免 3D gather 膨胀；
  - `recall_eval.py` 的 `max_queries` 蓄水池改为预分配连续 `float32` 缓冲区（不钉住父 batch 数组），统一 `in_pool_hitrate@K` 在全量正例行上计算，并接入 `timing.current().span("recall_eval")` 与 `_timed_run`；
  - `recall_eval` `filter` 校验语法、要求布尔类型并支持 0D 标量布尔广播（如 `"True"`）；
  - `model_params.parameters(..., dtypes=...)` 校验 `candidate_item_features` 存在性与 `candidate_key` 标量 `int32`/`int64`/`str` 类型，并收紧 `norms`/`dropouts`/`item_projection`/`candidate_item_sampling`/`logq_clip_*`/`candidate_key`/`recall_eval` 的 fail-closed 类型与空值校验。
- 2026-12-17 底座末层激活对齐 Finder：
  - `model_params.py` 放宽 `user_tower_layer` 及全任务配置 `item_projection` 时的 `item_tower_layer` 允许末层使用 `relu`（消除底座与每任务投影层之间的多余连续线性层）；任一任务省略 `item_projection` 时仍 fail-closed 要求 `item_tower_layer.acts[-1] == ""`；
  - 新增 `test_tower_bottom_relu_allowed_with_projections_and_rejected_without_item_projection`；验证 `test_cangen.py` + `test_cangen_recall.py` **75 passed**、`ruff format --check .` / `ruff check .` / `mypy recommend` 全通过，且本地草稿配置 1-epoch 合成训练/验证/全库召回评估 smoke 通过。
- 2026-12-17 Cangen 耗时观测补齐（对齐 Spec 019 / Spec 035 `comm/timing.py`）：
  - 常驻 `stage_seconds`（写入 `epoch_complete`、`metrics.json` 与 TensorBoard `timing/*`）对启用跨 batch 队列 / 离线召回评估的 Cangen 任务补充 `candidate_queue` 与 `recall_eval`；
  - `candidate_queue.py`、`logq.py`、`recall_eval.py` 补齐细粒度 `timing.current().span(...)`（`logq_collect`/`logq_finalize`、`candidate_queue/{sample,update}`、`recall_eval/{corpus_pass,query_pass}` 下 `dedup_slice`/`encode`/`in_pool_score`/`reservoir_sample`/`full_corpus_score`），`run.py` 增加可选 `--profile` / `--profile-dir` / `--print-timing`（落盘于密封目录外 `<output>.timing`，不影响 checkpoint identity）；
  - 扩充 `test_input_pipeline_columns_prefetch_and_query_sample_ratio_and_timing` 并新增 `test_run_cli_profile_and_print_timing_for_cangen`；验证 `test_cangen.py` + `test_cangen_recall.py` + `test_training_timing.py` + `test_benchmark.py` **81 passed**，`ruff format --check .` / `ruff check .` / `mypy recommend` 全通过，且本地草稿配置 1-epoch 合成 smoke 与 `stage_seconds` 核对通过。

## 5. 边界声明

- 本次所有验证均基于独立合成 fixture 与单机 CPU 运行，不宣称真实业务数据上的线上召回效果或生产机器 SLA。
- 未执行云端 SageMaker 训练、未推送远端仓库分支、未触碰 `origin/main` 或生产配置。
