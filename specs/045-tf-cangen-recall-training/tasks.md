# Spec 045：TF Cangen 召回负采样、塔增强与离线召回评估实施任务

状态：本地实施与全量验收完成。对应 [requirements.md](requirements.md)、[design.md](design.md) 与 [verification.md](verification.md)。

## 任务清单与顺序

- [x] **T1：更新 Spec 045 状态与文档索引**
  - 文件：`specs/045-tf-cangen-recall-training/{requirements.md,design.md,tasks.md}`、`AGENTS.md`
  - 完成条件：需求与设计状态同步为已确认并授权本地实施，任务拆分与依赖明确。

- [x] **T2：扩展 Schema、参数校验与塔结构层（`dense_utils.py`）**
  - 文件：`recommend_tf/train/models/cangen/{config.schema.yml,model_params.py,dense_utils.py}`
  - 内容：
    - Schema 与 `model_params.py` 新增并 fail-closed 校验：`user_share_bottom`、`item_share_bottom`、`candidate_key`、`candidate_item_features`、`candidate_item_sampling`（`candidate_batch_count` / `random_candidate_cnt` / `candidate_sample_ratio`）、`sample_candidate_cnt`、`sample_candidate_method`、`logq_clip_min`、`logq_clip_max`、`recall_eval`；层配置 `norms` / `dropouts`（含 `l2` + `dropout > 0` 禁止规则）；任务级 `loss_type`（新增 `softmax_multiclass` / `logloss_multiclass` / `wlogloss_multiclass`）、`predict_fn`（允许 `""`）、`logits_tao`、`logq_scale` 及 `item_share_bottom=True` 时可选 `item_projection`。
    - 扩展既有 `dense_utils.py:dnn_layer` 支持 `Linear → BN/LN/BNR → Act → Dropout → L2`（`ln` 复用 `comm/layernorm.py`），无 `norms`/`dropouts` 时与 Spec 029 权重和数值 100% 等价。

- [x] **T3：实现跨 Batch Raw Feature FIFO 队列、候选去重子采样与离线静态 LogQ**
  - 文件：`recommend_tf/train/models/cangen/{candidate_queue.py,candidate_item_utils.py,logq.py}`
  - 内容：
    - `candidate_queue.py`：仅缓存 item 侧特征列（含 item 序列组），支持 `candidate_batch_count` FIFO 上限、确定性源头均匀抽样（`random_candidate_cnt` / `candidate_sample_ratio`）、epoch 边界重置与 0 行冷启动兼容。
    - `candidate_item_utils.py`：迁移 Finder `process_candidate_item`（Dense/Sparse/序列组拼接 + `tf.unique(candidate_key)` 去重 + `indices` 定位）与 `sample_candidate_indices`（`random` / `rotate`）。
    - `logq.py`：单遍 train split 频次统计、写入/读取 `feature-state.json` 可选字段 `__cangen_logq__`（不影响既有 `vocabs` 摘要）、图内 `StaticHashTable` 查找与 OOV `clip_min` 兜底。

- [x] **T4：实现 Multiclass Loss（含零损 `B_pos × C`）、双塔构图与公共流水线窄钩子**
  - 文件：`recommend_tf/train/models/cangen/{cangen_utils.py,cangen_model.py,__init__.py}`、`recommend_tf/train/comm/{model_interface.py,training_pipeline.py}`
  - 内容：
    - `cangen_utils.py`：新增 `is_multiclass`、`softmax_multiclass` / `logloss_multiclass` / `wlogloss_multiclass` 与 `B_pos × C` 稀疏正例计算（严格保持分母等价与空正例保护）。
    - `cangen_model.py`：支持共享/独立双塔、候选去重、温度缩放 `logits_tao`、`TRAIN` 专属静态 LogQ 扣减、BN `UPDATE_OPS` 挂载至 `train_op`、同图 pointwise + multiclass 混训及评估所需向量/掩码输出。
    - `comm/model_interface.py` 与 `comm/training_pipeline.py`：新增可选钩子 `fit_extra_state` / `batch_adapter` / `recall_evaluator`（默认 `None`），`rerank` 零变更。

- [x] **T5：实现离线全库精确 Top-K 召回评估与可选池内 `in_top_k`**
  - 文件：`recommend_tf/train/models/cangen/recall_eval.py`
  - 内容：
    - `eval_only` 唯一 `candidate_key` 去重全库建 Item 向量矩阵（共享 Item 塔时跨任务复用单份矩阵）；
    - 分块矩阵乘 + 无排序 $O(|C|)$ 悲观排名计算 `hitrate@K`、`ndcg@K`、`mrr`（含有限性检查、空正例 `null`、可选确定性 `max_queries` / `query_sample_ratio` 兜底）；
    - 可选 Finder 式评估池内 `in_pool_hitrate@K`；结果写入逐 epoch 记录与 `evaluate_checkpoint` 的 `metrics.json`。

- [x] **T6：编写全面测试、运行全量验证并记录 `verification.md`**
  - 文件：`recommend_tf/train/tests/test_cangen_recall.py`（及必要的 fixture/回归）、`specs/045-tf-cangen-recall-training/verification.md`、`specs/045-tf-cangen-recall-training/tasks.md`、`AGENTS.md`
  - 完成条件：覆盖所有 R1–R18 验收项、Finder 原函数对照、`B_pos × C` 与全量 `B × C` 等价性、独立进程复现与中断恢复、Spec 029 与 `rerank` 全量回归、`ruff` / `mypy` / `pytest` 全部通过并写入可执行证据。
