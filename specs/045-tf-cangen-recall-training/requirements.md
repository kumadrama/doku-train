# Spec 045：TF Cangen 召回负采样、塔结构增强与离线召回评估需求

状态：用户已确认需求与设计并授权本地代码实施；不涉及云训练、模型发布或线上推理改造。

Source: 2026-12-16 本会话 4 轮 Grill Me 与耗时讨论确认；基于 [Spec 029](file:///Users/yujiatang/doku/doku-train/.worktrees/cangen-resume-20261126/specs/029-tf-cangen-training/requirements.md) 与本地 Finder `cangen` 源码只读审计。

## 1. 目标与边界

- R1：在现有 `recommend_tf/train/models/cangen/` 上增量扩展召回训练与离线评估能力，保持单机 CPU、Python 3.10 / TensorFlow 2.11 离线训练基线；现有 Spec 029 pointwise YAML 配置、变量命名、特征状态摘要与训练语义必须 100% 向后兼容。
- R2：公共运行时通过窄接口装配模型能力，不向 `comm/training_pipeline.py` 引入按模型名分支；现有 `models/rerank/` 数学计算、变量 scope、配置摘要与回归行为保持零变更。
- R3：复用 Finder `cangen` 已有算法与公式语义（去重、子采样、multiclass loss、温度、LogQ 扣减时机、BN `UPDATE_OPS`），仅对 Finder 缺失或依赖私有设施（C++ `datasvr`、WePS/PSStor、私有评估服务）的部分做本地离线新增或适配；不迁入 GPU、Horovod、WePS/PSStor、ANN 索引导出、在线 serving 或云部署。
- R4：本 Spec 仅在 `metrics.json` 与逐 epoch/测试评估报告中输出离线召回指标，不改动 `comm/early_stop.py`（早停与选模逻辑仍沿用既有 loss / AUC / logloss 合同）。

## 2. 多任务 Loss 与双塔共享

- R5：按任务配置 `loss_type`，支持同一模型图内混训：
  - 既有 pointwise：`logloss`、`mseloss`；
  - 新增 Finder multiclass：`softmax_multiclass`（配合 L2 归一化与温度缩放即 InfoNCE）、`logloss_multiclass`、`wlogloss_multiclass`。
- R6：对齐 Finder `cangen_utils.py` 正例门控语义：所有 multiclass 任务的有效行权重为 `loss_weight * tf.cast(labels, tf.float32)`；全量曝光中 `label <= 0` 的样本不产生正例 loss，但其 item 仍进入候选池作为负样本；连续正值标签（如观看时长）可直接作为正例权重。
- R7：对齐 Finder `cangen_model.py` 双塔共享模式并兼容 Spec 029：
  - 支持 `user_share_bottom` 与 `item_share_bottom` 开关；
  - 保留 Spec 029 共享底座 + 每任务 `user_projection` / `item_projection` 配置形态，同时允许 `item_share_bottom: true` 且不配每任务 `item_projection` 时全任务共享同一套 Item 向量（对应线上单份 ANN 索引），以便同一份代码通过 YAML 对比“共享 Item 向量 vs 每任务独立 Item 向量”。

## 3. 负采样、跨 Batch 队列、LogQ 与去重

- R8：支持纯 in-batch 负采样与跨 batch 负采样，通过输入侧 **Raw Feature FIFO 队列**实现（不依赖 Finder 私有 C++ `datasvr`）：
  - 仅缓存显式声明的 `candidate_item_features` 原始列，不缓存用户特征与历史序列；
  - 队列上限由 `candidate_batch_count` 控制；为 `0`（或未启用）时退化为纯 in-batch 负采样；
  - 每个 epoch 边界清空队列，保证中断恢复（resume）和独立进程复现结果严格一致。
- R9：支持队列源头随机均匀降采样以控制 CPU 开销：
  - 进 Item 塔前，可按 Finder `random_candidate_cnt`（固定抽样上限）或 `candidate_sample_ratio`（`(0, 1]` 抽样比例）从跨 batch 队列中均匀抽样，再与当前 batch 的 item 原始特征拼接；
  - 两者均可选，未配置时取当前队列全量。
- R10：对齐 Finder `candidate_item_utils.py` 做同 item 去重与可选图内二次子采样：
  - 拼接跨 batch 候选与当前 batch item 后，按 `candidate_key` 执行 `tf.unique` 去重并生成当前 batch 每行对应的正例列索引 `indices`；
  - 不做同 user 假负样本掩码，不引入 `user_id` 作为输入列或特征；
  - 支持 Finder 可选 `sample_candidate_cnt` 与 `sample_candidate_method`（`random` / `rotate`）。
- R11：对 multiclass 任务内置**零损耗稀疏正例计算优化**：所有 batch 行照常进入候选池 `C`，但计算 `matmul` 与 multiclass loss 时仅对有效正例行（`label > 0` 且 `loss_weight > 0`）计算 `B_pos × C`，归约分母严格保持原 batch 大小（或 `loss_by_weight` 时的有效行数），数学值与梯度与全量 `B × C` 后乘零严格等价。
- R12：实现**离线静态频次 LogQ 纠偏**（替代 Finder 依赖 WePS 的在线流式 EMA `fti_debias`）：
  - 在 `fit_vocabulary` 扫描 train split 的同一遍中统计各 `candidate_key` 出现频次与概率 $q_j = \text{count}(j) / N$，并冻结写入 `feature-state.json`（不增加额外扫盘，resume 复用冻结表；未见/OOV 项按最小概率或截断下限兜底）；
  - 仅在 `TRAIN` 模式的 multiclass 任务中生效，且位于温度缩放之后：
    `logits = logits - logq_scale * clip(log(q_j), logq_clip_min, logq_clip_max)`；
  - 每任务独立配置 `logq_scale`（默认 `0.0` 关闭），默认截断区间 `[-10.0, 0.0]` 对齐 Finder；`EVAL` 与 `PREDICT` 不减 LogQ。

## 4. 塔结构增强

- R13：扩展现有 `models/cangen/dense_utils.py:dnn_layer`（不另建重复函数），为 `user_tower_layer`、`item_tower_layer`、`user_projection`、`item_projection` 统一支持可选层级 `norms` 与 `dropouts`：
  - `norms` 允许值：`""`、`"bn"`、`"ln"`、`"bnr"`（残差 BN：`x + bn(x)`）、`"l2"`；其中 `"ln"` 复用仓内已有 `comm/layernorm.py`；
  - `dropouts` 为与 `dims` 等长的浮点列表，取值 `[0.0, 1.0)`，仅在 `mode == TRAIN` 时生效；
  - 单层执行顺序采用现代 MLP + Finder L2 兼容顺序：`Linear(无激活) → BN/LN/BNR → Activation → Dropout → L2`；
  - 校验 fail-closed：同一层配置 `norm == "l2"` 时禁止同时配置 `dropout > 0`；未配置 `norms` / `dropouts` 时与 Spec 029 权重名和数值 100% 等价；末层线性（`act == ""`）加 `l2` 时与 Finder 数值 100% 等价。
- R14：对齐 Finder `cangen_model.py`，将 `tf.GraphKeys.UPDATE_OPS` 接入 `cangen` 的 `train_op` 依赖以保证 BN `moving_mean` / `moving_variance` 正常更新，不改变 `rerank` 的优化器图结构。
- R15：对齐 Finder 支持任务级固定正标量温度 `logits_tao`（`logits = logits / logits_tao`），支持任意任务开启；在 `TRAIN` 模式位于 LogQ 消偏之前，在 `EVAL` 与 `PREDICT` 模式保持一致。

## 5. 离线召回评估

- R16：实现以**全库精确 Top-K 召回评估**为主口径的离线评估（同时保留可选的 Finder 式候选池内 `in_top_k` HitRate@K 指标）：
  - 全库候选池口径固定为 `eval_only`：当前评估 split（`validation` 或 `test`）内全部样本（含正负曝光）按 `candidate_key` 确定性去重后的唯一 item 集合 $C$；
  - 评估粒度为单条正样本曝光行集合 $P_t$（默认 `label > 0`，支持显式布尔 `filter` 表达式），不依赖 `user_id`，不做用户历史已看排除；
  - 全库排名使用**悲观排名** $r_i = \sum_{c \in C} \mathbb{I}(s_{i,c} \ge s_{i, d_i})$（防止常数/全零向量虚高排名），通过分块矩阵乘与无排序 $O(|C|)$ 向量化比较一次精确计算所有可配 `K` 的 `HitRate@K`（单行等价 `Recall@K`）、`NDCG@K` 与 `MRR`；
  - 若 $|P_t| = 0$，指标值记为 `null`（`reason: "empty"`）；发现非有限向量或分数时显式报错（fail-closed）；
  - 预留可选确定性查询抽样保护（`max_queries` 或 `query_sample_ratio`，默认关闭即全量评估），并支持配置评估分块大小 `chunk_size`。

## 6. 工作流与验收边界

- R17：所有新能力必须先在 `models/cangen/config.schema.yml` 与 `model_params.py` 中显式声明并 fail-closed 校验；未声明或非法组合立即报错，不静默忽略。
- R18：本地验收必须提供可执行的自动化验证证据（`verification.md`），覆盖：Finder 原函数数学对照、in-batch / 跨 batch FIFO / 源头抽样 / `sample_candidate_cnt`、`B_pos × C` 与全量 `B × C` 等价性、静态 LogQ 与 OOV 兜底、层内 `bn`/`ln`/`bnr`/`l2`/`dropout` 与 `UPDATE_OPS` 更新、全库精确 Top-K 与 `in_top_k` 手算校验、独立进程复现与 epoch 边界恢复、Spec 029 pointwise 与 `rerank` 全量回归。
- R19：实际业务实验 YAML、真实数据与权重保留本地，不随源码提交；本 Spec 不授权云训练、远端 push 或生产变更。
