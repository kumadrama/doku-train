# Spec 045：TF Cangen 召回负采样、塔结构增强与离线召回评估设计

状态：用户已确认目标设计并授权本地代码实施。需求见 [requirements.md](requirements.md)，任务见 [tasks.md](tasks.md)。

Source: 2026-12-16 本会话 4 轮 Grill Me 与 CPU 耗时讨论；[Spec 029 设计](file:///Users/yujiatang/doku/doku-train/.worktrees/cangen-resume-20261126/specs/029-tf-cangen-training/design.md)；本地 Finder `cangen` 源码（`finder-models` `0abdcc692a84319833d871e30c0bfd7ee6a22080`）与 `recommend_tf/train` 现网代码只读审计。

---

## 1. 当前状态与目标状态

**当前状态**：
- `models/cangen/`（Spec 029）仅支持 pointwise 双塔（`logloss` / `mseloss` 逐行点积）、每任务固定线性投影、无归一化/温度/dropout、无负采样与候选池、无离线 Top-K 召回评估。
- `comm/model_interface.py` 仅包含 `parameters`、`transform_features`、`model_fn` 三个回调；`comm/training_pipeline.py` 的 `fit_vocabulary` 仅收集词表 key；`comm/graph_helper.py` 的 `optimize_loss` 未挂载 `tf.GraphKeys.UPDATE_OPS`。

**目标状态**：
- 在 `models/cangen/` 内支持 Finder 风格多任务召回训练（in-batch + 跨 batch Raw Feature FIFO 队列、源头抽样、同 item 去重、图内二次子采样、离线静态 LogQ、`softmax/logloss/wlogloss_multiclass` 与既有 pointwise 混训、双塔共享切换、现代 MLP 顺序的 `bn`/`ln`/`bnr`/`l2`/`dropout`、温度 `logits_tao`）与全库精确 Top-K 离线召回评估（及可选池内 `in_top_k`）。
- 通过 `comm/model_interface.py` 的**可选窄钩子**（默认 `None`）将“候选队列输入适配”、“额外词表统计（LogQ 频次）”与“离线召回评估”装配进 `comm/training_pipeline.py`，**不在公共层按模型名写分支**，保证 `models/rerank/` 与 Spec 029 旧配置行为、摘要和 checkpoint 100% 不变。

---

## 2. 来源与迁移边界（直接迁移 / 适配 / 新增）

Finder 参考根：`/Users/yujiatang/myProject/finders/finder-models/recommend/train/models/cangen/`。

| 能力项 | 分类 | Finder 来源 / 说明 | 本仓落点 |
| :--- | :--- | :--- | :--- |
| 同 item 拼接去重与 `indices` 映射 | 直接迁移（剥离 `fkv_embeddings`） | `candidate_item_utils.py:process_candidate_item` | `models/cangen/candidate_item_utils.py` |
| 图内二次子采样（`random`/`rotate`） | 直接迁移 | `candidate_item_utils.py:sample_candidate_indices` | `models/cangen/candidate_item_utils.py` |
| Multiclass Loss（`softmax`/`logloss`/`wlogloss`）与 `loss_weight * label` 门控 | 直接迁移 + 稀疏正例优化 | `cangen_utils.py:get_loss`、`cangen_model.py:calc_logits` | `models/cangen/cangen_utils.py`、`cangen_model.py` |
| 温度缩放 `logits_tao` 与 LogQ 扣减时机/截断公式 | 直接迁移（`EVAL`/`PREDICT` 一致） | `cangen_model.py:debias_logits`、L150–L164 | `models/cangen/cangen_model.py` |
| `l2`/`bn`/`bnr`/`ln` 算子与 `UPDATE_OPS` 挂载 | 直接迁移（`ln` 复用 `comm/layernorm.py`） | `dense_utils.py:dnn_layer`、`cangen_model.py:400-402` | `models/cangen/dense_utils.py`、`cangen_model.py` |
| Item 塔共享模式（`item_share_bottom` + Spec 029 `item_projection`） | 适配改造 | `cangen_model.py:128-137` 与 Spec 029 双侧投影兼容 | `models/cangen/cangen_model.py`、`model_params.py` |
| 候选池内 `in_top_k` HitRate@K | 适配改造 | 替代 Finder `custom_evaluator_server` 表达式 | `models/cangen/recall_eval.py` |
| Python 侧跨 Batch Raw Feature FIFO 队列 + 源头抽样 | **全新新增** | 替代 Finder 私有 C++ `datasvr` 候选流 | `models/cangen/candidate_queue.py` |
| 离线静态频次 LogQ（`feature-state.json` 固化 + OOV 兜底） | **全新新增** | 替代 Finder WePS 在线 EMA `fti_debias` | `models/cangen/logq.py` + `comm/training_pipeline.py` 钩子 |
| 层内 `dropouts` + 现代 MLP 顺序（`Linear→Norm→Act→Dropout→L2`） | **全新新增** | Finder `cangen/dense_utils.py` 未实现 dropout 且为 `Act→Norm` | `models/cangen/dense_utils.py` |
| 全库精确 Top-K 离线评估（`eval_only`、HitRate@K / NDCG@K / MRR） | **全新新增** | Finder 无全库矩阵检索与 NDCG/MRR | `models/cangen/recall_eval.py` |

---

## 3. 文件与窄接口设计

```text
recommend_tf/train/
  comm/
    model_interface.py          # 扩展可选钩子（均默认 None，rerank 零变更）
    training_pipeline.py        # 调用可选钩子：额外 feature_state、训练候选队列、离线召回评估
  models/cangen/
    __init__.py                 # 装配 ModelInterface（挂载 cangen 可选钩子）
    config.schema.yml           # 声明全部新增配置键及约束
    model_params.py             # fail-closed 校验与默认值规范化
    dense_utils.py              # 扩展既有 dnn_layer：norms + dropouts + 现代 MLP 顺序
    candidate_queue.py          # Raw Feature FIFO 队列与源头均匀抽样（epoch 边界重置）
    candidate_item_utils.py     # Finder process_candidate_item / sample_candidate_indices
    logq.py                     # train split 频次统计、feature_state 编解码与图内 lookup
    cangen_utils.py             # multiclass loss 家族 + 零损 B_pos×C 计算
    cangen_model.py             # 共享/独立双塔、候选去重、温度、LogQ、UPDATE_OPS、eval 输出
    recall_eval.py              # eval_only 全库精确 Top-K（HitRate@K/NDCG@K/MRR）与可选 in_top_k
```

### 3.1 `comm/model_interface.py` 可选钩子（[INFERRED] 窄协议）

```python
@dataclass(frozen=True)
class ModelInterface:
    parameters: Callable
    transform_features: Callable
    model_fn: Callable
    fit_extra_state: Callable | None = (
        None  # (prepared_train, identity, params, dtypes, batch_size, transform) -> dict | None
    )
    batch_adapter: Callable | None = (
        None  # (params, dtypes, seed, epoch, mode) -> Callable[[values], values]
    )
    recall_evaluator: Callable | None = (
        None  # (sess, graph, ph, prepared_split, pipeline, params, dtypes, config, split) -> dict | None
    )
```

- `rerank` 不提供任何可选钩子（全为 `None`），`training_pipeline.py` 走完全原始路径，`feature-state.json`、`logical` digest 与训练/评估流程与现状逐字节一致。
- 当 Spec 029 旧 pointwise `cangen` 配置未启用 LogQ / 跨 batch 队列 / 离线召回评估时，各钩子返回 `None` 或直通，同样保持 `feature-state.json` 与 `logical` digest 零变化。

---

## 4. Schema 与配置合同

所有新增键均在 `models/cangen/config.schema.yml` 声明并在 `model_params.py` 强校验（fail-closed）：

### 4.1 模型级新增键（均为可选，缺省保持 Spec 029 行为）

```yaml
model:
  # 双塔底座共享开关（默认 True，保持 Spec 029 兼容）
  user_share_bottom: true
  item_share_bottom: true

  # 负采样与候选池配置（存在任意 multiclass 任务时必须声明 candidate_key 与 candidate_item_features）
  candidate_key: "drama_id"
  candidate_item_features: ["drama_id", "drama_tag_ids", "drama_category"]
  candidate_item_sampling:
    candidate_batch_count: 4096          # 跨 batch FIFO 队列容量；0 = 纯 in-batch
    random_candidate_cnt: 1024           # 可选：进 Item 塔前从队列均匀抽样条数（0 = 不限）
    candidate_sample_ratio: null         # 可选：(0, 1] 从队列均匀抽样比例；与 random_candidate_cnt 互斥
  sample_candidate_cnt: 0                # 可选：图内二次子采样数（0 = 关闭）
  sample_candidate_method: "random"      # "random" | "rotate"

  # 离线静态 LogQ 默认截断区间（与 Finder [-10.0, 0.0] 对齐）
  logq_clip_min: -10.0
  logq_clip_max: 0.0

  # 离线召回评估（可选，未声明时不运行）
  recall_eval:
    enabled: true
    corpus_source: "eval_only"           # 本 Spec 仅允许 "eval_only"
    ks: [20, 50, 100, 200]
    chunk_size: 2048                     # 分块矩阵乘 query 数，控制 CPU 峰值内存
    max_queries: null                    # 可选：确定性查询抽样上限（null = 全量）
    query_sample_ratio: null             # 可选：(0, 1] 确定性查询抽样比例；与 max_queries 互斥
    in_pool_top_k: []                    # 可选：Finder 式候选池内 in_top_k 的 K 列表（空 = 关闭）
    tasks:                               # 可选：按任务配置评估正例过滤；缺省对所有 multiclass 任务按 label > 0 评估
      completion:
        filter: "completion > 0"
```

### 4.2 层级配置扩展（`user_tower_layer` / `item_tower_layer` / `user_projection` / `item_projection`）

```yaml
user_tower_layer:
  dims: [128, 64, 32]
  acts: ["relu", "relu", ""]
  norms: ["ln", "ln", ""]       # 可选，缺省全 ""；允许值: "", "bn", "ln", "bnr", "l2"
  dropouts: [0.1, 0.1, 0.0]     # 可选，缺省全 0.0；允许区间 [0.0, 1.0)
  regs: [0, 0.0000001]
```

校验规则：
- `norms`、`dropouts` 若提供，长度必须等于 `dims`；
- 任意层若 `norms[i] == "l2"` 且 `dropouts[i] > 0`，立即报错（防止破坏单位向量范数）；
- `user_projection` / `item_projection` 放宽以允许在投影层末位配 `norms: ["l2"]`（仍保持单层线性 `len(dims) == 1`、`acts == [""]` 校验）；
- 底座末层激活放宽以对齐 Finder（消除底座与投影层之间多余的连续线性层）：`user_tower_layer`（因各任务必有 `user_projection`）以及当全部任务均显式配置 `item_projection` 时的 `item_tower_layer` 允许末层使用 `"relu"`；当任意任务省略 `item_projection` 直接复用 `item_tower_layer` 输出时，仍要求 `item_tower_layer.acts[-1] == ""`（fail-closed）；
- 当 `item_share_bottom: true` 时，任务内 `item_projection` 允许省略（此时该任务直接使用 `item_tower_layer` 末层输出作为共享 Item 向量，并校验 `user_projection.dims[-1] == item_tower_layer.dims[-1]`）；若显式提供 `item_projection`，则走 Spec 029 的每任务独立 Item 投影路径。
- 当 `item_share_bottom: false` 时，每个任务拥有独立 variable scope `core_item_model_{task}`（对齐 Finder），输出各自任务专属的 Item 向量（可省略或保留 `item_projection`）。

### 4.3 任务级新增键

```yaml
tasks:
  completion:
    label: "completion"
    loss_type: "softmax_multiclass"   # 新增: softmax_multiclass | logloss_multiclass | wlogloss_multiclass
    predict_fn: "sigmoid"             # 允许: sigmoid | softplus | ""（multiclass 可选 "" 或 "sigmoid"）
    logits_tao: 0.05                  # 可选：正标量温度（null/省略 = 不缩放）
    logq_scale: 0.8                   # 可选：>= 0，仅 multiclass 允许 > 0（默认 0.0）
    task_weight: 1.0
    loss_weight: "1.0"
    loss_by_weight: false
    user_projection: { dims: [32], acts: [""], norms: ["l2"] }
    # item_projection 在 item_share_bottom=true 时可省略，表示复用共享 item_tower 输出
```

校验规则：
- `candidate_item_features` 中的所有原始字段在 `feature_roles` 中必须全部为 `"item"`，且必须覆盖 Item 塔所依赖的全部原始字段（含 `candidate_key`），防止跨塔泄露或字段缺失；
- 仅当配置了任意 multiclass 任务时要求声明 `candidate_key` 与 `candidate_item_features`；pointwise 任务若配置 `logq_scale > 0` 则 fail-closed 报错；
- `logits_tao` 若设置，必须为有限正数（`> 0`）。

---

## 5. 核心算法与执行流设计

### 5.1 跨 Batch Raw Feature FIFO 队列与源头抽样（`candidate_queue.py`）

```text
[Batch t (size B)]
   │
   ├─► (1) 从 FIFO 队列 (size <= candidate_batch_count) 取出历史 item 原始特征
   │       └─ 若配置 random_candidate_cnt / candidate_sample_ratio：
   │          用确定性 RNG (seed + epoch + step) 无放回均匀抽样 M 条
   │
   ├─► (2) 将抽取的 M 条历史候选写入 feed['candidate_items']（仅含 candidate_item_features）
   │       当前 batch 写入 feed['item']，送入 TF 图
   │
   └─► (3) 将当前 batch 的 item 原始特征追加进 FIFO 队列尾部，超限时从头部弹出最旧条目
           （每个 epoch 开始时重置为空队列，保证 resume 严格复现）
```

- **首步冷启动**：epoch 第 1 步队列为空，`candidate_items` 长度为 0，图内拼接后自然退化为纯 in-batch 负采样（兼容 TF 0-length 张量与 SparseTensor）。
- **与 `InputPipeline` 的关系**：队列维护在训练主循环/单线程消费者侧（在 `pipeline.batches` 产出有序 batch 之后），避免破坏多线程预取顺序，确保每个 `(seed, epoch, step)` 队列内容完全确定。

### 5.2 图内候选拼接、去重与子采样（`candidate_item_utils.py`）

完全对齐 Finder [candidate_item_utils.py](file:///Users/yujiatang/myProject/finders/finder-models/recommend/train/models/cangen/candidate_item_utils.py#L8-L102)：
1. `TRAIN` 模式且存在 multiclass 任务时：
   - 对 `candidate_item_features` 中每个特征，将 `features['candidate_items'][k]` 与 `features['item'][k]` 沿 axis=0 拼接（支持 Dense 与 SparseTensor）；
   - 对 `candidate_key` 执行 `keys, indices = tf.unique(key_feat, out_idx=tf.int64)`，通过 `unsorted_segment_min` 取每个唯一 key 首次出现的位置 `inverted_indices`，对所有候选特征做 `tf.gather` / SparseTensor `mask_features` 去重；
   - `features['indices'] = indices[-B:]` 为当前 batch 每行正例在去重候选池中的列下标；
   - 随后 `candidate_items` 走与 `item` 相同的 `transform_features`、`embedded_features`（共享同一张 Embedding 表，无额外表）、`scalar_features` 与 Item 塔前向，得到去重后的候选向量矩阵 $V_{\text{cand}} \in \mathbb{R}^{C \times D}$。
2. 若配置了 `sample_candidate_cnt > 0`：
   - 复用 Finder `sample_candidate_indices(features, params, method)` 生成 `sample_indices`（形状 `[B_active, K]`，第 0 列恒为正例下标 `indices`）；
   - 仅当 $K < C$ 时按索引对有效正例行做子采样（详见 5.3）。
3. 同一模型若同时存在 pointwise 任务：
   - Pointwise 任务直接通过 `tf.gather(V_cand, features['indices'])`（共享 Item 塔时）或走 `features['item']`（独立 Item 塔时）拿到逐行 Item 向量，算 `tf.reduce_sum(u * v, axis=-1)`，与 multiclass 任务互不干扰。

### 5.3 零损耗稀疏正例 `B_pos × C` 与 Multiclass Loss（`cangen_utils.py`）

对每个 multiclass 任务 $t$（在 `TRAIN` 模式）：
1. 计算 Finder 有效行权重：
   $$w_i = \text{loss\_weight}_i \cdot \text{cast}(\text{label}_i, \text{float32})$$
2. 提取有效正例掩码 `active_mask = w_i > 0`（对 `label <= 0` 或 `loss_weight <= 0` 的行，其对总 loss 和所有梯度的贡献恒为 0）：
   - `u_active = tf.boolean_mask(u, active_mask)`（形状 `[B_pos, D]`）；
   - `idx_active = tf.boolean_mask(labels_indices, active_mask)`；
   - `w_active = tf.boolean_mask(w, active_mask)`；
   - `label_active = tf.boolean_mask(labels, active_mask)`（供 `wlogloss_multiclass` 使用）。
3. **空正例 batch 保护**：若 `B_pos == 0`，直接返回 `loss = 0.0`，跳过矩阵乘，避免空矩阵边界异常。
4. 仅对 `B_pos` 行计算 logits：
   - 常规路径（`sample_candidate_cnt == 0`）：`logits_active = tf.linalg.matmul(u_active, V_cand, transpose_b=True)`（形状 `[B_pos, C]`）；
   - 图内二次子采样路径（`sample_candidate_cnt = K > 0`）：先生成 `[B_pos, K]` 的 `sample_indices`（对齐 Finder `random`/`rotate` 语义，第 0 列为正例），再根据 `K` 与 `C` 的比例可直接 `gather` 或 `batch_gather` 计算 `[B_pos, K]` 的 logits（正例目标下标恒为 `0`），并同步 `batch_gather` 对应候选的 LogQ 偏置。
5. **温度缩放 + 离线静态 LogQ 纠偏**（顺序严格对齐 Finder `cangen_model.py:152-159`）：
   - 先除温度（若配置 `logits_tao`）：`logits_active = logits_active / logits_tao`；
   - 再减静态 LogQ（仅 `TRAIN` 且 `logq_scale > 0`）：
     $$\text{logits\_active}_{i, j} \leftarrow \text{logits\_active}_{i, j} - \text{logq\_scale} \cdot \text{clip}(\ln q_j,\ \text{clip\_min},\ \text{clip\_max})$$
6. **三种 Finder Multiclass Loss**：
   - `softmax_multiclass`：`tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target_idx, logits=logits_active)`；
   - `logloss_multiclass`：`tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=one_hot(target_idx), logits=logits_active), axis=-1)`；
   - `wlogloss_multiclass`：对齐 Finder `cangen_utils.py:110-121`，正例列乘 `label_active`，负例列权重 1，沿候选维 `reduce_mean` 后再乘 `w_active`。
7. **分母严格等价归约**：
   - `loss_by_weight == False`（默认对齐 Finder `reduce_mean`）：`tf.reduce_sum(w_active * per_row_loss) / tf.cast(B, tf.float32)`（总和与 `B` 均与全量 `B × C` 乘 0 后求均值完全一致）；
   - `loss_by_weight == True`：`tf.reduce_sum(w_active * per_row_loss) / (tf.cast(B_pos, tf.float32) + 1e-10)`。

### 5.4 离线静态 LogQ 频次表（`logq.py`）

- **统计阶段（`fit_extra_state`）**：复用 `fit_vocabulary` 扫描 `prepared_root / "train"` 的单遍流程（不二次读盘），对 `candidate_key` 经 `transform_features` 后的张量累计出现次数 `counts[key]` 与总行数 `total_rows`。
- **固化格式**：写入 `feature-state.json` 的可选顶层字段（`"__cangen_logq__": {"key": candidate_key, "dtype": ..., "total_rows": N, "keys": [...], "counts": [...]}`；仅在启用 LogQ 时写出，不影响既有 `vocabs` 键或 `rerank` / Spec 029 摘要）。
- **图内查表**：通过 `tf.lookup.StaticHashTable` 将 `candidate_key` 映射到预计算的 `clip(log(count / total_rows), clip_min, clip_max)`；OOV/未见 key 的默认值设为 `clip_min`（`min(log(1 / total_rows), clip_min)` 截断后即 `clip_min`，防止 $-\infty$ 或 NaN）。
- **均匀队列抽样不变性**：当从跨 batch 队列均匀抽样比例 $\rho$ 时，所有候选实际概率同乘 $\rho$，$\ln(\rho q_j) = \ln q_j + \ln \rho$，常数项 $\ln \rho$ 在 `softmax` 中分子分母完全抵消，因此静态 `log(q_j)` 保持无偏。

### 5.5 塔结构增强与 BN `UPDATE_OPS`（`dense_utils.py` & `cangen_model.py`）

在既有 `models/cangen/dense_utils.py:dnn_layer(layer, x, mode, debug_name)` 内扩展：

```python
for i, (dim, act, norm, drop) in enumerate(zip(dims, acts, norms, dropouts)):
    with tf.variable_scope(f"layer_{i}", reuse=tf.AUTO_REUSE):
        x = tf.layers.dense(
            x,
            units=dim,
            activation=None,
            kernel_initializer=initializer,
            kernel_regularizer=regularizer,
            bias_regularizer=None,
        )
        if norm == "bn":
            x = tf.layers.batch_normalization(x, training=(mode == TRAIN))
        elif norm == "bnr":
            x = x + tf.layers.batch_normalization(x, training=(mode == TRAIN))
        elif norm == "ln":
            x = LayerNorm(x).forward(x)
        if act_fn[act] is not None:
            x = act_fn[act](x)
        if drop > 0.0:
            x = tf.layers.dropout(x, rate=drop, training=(mode == TRAIN))
        if norm == "l2":
            x = tf.nn.l2_normalize(x, axis=-1)
```

- **BN 状态更新**：在 `cangen_model.py` 的 `TRAIN` 分支获取 `update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)`，通过 `tf.group([train_op, *update_ops])`（对齐 Finder `cangen_model.py:400-402`）绑定到返回的 `train_op`；`comm/graph_helper.py` 对 `rerank` 零影响。
- **确定性**：`tf.layers.dropout` 受图级 `seed_graph(config["seed"])` 控制，保证独立进程复现与 epoch 边界恢复一致。

### 5.6 离线召回评估（`recall_eval.py`）

1. **全库精确 Top-K（主口径，`eval_only`）**：
   - **Step 1（建全库候选池）**：单遍流式扫过当前 split（`validation` 或 `test`），按 `candidate_key` 去重收集所有唯一候选的 `candidate_item_features`（确定性去重规则：按流式遍历顺序**保留首次出现**的 item 特征记录；因短剧侧为稳定属性，确定性可复现），分块送入 Item 塔前向得到全库向量矩阵 $E_t \in \mathbb{R}^{|C| \times D}$（若 `item_share_bottom=True` 且无每任务 `item_projection`，所有任务共享同一份 $E$，只算一次！）。
   - **Step 2（流式检索算精确排名）**：在常规 eval 前向遍历（或分块流式遍历，按 `chunk_size` 控制内存）中，对每个启用召回评估的任务 $t$：
     - 按任务正例过滤（默认 `label > 0` 或配置 `filter` 表达式）选出正样本行（若配置 `max_queries` / `query_sample_ratio`，按固定 seed 确定性抽样）；
     - 计算当前 chunk 的分数矩阵 $S = U_{\text{chunk}} E_t^\top \in \mathbb{R}^{b \times |C|}$（不减 LogQ；正标量温度不改变排名），检查有限性（非有限立即 fail-closed）；
     - 取出每行真实目标列分数 $s_{\text{target}} = S[\text{arange}(b), \text{target\_idx}]$；
     - 无排序 $O(|C|)$ 向量化计算悲观排名：
       $$r_i = \sum_{c=0}^{|C|-1} \mathbb{I}(S_{i, c} \ge s_{\text{target}, i})$$
     - 累加所有可配 $K$ 的命中数 $\mathbb{I}(r_i \le K)$、折损增益 $\mathbb{I}(r_i \le K) / \log_2(r_i + 1)$、倒数排名 $1 / r_i$ 与有效正样本行数 $|P_t|$。
   - **Step 3（汇总输出）**：
     - 输出 `hitrate@K`、`ndcg@K`、`mrr`、`corpus_size`、正样本 `rows`（若 $|P_t| = 0$ 则值为 `null`、`reason: "empty"`）；
     - 写入逐 epoch 记录的 `validation_recall_metrics`（validation）与 `evaluate_checkpoint` 输出的 `metrics.json` 中的 `recall_metrics`（test），不改动既有 `metrics` / `early_stop` 结构。
2. **Finder 式池内 `in_top_k`（可选辅助口径）**：
   - 若配置了 `in_pool_top_k`（非空列表），在评估 batch 内按 `candidate_key` 去重后算 batch 内 logits 矩阵，对每个评估 batch 中的**全部正样本行**（不受全库 `max_queries` / `query_sample_ratio` 抽样影响，并在指标中独立记录自身 `rows`）按悲观排名统计目标排进池内前 $K$ 的正样本比例，记为 `in_pool_hitrate@K`，与全库指标清晰区分命名，不混淆。

### 5.7 耗时可观测性与瓶颈定位（对齐 Spec 019 / Spec 035 `comm/timing.py`）

- **常驻 `stage_seconds`（写入 `epoch_complete` 日志、`metrics.json` 与 TensorBoard `timing/*`）**：
  - 在原有 `graph_restore`、`train_with_input`、`validation_with_input` 基础上，仅当开启跨 batch 候选队列时增记 `candidate_queue`，仅当开启离线召回评估时增记 `recall_eval`（`rerank` 零影响）。
- **Opt-in 细粒度 profiling（复用 `comm/timing.py`，默认关闭、零开销、不进入配置/checkpoint identity）**：
  - `run.py` / `train_cangen.py` 支持 `--profile`、`--profile-dir`（默认 `<output>.timing`，不污染密封产物目录）与 `--print-timing`（输出 `DOKU_TIMING` 实时 JSON 行及每 epoch `delta_seconds`）；`benchmark.py --profile` 自动继承全部新 span；
  - 新增 Cangen 细分阶段：
    - `training/vocabulary/logq_collect`、`training/vocabulary/logq_finalize`
    - `training/train_epoch/candidate_queue`（含 `sample`、`update`）与 `validation_epoch/candidate_queue`
    - `.../recall_eval/corpus_pass`（含 `input`、`dedup_slice`、`encode/concat`、`encode/candidate_queue`、`encode/feed`、`encode/compute`）
    - `.../recall_eval/query_pass`（含 `input`、`candidate_queue`、`feed`、`compute`、`in_pool_score`、`reservoir_sample`、`full_corpus_score`）

---

## 6. CPU 耗时与内存控制分析

以 `ml.m5.4xlarge`（16 vCPU）、`batch_size=4096`、`dim=32`、4 任务、活跃短剧唯一数 $|C| \approx 2{,}000\text{–}10{,}000$ 为参考：
- **训练期核心护栏**：
  1. 零损 `B_pos × C` 稀疏正例计算：互动类正例率 10%–30% 时，`matmul + softmax` 计算量与峰值内存直接降 3×–10×；
  2. 队列源头均匀抽样（`random_candidate_cnt` / `candidate_sample_ratio`）：队列可存大窗保多样性，单步只抽小批量进 Item 塔，三段耗时同步线性下降；
  3. 队列仅存 `candidate_item_features` 原始列，不存用户/历史序列；
  4. 推荐实验起步 `item_share_bottom: true` + `candidate_batch_count: 0`（纯 in-batch）或 `2048–4096`，避免照搬 GPU 侧 `50000` 队列导致 CPU OOM。
- **评估期核心护栏**：
  - 全库 Item 向量单次前向 + 分块矩阵乘 + 无排序 $O(|C|)$ 排名统计，5,000 部短剧 × 20 万正样本 × 4 任务预计约 6–15 秒/epoch，常驻内存数十 MB；大库场景可随时启用 `max_queries` / `query_sample_ratio` 兜底。

---

## 7. 验收计划（尚未执行）

| 需求 | 可执行验证证据（写入后续 `verification.md`） |
| :--- | :--- |
| R1–R4 | 现有 Spec 029 全部 pointwise 测试与 `models/rerank/` 回归测试 100% 通过；旧 YAML 的 `feature-state.json` 与 `logical` digest 零变更；`comm/early_stop.py` 零改动验证 |
| R5–R7 | 固定权重与合成输入对照 Finder `softmax_multiclass`/`logloss_multiclass`/`wlogloss_multiclass` 与 `loss_weight * label` 数值和梯度；验证同图混训 pointwise + multiclass；验证 `item_share_bottom=True`（共享 1 套 Item 向量）与 `False`（按任务独立 Item 向量）及 Spec 029 `item_projection` |
| R8–R11 | 验证纯 in-batch、跨 batch Raw Feature FIFO 队列（含首步空队列、容量截断、epoch 边界重置）、`random_candidate_cnt`/`candidate_sample_ratio` 源头抽样、`tf.unique` 去重、`sample_candidate_cnt`（`random`/`rotate`）；严格数值对照 `B_pos × C` 与全量 `B × C` 乘 0 的 loss 和全参数梯度一致性 |
| R12 | 验证 train split 静态频次统计、冻结 `feature-state.json` 复用、OOV 兜底截断；验证 LogQ 仅在 `TRAIN` 且在 `logits_tao` 之后扣减，`EVAL`/`PREDICT` 不减 LogQ |
| R13–R15 | 验证 `dnn_layer` 顺序 `Linear→BN/LN/BNR→Act→Dropout→L2`；验证 `l2 + dropout > 0` fail-closed；验证 `TRAIN` 启用 dropout、`EVAL` 关闭 dropout；验证 BN `moving_mean`/`moving_variance` 随 `train_op` 更新；验证无 norms/dropouts 时与 Spec 029 权重与输出逐位一致；验证末层线性 + L2 与 Finder 一致；验证 `logits_tao` 缩放 |
| R16 | 构造小型合成数据集手算精确全库 `HitRate@K`、`NDCG@K`、`MRR`（覆盖正常排名、并列分悲观排名、全零常数向量不虚高、空正例返回 `null`、`in_pool_hitrate@K` 及 `max_queries` 确定性抽样），与 `recall_eval.py` 输出逐项对齐 |
| R17–R18 | 非法 schema/跨塔 `candidate_item_features`/点积维度不匹配 fail-closed 单测；独立进程重复训练与 epoch 边界中断恢复一致性测试；本地 CPU smoke 实测并记录步耗时与峰值 RSS；`make check` 与 TF 全量测试通过 |

本节为待确认验收计划；实际命令、环境与输出将在实施完成后写入 `verification.md`。
