# Spec 045：TF 精排内容理解 Embedding 接入需求

## 1. 背景与目标

`doku-rec-offline` 已交付不可变的 Drama FYP 内容理解向量旁路交付包（`drama-fyp-content-delivery/v2` 与 `v3`，含 `cu4plus9` 4+9 字典与 `cu4plus9plus5` 4+9+5 字典，以及按日对齐的 `indices.parquet`），并演进为每日剧集字典格式 `drama-content-embedding-daily/v1`（按日存放 `dt=YYYY-MM-DD/{manifest.json, cu4plus9.parquet, cu4plus9plus5.parquet}`，无需预对齐 `indices.parquet`）。本 Spec 覆盖：

- **阶段 1（离线回刷实验）**：支持 v2/v3 不可变回刷交付，在同一份代码下通过 YAML 切换公平对比 `baseline`、`baseline + 4+9`、`baseline + 4+9+5` 及双向量组合，并支持独立 `forward_validation`（如 `2026-12-17`）前向测试评估。
- **阶段 2（每日纯字典查表 + 在线推理直传向量导出）**：支持 `drama-content-embedding-daily/v1` 在 `prepare` 阶段按分片日期直接查表（跨天去重且保持 point-in-time 无穿越）；支持 `export_model.py` 将含 `pretrained_vector` 的模型导出为 `PREDICT` 直传 `float32[B, D]` 向量与 `content_present` 掩码的 SavedModel（兼容 `doku-tf-inference/v1` 与 `v2` / `padded-struct`，签名中移除 `content_index` 与 `frozen_table`，适配线上 Ranker 从 Redis 取向量直传推理）。

Source: 2026-12-22 用户确认阶段 1 方案、每日字典 v1 简化方案及线上直传向量导出方案。

## 2. 功能需求

### FR-1：极简配置驱动与 100% 向后兼容
- 未配置 `content_delivery` 且未声明 `input_type: pretrained_vector` 的既有 YAML 配置，运行时行为必须与改造前完全一致。
- 在权威顶层 schema `recommend_tf/train/comm/config.schema.json` 中声明可选顶层配置 `content_delivery`（`oneOf` 支持 v2/v3 回刷 `uri`/`sha256` + 可选成对 `test_uri`/`test_sha256`，或每日纯字典 `daily_root_uri` + 可选 `daily_sha256`，均 `additionalProperties: false`）。
- 在 `recommend_tf/train/models/rerank/config.schema.yml` 中：
  - `input_features.<group>.input_type` 新增允许值 `pretrained_vector`；
  - `input_features.<group>.projection` 可选，复用现有 `model_params.layer()` 的语法与校验（`dims`、`acts`、`norms`、`layer_dropout`、`regs`）。

### FR-2：不可变 `delivery.json` 校验与逐行对齐（Fail-Closed）
- 加载 `content_delivery` 时必须校验 `delivery.json` 的 SHA-256、版本（`drama-fyp-content-delivery/v2` 或 `v3`）、分片清单 SHA-256、每日 `manifest.json` 的 `content_sha256`、`indices.parquet` 的 SHA-256 以及向量字典 Parquet 的 SHA-256。
- 按日清单 `slices` 顺序读取原始 FYP 分片（v3 自动同步排除 `2026-12-02T00:00:00Z ~ 2026-12-02T09:00:00Z`），在 `item_filter`、打乱与词表拟合之前，逐行核对样本 `i_drama_id` 与 `indices.parquet` 的 `i_drama_id` 完全一致；任一不匹配必须立即报错终止。
- 准备阶段向样本块注入：
  - `content_index`（`int32`，`0` 表示缺失）
  - `content_present`（`float32`，`1.0` 当 `content_index > 0` 否则 `0.0`）
  - `has_episode_outlines`（`float32`，v3 时按 `cu4plus9plus5` 字典的 `has_episode_outlines` 取 `1.0/0.0`，v2 时为 `0.0`）
- 向量字典摘要与交付清单摘要必须纳入 `prepared_identity`，保证缓存和断点续训严格绑定同一份向量字典。

### FR-3：TF 图内高速静态查表与严格零梯度回传
- 向量字典在 TF 会话初始化时加载到不可训练的静态变量（不进入 `TRAINABLE_VARIABLES`，不进入 `GLOBAL_VARIABLES` / Checkpoint 权重，避免 Checkpoint 膨胀与 GraphDef 超限）。
- 训练每个 batch 仅向 `feed_dict` 传递 `int32` `content_index`，在图内执行 `tf.gather` 查出 `[batch, dim]` 向量，并立即施加 `tf.stop_gradient`。
- 必须确保优化器绝不更新内容理解向量字典，训练前后字典内容逐位不变。

### FR-4：特征压缩投影（`dnn_pooling`）与缺失行零掩码
- `pretrained_vector` 组支持通过 `projection` 配置多层 Dense + LayerNorm + ReLU + Dropout + L2 正则（直接复用现有 `dnn_layer()`），将 1024 维内容向量压缩对齐到精排语义空间（如 `1024 → 128 → 16`）。
- 投影层输出必须自动乘以 `(content_index > 0)` 掩码，确保缺失行严格归零，不被 `Dense` bias 或 `LayerNorm` beta 污染；不依赖 YAML 是否显式配置 `content_flags`。
- 投影层参数纳入常规可训练变量与现有 `dense_use_weight_decay` 规则。

### FR-5：独立 `forward_validation` 测试评估隔离
- 当配置 `content_delivery.test_uri` / `test_sha256` 时，支持在 `evaluate_checkpoint(..., split="test")` 时使用该前向验证交付自带的独立向量字典（物理行数允许与训练集字典不同），严禁将前向验证的 `content_index` 混用于基线字典。

### FR-6：每日纯字典 `drama-content-embedding-daily/v1` 查表与样本级版本对齐
- 支持配置 `content_delivery.daily_root_uri`（及可选 `daily_sha256`、`use_sample_version`，默认 `true`），按当前运行 `splits` 涉及的分片日期与样本 `i_cu_emb_version` 引用的词表日期加载每日 `manifest.json`（校验 `content_sha256` 自签名，显式提供 `daily_sha256` 时要求全日期覆盖且逐日匹配）与字典 Parquet。
- 当 `use_sample_version: true` 且分片合同包含 `i_cu_emb_version` 时：
  - `"<YYYY-MM-DD>:<12-hex>"`：校验对应 `dt=<YYYY-MM-DD>/manifest.json` 的 `content_sha256[:12]` 匹配（不匹配或格式非法时 fail-closed），在该版本词表中查 `i_drama_id`；
  - `""`（空字符串，在线超时/未命中降级标记）：直接映射 `content_index = 0`（`content_present = 0.0`、`has_episode_outlines = 0.0`）；
  - `NULL` 或历史无该列分片（或 `use_sample_version: false`）：平滑回退按分片日期 `dt` 查 `day_lookup[dt][i_drama_id]`。
- `i_cu_emb_version` 仅用于 `prepare` 阶段寻址，不进入模型输入张量或在线 `PREDICT` 推理签名。
- 按 `(i_drama_id, vector_hash, outline_flag)` 跨天去重合并为单张 `.npy`，保证 point-in-time 无跨天穿越。

### FR-7：`PREDICT` 直传向量导出与训练/推理数值一致
- 训练阶段将 `content.identity_payload()` 密封写入 `input/content-delivery.json` 并纳入 `prepared_identity`。
- `mode == PREDICT` 时，`pretrained_vector_features` 跳过 `frozen_table` 与 `tf.gather`，直接接收 `float32[B, D]` 向量张量与 `content_present` 标量，复用同名 `pretrained_projection/<name>` 变量与 `(content_present > 0)` 置零掩码；导出签名移除 `item__content_index`。
- `export_model.py` 与 `export_adapter.py` 兼容 `doku-tf-inference/v1` 与 `v2`（`padded-struct` + `synthetic-probes.json`），在导出时自动校验 `EVAL (content_index + gather)` 与 `SavedModel (直传 float32[B, D])` 的 `rtol=1e-6, atol=1e-7` 一致性，并在 `feature-config.json` 中完整记录 `pretrained_vectors` 及派生标量 `dtypes`。

## 3. 验收标准

- **AC-1**：旧有 `recommend_tf` 全部单元测试通过，无任何破坏性变更。
- **AC-2**：使用合成 v3 `delivery.json`（含 `cu4plus9`、`cu4plus9plus5`、缺失行 `content_index=0`、降级行 `has_episode_outlines=False`）运行端到端本地训练与 `evaluate_checkpoint`，`baseline`、`baseline+4+9`、`baseline+4+9+5` 及双向量均可正常收敛并产出指标。
- **AC-3**：单元测试验证内容向量字典不在 `tf.trainable_variables()` 中、不写入 Checkpoint，且训练前后字典数值逐位不变；缺失行投影输出严格全 0。
- **AC-4**：单元测试验证 `config.schema.json` 合同校验、SHA-256 不匹配、分片顺序错位、`i_drama_id` 行级不对齐、`daily_sha256` 缺失日期时 fail-closed 抛错。
- **AC-5**：单元测试验证独立 `forward_validation`（不同词典行数与物理下标）可正确加载并完成 `test` split 评估。
- **AC-6**：单元测试验证 `drama-content-embedding-daily/v1` 跨天去重、单日变更 point-in-time 隔离与端到端训练。
- **AC-7**：单元测试验证 `doku-tf-inference/v1` 与 `v2`（`padded-struct`）导出签名（无 `content_index`、含直传向量与 `content_present`）、`feature-config.json` 完整 `dtypes`、`EVAL` vs `SavedModel` parity 及 `content_present == 0` 置零掩码。
