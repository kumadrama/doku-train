# Spec 040：TF 精排内容理解 Embedding 接入需求（阶段 1）

## 1. 背景与目标

`doku-rec-offline` 已交付不可变的 Drama FYP 内容理解向量旁路交付包（`drama-fyp-content-delivery/v2` 与 `v3`，含 `cu4plus9` 4+9 字典与 `cu4plus9plus5` 4+9+5 字典，以及按日对齐的 `indices.parquet`）。本 Spec 聚焦**阶段 1（离线实验）**：

- 仅修改 `doku-train`（`recommend_tf/train`），不修改 `doku-rec-offline`，暂不修改线上推理导出 `export_model.py`。
- 支持以 `inner_watch_lhuc_m512_e16_t64_new` 为基线，在同一份代码下通过 YAML 切换完成公平对比实验：
  - `baseline`（不使用内容向量，但严格复用同一份 v3 `slices` 与异常窗口排除）
  - `baseline + 4+9`
  - `baseline + 4+9+5`
  - （自然支持双向量 `4+9 + 4+9+5` 组合）
- 支持本地与 SageMaker 云端训练、验证与独立 `forward_validation`（如 `2026-12-17`）前向测试评估。

Source: 2026-12-22 用户确认阶段 1 方案、精简 YAML schema 与语义空间对齐设计。

## 2. 功能需求

### FR-1：极简配置驱动与 100% 向后兼容
- 未配置 `content_delivery` 且未声明 `input_type: pretrained_vector` 的既有 YAML 配置，运行时行为必须与改造前完全一致。
- 新增可选顶层配置 `content_delivery`（`uri`、`sha256`，可选 `test_uri`、`test_sha256` 用于独立前向验证）。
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

## 3. 验收标准

- **AC-1**：旧有 `recommend_tf` 全部单元测试通过，无任何破坏性变更。
- **AC-2**：使用合成 v3 `delivery.json`（含 `cu4plus9`、`cu4plus9plus5`、缺失行 `content_index=0`、降级行 `has_episode_outlines=False`）运行端到端本地训练与 `evaluate_checkpoint`，`baseline`、`baseline+4+9`、`baseline+4+9+5` 及双向量均可正常收敛并产出指标。
- **AC-3**：单元测试验证内容向量字典不在 `tf.trainable_variables()` 中、不写入 Checkpoint，且训练前后字典数值逐位不变；缺失行投影输出严格全 0。
- **AC-4**：单元测试验证 SHA-256 不匹配、分片顺序错位、`i_drama_id` 行级不对齐时 fail-closed 抛错。
- **AC-5**：单元测试验证独立 `forward_validation`（不同词典行数与物理下标）可正确加载并完成 `test` split 评估。
