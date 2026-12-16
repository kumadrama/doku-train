# Spec 029：TF 多目标 U2I 双塔训练需求

状态：用户已确认 requirements/design（含 INFERRED 工程方案），已授权本地代码实施；未授权云操作。

Source: 2026-10-30 本会话 Q1–Q18 及后续确认；用户要求参照 Finder rerank 迁移方式迁移 cangen，先提交 requirements/design 确认。[设计](design.md)描述待批准的工程方案。

## 1. 目标与边界

- R1：在独立 `recommend_tf/train` 内迁移 Finder cangen 首版实际需要的核心双塔及依赖，沿用 Python 3.10 / TensorFlow 2.11 CPU、单机训练基线。保留可复用函数边界与计算语义，逐项标明直接迁移、适配及新增逻辑。
- R2：召回实体为 drama；交付训练、验证集选模、独立 test、checkpoint、指标、Feature State 和 lineage。模型内向量是训练中间量，不交付向量导出、批量生成、索引、Top-K 召回评估或线上服务。
- R3：复用现有 TF 数据准备、词表拟合、shuffle、优化器、学习率调度、可选早停、恢复与产物能力；模型与公共运行时通过接口解耦，现有 rerank 行为不变。
- R4：本轮不迁入 GPU、分布式、Horovod、WePS/PSStor、私有数据服务、平台进程管理和内部 exporter。Spec 027/028 的发布授权不延伸到本 Spec；不启动云训练、上传模型或修改生产环境。

## 2. 数据与特征

- R5：保留配置过滤后的全部真实曝光，不额外抽负例，不使用 batch 内其他 drama 作负例；不构造候选池、不做候选采样或采样去偏。真实曝光中的零标签仍参与对应分类训练。
- R6：输入沿用不可变 Manifest/Parquet 合同，按配置日期切分 train/validation/test；不设固定日期、天数或隐藏过滤规则。不从业务数据库/RPC 拼接样本。
- R7：用户侧使用用户画像、用户统计、请求上下文与四路历史。skip、finish、immersive_enter 历史 mean pooling；interest 历史 weighted_mean。历史整理、截断、重复与权重规则沿用现有已确认语义，由配置声明。
- R8：drama 侧首版只使用 drama ID、标签和稳定内容属性，不加入热度、曝光率、点击率等动态统计。具体字段和表达式由 YAML 声明；“稳定属性”须在实验字段清单中明确，不自动纳入所有 item 字段。
- R9：用户塔不得依赖当前候选 drama；drama 塔不得依赖用户、请求或曝光位置。历史不能使用当前候选作为 attention query。上下文只使用请求时可得信息，历史/统计遵守 point-in-time 合同，不使用本次曝光结果或未来行为。
- R10：item drama ID 与四路用户历史共享同一张可训练 drama embedding 表及 train-only 词表；两侧 DNN 和任务投影各自独立。维度、共享映射、默认值均由配置声明；沿用 padding 0、OOV 1 和冻结 Feature State 规则。
- R11：缺失标签及特征沿用现有 TF rerank 配置处理；不自动增加 nullable mask。`loss_weight` 控制样本贡献，评估过滤独立配置。首个实验沿用缺失时长默认 0；不暗中把缺失时长排除。

## 3. 模型与任务

- R12：两侧共享底座各为 `128 → 64 → 32`，激活为 ReLU、ReLU、线性；每侧每任务各有独立 `32 → 32` 线性投影，再逐行点积。这里“共享底座”指同一侧四任务共享，不是 user/item 共享 DNN 参数。层数、维度和输入组均为配置值。
- R13：首版不做输出 L2 normalization、温度缩放，不加入 Transformer、attention、ensemble 或额外非线性任务网络。不把 schema 声明但实现未消费的功能当成已支持。
- R14：四主目标如下，不默认迁入三个辅助观看阈值任务：

| 目标 | 标签/预测 | 单样本 loss | 初始任务权重 |
| --- | --- | --- | --- |
| completion | completion；sigmoid 点积 | logloss | 1 |
| fast_swipe | 1 - non_fast_swipe；sigmoid 点积 | logloss | 1 |
| immersive_click | immersive_click；sigmoid 点积 | logloss | 3 |
| watch_seconds | 见 R15 | 对数尺度 MSE | 0.3 |

- R15：时长秒数由 `watch_duration_ms / 1000` 得到；标签 `y=log1p(clip(watch_seconds,0,300))`，预测 `y_hat=softplus(u_duration·v_duration)`，loss 为二者 MSE；评估以 `expm1(y_hat)` 还原秒数。该值不宣称为条件平均观看秒数。替代 rerank 的 61 桶分布预测，属于明确扩展，不能声称直接复用完整 Finder cangen 回归实现。
- R16：联合优化四任务加权 loss；任务权重和样本 loss_weight 明确分离。记录各任务原始 loss、加权贡献及正则项；权重为首个实验起点，不引入自动调权。

## 4. 指标、早停与恢复

- R17：分类任务报告 AUC/logloss；时长报告对数尺度 MSE、还原秒数后的 MAE/RMSE。训练集沿用逐轮 task loss 记录，不隐式增加训练集全量指标重扫。曝光指标不声称证明全库召回质量。
- R18：完整复用 Spec 026 的可选早停：仅显式 `early_stop` 启用，支持 validation AUC/logloss，启用后替代原 loss 选模；缺省跑满 max_epochs，并沿用配置任务 loss 选模。
- R19：首个实验配置 patient=8、metric=auc、min_delta=0；权重 immersive_click=0.5、fast_swipe=0.25、completion=0.25。时长参与训练与指标报告，不参与该 AUC 早停评分。所有值由配置控制。
- R20：沿用有效评估计数、最佳 checkpoint、不可计算指标处理与早停状态恢复。test 只使用验证集选出的 checkpoint；选择不可用则显式记录并保留训练产物，不隐式改指标或使用 test 选模。不恢复训练质量门禁。
- R21：保留输入/源码/配置/依赖摘要、seed、优化器状态、已完成 epoch、词表和早停状态；按既有 epoch 边界恢复。独立进程重复训练与中断恢复必须验证一致性。数据/执行错误如实失败。

## 5. 工作流与验收

- R22：已完成 requirements/design 确认；随后生成 tasks、执行本地代码迁移并记录 verification。实际实验 YAML、数据、模型权重留本地，不随源码发布。
- R23：实现验收至少覆盖源函数对照、双塔独立性、共享 embedding 梯度、四任务 loss/预测、缺失与 OOV/空历史、无跨样本负例、早停与恢复、CPU 最小训练和 rerank 回归。设计列出可执行验证计划，不把计划写成已通过。
- R24：具体 Manifest、日期、字段清单、embedding 维度、优化器/学习率/正则、资源预算由实验配置声明；未在会话中给出的数值不编造为已确认默认。本 Spec 不授权一次具体的云实验。

## 6. 实施确认与参考优先级

Source: 用户确认全部需求、设计及 INFERRED 方案，并要求开始代码实施。

- 方案或逻辑不确定时，优先查阅 Finder 对应设计、源码与配置，不凭空重写。除特征预处理与 GPU 执行差异外，Finder 其他设计均可作为参考。
- 特征预处理和 GPU→CPU/本地运行适配参考已迁移的 TF rerank；公共能力抽取复用，不让 cangen 直接依赖 rerank 模型内部实现。
- 已确认的双侧任务投影、无负采样、时长回归、无归一化/温度与现有早停语义优先；Finder 的私有基础设施与分布式依赖不因“可参考”而纳入迁移。
- 必要适配与差异须记录来源和验证；源码仍不能解决且会改变已确认语义的问题，先明确说明再确认，不静默猜测。
