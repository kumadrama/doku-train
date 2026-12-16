# Spec 029：TF 多目标 U2I 双塔迁移设计

状态：用户已确认目标设计（含 INFERRED 项），已授权本地实施。需求见 [requirements.md](requirements.md)。本文接口和工程拆分已随整体设计确认；INFERRED 保留为最初推导来源标记。

Source: 本会话 Q1–Q18；Spec 024 TF 迁移、Spec 025 学习率调度、Spec 026 早停；本地 Finder 与 Doku 源码只读审计。

## 1. 当前状态与目标状态

实施前状态：Doku 有 TF rerank、准备输入和训练/评估流水线；`comm/training_pipeline.py` 直接 import rerank 的 parameters/model_fn/transform_features，尚不符合本次多模型装配目标。现有 rerank 参数校验要求 Dense ReLU，不能直接拿来校验线性投影。当前 Metrics 对每个任务只接收一组预测，不能把同一组数同时视为对数时长与秒数。

目标：增加 cangen 模型与入口；公共流水线依赖窄模型接口；按模型提供校验、特征变换与构图。只抽取确实共用的特征/输入能力，不让 cangen import rerank 内部实现，不为本次建设通用插件平台。

现有 rerank 数学行为、变量 scope、配置语义与训练流程保持不变；不承诺跨源码摘要恢复旧 run，也不绕过现有身份校验。运行中的任务不修改。

## 2. 来源与迁移边界

Finder models revision：`0abdcc692a84319833d871e30c0bfd7ee6a22080`。
Finder train revision：`cbd00cdc32f9e843204eda52d52480d71fde0105`。

源码根分别为 `/Users/yujiatang/myProject/finders/finder-models/recommend/train/` 和 `/Users/yujiatang/myProject/finders/finder-train/recommend/train/`。

| 来源 | 处理方式 |
| --- | --- |
| models/cangen/cangen_model.py：core_model、calc_logits | 保留双塔与逐行点积组织；移除候选池、采样去偏、WePS 写向量及私有运行依赖 |
| models/cangen/dense_utils.py：dnn_layer、user_tower、item_tower | 迁移 concat→Dense 边界、激活与初始化；支持首版线性末层/投影；不添加 schema 有但函数未执行的 dropout |
| models/cangen/cangen_utils.py：get_loss | 对照普通 logloss；首版无 multiclass、wlogloss；增加已批准的时长标量回归 |
| models/cangen/config.schema.yml、model_params.py | 提取所需配置语义，拒绝未迁移分支；不整份复制私有平台默认值 |
| Doku Spec 024 的 transform/scalar/embedding、固定词表与历史处理 | 将需要共用的实现迁到公共特征模块，模型显式调用；保持 rerank 原数学与 scope；标明属于 Doku 已有适配 |
| Doku comm/graph_helper、regularization、early_stop、learning_rate、datasvr、eval | 复用现有 CPU 公共能力；保留全部梯度就绪屏障、随机状态和配置语义 |

审计发现：本地未找到 `train_cangen.py`，不能声称按该入口逐行迁移；目标入口根据已确认用例与现有 Doku 入口实现。`calc_logits` 虽列 mseloss，cangen get_loss 并未实现对应分支；回归是新增能力。Finder 用户侧已有任务层，item 侧共享底座后四个任务投影是本次扩展。

真实配置参考：`/Users/yujiatang/myProject/finders/bderec/mmfinder/tools/playtag_exporter/gpu_cangen6092/gpu_cangen6092.yaml`，包含 multiclass、双侧 L2、温度及 Transformer 等，与本次方案不同，不复制其业务配置或平台地址。未找到可直接采用的简单 pointwise 实验配置或专项结构文档。

实现时按实际迁入函数记录文件摘要、直接迁移/适配/新增及理由，并以合成数据验证；不声称复现私有服务。

## 3. 目录与模型接口（提案）

```text
recommend_tf/train/
  train_cangen.py                  # 参数/用例装配，不含网络算法
  comm/
    model_interface.py            # 参数校验、特征变换、构图的窄协议
    feature_utils.py              # 从现有适配中抽取共用图特征能力
    training_pipeline.py          # 接收模型实现，不引用具体模型
    eval/metrics.py               # 兼容已有预测，增加显式指标预测尺度
  models/cangen/
    config.schema.yml
    model_params.py
    cangen_model.py
    dense_utils.py
    cangen_utils.py
  tests/                          # 独立合成 fixture 与回归测试
```

[INFERRED] 装配层解析模型类型，传入含 `parameters(config,vocabs)`、`transform_features(features,params)`、`model_fn(features,labels,mode,params)` 的实现。fit_vocabulary、train、checkpoint evaluation 使用同一实现；参数解析不能在公共层固定调用 rerank。现有 experiment 负责 train→selection→test，沿用现有 rerank 入口路径，显式新增 cangen 路由。模型选择不分散到公共训练循环。

模型图沿用当前本地返回字典合同，提供训练 loss/更新、各任务 loss、预测与指标标签；不引入 Estimator 私有服务。特征准备和历史整理仍在既有输入链路中，图内执行特征表达式、embedding、pooling、标签和模型计算。新配置/图身份拒绝加载不匹配的 rerank checkpoint。

## 4. 数据与特征合同

按 R5–R11 复用 Manifest 冻结、时间切分、基础输入物化、train-only 词表、逐 epoch shuffle 和动态 padding。不缓存最终 embedding，不改变曝光采样分布；配置 item_filter 仍有效。validation/test 不扩词表。

| 侧 | 首版输入 | 图内处理 |
| --- | --- | --- |
| user | 画像、用户统计、请求上下文 | 配置表达式、scalar/embedding、组内聚合、拼接 |
| user | skip/finish/immersive_enter 历史 | 依 length mask 的 mean，不依赖候选 |
| user | interest 历史 | sum(w·embedding)/sum(w)，零权重/空历史返回零 |
| item | drama ID、标签、稳定属性 | 配置表达式、scalar/embedding、标签聚合、拼接 |

共享 drama 表按显式 embed_name 合并 item ID 和四路历史的训练类别；类型、维度必须一致。padding 常量零行不参与更新，OOV 正常可训练。mean 的分母为整理后的真实 length，重复历史按既有配置语义计入；不得把 OOV 当 padding。其他字段是否共享由配置声明。

输入声明需能追踪字段来源和表达式依赖：user 不读取当前候选字段，item 不读取 user/context/history；校验拒绝明显跨塔引用。真实字段的时间可用性仍由上游版本化合同保证，合成测试不能证明生产 point-in-time 正确。

精确业务字段清单随本地实验配置审阅，不能根据名称猜测稳定性；缺少所需字段时显式报错或使用已声明默认值，不隐式新增上游数据生产。保留首版不使用原始 user_id 的现有规则。

## 5. 双塔数学与配置

令两侧共享底座输出 h_u、h_i，均为 32 维。对每个任务 t：

```text
h_u = user_dnn(concat(user_inputs))
h_i = item_dnn(concat(item_inputs))
u_t = user_projection_t(h_u)
v_t = item_projection_t(h_i)
s_t = reduce_sum(u_t * v_t, axis=-1)
```

两侧底座各为 128/ReLU→64/ReLU→32/linear；每侧每任务投影 32/linear。没有 batch 矩阵 U·Iᵀ、候选池或负采样。user/item 和任务间的参数 scope 显式隔离，只有声明的底座和 embedding 共享。

[INFERRED] Dense/投影沿用 Finder tf.layers.dense 的可训练 bias 和 VarianceScaling 初始化；不额外加独立点积 bias。两个仿射投影不宣称一定优于单侧投影。初始不启用 dropout、BN/LN 或输出 normalization；正则能力沿用公共配置，未声明时不隐式启用。首版不新增高级分支支持。

建议配置在 model 内声明 `user_tower_inputs/user_tower_layer`、`item_tower_inputs/item_tower_layer`，每个 task 声明 `user_projection/item_projection`，以及 label/loss/predict/metric 配置。输入组、层数、维度、任务名均不写死；两侧对应任务输出维度须相等，dims/acts/norms 数量须一致。不支持的配置 fail closed，不静默忽略。

共享 embedding 维度、优化器、学习率、正则、batch、资源上限沿用现有配置能力；本次不为未确认的实验参数添加生产默认值。

## 6. 四目标与回归扩展

前三目标以 s_t 为 logit，使用数值稳定 sigmoid cross entropy；标签与初始权重见 requirements R14。fast_swipe 使用 1-non_fast_swipe，不自动翻转成 non-fast-swipe 任务。

时长：

```text
seconds_label = clip(watch_duration_ms / 1000, 0, 300)
log_label = log1p(seconds_label)
log_prediction = softplus(s_duration)
per_example_loss = square(log_prediction - log_label)
seconds_prediction = expm1(log_prediction)
```

softplus 使用稳定算子；评估逆变换采用足够精度并检查有限值。标签截断不意味着预测自动截到 300；不另加预测截断掩盖大误差。非有限预测是执行错误，不能作为“指标不可计算”静默跳过。softplus/expm1 不加隐藏偏移或温度。

默认值先于标签表达式，沿用现有 loss_weight 和 loss_by_weight 配置合同，不新增自动 mask。普通默认归约为 mean(sample_weight·per_example_loss)；如果显式启用现有 loss_by_weight，保留其 count_nonzero 分母规则，不改成权重和。

总目标为四任务系数加权 loss 之和及显式配置正则项。任务系数与样本权重分别保存；不重复乘系数。首个实验系数 1/1/3/0.3；原始任务 loss、加权项与正则项分别记录。共享 embedding 在单一优化步骤中接收各路径累计梯度；命中正则如启用，沿用既有按 lookup 出现次数计数的合同。

## 7. 指标与早停

当前 Metrics 单一 prediction 参数不能同时承载两个时长尺度。[INFERRED] 新增可选的每指标预测张量映射；未声明时保留旧任务 prediction 路径。模型提供明确的预测/标签配对：

| 指标 | prediction | label |
| --- | --- | --- |
| 分类 AUC/logloss | sigmoid(s_t) | 对应二分类标签 |
| 时长 log_mse | log_prediction | log_label |
| 时长 MAE/RMSE | seconds_prediction | seconds_label |

聚合继续按样本数而非 batch 数加权，尾 batch 不偏置结果；过滤、空集/null 原因和流式/SQLite 能力沿用现有实现。log_mse 不是加权训练 loss；不把相同数值换名伪造两种尺度。

早停直接复用 comm/early_stop.py：

```yaml
early_stop:
  patient: 8
  metric: auc
  weight:
    immersive_click: 0.5
    fast_swipe: 0.25
    completion: 0.25
  min_delta: 0
```

这是首个实验设置，字段均可配置。启用后按三分类验证 AUC 选模，时长不参与该评分。正权重指标缺失时 score=null，wait/best/reference 均不变；严格更优更新最佳 checkpoint，充分改善才清零 wait；同分保留早轮。缺省早停时沿用配置 loss 选模并跑满 max_epochs；不新增混合 AUC/MSE 早停。选择不可用不执行 test、不伪造最佳轮。

## 8. 可复现性与产物

复用 seed+epoch 的 Python/NumPy/TF 随机状态、shuffle、图重建、epoch 边界恢复及全部梯度就绪屏障。训练、验证、独立 test 使用相同点积和预测公式；不迁入 Finder TRAIN/EVAL 温度不一致的行为。

训练产物沿用 TF checkpoint、metrics、Feature State、lineage、逐 epoch JSON/TensorBoard、selection/early-stop 状态及配置/输入冻结协议。新增模型类型/配置/源码纳入身份；失败不写成功完成状态。并列任务投影与共享表都进入 checkpoint，包含优化器 slots。

没有 embedding 文件、ANN 索引、SavedModel 导出或 serving 包。本轮不接入每日发布和 endpoint 更新；已有上传/云执行能力不能因接口复用而隐式触发。

## 9. 验收计划（尚未执行）

| 需求 | 可执行验证证据 |
| --- | --- |
| R1/R12/R13 | 固定合成输入与权重，对照 Finder Dense/concat/pointwise 点积/logloss 的输出、梯度及一步更新；item 投影与回归独立公式验证 |
| R5 | 同一样本前向在不同其他 batch 行下相同；无候选池/跨样本 logit；每 epoch 每条准备曝光覆盖一次（模型前向关闭批次相关分支） |
| R7–R10 | 改候选不改 user 向量，改用户不改 item 向量；空历史、重复/OOV/padding、weighted_mean 零权重；共享表来自两侧梯度求和 |
| R11/R14–R16 | 四标签、默认值、零权重、归约分母、权重贡献、时长负值/0/300以上边界、softplus/expm1 与有限性检查 |
| R17 | 手算两种时长尺度及分类指标；不等长 batch 聚合；旧 rerank 指标结果不变 |
| R18–R21 | 早停最佳轮/计数/指标缺失/同分；独立进程重复训练、连续训练与 epoch 恢复一致；test 使用选中 checkpoint |
| R2/R3/R23 | 小型合成四任务 CPU train→selection→test→恢复；rerank 现有回归；检查无 embedding/发布产物 |

实施后运行仓库适用 make check、TF 专属测试与最小 CPU smoke；精确命令、运行环境和结果写入随后创建的 verification.md。真实数据性能评估单列 CPU/内存/行数/准备与拟合/训练评估耗时及峰值 RSS，不宣称开发机 SLA。

本节为已批准验收计划；实际命令及结果见 verification.md，不以计划代替执行证据。

## 10. 实施参考原则

Source: 用户确认设计并补充 Finder 优先原则。实现遇到不确定逻辑先查 Finder；特征预处理与 GPU 执行差异参考现有 TF rerank。保留已确认例外和私有基础设施禁入边界，具体规则见 requirements 第 6 节。

## 11. 本地实施落地

Source: 本轮本地代码和合成测试；实际验收结果见 verification.md。

- `models.resolve_model` 集中装配 ModelInterface；未声明 model_type 保留现有 rerank 行为，cangen 必须显式声明。prepare/train/evaluate 使用同一配置选择；词表拟合使用对应 transform_features。
- `comm.feature_utils` 原样抽取原 rerank 图特征函数；`comm.model_params` 抽取公共默认值与正则校验。rerank 原公开函数 import 保留，变量 scope 与数学计算不变。
- cangen 配置使用 `user_tower_layer/item_tower_layer` 与任务内 `user_projection/item_projection`，分别声明 dims/acts/regs。线性激活写空字符串。第一版拒绝 dropout、normalization、采样和未支持选项。
- 新增 `feature_roles` 原始字段声明（user/item/label），顺序传播特征赋值依赖并检查两塔输入。不能用中间变量、group.field 或 group["field"] 隐藏跨塔或标签依赖；声明的业务真实性仍依赖输入合同。
- `task_weight` 与 `loss_weight` 分离，task loss 不含任务系数，优化目标记录各加权贡献。loss_by_weight 明确属于 rerank 已批准的适配，不冒称原始 cangen 已有该选项。
- 指标新增可选 `prediction: expm1`，默认用任务 prediction；`log_mse` 的 func=mse，标签为对数时长，MAE/RMSE 显式用秒数标签。逆变换用 float64 并检查有限性，不自动截断预测。
- 统一 CLI 兼容 YAML/JSON；`train_cangen` 入口校验 model_type=cangen，复用 experiment 的 train→selection→test。没有向量文件、导出/发布或召回实现。
- 精确源函数摘要与适配登记见 source-inventory.json；固定源函数文本保存在独立测试 fixture，只执行已选数学路径，无 Finder 运行依赖或私有模块 import。

## 12. 2026-11-26 恢复至当前训练运行时

Source: 用户要求在独立工作区恢复并继续 Cangen，保留原工作区未提交代码；
恢复来源为 stash `fc84d54cb5124752f5f034e8888c50888bf3c3fb`，集成基线 `912ded9`。

当前状态：仅恢复 Cangen 源码、公共接入、测试和 Spec 029；stash 中 Spec 031/032/033
的旧文档不覆盖当前版本。恢复保留现有输入流水线、计时、混训准备和 rerank 的
`eval_tasks`/逐指标过滤语义。Cangen 内部 `eval_tasks` 使用已声明 tasks 的副本，
不增加新的可配置评估覆盖能力。双尺度指标的预测张量在 validation 和独立评估
路径显式传给公共 Metrics，逐指标过滤后统计有效行数。

公共特征函数与当前已提交 rerank 的函数 AST 一致；模型结构、loss、采样和发布
边界保持已确认设计。当前工作区未提交 LHUC 修改不进入此恢复分支。
本轮为本地恢复与回归，目标中的真实数据容量实验及向量导出/召回不在本轮实施范围。

因恢复改变 TF worker 源码包，本地 `idea-mapped-daily/deploy/prod/task-definition.yml`
的 ARTIFACT_SHA/ARTIFACT_KEY 由既有打包工具同步更新，满足源码 pin 合同。
该本地 manifest 变更不表示制品已上传或生产已部署；线上状态保持不变。
