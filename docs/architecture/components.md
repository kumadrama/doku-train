# 组件与依赖

Source: Spec004 与本轮实现。当前入口已切换为声明式配置，不兼容旧固定任务/日期格式。

- `run.py`：validate/train/test/search/report 参数解析。
- `train_rerank.py`：模型延迟装配与独立进程调用；仅在 composition root 选择模型实现。
- `comm/model_params_validator.py`：加载公共及插件schema；结构和跨字段校验。
- `comm/expressions.py`：受限AST、[*]与feature_list展开；不执行任意Python。
- `comm/datasvr/published_dataset.py`：v1 adapter、合同版本、摘要、分片和UTC日期校验。
- `comm/feature_plan.py`：默认值、log、训练词表、共享历史截断和树标量；编码结果落盘。
- `comm/training_pipeline.py`：数据隔离、训练与最终评估、create-only输出及lineage。
- `comm/task_metrics.py`：任务指标，不可计算指标记录原因，没有质量门禁。
- `comm/search.py`：配置路径覆盖、声明式网格、逐task比较和报告。
- `models/rerank/rerank_model.py`：共享embedding、DNN、可选FM与任务塔。
- `models/rerank/runner.py`：CPU优化、验证选择、epoch checkpoint恢复。
- `models/rerank_tree/runner.py`：CPU hist独立Booster、目标与轮次按task配置。

不创建models/deepfm。神经与树运行时分进程加载，避免本机OpenMP冲突；两者之间不共享可训练参数。

## SageMaker 平台适配（已部署，单个 DNN 云训练通过）

Source: [Spec 008 需求](../../specs/008-sagemaker-dnn-training/requirements.md) 与
[设计](../../specs/008-sagemaker-dnn-training/design.md)，2026-10-19 用户会话确认。

当前状态：已增加 SageMaker 专用入口、冻结提交包、产物校验和 step 事件同步。
目标状态 [INFERRED]：在 recommend/train/platforms/sagemaker 增加提交、运行与归档适配，
调用现有训练用例；comm/models 不依赖 SageMaker。云端运行配置独立于实验 YAML。
IAM、专用 SG、网络/存储授权与 binding 归 doku-iac；不另建训练仓库。
首期仅实验训练，不切换线上模型；2026-10-20 需求与设计已确认，实施顺序见 [Spec008 任务](../../specs/008-sagemaker-dnn-training/tasks.md)，本地及原生 amd64 合成容器验收已通过。

Source: 2026-10-19 用户后续确认：Spec008 首期不创建 Studio Domain，本地提交，
通过 SageMaker 控制台 / CloudWatch 查看 AUC/loss 曲线；指标适配属于平台层，
后期 Studio 接入复用训练接口与产物，首期平台适配已实现，Studio 接入仍为后续目标。

Source: 2026-10-20 Q20/Q21 确认：step 曲线使用本地 TensorBoard（S3 同步），
AWS 控制台/CloudWatch 继续用于任务、日志与时间指标；SageMaker 服务时限显式设为 86400 秒。

Source: 2026-10-20 用户授权单任务云端验收。当前状态：专用 IAM/网络已部署，真实 DNN train/test/归档及 33 条 step 指标数据验证通过；浏览器视觉验证受 Work 设置阻塞。DeepFM 仅验证原生合成容器，15 并发和每日自动训练未执行。详见 [Spec008 验证](../../specs/008-sagemaker-dnn-training/verification.md)。

## 公共 loss（Spec 016，当前实现）

Source: 2026-10-23 用户确认的 [Spec 016](../../specs/016-shared-nn-loss/design.md)。

沿用 Finder comm/nn_utils.py:get_loss 的公共入口与按任务类型分派结构，
使用 PyTorch CPU 实现。神经网络训练、验证和 logloss 指标共用该入口；
树评估传入原始 margin。task_metrics 不再维护独立 logloss 公式。
标签、mask 与表达式由调用方解析，训练保留加权均值，验证保留无权均值；
指标按自身标签与 mask 计算。极端预测直接按 logits 计算，不再概率截断。

### Spec 016 公共 NN loss（当前状态）

NN 训练、验证、测试的 loss 与 logloss 指标共用 `comm/nn_utils.py:get_loss`，按 Finder 的公共入口与任务分派结构组织。树的 logloss 位于 `models/rerank_tree/loss_utils.py`，由树 runner 注入指标层；comm 不反向依赖树，NN 不依赖该目录。底层运行时仍为 PyTorch CPU。

Source: Spec 016；2026-10-23 用户确认及树实现独立保留的补充要求。

## NN 字段组合与历史聚合

Source: [Spec 015](../../specs/015-parameter-free-attention/design.md)，2026-10-21 用户确认拆分语义。
当前本地 rerank 先用 combiner（concat/sum/avg）组合字段，再用 history_pooling（mean/weighted_mean/attention/none）归约历史位置。多字段历史和标量 query 均先组合，attention 为固定尺度点积、masked softmax、加权和。DNN/DeepFM 共用，none 保留序列并拒绝直接送入 DNN/FM。
公共 FeaturePlan 负责对齐检查与同步 tail 截断，模型负责组合、聚合和维度验证；不引入公共层反向模型依赖。旧 pooling 配置需要显式迁移，树模型不支持神经聚合。尚未部署新训练镜像。


## 配置驱动的树阈值前置训练

Source: [Spec 017](../../specs/017-tree-threshold-binning/design.md)，2026-10-23 用户确认。

train_rerank composition root 装配公共前置编排与模型专属阈值导出；comm 保持不依赖具体模型。NN 特征拟合前加载 train-fitted 的冻结树阈值，全桶域编码进入 Feature State。目标和验证状态见 Spec 017。


## DeepFM 耗时观测（Spec 019）

Source: [Spec 019](../../specs/019-deepfm-timing/design.md)，2026-10-27 用户确认。

当前状态：公共 timing collector 以上下文 session 装配，公共数据组件不依赖具体模型。
rerank schema/validator 限制仅 DeepFM 可开启 profiling，默认关闭；train/test/归档各有
独立 invocation。stdout 和 Run JSONL/summary 共用累计事件，普通失败保留诊断。
profiling 不参与训练逻辑 identity，不改变模型、特征或选模；SageMaker 收录计时产物。
目标状态：本地验证后可另行授权更新镜像和云端诊断；当前未部署，不声明生产性能收益。

## 批量特征准备（Spec 022，当前本地实现）

Source: [Spec 022 设计](../../specs/022-batched-feature-preparation/design.md)，2026-10-27 用户确认并授权本地实施。

`train_rerank` / `eval_rerank` 在 composition root 为神经网络注入 BatchFeaturePlan；
公共 pipeline 只依赖 fit_dataset / prepare_dataset 接口，独立树继续 FeaturePlan。
批计划在初始化时构建，复用旧历史算法；批读取保持分片/时间校验，训练拟合携带完整宽度以省去
重复扫描，validation/test 仍扫描。编码按块写 memmap，原词表编号与状态合同保持。
通用表达式采用保留 Python 标量语义的列内核，对数桶提供受保护的 NumPy 快路径；
不等同于所有表达式已成为原生算子。当前仅本地验证，不声明云端性能或已部署。


## Spec 024：独立 Finder TF CPU 路径

Source: [Spec 024 设计](../../specs/024-finder-strict-migration/design.md)，用户批准实施。

当前状态：独立 `recommend_tf/train` 已建立本地迁移实现，依赖与 `recommend` 隔离；
图表达式与主模型来自 Finder，Doku Manifest/合同读取适配到独立命名空间。
训练前基础分片与固定词表、图内标签/loss_weight、本地优化器与epoch恢复均有合成测试。
目标状态及完整边界以 Spec024 为准。原生 Linux amd64 完整合成链路已通过 SageMaker 验收；真实数据性能尚待验收，
本地合成测试不代表云端部署或当前 e1 实验数值等价。

### Spec 041：TF LHUC（2026-11-25）

Source: [Spec 041 设计](../../specs/041-tf-lhuc/design.md)，用户确认直接复用 Finder LHUC。

`recommend_tf/train/models/rerank` 通过 `lhuc_inputs`、`lhuc_share_embed`、
`target_layer_use_lhuc` 接通已有 Finder 门控函数。条件向量来自现有编码/池化后的输入组；
共享 DNN 和可选任务塔在 Dense 前应用 `2 * sigmoid(Dense(condition))` 缩放。
默认关闭；门控支路梯度控制沿用 Finder，训练和导出共用 model_fn。目标结构已本地接通，
模型14以独立FYP候选别名部署，日更沿用FYP任务家族；不更改默认路由或AB分桶。
当前部署验收与日更状态见 Spec 041 验证记录。

### Spec 024 训练前批量准备（当前本地实现，2026-10-29）

Source: [Spec 024 设计](../../specs/024-finder-strict-migration/design.md)。

TF PublishedDataset 批量验证带时区的审计时间，train_rerank 保留列块，prepared 只对历史字段复用逐行整理；train-only 词表拟合直接读取列批并组装张量。模型图中的表达式、lookup 与训练 shuffle 不变。本地代码变化不代表正在运行的云任务已经更新，性能证据见 Spec 024 verification。

### Finder affine LN（当前本地实现，2026-10-29）

Source: [Spec 024搜参扩展](../../specs/024-finder-strict-migration/hyperparameter-experiments.md)。公共comm/layernorm.py迁移Finder LayerNorm affine路径；模型层在Dense与ReLU之间通过norms="ln"启用，gamma/beta参与训练并保存checkpoint。默认空norm不变，无动态Embedding依赖。仅本地验收，本轮搜参尚未提交。

### TF Adam loss 正则（2026-10-29，本地实现）

Source: Spec 024 regularization-design.md 与用户确认。comm/regularization.py 汇总配置层 Dense L2 与有效 lookup 位置的 Embedding L2；model_fn 将其加入 TRAIN 目标。输入、选模和验证 task 指标不变；关闭时不增加正则。原生 Linux 合成验收38项通过，用户授权新增五组实验；真实数据结果待完成，已有云任务保持原镜像。

### TF 可复现性（2026-10-29，已修复待部署）

Source: Spec024 consistency-investigation.md、design.md、verification.md及用户修复授权。每轮构图前固定Python/NumPy/TF随机状态，沿用seed+epoch；全部实际梯度计算完成后才允许任一优化器更新参数，消除本地Finder AdamW衰减的执行次序竞态。Finder衰减公式不变。本地及原生Linux各41项测试通过。已有训练任务仍使用原镜像，未部署本修复。


### Spec 024 合入状态（2026-10-29）

Source: 用户确认 opt15/prep15 逐 epoch 一致并授权 PR 合入；[合入验证](../../specs/024-finder-strict-migration/verification.md)。

当前交付包含独立 Finder TF 路径、列投影/列数组行视图与 RSS 检查降频、列式基础输入准备与 train-only 词表拟合，以及统一随机状态/跨优化器梯度屏障。上述历史阶段中的“待验收”不代表当前状态。两项输入优化保持模型图、loss、shuffle 随机调用顺序和 batch 边界；RSS 检查降频改变超限检测时延。现有 PyTorch/XGBoost 路径不变；云端实验镜像不因源码合并自动更新。


## Spec 027：TF 日更与 Endpoint 发布（目标）

Source: 2026-10-30 用户确认模型提供方边界与 Q12 B；[需求](../../specs/027-tf-daily-serving/requirements.md)、[设计](../../specs/027-tf-daily-serving/design.md)。

当前状态：新版 TF 已有训练/validation/选模和离线 test；Spec 027 已新增本地两阶段日更、独立导出和平台发布代码，验证见 [Spec 027 记录](../../specs/027-tf-daily-serving/verification.md)；未部署云端。

目标状态：`train/daily_train_model.py` 根据 `online_config` 执行冻结的 30+1 训练，复用公共数据准备及 `training_pipeline.run()`；离线实验三阶段不变。`train/export_model.py` 从成功 run 导出推理包；`platforms/sagemaker` 在上游发布成功触发的一次性 ECS 中编排训练、导出及固定 Endpoint 更新。新实例就绪后一次性切换，失败保留旧版本。

本仓不新增 `serving/` 或自研 C++ 服务。独立 serving 仓库交付 TensorFlow Serving 推理镜像与版本化合同；本仓通过固定镜像和制品部署，不跨仓 import 实现。IAM/网络/触发属 iac，监控属 monitoring，调用方实验与业务排序不属于本次工作。

## Selected-model monitoring

Source: [Spec 030](../../specs/030-selected-model-monitoring/design.md).
训练复用 selection 和同 epoch 指标；成功 run 封存标准事件。平台写不可变 outbox 与发布 journal；
独立 monitoring worker 负责目录、补偿和 Grafana 同步，基础设施由 iac 装配。


## TF 训练耗时观测（Spec 035）

Source: specs/035-tf-training-time-optimization/design.md；2026-11-05 Q11本地实施授权。

当前状态：TF公共timing组件接入准备、编码、计算、保存与评估，默认关闭；独立benchmark入口通过本地镜像运行隔离进程，记录阶段和资源证据，不参与模型算法或checkpoint配置身份。
目标状态：冻结tf-lr002输入后，以代码优化和单机CPU资源对照验证完整训练耗时降低至少50%。已按用户后续授权完成12个独立两epoch资源/代码实验；随后组合及b4096完整40epoch验证通过，有界预取和批量编码为推荐显式配置，默认仍关闭，完整流程50%目标未宣称达成。

TF input_pipeline提供显式可选的columns编码、按不可变prepared分片身份索引的有界编码缓存、FIFO单线程预取；默认rows/缓存0/预取0。三项仅优化输入，不改模型、随机序列、batch边界或跨日切分；缓存仅每Run复用，不跨Run或checkpoint共享。Source: Spec 035设计及用户后续实施授权。


## 配置驱动的模型管理（Spec 042）

当前线上状态（本轮保持不变）：`recommend_tf/platforms/model_management/` 已提供配置登记、共享调度及请求冻结，
与旧逐模型日更入口并存；两个 profile 模型的上线和日更记录见 Spec 044。训练镜像及源码/锁
摘要仍由组运行声明提供，worker 本机执行导出，新模型推理镜像默认来自组模板。原请求冻结
保护已有请求，尚不能隔离旧模型未来日更与组运行时升级。

v2 实现（2026-12-04 已合入主干）：每模型显式引用不可变运行描述，固定训练、导出和推理
镜像 digest。共享 controller/worker 只负责编排，导出改为指定固定镜像的独立 CPU 作业；
模型专属校验和计算不依赖 worker 当前代码。新模型上线及 worker 升级均不修改其他模型引用；
旧模型只有显式运行版本变更才切换未来请求。请求分别冻结模型运行版本和编排版本，恢复使用
原快照。IAM/网络/KMS/存储边界继续归组，执行资源默认值在模型登记时固化。

CLI/skill归doku-rec-deploy，共享资源与IAM归doku-iac，配置版本指标接收归doku-monitoring。
跨仓通过`contracts/model-management/`的JSON协议协作。

Source: [Spec 042 需求](../../specs/042-model-management/requirements.md)、
[设计](../../specs/042-model-management/design.md)、
[Spec 044 验证](../../specs/044-struct-sagemaker-export/verification.md) 及 2026-12-04 用户确认。
本次实现 v2 登记及 SageMaker Processing 固定镜像导出，保留 v1。按用户随后授权已发布 FYP
兼容控制器与共享监控，PROD IaC apply 零变更；65 项回读确认旧模型绑定未变。生产 v2 组、
新版 worker 和独立导出执行未启用，未迁移存量模型；部署证据见 [Spec 042 验证](../../specs/042-model-management/verification.md)。

## Spec 043：TF struct 与变长输入

Source: [Spec 043 设计](../../specs/043-deeplink-profile-comparison/design.md)，2026-12-01 用户确认本地实施。

当前状态：`comm/input_types.py` 定义 schema 对应的输入计划与类型校验；公共 prepare 先应用
整个缺失 struct 的显式默认值，再投影为平面点路径列。prepared 保存 list，
`comm/tensor_values.py` 在 batch 时组装 SparseTensorValue，统一按行选取/拼接、内存统计和
placeholder/feed。原有历史 dense padding 与 shuffle 行引用语义保持。
`common_utils` 解析原 YAML 点路径、注册固定宽度 to_dense/log1p/divide_no_nan，
稀疏二元运算验证坐标一致；业务特征计算仍位于 YAML transformation。

当前状态：profile/paid 的版本化合同与独立云实验已完成；struct 改写前后两组各15个
epoch 的训练/验证指标完全一致。目标状态：结构化/sparse 推理输入需单独确定消费合同。本次不改变线上 request/signature v1；导出明确拒绝未支持的输入声明。

2026-12-02 本地实施补充：原始 struct 默认值后仍一次 prepare 展平，batch、
缓存和 shuffle 保持平面叶子列；公共图入口将 Tensor 引用组织为顶层 struct 域，
词表拟合、训练与离线评估共享域解析。配置统一采用 from: struct名 + 相对字段名，
不兼容 item 下读取 struct 完整路径的旧输入组写法；跨域同名字段默认共享 embedding，
隔离通过 transformation 派生不同字段名。Source: 用户逐项确认，详见
[Spec 043 收敛设计](../../specs/043-deeplink-profile-comparison/design.md)。

Spec 043 加权 embedding（本地已实现）：公共 replace_values 保留稀疏坐标并同时替换标签；
comm/sparse_pooling.py 在词表拟合与模型中共享二维 labels/weights 对齐、有限非负校验，
按行加权求和保留空行零向量。prepare 原始权重处理限定于 history_pooling 组；
年龄/性别映射与维度仍由 YAML 声明。Source: 用户确认独立 4+4 维配方并授权训练，
[Spec 043](../../specs/043-deeplink-profile-comparison/design.md)。


Spec 043 JSON输入扩展（2026-12-02）：顶层struct可声明encoding: json，在公共prepare中
先解析JSON对象，再应用结构化默认值与投影；未声明时保留原生struct行为。解析不进入
batch热路径，域/算子/模型不变。Source: 用户确认的[JSON设计](../../specs/043-deeplink-profile-comparison/design.md)。

Struct 模型的 SageMaker 导出采用显式 padded-struct/v1 布局和 v2 推理签名；dense values/lengths 在模型图内重建稀疏输入。FYP 模型管理按模型传递布局，旧模型仍使用 v1。当前状态：run 13 epoch 3 的独立 Endpoint 已 InService，真实调用的版本、五输出头和有限分数验收通过；FYP 日更已启用；2026-12-04 核实首个 cutoff 2026-11-30 已完成训练、导出及 Endpoint 发布，下一窗口在训练。不包含 ai-engine。Source: Spec 044 verification，2026-12-03 实际验收。

16 profile2 优先模型：2026-12-04 已使用同一主线 exporter/worker 发布独立 Endpoint，9 组真实调用验收通过，profile2 缺失时回退 profile1；FYP 日更已启用并完成观测，自动首轮已通过启动校验进入数据准备。保留 13，未修改 ai-engine。Source: Spec 044 requirements/design/verification，用户追加部署授权及实际调用回执。

Spec 043（2026-12-05）：FYP JSON 画像选择后的定宽标签/概率可通过公共表达式 `to_sparse(value, mask)` 使用相同显式掩码恢复稀疏坐标，复用 weighted_sum；stack 组合独立年龄/性别边际概率，避免重复 lookup 改变正则语义。不在数据 prepare 添加画像业务逻辑。Source: Spec 043 FYP 五组复验设计。

## Spec 029：TF cangen 模型装配

Source: 已确认的 [Spec 029 设计](../../specs/029-tf-cangen-training/design.md)。

当前本地实现：cangen 与 rerank 通过窄模型接口共用 CPU 训练/评估、准备输入、词表和早停。
模型注册位于 models 装配模块，公共训练循环不按具体模型分支；共用图特征与参数能力位于 comm，
cangen 不导入 rerank 内部模型实现。特征预处理/GPU 执行适配参考已迁移 rerank，其余不确定逻辑优先查 Finder。
本轮本地实现与验证进度见 Spec 029 tasks/verification；没有部署或召回服务能力声明。
