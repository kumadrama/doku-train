# Spec 043：Deeplink profile 三方案比较

> 当前交付（2026-12-02）：struct 域、SparseTensorValue 输入、replace_values 与 weighted_sum 已实现并通过云训练。
> 以下按时间保留需求演进；旧平面 input_features 写法及早期维度草案由后续确认方案取代。
> 原本地编号为 Spec 042；与远端已有编号冲突，推送时统一为 Spec 043。

Source: 2026-12-01 用户要求比较联合概率、年龄/性别分别加权 embedding、
联合桶加权 embedding 三种情况；当前明确要求“你先做这个 yaml 然后给我 review”。

## 当前交付范围

- 先准备第一种的本地 YAML；2026-12-01 用户已确认 struct / sparse 技术方案并授权本地实施，随后授权使用该配置构建新 Docker 并提交一次独立训练。
- 基于已完成 backfill 任务 `doku-exp-lhuc-backfill-20261130-93651fc743f1` 的冻结配置。
- 原训练参数、日期、特征和任务保持，新增 `u_deeplink_profile_1` 的输入表示及
  `u_paid_drama_id` 剧目特征。
- `model.feature_transformations` 声明全部特征计算，通用 Python 层不隐藏渠道、年龄桶、
  合并方式或可信度公式；后续缺少的通用算子放到 `recommend_tf/train/comm/`。
- 平台判断使用画像的 `source_id`（投放渠道），不是操作系统字段 `ctx_platform`。
- META 将 14 项联合概率变为 12 项：前十项不变，最后四项按性别相加。
  零基索引为 `(10 + 12)`、`(11 + 13)`，不将不同性别合并。
- 当前冻结数据中 TIKTOK、SNAPCHAT 已是 12 项，保持其顺序和值。
- 可信度是两个数值：`log1p(known_installs)`、
  `unknown_installs / (known_installs + unknown_installs)`；分母为零时结果为零。
- null 画像的默认值必须在 YAML 显式声明；两个输入组输出 12+2 个零。
- 首次训练只新增主干输入；LHUC 条件使用 `[context, country]`。随后追加的 LHUC 对比任务见文末。
- `u_paid_drama_id` 独立于画像是否命中读取，作为 int64 类别特征接入主干；原有
  `u_deep_link_drama_id` 保留。此新增字段在后续三个方案中一致启用，避免把剧目 ID 的
  效果与不同画像编码的效果混在一起。

Source: 用户随后补充“还有 u_paid_drama_id 这个特征也要加入模型”。

## 后续范围

年龄/性别独立加权 embedding 已进入配置草案 review，范围见文末；联合桶 embedding 待后续细化。
此前云操作授权仅对应上述已提交任务，不延伸为新方案的训练授权。

## 已知依赖与待确认项

- 当前训练 Feature Contract 未声明新增 profile 和 paid drama 字段，需要新版本合同/Manifest，
  不覆盖既有冻结证据。
- struct/变长数组 schema、默认值后展开与公共输入编码已本地实施，验证见 verification.md。
- `to_dense`、`log1p`、`divide_no_nan` 已在公共表达式中注册。
- 本次按用户指定的原 backfill 冻结输入执行回溯画像实验，合同显式记录
  `retrospective_frozen_profile_experiment`，结果不作为曝光时可用画像的在线效果验收。

Source: 已校验冻结运行包及画像快照；画像发布日期为 2026-11-26T14:10:12.385Z，
`select_day` 未比较画像发布时间与请求时刻。现有 profile 的 5,169 行中，
META 的 4,250 行有 7 个年龄桶；TIKTOK 460 行、SNAPCHAT 459 行有 6 个年龄桶。
本地检查记录：`runs/lhuc-daily-vs-backfill-20261130/result-review-20261201/profile-inspection.json`。

## 2026-12-01 本地实施授权

Source: 用户确认“按照你说的这套技术方案，新增 struct 的数据结构”，并要求参考 Finder
处理 SparseTensor。需求与设计确认：保留结构化 defaults / dtypes，在公共 prepare 先填
整个缺失 struct 的默认值，再展开为平面字段；变长数组在 batch 编码为 sparse。
原字段路径表达式继续可用，全部画像计算仍在 transformation。实施包含行式/列式、
缓存/预取、训练/评估/恢复和缺失/类型验证；当前线上推理 v1 合同不扩展为 sparse，
结构化输入的发布需要后续消费合同，导出入口应明确拒绝而非产出不可消费包。

## 2026-12-01 单次云训练授权

Source: 用户确认原 backfill 配置来源后要求“好 用这次的配置 打新的docker 提交一次训练任务”。

构建独立 Linux/amd64 CPU 镜像，原生输入回归通过后发布到现有 ECR；新增不可变实验
Manifest/合同与配置，复用原 1,680 个 Parquet 对象；提交一次 SageMaker 训练。
日期、15 epochs、batch size 2048、seed 42、LHUC 与已有参数保持原配置。
使用原冻结画像快照的回溯实验含义由上述指定输入确定，并写入合同与运行证据。
该授权不包括线上模型发布、Endpoint、IAM 或调度修改。

## 2026-12-01 追加 LHUC 条件对比训练

Source: 用户要求再提交一个任务，基于刚才任务，将 `deeplink_profile_joint`、
`deeplink_profile_confidence`、`paid_drama` 三个输入组加到 LHUC。

以 `doku-exp-lhuc-profile-paid-20261201-d24be5836e47` 的已提交配置为唯一基线，
仅追加上述三项到 `model.lhuc_inputs`，保留原顺序 `[context, country]`。
三个组继续作为主干输入，其他训练配置、镜像 digest 与冻结数据保持；使用独立的任务名、
配置输入目录与输出目录。本次明确授权再提交一个云训练任务。

## 年龄/性别独立加权 embedding 配置草案

Source: 用户要求提供此方案对应配置，新增原始字段 `age_labels`、`age_weights`、
`gender_labels`、`gender_weights`；本轮仅交付 YAML review 草案。

四个字段作为 `u_deeplink_profile_1` 的 struct 子字段；年龄与性别分别维护独立 embedding
表，以各自概率为权重求和。沿用 55+ 统一口径、二维可信度和 paid drama。
用户随后明确纠正基线为原始 `doku-exp-lhuc-backfill-20261130-93651fc743f1`。
草案直接基于该任务冻结配置，在主干新增年龄、性别、可信度和 paid drama 四组；
LHUC 保持原始 `[context, country]`。两张表暂定各 8 维，沿用现有默认维度作为 review 选择。
此配置仍需通用 sparse 加权 embedding 支持和新字段合同；本轮不实施运行时代码或提交训练。

## 2026-12-02 struct 域配置决策（已确认）

Source: 用户要求结合 Finder 及配置文档讨论；逐项选择顶层 struct 域、短字段名共享
embedding、通过 transformation 改名隔离 embedding；性能评估后选择方案 A，随后明确
“迁移到新写法。不用兼容旧写法”。本节取代前述目标中模型输入组保留旧 struct 路径的要求。

- 原始 `feature_default_values` / `dtypes` 保留结构化声明，仍先填默认值再 prepare 展平。
- prepared、batch、编码缓存和 shuffle 继续使用平面叶子列；建图时按域组织 Tensor 引用。
- 顶层 struct 名即域名，内部字段用相对路径；保留现有递归 struct 类型能力。
- 模型输入组统一使用 `from: u_deeplink_profile_1` 和 `features: [gender_labels]`；
  `weight_feature` 同样相对于该域。迁移可编辑的实验配置，不兼容
  `from: item` 配合 `features: [u_deeplink_profile_1.gender_labels]`。
- 跨域相同相对字段名默认共享 embedding；显式 `embed_name` 仍可指定表名。
  需要隔离时由 transformation 派生不同字段名，不增加按域覆盖 embedding 表的配置项。
- transformation 可选择 struct 域，使用域内字段名读写；跨域读取使用显式域路径。
- 词表拟合、训练与评估共用域解析规则；冻结的已提交配置、运行证据不回写。
  本轮不扩展线上推理消费合同，不自动提交新的训练任务。

本节域适配运行时代码已实施并通过本地及原生 Linux 验证。与 sparse weighted_sum 配置草案的后续
接线分别验证，不把域字典支持描述成加权 embedding 已可运行。

## 2026-12-02 实施与两次重跑授权

Source: 用户要求“代码实现后也把之前已提交的这两个训练任务，用新的代码改写配置 再提交两个训练任务”。

用户确认上述域设计并授权本地实施、构建新 CPU 镜像，以及分别重跑
`doku-exp-lhuc-profile-paid-20261201-d24be5836e47` 和
`doku-exp-lhuc-profile-paid-gates-20261201-8d9a664cf911`。仅迁移 profile 域写法；
各自模型特征、LHUC 条件、公式、日期和参数保持原任务；复用冻结 Manifest/合同与数据。
使用新任务名、配置和输出目录，两个任务共用验证后的新镜像。此授权不包括线上发布。

## 2026-12-02 年龄/性别域写法 YAML review

Source: 用户要求用新的 struct 域写法给出年龄、性别分别 embedding 后按比例加权求和的
配置，明确仍基于最初 backfill 任务，先 review YAML。

更新本地 `02_age_gender_weighted_embeddings.yaml` 及 `.review.yaml`；直接从原始
backfill 冻结配置重建。profile 的 transformation、年龄/性别输入组、二维可信度组统一
使用 `u_deeplink_profile_1` 域与相对字段名。保留此前 review 的各 8 维独立年龄/性别表、
55+ 归并、二维可信度与 paid drama；四组仅追加主干，LHUC 保持 `[context, country]`。
本轮仅配置和文档，不实施 weighted_sum/replace_values，不构建镜像或提交训练。

## 年龄/性别 review 配置追加 LHUC 条件

Source: 用户随后要求将 deeplink_profile_age、deeplink_profile_gender、
deeplink_profile_confidence、paid_drama 四组加入 LHUC。

当前草案的 lhuc_inputs 为 `[context, country, deeplink_profile_age,
deeplink_profile_gender, deeplink_profile_confidence, paid_drama]`；四组仍保留在主干。
本项取代前述该草案保持原 LHUC 条件的描述；其他配置保持，基线仍是最初 backfill。
本轮仅修改 review YAML，不实施算子或提交训练。

## 年龄/性别方案实施及单次训练授权

Source: 用户确认“就按这个配置实现，把 replace_values 和 weighted_sum 补齐，验证通过后
打新的 Docker，提交一次训练任务”。此前 review 范围限制被本次明确授权取代。

实现当前 8+8 维年龄/性别按概率加权求和配方，保留二维可信度与 paid drama；四组同时
进入主干和 LHUC，基线仍是最初 backfill。补齐公共算子、稀疏配对校验、词表拟合及历史
prepare 分支边界。通过本地及原生 Linux 验证后，发布不可变新合同/Manifest（复用原数据
对象）与 CPU 镜像，提交一个独立训练任务。不发布线上模型。

### 用户更新：年龄与性别各 4 维

Source: 用户在实施过程中明确要求将两张 embedding 从 8 维改为 4 维。
本次训练以 deeplink_age: 4、deeplink_gender: 4 为准，取代前述各 8 维的草案选择；
其他行为及四个新增组同时进入主干/LHUC 保持。联合方案仅另交付 review YAML，
不改变本次独立 embedding 训练的提交范围。

### 联合方案单独 review

Source: 用户提出年龄×性别联合 embedding，并明确选择“本次继续独立 embedding，
联合方案先给 YAML review”。本次仅提交独立 4+4 维方案；联合方案以同一最初 backfill
为基线，使用 age_gender_labels/age_gender_weights，不用边际概率乘积替代联合概率。
联合表暂定 8 维以匹配 4+4 的总输出宽度，属于待 review 选择。

### 联合方案维度更新为 4

Source: 用户明确“embed_dim 还是 4 维”，并再次指定最初 backfill 任务为基线。
联合 review 配方采用 deeplink_age_gender: 4，取代暂定 8 维的比较提案。基线仍为
doku-exp-lhuc-backfill-20261130-93651fc743f1；联合表示、可信度与 paid drama 同时进入
主干及 LHUC，其他配置保持。联合方案仍仅 review，未提交训练。

## 联合 4 维方案单次训练授权

Source: 用户确认联合 embedding 为 4 维、最初 backfill 基线后，明确要求“提交训练任务”。
本次发布联合 labels/weights 的独立版本化合同并提交一个任务；联合表示、可信度、paid
drama 同时进入主干及 LHUC。复用独立方案已验证的相同源码/依赖镜像，不改变训练代码。
本项取代联合方案仅 review 的范围限制，原日期与训练参数保持。

## 2026-12-02 paid-only 对照实验

Source: 用户要求基于 TensorBoard `02_backfill`，只加 paid_drama_id，同时进入 NN 和 LHUC，
不加 profile，并授权提交一个训练任务。

直接从原始 backfill 冻结配置派生；仅新增 u_paid_drama_id（缺失默认 0），沿用 drama
共享 16 维 embedding。原有特征、日期、训练参数和镜像保持，提交一个独立实验。

## 三项单组 DNN 消融

Source: 用户在代码推送期间要求将03/05新增的三个输入分别单独输入DNN，提交三个训练任务。

基于原始02_backfill，各自仅新增联合概率、二维可信度或paid drama组，LHUC保持
[context, country]。统一复用05镜像与相同冻结数据，其他训练参数不变，不改训练代码。

## FYP JSON profile（2026-12-02 已确认）

Source: 用户说明FYP已新增JSON格式profile，并确认采用建议的encoding: json方案。

保持逻辑dtype: struct/fields与结构化默认值，顶层struct可显式声明encoding: json；
未声明时继续读取原生struct。JSON仅在公共prepare解析一次，后续域、变换、sparse、
缓存和训练/评估/恢复链路复用。新增功能不启动云训练或部署。

## FYP JSON方案单次训练授权（2026-12-02）

Source: 用户确认review配置，要求补齐reduce_sum、验证、新Docker并提交一次FYP训练。
本项授权一次独立实验构建和提交；沿用05的主干/可信度/paid与LHUC(context/country)，
15epochs、batch2048、seed42，11/1–28训练、11/29验证（UTC）。使用该范围已发布的
FYP v9 JSON修复Manifest，不替换为backfill或v10原生struct，不发布线上模型。

## FYP profile选择优先级（2026-12-02）

Source: 用户说明线上逻辑为u_deeplink_profile_2非空优先，否则使用u_deeplink_profile_1，
要求加入配置。两份都缺失按原默认值处理；概率和可信度必须来自同一份被选画像。
此次变更为独立配置，不修改已提交任务的冻结输入，也未授权第二次训练。

## 07/08仅主干新增特征对照（2026-12-02）

Source: 用户要求07和08新增paid drama和profile不要加入LHUC，并提交训练。
分别从原始07独立4+4维与08联合4维配置派生；只将lhuc_inputs改为[context,country]，
保留所有DNN输入、可信度及paid embedding；相同冻结backfill数据、日期、15epochs、
batch2048、seed42及原不可变镜像，授权两个独立训练任务，不修改原任务。

## FYP profile2 优先实验授权（2026-12-03）

Source: 用户要求“把这个改动基于13加上，提交一个训练任务”。本次明确授权一次
profile2 非空优先、否则 profile1 的独立训练，取代上文该配置尚未授权提交的历史状态。
复用 13 的冻结 FYP v9 数据、不可变镜像、训练日期和超参数；不修改原任务或发布线上模型。

## 2026-12-05 FYP 五组复验

Source: 用户授权 profile1 scalar、profile2 优先回退 scalar、仅 paid drama、联合 embedding 4 维、年龄/性别各 4 维五项独立训练。最新完整 UTC 日验证，之前 29 日训练；15 epochs、batch 2048、seed 42、LHUC context/country 保持。两组 embedding 保留二维可信度，profile2 为空回退 profile1。不修改生产模型注册及路由。

## 2026-12-06 联合 embedding 模型上线

Source: 用户要求“把20推到SageMaker，接入FYP日更任务”。

发布 `inner_watch_lhuc_profile2_joint4_main`：复用成功密封的 Run 20，首次导出配置选中的 epoch 4；FYP 日更为前 29 日训练、最新完整 UTC 日验证，保留 15 epochs、batch 2048、seed 42 和原验证 loss 选模策略。导出 completion、fast_swipe、immersive_click、inner_watch_seconds、watch_seconds。验收终点为独立 SageMaker Endpoint InService、真实推理版本/输出头/有限分数验证及 FYP 日更启用。
