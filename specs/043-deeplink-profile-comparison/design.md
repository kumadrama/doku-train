# Spec 043：联合概率配置与公共结构化输入

> 当前交付（2026-12-02）：struct 域、SparseTensorValue 输入、replace_values 与 weighted_sum 已实现并通过云训练。
> 以下按时间保留需求演进；旧平面 input_features 写法及早期维度草案由后续确认方案取代。
> 原本地编号为 Spec 042；与远端已有编号冲突，推送时统一为 Spec 043。

Source: [需求](requirements.md)；2026-12-01 用户要求先交付 YAML review。
状态：2026-12-01 用户确认并授权本地实施；输入与算子已接通，实际验收见 verification.md。

## 当前状态

`common_utils.eval_expr` 已支持嵌套 Mapping 属性访问、切片、比较、加法、cast、where。
`model.feature_transformations` 按列表顺序执行；当前 scalar 输入组将各一维字段拼接。
公共输入已支持原始 struct 声明、默认值后展开、变长数组 sparse 编码、行式/列式与缓存/预取、
训练/评估 feed。原 backfill 合同未声明 profile 和 paid drama 字段；本次独立训练使用
新版本合同声明这两个已存在于 Parquet 的字段，并保留原数据对象及旧合同不变。

## 目标配置

完整本地实验配方：`runs/deeplink-profile-comparison-20261201/01_joint_probability.yaml`。
增量 review 片段：同目录 `01_joint_probability.review.yaml`。
增量文件仅供阅读：列表追加、映射合并，不能作为完整训练配置加载。

完整配方仍引用基线的精确 Manifest，并在文件头注明合同未就绪。
实施时需要新的版本化 Manifest/合同，不通过关闭合同校验让草案运行。

新增 `dataset_config.features: u_deeplink_profile_1`，根 struct 为 null 时使用 YAML 中
明确声明的 `{source_id: '', age_gender_weights: [], known_installs: 0, unknown_installs: 0}`。
有效 struct 的内部字段缺失/异常由合同校验拒绝，不把损坏数据当正常缺失。

`dtypes` 支持如下通用描述，现有字符串 dtype 语义保持：

```yaml
u_deeplink_profile_1:
  dtype: struct
  fields:
    source_id: str
    age_gender_weights: {dtype: float32, shape: [null]}
    known_installs: int64
    unknown_installs: int64
```

公共 prepare 在原始字段上应用显式默认值，然后按 dtypes.fields 递归投影为带点路径的
平面列；原 YAML 不需要维护另一份平面 dtype。非空 struct 中缺失/null 的声明字段失败；
额外源子字段不进入 prepared。仅支持标量、嵌套 struct、单层标量变长数组，拒绝歧义路径。
prepared 保存 list，batch 才组装 SparseTensorValue(indices, values, dense_shape)，显式零也
保留，空批宽度允许为 0。现有历史序列保持 dense + length。

Source: Finder finder-models/recommend/train/models/rerank/data_utils.py:get_feature_specs；
finder-train/recommend/train/comm/common_utils.py:padded_batch、mask_features、merge_features、
wrap_for_sparse；本仓采用它的 dense/sparse 分支和坐标保留语义，不引入私有 reader 或队列。

输入层保持 item/历史组的两层平面映射，公共 placeholder/feed 按叶子类型分派；
表达式解析器支持平面点路径，所以 profile.field / item.profile.field 仍可使用。
shuffle 仍处理行引用；编码缓存通过 sparse 按行选取/重编号/拼接保持样本顺序并计入三个
组成数组的内存。结构化 dtype 纳入 prepared identity，resume/eval 复用相同配置。

不在输入解码中完成平台判断、年龄桶归并或可信度计算。当前发布 v1 的 request/signature
合同不扩展；结构化/变长输入在发布入口明确拒绝。训练/评估共享本次张量支持；
推理合同与部署仍待后续确定。

## Transformation 与输入组

1. `source_id == 'META'` 得到逐样本条件。
2. `to_dense(age_gender_weights, width=14, default_value=0.0)` 在计算图内补零。
3. 前十项按索引原样取值；最后两项用 `where` 分别选择 META 的 `(10+12)`、`(11+13)`，
   或其他已批准渠道的原第 10、11 项。
4. `log1p(cast(known_installs, 'float32'))` 得到样本量特征。
5. `divide_no_nan(cast(unknown_installs, 'float32'), cast(known_installs, 'float32') +
   cast(unknown_installs, 'float32'))` 得到未知占比；分别 cast 后相加，避免 int64 加法溢出。

`deeplink_profile_joint` 由 12 个标量组成，顺序为 13–17、18–24、25–34、35–44、45–54、
55+，每个年龄段先 female 后 male。`deeplink_profile_confidence` 由上述两个标量组成。
两组追加至 `dnn_inputs`；画像本身不新增 embedding、FM 或 LHUC 条件。
采用标量组拼接，避免把 rank-2 向量误走当前 scalar_features 的 expand_dims 路径。

新增通用算子在 `comm/common_utils.py` 注册：

| 算子 | 通用行为 |
| --- | --- |
| `to_dense(x, width, default_value)` | 二维稀疏输入转固定宽度的稠密 Tensor；不足补零，超宽失败，不静默截断；保留 batch 与静态特征宽度 |
| `log1p(x)` | 自然对数 `ln(1+x)` |
| `divide_no_nan(x, y)` | 分母为零返回零，否则按浮点除法计算 |

META/SNAPCHAT/TIKTOK 名称、14→12 归并位置、概率取值及两个置信度公式只存在于
版本化数据合同和 YAML，不写进通用算子。

## u_paid_drama_id 主干输入

Source: 用户后续明确要求加入此特征。已检查冻结回刷实现 `reco_backfill.select_day`：
优先使用首会话归因的 `first_paid_link_drama_id`，否则使用仓库归因的 `drama_id`，
都无有效正 ID 时为 null。字段为 int64；画像未命中也可以有有效 paid drama ID。

[INFERRED] 本配方复用已有 `u_deep_link_drama_id` 的编码方式：

- `dataset_config.features` 新增 `u_paid_drama_id`，默认值显式为 `0`，dtype 为 `int64`；
  不转换为 float、不把剧目 ID 当连续数值、不替换原 deep-link 字段。
- 新增 `paid_drama` 输入组，`from: item`、`input_type: embed`、`combiner: concat`。
- `embed_name.u_paid_drama_id: drama`，共享候选剧目和已有历史的 16 维 drama 表；
  不创建独立 embedding 表。共享词表仍只用训练分区拟合，会纳入新增字段的训练 ID。
- `paid_drama` 追加到主干 `dnn_inputs`，LHUC 条件保持 `[context, country]`。
- 默认 ID 0 沿用现有标量类别查表行为：训练词表见过则有对应可学习向量，否则走 OOV；
  不能把它描述为 padding 或保证得到零向量。
- 三种画像表示比较时均启用同一 paid drama 输入。画像的 12+2 维之外，主干再增加 16 维。

此新增 ID 使用已有 embedding 能力，不需要新增 transformation 算子；但仍须补充版本化
Feature Contract。完整配方的输入/算子能力已经实现，真实数据合同仍待补齐。

## 合同与验证目标

合同必须声明 source_id 对应的标签顺序/数组长度，权重与标签一一对应，概率有限且非负，
非空画像概率和为 1，人数非负，known_installs 为正。未知非空来源、错序和错误长度失败；
不能依靠 `to_dense` 把畸形短数组伪装为有效画像。整个画像为空才使用显式默认值。

原 review 验证使用临时算子；当前已改为实际 prepare→batch→feed→transformation，比较独立
标签归并 oracle。合成版本化 Manifest 覆盖 CPU 训练、评估、恢复、OOV 与错误不声明完成。

## 追加 LHUC 条件对比

Source: 2026-12-01 用户明确要求基于刚提交的任务再提交一个任务，三个新增输入组同时加入 LHUC。

唯一训练配置变化为：

```yaml
model:
  lhuc_inputs:
    - context
    - country
    - deeplink_profile_joint
    - deeplink_profile_confidence
    - paid_drama
```

主干输入组保持，LHUC 条件拼接新增 12+2+16=30 维。沿用 `lhuc_share_embed: true` 和
`target_layer_use_lhuc: true`，因此共享网络和任务塔使用扩展条件，条件路径保持
stop_gradient，三个输入组原有主干梯度路径继续存在。
复用第一次任务的镜像 digest，训练入口通过 `DOKU_CONFIG` 读取独立输入 channel 中的新配置；
不依赖镜像内烘焙配置。Manifest URI、冻结 Manifest/合同字节与源分片均保持一致。
配置仅一处变化核验后，以实际完整模型图检查门控输入维度和单步训练，再提交独立任务。

## 年龄/性别独立加权 embedding（配置草案，待 review）

Source: 用户要求该方案配置；仅配置草案，以下新增配置语义尚未在当前镜像实现。

- 本地完整配置 `runs/deeplink-profile-comparison-20261201/02_age_gender_weighted_embeddings.yaml`，
  `.review.yaml` 为增量阅览。按用户纠正，直接基于原始 backfill 任务的冻结
  `runs/lhuc-daily-vs-backfill-20261130/result-review-20261201/backfill/experiment-config.json`。
- struct 新增 labels 的 `str + shape: [null]` 和 weights 的 `float32 + shape: [null]`；
  根 struct 缺失时四项显式默认 `[]`。本表示不声明 age_gender_weights 输入。
- 在 transformation 中通过拟新增通用 `replace_values` 将 55-64、65+ 标签映射到 55+，
  保持稀疏坐标和原始概率。同一标签查同一个 embedding，重复标签直接求和，因此
  `p1*E(55+) + p2*E(55+) = (p1+p2)*E(55+)`，与原先合桶一致。
- 拟新增组内 `pooling: weighted_sum` 配合 `weight_feature`；`combiner: concat` 仍表示
  组内字段向量组合。年龄表与性别表独立，各暂定 8 维；输出是两个 `[batch,8]` 向量。
  严格按对应概率求和，不重新除以权重和。
- 配对输入必须坐标/长度一致、标签合法、权重有限且非负；完整非空分布的和按源合同验证。
  空分布输出零向量，无额外可学习 missing embedding；零权重保留对应标签位置。
- 在原始 backfill 主干上新增 age/gender 两组、可信度两维和 paid drama。
  LHUC 条件保持 `[context, country]`，输入仍为 36 维；其余网络开关和训练参数保持原始基线。
- 当前已有 `history_pooling: weighted_mean` 是独立 history 输入路径，不能直接用于该
  struct/sparse 方案。待补齐通用映射算子、pooling schema/运行时、配对校验和词表拟合接线。
  原始 backfill Manifest 暂作为基线引用，正式运行前需另发声明 profile（含四个数组字段）
  和 paid drama 的新版本合同。
泛型输入校验结构/字段存在性/类型/整数范围/有限浮点数；上述渠道标签/概率/人数业务合同
属于真实数据接入的后续验收，不在公共类型解码中硬编码。
原历史数组继续使用现有 history_pooling 的 scalar element dtype 声明；本次 shape:[null]
数组提供给 transformation，未扩展任意稀疏切片或稀疏 embedding pooling。
此年龄/性别加权 embedding 仍为配置 review 草案；struct 域能力的实施见下节，不能将其
验收结果当作 weighted_sum 或 replace_values 已实现的证据。

## 2026-12-02 struct 域设计（已确认，本地实施）

Source: requirements.md 的 2026-12-02 用户决策；Finder
`finder-models/recommend/train/models/rerank/rerank_model.py:90-94` 在 model_fn 中将
`features['item']['域/字段']` 移为 `features['域']['字段']`；用户提供的
[配置文档](https://my.feishu.cn/docx/MerJdJpCzoHkkhxRL27cnBI0nrf) 中
`pos_stat_month/FinderUin_int` 对应 `from: pos_stat_month` 与短字段名。
这里借鉴图入口的域组织方式，不引入 Finder 私有 reader。

### 物理输入与逻辑域

```text
原始 struct → 显式默认值 → prepare 递归投影为平面叶子列
→ prepared Parquet → batch / 编码缓存 / shuffle → 平面 placeholder
→ 公共图入口建立域视图 → transformation → 词表扫描或模型
```

schema 声明生成叶子路径与域/相对字段名的映射。以顶层 struct 为域；更深嵌套保留
相对点路径。不根据任意字段名猜测 struct，不改变底层数组或稀疏张量坐标。
公共图入口创建新的字典容器并复用 Tensor 引用，不原地修改 placeholder/feed 映射。
图视图中 struct 叶子只属于对应域，不在 item 下额外保留可写别名。
当前训练每 epoch 重建图，因此组域发生于每次建图，不是每 batch，也不是全 Run 仅一次。

原始根字段默认值、非空 struct 子字段完整性校验、变长数组编码、历史 dense + length
及缓存按行选取逻辑保持现有语义。域名与 item/历史输入域冲突时在配置解析阶段明确失败，
禁止静默覆盖；引用未知域、字段以及旧 item 完整路径时同样明确报错。

### 配置和变换

```yaml
deeplink_profile_gender:
  from: u_deeplink_profile_1
  input_type: embed
  combiner: concat
  features: [gender_labels]
  weight_feature: gender_weights
  pooling: weighted_sum
```

本例的 weighted_sum 是前节待实现的配置草案能力，不是域适配自动提供的算子。
transformation 使用 `apply_to: [u_deeplink_profile_1]` 后，赋值目标写入该域，
右侧可直接引用 gender_labels 等字段；跨域表达式仍可写 `u_deeplink_profile_1.gender_labels`。
拒绝的旧写法是从 item 输入组读取 struct 完整字段路径，不能误禁上述合法跨域表达式。

embedding 以相对字段名查询显式 embed_name，未配置时默认使用相对字段名作为表标识；
同名字段跨域合并训练词表并共享表。若需隔离，先在 transformation 中派生新字段名，
再让输入组引用新字段。相同共享表的 dtype、维度等声明必须一致，冲突不得静默择一。
所有图消费者使用同一域适配入口，包括词表拟合、训练、validation 和离线 checkpoint
评估。旧 struct 输入组写法不提供兼容开关；迁移本地可编辑 YAML，不修改冻结 Run 记录。

### 验证边界

实现后需验证：默认值后展开与递归路径、域视图保持 Tensor 身份且不修改 feed 映射、
旧路径及域冲突失败、域内变换与跨域引用、跨域共享词表/embedding 和改名隔离，以及
行式/列式/缓存下样本与标签一致、训练及 checkpoint 评估使用相同域规则。
sparse weighted_sum 的配对坐标和数值 oracle 属于其自身验收，不能由域测试代替。

性能依据：本机 Darwin arm64、Python 3.10.20 / TF 2.11.0，合成 2048 行、35 个标量和
4 个变长数组，11 轮交替测量当前叶子操作；A/B 编码中位 6.4178/6.3936 ms，缓存选行
拼接恢复中位 15.7196/15.7549 ms，39 字段引用组域约 0.0025 ms，数组/坐标输出一致。
[INFERRED] 域字典组织没有显示显著性能差异；A 可沿用现有数据热路径。此局部基准不含
完整 B 实现、Parquet I/O 或完整训练，不能作为端到端加速比或跨机器吞吐承诺。

实施接线：`comm/input_domains.py` 从 dtypes 生成映射并校验输入引用；模型参数携带该
映射，transform_features 和 model_fn 原始输入视图共用纯引用适配。词表、训练、评估的
参数构造均传入 dtypes；prepare/batch/cache 未增加域遍历。模型 embed_name 为省略映射
的输入字段补齐同名表标识。运行与云端证据见 verification.md。

## 2026-12-02 年龄/性别 review YAML 更新

Source: 用户明确要求新 struct 域写法、原始 backfill 基线、先交付 YAML review。

完整配方及增量仍保存在本地 `02_age_gender_weighted_embeddings.yaml` / `.review.yaml`。
从原始 backfill 冻结 JSON 重建，并通过移除新增项后逐字段完全相等检查；不以任何新
LHUC 实验作为基线。原 Manifest URI 仅保留为基线证据，新增字段合同仍需单独版本化。

- `apply_to: [u_deeplink_profile_1]` 中执行
  `age_labels = replace_values(age_labels, {'55-64': '55+', '65+': '55+'})`；不改变权重数组
  及稀疏坐标。相同年龄标签的贡献通过 weighted_sum 自然相加，不重新归一化。
- 年龄组 `features: [age_labels]` / `weight_feature: age_weights`，性别组
  `features: [gender_labels]` / `weight_feature: gender_weights`，均从该 struct 域读取。
  `pooling: weighted_sum` 声明组内序列加权求和，`combiner: concat` 声明字段向量拼接。
- `embed_name` 使用短字段键，分别映射至 deeplink_age/deeplink_gender 两张 8 维表。
- 可信度在同域生成 `known_log1p` / `unknown_ratio`；paid_drama 仍从 item 读取
  u_paid_drama_id，映射到原 drama 表。主干新增 8+8+2+16 维，LHUC 输入保持原样。

已验证 YAML 解析、7 个 struct 叶子的域引用与基线还原。未执行完整模型图：当前仍缺
replace_values、稀疏 weighted_sum、配对校验/词表接线；实施时还需将 prepare 中对任意
weight_feature 的历史处理限定为历史组，避免误读 struct 域的相对字段。

## 年龄/性别 review 配置追加 LHUC 条件

Source: 用户随后要求将 deeplink_profile_age、deeplink_profile_gender、
deeplink_profile_confidence、paid_drama 四组加入 LHUC。

当前草案的 lhuc_inputs 为 `[context, country, deeplink_profile_age,
deeplink_profile_gender, deeplink_profile_confidence, paid_drama]`；四组仍保留在主干。
本项取代前述该草案保持原 LHUC 条件的描述；其他配置保持，基线仍是最初 backfill。
本轮仅修改 review YAML，不实施算子或提交训练。

## 年龄/性别方案实施设计（已确认）

Source: 用户授权按当前 review 配方实现并构建镜像、提交一次训练。

公共 replace_values 对 dense 元素或 SparseTensor.values 做同时替换：所有匹配均基于
原始值，避免 a→b、b→c 产生级联；保留 dtype、shape、稀疏 indices/dense_shape。
未列入映射的值保持原值。渠道及年龄标签映射仅由 YAML 声明。

模型 schema 新增 input_features.pooling: weighted_sum，仅用于 embed 组，要求一个
labels 字段及 weight_feature，不能与 history_pooling 混用。公共 sparse 配对校验要求
二维、相同 dense_shape/indices、有限且非负的浮点权重；不强制权重和为一，不重新归一化。
词表拟合使用同一校验后的 labels.values，仅扫描训练分区；空行不产生填充 key。
查表后按原行索引 unsorted_segment_sum(weight * embedding)，输出 [batch, embed_dim]，
包含尾部及全空行的零向量。重复标签的贡献相加，未见标签沿用现有 OOV 行。
Embedding L2（若显式启用）保留原 lookup 出现次数语义，作用于 pooling 前的查表结果。

prepare 的原始历史对齐/投影仅适用于 history_pooling 组，struct 中 labels/weights 经
默认值、投影与 sparse 编码后在图中校验。数据热路径不新增业务标签算法。
基线数据已存在四个数组字段；新版本合同声明这些叶子，并保留旧 Manifest 与数据对象。

### 用户更新：年龄与性别各 4 维

Source: 用户在实施过程中明确要求将两张 embedding 从 8 维改为 4 维。
本次训练以 deeplink_age: 4、deeplink_gender: 4 为准，取代前述各 8 维的草案选择；
其他行为及四个新增组同时进入主干/LHUC 保持。联合方案仅另交付 review YAML，
不改变本次独立 embedding 训练的提交范围。

### 联合 embedding review 配方

Source: 用户要求联合表示但确认本次训练仍用独立表示。
本地 `03_age_gender_joint_embedding.yaml` / `.review.yaml` 从最初 backfill 冻结配置
派生，使用同一 struct 域。将 55-64_female、65+_female 映射为 55+_female，male 同理；
原始联合权重保持，由 weighted_sum 合并同一 embedding 的贡献。只有一张联合表，
[INFERRED] 暂取 8 维以匹配用户更新后的独立 4+4 维主干宽度。联合表示、可信度和
paid drama 进入主干及 LHUC，需另行 review 与合同接入，不提交联合实验。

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

## 2026-12-02 paid-only NN / LHUC 对照

Source: 用户明确授权基于 02_backfill 仅加入 paid_drama_id 并提交训练。

从原始 backfill 配方增加 scalar int64 u_paid_drama_id、默认值 0、paid_drama embed 组，
复用 drama 表（16 维）；dnn_inputs 追加 paid_drama，lhuc_inputs 为
[context, country, paid_drama]（52 维）。不新增 deeplink profile 输入、变换或可信度。
同一份原始 Parquet 分区不变，仅为 paid 字段发布独立版本合同及 Manifest；保留原合同。
直接复用原始 backfill 的不可变镜像、源码与依赖摘要，不修改训练代码或重新构建镜像。
训练 2026-11-01–28、验证 11-29（UTC），15 epochs、batch 2048、seed 42、单机资源不变。

## 三项单组 DNN 消融设计

Source: 用户明确授权三次消融训练；从03/05的三组新增输入分别单独加入DNN。

三份配方从原始02_backfill重建，移除单组新增项并还原Manifest URI后严格等于基线。
joint只读取struct的source_id与age_gender_weights，执行原12维概率变换；confidence
只读取known_installs与unknown_installs，输出原二维可信度；paid只读取u_paid_drama_id，
共享16维drama表。三项LHUC条件均保持context/country（36维）。
复用05完整合同/Manifest作为不可变输入证据，合同超集不等于模型启用全部字段；实际
投影由各自dtypes及dataset.features声明。统一05镜像，日期、15epochs、batch2048、
seed42与单机资源保持。训练产物与配方仅保存在本地runs及独立云端run前缀。

## 显式JSON存储编码

Source: 用户2026-12-02确认encoding: json方案。

在顶层dtype: struct声明中新增可选encoding: json；未声明保持原生struct语义。
fields仍声明逻辑叶子类型和变长数组；嵌套结构由JSON对象自然递归表示，不新增嵌套
encoding、JSON数组根或自动猜测普通字符串格式的能力。

公共prepare在默认值前解析声明字段：JSON对象转Mapping，物理null或JSON文本null
转None，随后按原YAML填结构化默认值，再展平。reader为缺失旧日期字段提供的Mapping
默认值可直接通过，避免重复解析。空串、非法JSON、非对象根、重复key、NaN/Infinity
明确失败；非空对象缺失声明字段或类型错误沿用现有校验，不以默认值掩盖坏数据。
错误只显示声明字段名，不携带JSON原文。未声明encoding时字符串仍不能冒充struct。

编码项随dtypes写入prepared identity及冻结运行配置，旧native配置身份保持原样。
模型分域、transformation、embedding、LHUC、SparseTensorValue、batch缓存无需修改。
当前v1推理导出对struct仍明确拒绝。验证覆盖行式/列式、缺失旧日期默认值、解析次数、
默认值顺序、非法输入、native/JSON数值一致及Manifest到训练/恢复链路。

配置示例（字段集合按模型实际输入声明；backfill仅去掉encoding这一行）：

```yaml
dtypes:
  u_deeplink_profile_1:
    dtype: struct
    encoding: json
    fields:
      source_id: str
      age_gender_weights:
        dtype: float32
        shape: [null]
      known_installs: int64
      unknown_installs: int64
feature_default_values:
  u_deeplink_profile_1:
    source_id: ''
    age_gender_weights: []
    known_installs: 0
    unknown_installs: 0
```

feature_default_values仍是结构化对象，不需要把默认值转成JSON字符串；模型输入继续
通过from: u_deeplink_profile_1引用域。该例不自动启用任何profile特征或修改已有实验。

## 05 主干方案适配FYP JSON（2026-12-02，配置review）

Source: 用户指定05 struct域主干版，要求FYP缺少weights时在transformation计算，先review。

本地配方位于runs/fyp-profile-main-review-20261202（实验配置不提交）。原始输入改为
JSON struct的age_gender_labels、age_gender_buckets、known_installs、unknown_installs；
counts/known生成概率，55-64和65+标签映射55+，按标签归并为原12维，避免依赖JSON内
不存在的source_id及数组位置。可信度、paid、主干结构与LHUC(context/country)保持05。

当前review表达式需要尚未暴露的reduce_sum；仅在验证进程临时绑定TensorFlow算子，
此次不修改运行时代码。冻结FYP JSON Manifest尚未指定，原日期只是保留基线；
正式执行前需核验真实非空标签/桶计数及日期合同，不把新v10原生struct当成JSON。

## FYP JSON方案执行（2026-12-02，已授权）

Source: 用户明确批准上述配置并授权实现、构建和一次训练。
公共expr_funcs注册TensorFlow dense reduce_sum，支持axis及keepdims；不套用只对
SparseTensor.values运算的包装器，稀疏输入先to_dense再归约。schema说明该表达式语义。
本轮生产配置从已review YAML只替换冻结FYP Manifest，标签归并公式不变。
冻结29个唯一v9 JSON Manifest与逐日合同，以source_manifests记录原文及摘要；
训练6,494,265行、验证325,276行，原配置资源与日期保持。云端逐分片SHA256由reader核验。

## FYP profile 2优先（2026-12-02，配置已实现）

Source: 用户要求对齐线上profile_2非空优先、否则profile_1的规则。
本地新配方runs/fyp-profile-fallback-20261202/config.yaml同时声明两个JSON struct。
profile_2默认known_installs=-1，其余默认值沿用；合法非空画像known_installs>=0。
在原profile_1域定义逐行use_profile2条件，分别对to_dense后的labels/counts和标量
known/unknown使用同一个where选择，随后执行原权重、标签归并及可信度表达式。
非空且known=0仍优先profile_2；null和JSON null回退；坏JSON/缺字段对象继续报错。
内部选择条件不加入模型输入，不新增运行时算子，也不改已提交任务的配置。

## 07/08主干对照配置

Source: 用户2026-12-02授权两项去掉新增LHUC条件的对照。
两份配置的唯一模型差异是lhuc_inputs；恢复该字段后与各自原提交完整配置严格相等。
冻结input目录逐字节复用原07/08，Manifest URI保持；只为新任务生成独立recipe/output
前缀及配置摘要。复用原digest 68ef38d78d53d11858ac765fe418fe9a74fd1edd1c5ccaac3e04172bcf54029f，
不改训练代码，不新建Docker。独立版DNN新增4+4+2+16维，联合版4+2+16维；18个LHUC
kernel的条件输入宽度均为36。实验配方仅在runs/profile-embedding-main-only-20261202。

## FYP profile2 优先独立提交（2026-12-03）

Source: 用户在 run 13 基础上授权一次 profile 选择变更训练。
配方保存于 runs/fyp-profile-fallback-20261203；只新增 profile2 的 JSON struct 输入、
dtype、默认值以及统一字段选择表达式，去除这些改动后与 13 的冻结配置严格相等。
原 13 的 Manifest、分片、镜像和源码摘要复用；DNN 输入仍为联合概率12维、可信度2维、
paid drama16维，LHUC 仍为 context/country。新输出使用独立前缀、create-only 发布。

## FYP 选择后按比例加权（2026-12-05）

已确认的 JSON struct 域及画像选择逻辑继续复用。选择后的定宽标签与概率通过通用 transformation 算子 `to_sparse(value, mask)` 转为匹配的 rank-2 SparseTensor；两者使用相同 `labels != ""` 掩码，合法零权重保留，空画像为空行。算子校验 rank、boolean mask 和动态 shape。联合方案标签合并为 12 桶后做 4 维 weighted_sum；独立方案先按原始年龄标签/性别聚合联合概率，通过公共 stack 组成边际权重，按标签是否存在生成配对稀疏输入，再分别 weighted_sum。原始 55–64/65+ 标签映射到共享 55+ embedding，与原 07 的 lookup 次数及正则语义一致；不能直接对每个联合桶重复 lookup 年龄/性别，否则重复出现正则会改变。不在 prepare 中加入画像专用算法。

## 2026-12-06 Run 20 发布方案

Source: 用户授权 Run 20 SageMaker 发布与 FYP 日更。

当前 FYP 为 model-management/v1，共享 worker/训练运行时；模型级运行时 v2 尚未启用。先通过主线 PR 和 DKD 发布支持 `to_sparse`/`stack` 的兼容 worker 与控制器运行时 pin，保留原注册模型配置、Endpoint 和已冻结请求；随后按 plan/apply 登记新模型。首发复用成功 Run，不重新训练；独立 Endpoint 验收后启用日更，first_cutoff 为 2026-12-04。

使用 padded-struct/v1，profile1/profile2 的 labels 和 buckets 宽度均 14，保留显式长度和零值；概率、桶归并与 fallback 在图内。合成探针覆盖两份缺失、profile1 回退、profile2 覆盖、零计数非空画像及 Meta 14 桶；导出与原 checkpoint 输出一致。
