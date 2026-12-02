# Spec 043：YAML 草案验证

Source: 2026-12-01 本地实际执行。下节保留初始 YAML review 记录；后续运行时验收见文末。

## 初始 YAML review（历史记录）

```sh
.venv/bin/python runs/deeplink-profile-comparison-20261201/build_draft.py
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/deeplink-profile-comparison-20261201/verify_draft.py
```

结果：`draft_checks_passed`。

- 完整 YAML 和 review 增量均解析成功；基线及配置文件 SHA256 核验通过。
- 删除新增 profile/paid drama 字段、默认值、dtype、paid drama embedding 映射、
  16 条 transformation 和三个输入组后，与冻结
  backfill 配置完全相等；15 epoch、batch2048、seed42、日期、模型、loss 与 LHUC 条件保持。
- 现有模型参数校验通过；该校验不覆盖 struct 输入、算子可用性或 Dataset 合同。
- 4 个合成情况：META14、TIKTOK12、SNAPCHAT12、null。
- 额外检查此前用户查看的 3 个真实字段样例，直接读取 `/private/tmp/` 的已有文件；
  不将真实样本写入测试源码或版本控制。
- 批大小 `[7, 2, 2, 1]` 覆盖混合渠道、全空批、全部 12 维、单个 META 样本。
- 以按标签名称归并的 NumPy 结果为 oracle，逐项与真实 `transform_features` 表达式及
  `scalar_features` 拼接结果比较，rtol=1e-6、atol=1e-7；全部通过。
- 输出始终为 `[batch, 12] + [batch, 2]`，无 NaN；非空前 12 项和为 1，空画像全零。
- 补充 paid drama 后重新运行上述生成和验证命令，仍为 `draft_checks_passed`。
  使用真实 `embedded_features` 路径验证新组输出 `[batch, 16]`，与候选剧目共享唯一的
  `local_embeddings/drama/weights` 变量，相同 ID 得到完全相同向量。
  合成数据覆盖超过 2^53 的两个不同 int64 ID、默认 ID 0、OOV，以及付费归因剧目输入
  到共享表的梯度连接；按手动赋值的表行索引逐项核验通过。

校验脚本在自身进程中临时绑定 3 个 TensorFlow 算子，结束后移除；没有修改生产
`comm` 文件。因此这证明草案算术成立，不证明当前训练入口可运行该 YAML。
初次校验暴露 to_dense 原型的 int32/int64 比较不匹配，修正原型后上述命令通过。

证据：`runs/deeplink-profile-comparison-20261201/verification.json`。
仍待实施：嵌套 dtype schema/张量传递、算子注册、版本化输入合同及端到端验证。
没有发起云训练、上传输入或改动线上配置。

文档检查：`git diff --check` 通过；使用 Python 检查 `AGENTS.md` 与本 Spec 中全部
Markdown 本地链接，144 个目标均存在。

## 公共 struct / sparse 输入本地验收（2026-12-01）

Source: 用户确认技术方案后，本地实现并实际执行以下命令。没有启动云训练、上传数据/模型或部署。

实现范围：schema 与公共输入类型计划；原始结构默认值后展开；平面点路径表达式；
prepared Arrow 类型固定；行式/列式 sparse 编码；缓存重排/拼接和内存计数；预取与
placeholder/feed；to_dense 固定宽度、log1p、divide_no_nan。原历史 dense padding 保持。

```sh
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests \
  -q -p no:cacheprovider --disable-warnings
```

完整 TF 回归：265 passed，251 warnings，252.38s。日志 `/tmp/spec042-tf-pytest.log`。
随后审查发现旧 scalar item_filter 必须保持原先 TF constant 类型推断，而不能提前使用
batch dtype cast；保留旧路径并新增 float64 边界回归。最终代码的定向复验命令：

```sh
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python -m pytest \
  recommend_tf/train/tests/test_struct_input.py \
  recommend_tf/train/tests/test_migration.py \
  recommend_tf/train/tests/test_input_pipeline.py \
  -q -p no:cacheprovider --disable-warnings
```

最终定向结果：56 passed，144 warnings，80.08s，日志 `/tmp/spec042-final-targeted.log`。
其中新的 struct/sparse 文件包含 15 个测试情况。新增用例验证：

- 混合 14/12/0 长度、全空首 batch、单行、反序、重复选行、跨 prepared shard；
  行式、列式、关闭缓存、缓存不足、缓存启用及预取的结果一致。
- 原始默认对象不被修改，各行默认 struct 独立；额外源子字段不写入 prepared；
  全空 shard 的 weights 保留 list<float32> 类型。
- 显式零概率保留原位置，超过 2^53 的 int64 ID 保持精确。
- 缺字段/null 叶子/错误类型/整数溢出/NaN/嵌套数组在过滤前失败，不产生 complete.json。
- sparse 超宽失败、相同 nnz 但坐标不同的二元运算失败。
- 合成版本化 Manifest → 两轮 CPU LHUC 训练 → 验证/测试 → 从 epoch 1 恢复，
  epoch 2 checkpoint 所有变量与连续训练逐项相等；test-only paid ID 不进入训练词表。
- 结构化输入不能导出到未扩展的线上 inference v1 合同；明确失败且不产生发布包。

真实实验 YAML 校验已改用生产 prepare / 编码 / 算子 / feed，没有临时算子替换：

```sh
.venv/bin/python runs/deeplink-profile-comparison-20261201/build_draft.py
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/deeplink-profile-comparison-20261201/verify_draft.py
```

结果 `runtime_recipe_checks_passed`：批大小 [7,2,2,1] 的 12+2 维结果与标签 oracle 一致；
paid drama 16 维共享表、默认 ID、OOV、大整数和梯度路径校验通过。基线还原完全一致。
3 个已有字段示例仅从本地临时文件读取，没有写入版本控制；证据位于 ignored runs。
真实 backfill Manifest / 新特征合同尚未发布；上述验收不代表已使用真实全量数据训练。

其他回归：

```sh
UV_CACHE_DIR=/tmp/spec042-uv make lockcheck format lint typecheck test inference-check
python3 idea-mapped-daily/build/package_source.py --pin
UV_CACHE_DIR=/tmp/spec042-uv make format lint inference-check
git diff --check
```

- 锁、格式、lint、类型检查通过；`recommend` 测试 329 passed、3 skipped（188.83s）。
- 首次 inference-check 发现源码包摘要与本地 task-definition 不一致。按仓库现有
  package_source.py --pin 同步本地摘要后，29 tests 全部通过（0.422s）。
  SHA 为 `281036476a5dc8a5f6834adec354a120d75c5d6103c946eb246a7da6563745ab`。
  只生成 ignored 本地包并更新摘要；没有上传 S3、注册任务或修改线上调度。
- `make tf-check` 的锁检查通过，但 uv 同步尝试下载 TensorFlow wheel 时因 DNS 不可用失败；
  上面的完整 TF 测试直接使用现有 recommend_tf/.venv 执行同一套 pytest。没有宣称
  依赖同步成功，也未引入新依赖。
- 文档本地链接检查 164 个目标存在；`git diff --check` 通过。

真实数据渠道/标签顺序/概率和等业务合同验收、另外两种 embedding 表示、结构化推理
消费合同与云训练均不在本次完成声明内。

## 单次云训练构建与输入验收（2026-12-01）

Source: 用户随后授权“用这次的配置 打新的docker 提交一次训练任务”。本节更新前述本地
阶段的范围，运行证据位于 ignored `runs/deeplink-profile-comparison-20261201/cloud/`。

```sh
env PYTHONPATH=. recommend_tf/.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/prepare_run.py
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/cloud.py build
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/cloud.py build-status
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/validate_data.py
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/validate_runtime.py
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/cloud.py submit
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud/cloud.py job-status
```

- 原始基线为 `doku-exp-lhuc-backfill-20261130-93651fc743f1`。新配置新增 profile 的 12+2
  维数值和 paid drama 共享 16 维 embedding；冻结合同使用新的 Manifest 地址。
  原 1,680 个分片、15 epochs、batch 2048、seed 42、UTC 11/1–28 训练和 11/29 验证保持。
- 重新读取全部 S3 对象的 SHA256 校验值，与冻结 Manifest 逐一一致；读取全部 Parquet
  footer，profile struct、paid int64 和行数均符合新合同。总计 6,819,541 条过滤前样本，
  其中训练 6,494,265、验证 325,276。
- 全部 5,169 条源画像的渠道、年龄/性别标签顺序、桶计数与归并守恒验证通过：
  META 4,250、TIKTOK 460、SNAPCHAT 459。
- 一个 SHA256 验证过的真实分片 4,096 条，经完整配置 reader/prepare/filter 后 3,919 条；
  生产 sparse 编码、placeholder/feed、transformation 输出 `[3919,14]`，逐项与 oracle
  比较通过，paid ID 保持 int64。真实数据只存于临时目录，证据只记录计数和摘要。
- CodeBuild `doku-train:d997f246-94a9-456c-af2d-88a60ea24212` 成功。
  Linux/x86_64、TensorFlow 2.11.1、PyArrow 17.0.0；镜像内执行上述本地定向回归的
  相同三个测试文件，结果 `56 passed, 44 warnings in 132.41s`。
  测试依赖仅装入验证 stage；发布的 training stage 沿用基线依赖锁。
- ECR 镜像：`doku-train/doku-reco-train@sha256:0f2798ecfeca89713f6bd77897fdf4fe35b75d36e5613b5cca3e706ef87de38f`。
  训练入口源码 SHA256 `0bd34214393b8ab57be90edbfa0cdae5496d27196fb3af5d314f5d814969e2ab`；
  配置 SHA256 `2764ee4f440afc591abe487718d7c6e7734d8590c01319fcff9aa99e589c47c9`。
  源码包含本地已验证改动，以构建上下文逐文件摘要冻结，不能仅用 Git HEAD 代替。
- 配置、29 日标准合同/Manifest 和合并输入以 create-only 写入独立实验前缀，回读验证摘要；
  沿用原分片字节和原模型资源配置。合同明确记录 `retrospective_frozen_profile_experiment`。
  每 epoch 继续生成关闭后的 TensorBoard event 文件并随训练产物同步到本次 live 前缀。

任务 `doku-exp-lhuc-profile-paid-20261201-d24be5836e47` 于北京时间 23:27:02 创建，
DescribeTrainingJob 确认 `InProgress / Training`，资源 `ml.m5.4xlarge × 1`、100 GB；
23:27:59 完成镜像下载，CloudWatch 首条应用日志为 `prepare_split: train`。
[查看任务](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-lhuc-profile-paid-20261201-d24be5836e47)。
证据：`submission.json`、`request.json`、`job-status.json`、`job-logs.json`、`input-publication.json`。
当前实际阶段为训练数据准备，尚无 epoch 完成证据，不代表训练完成。
最终 `git diff --check` 通过；AGENTS 与 Spec 043 中 145 个本地文档链接均存在。

## 追加三个 LHUC 条件输入（2026-12-01）

Source: 用户明确要求基于刚才提交的任务，将 profile 联合概率、可信度和 paid drama
三个组加入 LHUC，并再提交一次训练。

```sh
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 recommend_tf/.venv/bin/python \
  runs/deeplink-profile-comparison-20261201/cloud-lhuc/prepare_variant.py
env PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud-lhuc/verify_variant.py
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud-lhuc/submit_variant.py submit
.venv/bin/python runs/deeplink-profile-comparison-20261201/cloud-lhuc/submit_variant.py status
```

- 基线 `doku-exp-lhuc-profile-paid-20261201-d24be5836e47`；配置结构比较确认唯一变化
  `model.lhuc_inputs`，从 `[context, country]` 追加
  `[deeplink_profile_joint, deeplink_profile_confidence, paid_drama]`。
  三项主干输入及原 LHUC 开关保持，日期、15 epochs、batch 2048、seed 42 保持。
- 本地完整模型图使用真实分片准备后的 128 行做单步验证；基线与变体的训练 loss、
  评估预测均为有限值，门控参数发生更新，评估图复用变量。
  18 个 LHUC kernel 的条件输入宽度均由 36 增为 66，输出宽度保持；新增恰为 12+2+16 维。
- 复用上一任务已验证的镜像 `sha256:0f2798ecfeca89713f6bd77897fdf4fe35b75d36e5613b5cca3e706ef87de38f`。
  新配置 SHA256 `3405a69e23085b34a9288dcfb171cdfe40ee04596e86464dd42acb9693ad56ab`；
  Manifest URI 和全部冻结输入字节不变。仅独立配置 channel 与产物位置改变。
- 实验配置、完整 YAML、参数差异和本地验证证据位于 ignored
  `runs/deeplink-profile-comparison-20261201/cloud-lhuc/`；真实样本及临时词表不写入仓库。
- 提交前通过 DescribeTrainingJob 与 S3 原始字节核验上一任务的实际配置、镜像、环境、
  资源和输入；独立 recipe 的 5 个对象 create-only 发布并回读一致。
  [新任务](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-lhuc-profile-paid-gates-20261201-8d9a664cf911)
  于北京时间 23:33:34 创建，23:34:29 进入 `InProgress / Training`；CloudWatch 确认
  `prepare_split: train`，当前在准备训练数据，尚无 epoch 完成证据。
- 最终 `git diff --check` 通过；AGENTS 与本 Spec 的 145 个本地文档链接检查通过。

## 年龄/性别独立加权 embedding 配置 review

Source: 用户仅要求此方案配置。本轮生成完整 YAML 和 review 增量，无运行时代码改动。
使用 `.venv/bin/python` 直接解析两份 YAML，并比较基线：日期、训练参数、网络任务和
优化器保持；仅新增 profile/paid 原始字段、transformation、embedding 声明及主干输入组。
新增 labels/weights 均为已支持的变长输入 dtype；运行时新增 `replace_values` 和
`pooling: weighted_sum` 尚未实施，不把 YAML 解析成功视为训练验收通过。
生成摘要和待实现项保存在 ignored `02_age_gender_weighted_embeddings.record.json`。

用户纠正基线后已从原始 backfill 冻结配置重建：基线 SHA256 为
`86e268eafc482715b1334bb0fe84bd1c2e1904e755ea2733aa43468e96a3271f`；
剥离声明的新增字段、三条 transformation、四个主干组及 embedding 声明后，
配置与原始基线逐项完全相等。LHUC 保持 `[context, country]`，Manifest URI 亦保持原始基线。
两份 YAML 解析和输入 dtype 检查通过；`git diff --check` 通过。未修改运行时代码或云任务。


## 2026-12-02 struct 域迁移与两项重跑（已提交并启动，训练未完成）

Source: 用户确认完整域设计并授权用新代码改写两项旧任务配置、构建镜像与重新提交。

本地实现通过 `comm/input_domains.py` 将声明的平面 Tensor 引用组织为域，不修改原始
placeholder/feed 字典；两个组转为 from: u_deeplink_profile_1，16 条画像 transformation
转到该域，原始字段引用改短名。公式、顺序、默认值、dtypes、数据、日期、15 epochs、
batch size 2048、seed 42 和各自 LHUC 设置保持。

已运行：

- `PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_struct_input.py recommend_tf/train/tests/test_migration.py recommend_tf/train/tests/test_input_pipeline.py -q --disable-warnings --maxfail=2`：56 passed。
- `PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_input_domains.py -q --disable-warnings --maxfail=1`：3 passed。
- Linux/amd64 CodeBuild `doku-train:8cfde9b4-47e5-4c71-b3df-5f11a326f264` 内运行上述四个文件：59 passed，127.71 秒。
- `/private/tmp/spec042_domain_runtime.py`：真实 4096 行分片，prepare 后 3919 行，14 维输出对独立 oracle allclose 通过；不保存真实样本到仓库。
- `/private/tmp/spec042_domain_gates.py`：两份完整配置均通过 128 行单步训练与评估；18 个 LHUC gate 的输入分别保持 36/66 维，参数实际更新，EVAL 无新增变量。
- 首轮完整 TF 回归 268 passed / 1 failed：执行期间 import 排序修改了源码摘要，resume 正常拒绝不同源码身份。已用修改前仅 import 顺序不同的源码重算摘要，精确复现原 checkpoint identity；配置和词表相同。固定源码后同命令重跑完整回归：269 passed，233.13 秒。

冻结配置与构建记录：`runs/struct-domain-rerun-20261202/{main,gates}/`；原任务 recipe
及 input 冻结记录不回写。提交前对 AWS 原任务请求、远程原配置/合同与本地冻结字节核对。

最终完整回归命令：
`PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests -q -p no:cacheprovider --disable-warnings --maxfail=1`。
日志保存在 `runs/struct-domain-rerun-20261202/full-tf-tests.log`。

新镜像：`703844615824.dkr.ecr.us-east-2.amazonaws.com/doku-train/doku-reco-train@sha256:fbb793c10e8fad3a128f388b4171ce17ed3db1389673d45c81171bf38b1565e2`。
Linux x86_64 / TF 2.11.1 / pyarrow 17.0.0，训练源码（含测试）SHA256：
`b2258a9606a69dc068f9ce6f7e66f3bc66fb9e18b75fe98b235440d14620a769`。
已比对完整构建上下文与当前源文件字节一致；Ruff check、format check、git diff --check
通过，5 份相关文档的 21 个本地链接校验通过。

两项新任务均已核对 AWS 实际 Environment 与 AlgorithmSpecification 等于提交请求，
状态 InProgress / Training；容器日志均出现 `prepare_split`、`split: train`。这里的
Training 为 SageMaker 状态，当前处于训练数据准备阶段，不能解读为 epoch 已开始或训练完成。

| 原任务 | 新任务 |
| --- | --- |
| `doku-exp-lhuc-profile-paid-20261201-d24be5836e47` | [doku-exp-struct-main-20261202-c8009e08aeec](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-struct-main-20261202-c8009e08aeec) |
| `doku-exp-lhuc-profile-paid-gates-20261201-8d9a664cf911` | [doku-exp-struct-gates-20261202-2d104e6e94f3](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-struct-gates-20261202-2d104e6e94f3) |

每项的 config.yaml、recipe/config.json、request.json、submission.json、job-status.json、
job-logs.json 与输入发布摘要均保存在对应 main/gates 目录。

## 2026-12-02 年龄/性别新域写法 review 配置

Source: 用户要求仅 review YAML，且直接基于最初 backfill。

执行 `PYTHONPATH=. .venv/bin/python /private/tmp/spec042_age_gender_review.py`：通过。
该本地脚本重建并验证以下内容：完整 YAML 回读一致；删除明确新增项后与原始 backfill
冻结配置完全相等；当前 domain_plan 解析 7 个 struct 叶子、域内 transformation 及
输入/权重相对引用通过；LHUC 保持 `[context, country]`，15 epochs / batch 2048 / seed 42。

- 基线任务：`doku-exp-lhuc-backfill-20261130-93651fc743f1`。
- 基线配置 SHA256：`86e268eafc482715b1334bb0fe84bd1c2e1904e755ea2733aa43468e96a3271f`。
- 新 review 完整 YAML SHA256：`75db5c447e8916e78e9881582f624e03b078b98e6c409c238d0bca289f81c3a9`。
- 文件及机器可读记录位于 `runs/deeplink-profile-comparison-20261201/02_age_gender_weighted_embeddings{.yaml,.review.yaml,.record.json}`。

`runtime_verified: false`：配置解析与域引用检查不代表 weighted_sum/replace_values 可运行。
本轮未改运行时代码，未构建镜像，未提交训练。

### 年龄/性别 review 配置追加四组 LHUC

执行 `.venv/bin/python -` 内联 YAML/JSON 校验：通过。完整及增量 YAML 回读后，
与上版的唯一配置差异为 model.lhuc_inputs；四个新增组同时存在于 input_features、
dnn_inputs 和 lhuc_inputs，无重复。移除所有已声明新增项（含 LHUC 四组）后，
与最初 backfill 冻结配置完全相等。runtime_verified 仍为 false。

更新后完整 YAML SHA256：`f11b9c7887b8b046b3ed4f63daa06678eb2f28fea962a81937a5c7f289523f5e`。

## 独立 4+4 维 weighted_sum 实施（验证与提交进行中）

Source: 用户授权实现并提交一次独立训练；过程中将两张表改为各 4 维，联合方案仅 review。

- `PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_sparse_pooling.py -q --disable-warnings --maxfail=2`：18 passed，6.60 秒。覆盖同时替换、dense/sparse 保形、重复标签、OOV、零权重、全空词表/空行、梯度、配对错误、缓存重复选行、训练/评估/resume 精确一致。
- `/private/tmp/spec042_weighted_data.py`：1680/1680 S3 全对象 SHA256 匹配，所有 Parquet footer 的四个数组叶子类型/行数通过；5169 条源画像的 age/gender 边际计数与联合计数守恒；真实代表分片的概率等于 counts/known_installs。只保存汇总证据。
- `/private/tmp/spec042_weighted_runtime.py`：4096 原始行→3919 prepared 行；两张 4 维表的加权输出逐行对 NumPy oracle 通过；128 行完整模型训练/评估有限，两张表均更新；18 个 LHUC gate 条件宽度 62，EVAL 复用变量。
- 冻结执行配置相对 review 仅更新 Manifest URI；去除声明新增项后还原最初 backfill 配置完全相等，数据分片不变，15 epochs / batch 2048 / seed 42。
- `/private/tmp/spec042_joint_review.py`：联合 review YAML 与原始基线还原校验、5 个 struct 叶子域解析通过；联合表 8 维仅为 review 选择，未提交训练。

执行配方、合同、Manifest、构建上下文和验证汇总：`runs/age-gender-weighted-20261202/`。
联合 review 文件：`runs/deeplink-profile-comparison-20261201/03_age_gender_joint_embedding{.yaml,.review.yaml,.record.json}`。

完整回归命令：`PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests -q -p no:cacheprovider --disable-warnings --maxfail=2`，287 passed / 238.67 秒。日志位于新 run 目录 full-tf-tests.log。
所有本次修改的运行时和测试文件 Ruff check/format 通过；冻结镜像上下文与当前源文件逐字节相同。

原生 Linux 构建 `doku-train:63ceaf50-0f0f-44c4-ac5f-a46a3a092387` 成功：
pytest 覆盖 test_sparse_pooling、test_input_domains、test_lhuc、test_struct_input、
test_migration、test_input_pipeline 六文件，98 passed / 137.33 秒。
镜像 digest：`sha256:68ef38d78d53d11858ac765fe418fe9a74fd1edd1c5ccaac3e04172bcf54029f`；
训练源码（含测试）SHA256：`2f36ef50598019b6cd15361cf599a296c53b6fd53cf624186739337d64d916eb`。
AWS 最初 backfill 的请求、远程冻结配置及分片与本地基线比对通过；仅新增明确声明的特征、
LHUC 条件及版本化合同 URI，不改训练参数与输入数据对象。

02 配方已更新为实施验证后的执行 Manifest URI，原 review YAML 字节保存在新 run 目录
review-config.yaml。03 联合配方仍是单独 review，未提交训练。

### 独立 4+4 维训练提交及启动

[任务 doku-exp-age-gender4-lhuc-20261202-56378fc3e0a2](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-age-gender4-lhuc-20261202-56378fc3e0a2)
已提交，实际镜像与固定 digest 一致，SageMaker 状态 InProgress / Training。
容器日志出现 prepare_split(train)，正在准备训练数据；没有宣称 epoch 已完成或训练结束。
submission.json、request.json、job-status.json、job-logs.json、verification.json 记录在
`runs/age-gender-weighted-20261202/`；仅提交这一项独立方案，联合方案未提交。

### 联合 review：4 维及最初 backfill 基线复核

执行 `.venv/bin/python -` 内联校验通过：两份联合 YAML 的唯一配置变化是
model.embed_dim.deeplink_age_gender 从 8 改为 4；移除声明新增项（含 LHUC 增量）后，
完整配置与最初 backfill 冻结 JSON 完全相同，基线文件 SHA256 亦与既有记录一致。
新完整 YAML SHA256：`76adcd51379de8c847d0205c788a6c10f07bcc55c8a297882f1eb2b088d284a9`。未提交联合训练。

## 联合 4 维提交前验证

Source: 用户在确认最初 backfill 基线及 4 维后明确授权提交训练。

- `PYTHONPATH=. .venv/bin/python /private/tmp/spec042_joint_prepare.py`：通过。当前源码、schema、依赖等与独立方案已验证镜像上下文逐字节一致；复用 digest `sha256:68ef38d78d53d11858ac765fe418fe9a74fd1edd1c5ccaac3e04172bcf54029f`，没有重新构建或修改运行时代码。
- `PYTHONPATH=. .venv/bin/python /private/tmp/spec042_joint_validate.py`：通过。移除声明新增项及还原 Manifest URI 后与最初 backfill 配置完全一致；1680 个分片列表和 schema 指纹与此前全量校验记录相同，复用原 S3 SHA256 证据；重新核对全部 5169 条源画像的联合标签布局与非负计数守恒（源表允许 known_installs 为零）。
- `PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 recommend_tf/.venv/bin/python /private/tmp/spec042_joint_runtime.py`：通过。真实 4096 行分片→3919 prepared 行；联合 4 维输出逐行匹配独立 NumPy oracle，合并保持性别；12 个合并后词表标签、128 行完整模型 TRAIN/EVAL 有限、联合表更新、18 个 LHUC gate 输入宽度 58，EVAL 复用变量。
- `.venv/bin/python /private/tmp/spec042_joint_parent_check.py`：通过。AWS 原始 backfill 请求、远程冻结配置和分片与本地基线一致，资源及角色设置保持。

冻结执行配方、合同及验证记录：`runs/joint-embedding4-20261202/`。原 review YAML
完整字节另存 review-config.yaml；当前实施配置为 recipe/config.json 和 config.yaml。

### 联合 4 维提交结果

[任务 doku-exp-joint4-lhuc-20261202-ddba48c080b6](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-joint4-lhuc-20261202-ddba48c080b6)
已提交并启动；AWS 实际 Environment、AlgorithmSpecification 与请求一致。
状态 InProgress / Training，日志出现 prepare_split(train)：当前准备训练数据，训练未完成。
复用已验证镜像，无训练代码改动；任务、配置、输入发布及启动证据位于新 run 目录。
03 配方已更新为执行 Manifest URI，原 review 字节保存在 review-config.yaml。

## 2026-12-02 paid-only NN / LHUC 实验

Source: 用户要求原始 `02_backfill` 基线，仅加入 paid_drama_id 到 NN 和 LHUC，授权一次训练。

本地证据目录 `runs/paid-only-lhuc-20261202/`（实验产物不随源码提交）。

- `PYTHONPATH=. .venv/bin/python /private/tmp/prepare_paid_only.py`：通过。新增 paid 字段、
  默认值、embedding 映射、NN/LHUC 输入外，恢复 Manifest URI 后配置严格等于原始基线。
  原始 1,680 分区逐项相等，训练 6,494,265 行、验证 325,276 行（过滤前）。
- `PYTHONPATH=/private/tmp/paid-only-baseline-source recommend_tf/.venv/bin/python
  /private/tmp/paid_only_runtime.py`：通过。使用已发布 LHUC 的模型/schema patch 及本地
  release checkout 运行时；真实 4,096 行准备后 3,919 行，128 行 train/eval loss、预测有限。
  paid embedding 为16维，18个 LHUC kernel 的条件宽度均为52，eval复用变量，无deeplink profile。
  本地 runtime 并非云镜像整体逐字节复现；云端复用原始 backfill 镜像与源码/锁文件摘要。
- 冻结 YAML、JSON、请求及上述验证结果保存于证据目录；本次未修改训练代码。

云端提交：`.venv/bin/python /private/tmp/paid_only_cloud.py submit` 成功创建
`doku-exp-paid-only-lhuc-20261202-8c669ce9f143`（2026-12-02 13:05，上海时间）。
原始远端配置、分区、镜像、源码/锁文件摘要及资源配置核验通过；所有新合同与配方采用
create-only 写入并回读核对。`status` 返回 `InProgress / Starting`，尚未产生训练 epoch。
`git diff --check` 通过。


## 2026-12-02 六项实验完成及远端提交准备

Source: 用户要求同步六项实验到原 TensorBoard、比较结果，并将本次 struct 等代码推送远端。

六项实验均 Completed、15 epochs。S3 COMMITTED 摘要、原生 TensorBoard 与 epoch JSON
校验通过；localhost:6014 每项56条曲线、840个点与产物一致。两组重跑对比：03/05、04/06
全部15个epoch的训练loss、验证loss和验证指标完全一致。此证据验证struct域改写数值保持；
不把冻结回溯画像实验视作线上曝光时可用性证明。
本地证据：`runs/deeplink-profile-comparison-20261201/tensorboard-review-20261202/`
下 `tensorboard-verification.json`、`comparison-selected-epochs.json`，不随源码提交。

远端分支以 `4ac5d74` 为基线，保留已合入的LHUC、发布与监控实现，仅迁移本次输入能力。
原本地Spec042重编号为043，避免与远端模型管理/监控文档混淆；本地实验路径保持历史名称。
配置、数据、模型权重、运行缓存和无关Idea部署修改不进入提交。


本轮远端基线检查：

```sh
UV_CACHE_DIR=/private/tmp/spec042-uv UV_OFFLINE=true UV_NO_SYNC=true make check
python3 idea-mapped-daily/build/package_source.py --pin
UV_CACHE_DIR=/private/tmp/spec042-uv UV_OFFLINE=true UV_NO_SYNC=true make inference-check
./build/build.sh
bash -n build/build.sh build/docker-build.sh
git diff --check
```

使用已有锁定虚拟环境（不重新安装依赖）。最初未设置UV_NO_SYNC时离线构建缺少hatchling
缓存，尚未进入检查；增加UV_NO_SYNC复用既有环境后，锁文件、457文件格式、lint和70文件
mypy通过；主训练栈329 passed、3 skipped（本地未配置Redis集成服务），TF325 passed。
make check最后的inference阶段仅源码清单摘要一致性测试失败；按已有脚本更新本地Idea
清单的ARTIFACT_SHA/ARTIFACT_KEY后单独重跑，37项全部通过。没有改训练代码，未重复
已通过的训练回归。构建脚本、shell语法和diff检查通过，176个文档链接均存在。

新源码包摘要：3e39f94156991f55a20a6fd6bdf5ceaa9545dd51843a0240ac7368c426f8a4fc。
只有仓库内清单摘要同步；不上传该源码包，不更新ECS/IAM/Endpoint，不执行生产部署。
日志保留在本地 `/private/tmp/struct-support-make-check.log` 和
`/private/tmp/struct-support-inference-check.log`，不提交生成物。


## 三项单组 DNN 消融验证

Source: 用户要求三个新增输入分别单独进入DNN，授权三个训练任务。

本地证据 `runs/dnn-input-ablation-20261202/{joint,confidence,paid}/`；仅实验配方，不改代码。
`PYTHONPATH=. .venv/bin/python runs/dnn-input-ablation-20261202/prepare.py` 通过，三份
配置删除唯一新增组及其原始字段/变换、还原Manifest URI后严格等于02_backfill。
全部1,680分区与基线一致，三份输入证据均逐字节复用05；原合同允许的其他字段不启用。

```sh
PYTHONPATH=runs/struct-domain-rerun-20261202/main/context TF_CPP_MIN_LOG_LEVEL=3 \
  recommend_tf/.venv/bin/python runs/dnn-input-ablation-20261202/validate_runtime.py
```

三项通过。验证源码摘要与复用镜像的DOKU_SOURCE_SHA256严格一致；真实4,096行→3,919行，
联合概率/可信度全部行与NumPy oracle一致，分别新增12/2/16维DNN输入。三项均128行
完整train/eval有限，18个LHUC kernel条件宽度均为36，评估复用变量。


`.venv/bin/python runs/dnn-input-ablation-20261202/cloud.py submit` 成功提交三项：

| 单组新增DNN输入 | 训练任务 | 提交后状态 |
| --- | --- | --- |
| 联合概率12维 | doku-exp-dnn-only-joint-20261202-44e48c7d6bb5 | InProgress / Training |
| 可信度2维 | doku-exp-dnn-only-confidence-20261202-773526a8fde6 | InProgress / Starting |
| paid drama16维 | doku-exp-dnn-only-paid-20261202-01d95db3009a | InProgress / Starting |

原始远端02/05请求及配方、冻结输入、ECR digest均回读核验；发布使用create-only并逐文件
回读校验。`status`确认上述状态，尚无epoch完成记录。三项统一使用05镜像
`sha256:fbb793c10e8fad3a128f388b4171ce17ed3db1389673d45c81171bf38b1565e2`，
本次未构建Docker或修改训练代码。代码提交见PR #89，本段仅补充授权实验与验证记录。
