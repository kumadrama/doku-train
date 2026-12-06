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

## 2026-12-02 显式JSON输入兼容

Source: 用户确认FYP使用encoding: json，backfill继续原生struct。

实现位于独立工作树struct-json-encoding，基于合并PR #89后的main 7051158。
只修改公共schema、输入类型校验和prepare解码；模型、batch、SparseTensorValue不变。

```sh
PYTHONPATH=. TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_json_input.py \
  -q -p no:cacheprovider --disable-warnings
```

18 passed。行式/列式输入在默认值前解析，JSON对象两次及JSON null一次的调用计数通过；
后续打乱、重复行及缓存命中不再解析JSON。原生struct和JSON的prepared值、稀疏编码、
两轮逐任务训练/验证loss及验证指标完全相同；JSON从epoch 1恢复至epoch 2后，全部
checkpoint变量逐项相等。覆盖物理null、JSON null、reader提供的Mapping默认值、
缺字段、错误字段类型、空字符串、非法JSON、非对象根、重复key及NaN/Infinity。
非法输入在过滤之前失败，不产生complete标记，异常不携带JSON原文。

首次定向回归有3项断言失败，原因是测试直接比较含NumPy数组的ColumnRow；改为逐字段
array_equal后上述18项通过，生产实现没有因这些测试失败而改动。
Draft202012Validator.check_schema通过；2种合法配置和4种非法encoding配置边界通过。

只读检查2026-12-01 FYP v9（run_id d3f2ac4aa27c4a44a63730614b8df672），确认合同及
Parquet中的u_deeplink_profile_1/2都是string；Manifest content和projection摘要一致。
首8,192行两个profile都为物理null，不作为非空JSON字段结构的验证证据。使用Range读取，
未校验整个682,736,481字节分片的SHA256；未保存原始画像或训练样本。

按现有打包检查同步本地Idea源码摘要79217eed2975a27b8bb4f25c21c6ae3eaf7c3074e606d8371bcb3d5a5627a4e5。
仅修改本地清单，不上传源码包，不提交云训练，不发布或切换线上模型。

完整验证命令（使用已有锁定环境，临时.venv符号链接已移除）：

```sh
UV_CACHE_DIR=/private/tmp/spec042-uv UV_OFFLINE=true UV_NO_SYNC=true make check
```

退出码0：锁文件检查通过；458文件格式、ruff及70文件mypy通过；主训练栈329 passed、
3 skipped（本地无Redis服务），TF343 passed，推理37 passed。主栈耗时200.82秒，
TF耗时307.01秒，推理0.548秒；本地性能不作为生产SLA。完整日志位于
/private/tmp/struct-json-check.log。177个相对文档链接及git diff --check通过。

## 05适配FYP JSON配置review

2026-12-02运行本地build_review.py及validate_review.py（位于
runs/fyp-profile-main-review-20261202）均退出码0。基线SHA256为
9db287845b8d7306903e0b81e40c3b43c08085b41a54ad20ed8f1bbe5fc441a3；恢复输入Manifest、
profile dtype/默认值及对应transformation后严格等于05完整配置。
7类合成画像覆盖6/7桶、乱序、部分桶、null、全零、仅unknown；行/列式prepare及
[7,2,1,1] batch的12维概率和2维可信度与NumPy独立计算一致，YAML和模型参数校验通过。
测试进程临时绑定reduce_sum，运行时仍未实现该算子；未绑定真实FYP Manifest，
真实非空FYP数据未验收，未提交训练。该记录是配置数学验证，不是端到端训练通过声明。

## FYP JSON训练准备（2026-12-02）

Source: 用户授权实现reduce_sum、新Docker及一次FYP训练。
执行证据在本地runs/fyp-profile-train-20261202，不发布实验配方到源码仓库。

freeze.py冻结29个唯一v9 JSON Manifest（原文和逐日合同写入source_manifests），
content/projection及可用contract摘要验证通过。合并后训练6,494,265行、验证325,276行；
PublishedDataset读取冻结合同、字段声明与分区切分通过。只替换review配置的Manifest，
完整其他配置严格一致；资源、IAM角色、VPC和执行上限与05一致。

check_real_data.py下载11/28、11/29完整Parquet并验证SHA256，分别279,651和325,276行，
profile1非空分别94,542和91,405。全量非空画像标签/计数长度12或14，无weights/source_id，
标签合法且无重复、计数非负、sum(buckets)==known_installs；原始数据只存/private/tmp。
其余27个分片由云端reader在读取时逐一校验SHA256，不能将本地2分片核验称为全29核验。

```sh
PYTHONPATH=.worktrees/struct-json-encoding TF_CPP_MIN_LOG_LEVEL=3 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/fyp-profile-train-20261202/validate_runtime.py
PYTHONPATH=.worktrees/struct-json-encoding TF_CPP_MIN_LOG_LEVEL=3 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  recommend_tf/.venv/bin/python runs/fyp-profile-train-20261202/validate_model.py
```

均退出码0：7类合成+128条真实非空画像的14维输出，与NumPy独立计算allclose；
仅使用生产expr_funcs，无临时算子绑定。完整配置经真实reader→JSON prepare→sparse→
模型的3,660行准备，128行train/eval有限；DNN新增12/2/16维，18个LHUC kernel条件宽36。
新单测覆盖reduce_sum标签掩码、梯度、空维度及keepdims。生产代码只增加公共算子注册，
schema补充dense归约说明；既有JSON解析方案不变。

完整本地命令`UV_CACHE_DIR=/private/tmp/spec042-uv UV_OFFLINE=true UV_NO_SYNC=true make check`
退出码0：主栈329 passed/3 skipped（无本地Redis）、TF344 passed、推理37 passed；
458文件格式、lint、70文件mypy及锁文件通过。主栈187.80秒，TF295.14秒，推理0.546秒。
日志/private/tmp/fyp-profile-make-check.log；临时虚拟环境符号链接已清理。

CodeBuild构建doku-train:c75478d8-671e-4f6e-bf93-54d53c133619已启动；上下文摘要
 efd68a6b68484134ec99bc534270b3a0463d77bec252f4af424d5c37dc1f101e，配置摘要
 fe09a14131ad8576d33dae9418ccc31b266052ad131e2139a7f28ea3550b299b；
基于main 7051158及记录的本地源码变更，训练源码摘要
2d0e078e5f5d39de5d681b66aa2922789b4da24669dd56bfbbea8ea950cfc62d。

构建成功，Linux x86_64 / TensorFlow2.11.1 / PyArrow17.0.0；容器中JSON/struct/域/
加权pooling/迁移测试80 passed，85.13秒。无网络镜像provenance检查确认源码、锁文件及
配置摘要与plan一致。新镜像digest：
sha256:274e806e8d5a6eb2397cc5c088305bf45bfef652a0f7a6968a3ef0e2429a73a2。

`cloud.py submit`退出码0，create-only发布配方并回读逐文件SHA256，唯一任务：
[doku-exp-fyp-profile-main-20261202-288c161068ed](https://us-east-2.console.aws.amazon.com/sagemaker/home?region=us-east-2#/jobs/doku-exp-fyp-profile-main-20261202-288c161068ed)。
2026-12-02 19:01:12 Asia/Shanghai创建，API回读InProgress/Starting（尚未完成训练）。
单机ml.m5.4xlarge、100GB卷；只提交本次实验，未发布或切换线上模型。

## profile 2优先配置验证（2026-12-02）

build_config.py、validate.py及validate_model.py（本地runs/fyp-profile-fallback-20261202）
均退出码0。恢复新增profile_2输入、dtype、默认值及profile选择表达式后严格等于原提交配置。
6个合成场景与64对真实画像通过行/列式prepare和NumPy oracle核验；覆盖两份都有、
仅1、仅2、全缺失、profile2已知人数0但unknown非零，JSON null也正确回退。
11/28和11/29扫描均只有“两份都有”和“两份都缺失”；真实选择profile2分别94,542和
91,405行，其余默认。单边缺失分支由合成场景验证，不声称真实数据已覆盖这些分支。
完整配置使用冻结reader准备3,660行，128行train/eval通过，新增维度仍12/2/16，
18个LHUC kernel条件宽36。无新增运行时代码/算子；没有重建镜像、停止或重提任务。

## 07/08仅主干新增特征对照验证

本地prepare.py核对恢复lhuc_inputs后完整配置严格等于原07/08，input目录字节一致。
两项训练6,494,265行、验证325,276行，原日期11/1–28及11/29 UTC不变。

```sh
PYTHONPATH=runs/age-gender-weighted-20261202/context .venv/bin/python \
  runs/profile-embedding-main-only-20261202/prepare.py
PYTHONPATH=runs/age-gender-weighted-20261202/context TF_CPP_MIN_LOG_LEVEL=3 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python \
  runs/profile-embedding-main-only-20261202/validate_runtime.py
```

均退出码0。验证源码摘要2f36ef50598019b6cd15361cf599a296c53b6fd53cf624186739337d64d916eb，
与原镜像环境一致。真实4096行分片SHA256通过，准备后3919行；两项128行train/eval有限，
评估复用变量，profile embedding表均实际更新。独立版4/4/2/16维、联合版4/2/16维，
18个LHUC kernel条件宽36。没有训练实现改动，本次未重复全仓测试或构建镜像。

`cloud.py submit`与`cloud.py status`退出码0。远端原07/08请求、recipe原文及ECR digest核验，
新配方create-only发布并回读SHA256；新请求的镜像、环境、资源、输入、输出、角色、VPC和
执行上限逐项回读一致。2026-12-02 20:45 Asia/Shanghai两项均InProgress/Starting：
- 07主干对照：doku-exp-age-gender4-dnn-20261202-ee4cb3c0f860。
- 08主干对照：doku-exp-joint4-dnn-20261202-df4b051744a6。
尚未完成训练，未停止原任务或发布线上模型。

## profile2 优先训练提交（2026-12-03）

Source: 用户授权在 13 基础上加入 profile2 优先、否则 profile1 并提交一个任务。
本地证据：runs/fyp-profile-fallback-20261203。使用原 13 冻结源码：

```sh
PYTHONPATH=runs/fyp-profile-train-20261202/context TF_CPP_MIN_LOG_LEVEL=3 recommend_tf/.venv/bin/python runs/fyp-profile-fallback-20261203/prepare.py
PYTHONPATH=runs/fyp-profile-train-20261202/context TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python runs/fyp-profile-fallback-20261203/validate.py
PYTHONPATH=runs/fyp-profile-train-20261202/context TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python runs/fyp-profile-fallback-20261203/validate_model.py
.venv/bin/python runs/fyp-profile-fallback-20261203/cloud.py submit
```

上述命令均退出 0。6 个合成选择分支及 64 对真实画像与 oracle 一致；包含两份都有、
仅1、仅2、均缺失、profile2 known=0、JSON null。11/28–29 全量选择统计通过。
真实验证日原分片 SHA256 校验通过，prepare probe 3660 行，128 行全模型 train/eval
loss/prediction 有限；输入维数12/2/16，18个LHUC gate条件输入宽36。

远端 13 请求和 recipe 字节、ECR digest 核验通过；新 recipe create-only 发布后回读一致。
新训练 doku-exp-fyp-profile2-main-20261203-4105b335bd8e 于 2026-12-03 14:07:01
Asia/Shanghai 创建，API 状态 InProgress/Starting，尚未完成训练。远端配置摘要、镜像、
资源、角色、VPC、输入输出及执行上限与提交请求逐项一致。复用镜像 digest
274e806e8d5a6eb2397cc5c088305bf45bfef652a0f7a6968a3ef0e2429a73a2。
本次没有训练代码改动或 Docker 重建；未更改原任务或发布线上模型。

## 2026-12-05 FYP 五组实验（已提交，训练未完成）

新增显式掩码稀疏转换，验证空行、空 batch、合法零权重、重复标签加权、非法 rank/type/shape。实验与云端证据仅保留本地 runs/fyp-fourway-20261205（目录沿用初始四组名称，最终为五组）。不将真实样本写入仓库。

最终本地命令 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make check` exit 0：329 passed / 3 skipped（非性能基础测试），366 passed（TF），38 passed（推理）。原生 Linux x86_64 / TF 2.11.1 镜像验证 83 passed，另跑五份完整模型的 synthetic train/eval；联合/独立 embedding 与显式概率 oracle 一致，独立年龄 lookup 保持原始 6/7 桶、性别 2 桶。`git diff --check` 及 184 个本地文档链接通过。

冻结数据为 2026-11-04–12-02 训练（29 日）、12-03 验证，共 30 个分片 / 8,373,859 条投影样本；验证日 580,539 条。最后一日 24 小时成功标记 SHA256 核验通过，均为 daily 且包含 ai_snapshot；不使用 backfill/reco-first-day 流。真实 Parquet 未下载到开发机，云端 reader 按不可变 Manifest 校验。

五项训练已提交，统一 job 后缀 `1205-d127507413e3`：`doku-exp-fyp-01-profile1-scalar-`、`doku-exp-fyp-02-profile2-scalar-`、`doku-exp-fyp-03-paid-only-`、`doku-exp-fyp-04-joint4-`、`doku-exp-fyp-05-separate4-`。共同镜像 `doku-train/doku-reco-train@sha256:29b00cad552cb2fa9c1d2686b7beb71e5236221cb5aafe14206c48e1875a0d28`；源码摘要 `e1bf6116c3e25a7465c8d8540225b58a9b56b40991f0b0f9652f13b0b4eba445`；上下文摘要 `d127507413e3944c20f6753e17a370c635689b30d3a38fac0705356ccc950b14`。原 13/16 注册配置仅改变实验窗口和 Manifest，生产 Endpoint、日更和路由未变更。

## 2026-12-06 Run 20 发布准备

Source: 成功训练 COMMITTED 清单与本地导出验收。Run `doku-exp-fyp-04-joint4-1205-d127507413e3`，118 个产物文件、240,978,577 字节全部通过 SHA256。原配置选中 epoch 4。

使用 PR #101 的同源代码执行 `python -m recommend_tf.train.export_model --run <sealed-run> --output <new-package> --outputs <outputs.json> --input-layout <input-layout.json> --include-discovery-serving-version` 通过。9 组合成画像覆盖缺失、profile1 回退、profile2 覆盖、非空零 known、12/14 桶、乱序；导出与原 checkpoint 五头最大差值均为 0。版本 `3199c28847d10fc1d999bed01dbb7a9300a7d015b06b0682fdb6bccde77fb4f4`。

本机审计目录 `runs/fyp-profile20-release-20261206/`（不入库）；运行时构建与生产验收仍在进行，尚未声明上线完成。

正式 worker main 构建 `doku-train_model-worker-fyp:8bd38b80-943d-4178-9c21-aff6b8fb7c3d` 成功，resolved source `7bc453b`；57 项 native tests 通过。镜像 digest `e7b73b8a8586ff06473f46c188903074679af66240fbbf76642444a307fb310a`；DKD plan `dj_4451a1d0-89e2-46e9-82a7-e1929686a608` 与 apply `dj_6b4e48cc-9813-49da-a7d5-af2bf922fb28` 成功，仅注册 worker revision 3，未启动服务。角色、资源和网络字段回读与旧 revision 一致。

控制器 ZIP 与线上相比仅 runtime-release 和对应 inventory 变化，S3 完整 ChecksumSHA256 与 VersionId 已验证。`python -m unittest discover -s recommend_tf/inference/tests -v`：38 passed。现有两模型的 `runtime_release.apply`/`validate_registry`/`binding_for` 核对通过，只有新请求训练镜像/source digest 改变，其余绑定逐字段相等；冻结请求保留旧 runtime。

## 2026-12-06 Run 20 SageMaker 与日更接入验收

Source: 用户授权；PR #101/#102、DKD 回执、SageMaker/ECS/AppConfig/EventBridge/CloudWatch 真实回读。北京时间 13:38 回读完成，不代表后续日更训练已经完成。

- 控制器 plan `dj_e6cd9bba-0479-4e60-acae-da6957ab6c29`、apply `dj_418a818e-1aba-462c-9dcf-b0ae336082e8` 成功；实际 CodeSha256 与固定制品相符。PR #102 全部 CI 通过后合入 main `12b7236`。
- 管理 API 注册计划 `12dbec4c1c4bdf0314ffa7d670349122afc3d7bb2ac5d303bedcd240ce553e0a` complete；bootstrap `profile20_epoch4` 请求冻结 worker revision 3，实际 ECS 镜像 digest 与正式构建一致。首发复用原 Run，无新训练。
- `inner_watch_lhuc_profile2_joint4_main` 的独立 Endpoint `doku-prod-fyp-inner-watch-lhuc-profile2-joint4-main-9cb235b2` 已 InService，EndpointConfig `mm-fyp-1273e8a8ab436c3f3c55acd11067c641a526d416b6bf9e1d`；release journal 与请求状态均为 deployed，worker exit 0。
- 云端版本 `3199c28847d10fc1d999bed01dbb7a9300a7d015b06b0682fdb6bccde77fb4f4` 对应 epoch 4。`invoke_acceptance.py` 真实请求 `5ecd8dc3-5eb2-4d3d-9ea6-46b8fb2a6cbf`：9 组合成输入、五头、版本回显、有限分数、原 checkpoint 输出容差校验全部通过；调用前后 EndpointConfig 一致。
- 日更计划 `e188d0f478abd90f8e9d249f1d57570596284b625c090872f64daccbb4e0648a` 仅修改 daily_enabled；数据面回读为 true。配置 revision `03c45f4098f689397fae9b7b3bada101fbaeadb886fd0cb021edf100df818ed1`，窗口 29+1，15 epochs、batch 2048、seed 42、原 loss 选模。`ready_for` 对 first_cutoff=2026-12-04 的 30 日输入及合同校验通过（11/05–12/03 train，12/04 validation）。
- `verify_live.py` 通过：FYP reconcile ENABLED，新 Endpoint 两项告警 OK；原 profile1/profile2-fallback 注册条目逐字段不变、两 Endpoint InService 且 EndpointConfig 未变。接入范围止于 SageMaker 与 FYP 日更。

本机审计目录 `runs/fyp-profile20-release-20261206/` 保留密封产物校验、runtime-compatibility、registration-readback、endpoint-acceptance 和 live-verification；生产配置和模型文件不入源码。
