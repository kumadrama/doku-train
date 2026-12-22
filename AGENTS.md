# doku-train 协作约束

本文件适用于仓库内全部目录，是本仓唯一的 Agent 协作规则入口。不要新增子目录 `AGENTS.md`。
本文件只维护**当前有效的全局硬约束**（体积保持在 20 KB 以内，避免被 Agent 客户端静默截断）；
新增或更新功能 Spec 时，统一在 [specs/README.md](specs/README.md) 中维护索引与状态记录，禁止把逐条 Spec 索引或阶段性实验状态堆积回本文件。

## 仓库目标与边界

`doku-train` 是 Doku 推荐精排模型的 CPU-first 训练仓库。训练框架与模型实现在同一仓库，但必须通过稳定接口解耦。
容量规划参考每天约 100 万条有效曝光、28 个自然日（不作为输入天数上限）；实际日期与阶段由配置声明，提供单机 CPU 上可复现的训练、评估、检查点、产物写出与已授权范围内的推理导出/发布能力。

借鉴 Finder 的结构时，只继承“公共训练能力与模型实现分层、配置驱动、统一入口、评估与导出分离”等边界；不得复制 TensorFlow GPU、CUDA、NCCL、MPI、参数服务器、WePS/PSStor、内部数据服务或平台进程管理代码。

| 本仓负责 | 本仓不负责 |
| --- | --- |
| CPU 训练运行时、模型定义、损失与优化 | 曝光日志采集、标签归因和训练样本生产 |
| 直接从 S3 读取精确 Manifest、Parquet 分片并校验特征合同 | 直读业务 PostgreSQL、Redis 或线上 RPC 拼训练数据 |
| 时间切分、训练、评估、Checkpoint 与训练产物 | GPU 训练和未经批准的多机训练 |
| 已授权范围内的 TF 推理产物导出、S3 发布、Endpoint 更新及树模型发布入口 | 在线 Ranker 业务服务、业务可见性判断与基础设施创建 |

相邻系统职责（跨仓协作只能通过版本化数据合同或制品合同完成，不得复制内部类型或直接 import）：

- 上游样本与特征：由离线数据流经 S3 不可变 Manifest 交付（本仓经版本化 adapter 消费，不 import 上游实现）；
- `doku-data-export`：数据湖导出编排（RDS 快照与 DynamoDB PITR 导出）；
- `doku-mono`：在线服务读写路径与 RPC 实现；`doku-lib` / `doku-kitex-gen`：共享 Go 库与生成的 Kitex 代码；
- `doku-iac`：Terraform、IAM、S3 桶、EventBridge 规则与环境装配；
- `doku-monitoring`：生产训练任务、制品发布与在线模型的监控告警及看板。

## 文档与 AI-native 工作流

```text
doku-train/
├── AGENTS.md                   # 当前有效的全局协作硬约束（唯一入口）
├── docs/
│   ├── source/                 # 原始设计输入；默认只读
│   └── architecture/           # 当前有效的系统级整理
└── specs/
    ├── README.md               # 全部 Spec 索引与历史规则演进记录
    └── <NNN-feature-name>/     # requirements.md / design.md / tasks.md / verification.md
```

- `docs/source/` 保存原始设计输入；除用户明确要求外不修改既有内容，不把 Agent 推断写回原始文档。
- `docs/architecture/` 保存系统级、跨 Spec 的稳定设计；当前行为与目标不一致时须分别标注“当前状态”和“目标状态”。
- 系统级结论应附 `Source:`；推导内容标记 `[INFERRED]`；缺少关键信息时标记 `[NEEDS CLARIFICATION: ...]` 并在实现前确认。
- 功能变更统一进入 `specs/<NNN-feature-name>/`，按 `requirements.md` → `design.md` → `tasks.md` → `verification.md` 推进；`verification.md` 必须给出可执行证据，不以“人工看起来正常”作为验收依据。
- 代码、配置或合同变化必须同步更新对应 architecture/Spec 及 [specs/README.md](specs/README.md)；禁止只改代码不改目标设计。

核心文档入口：

- 全部 Spec 索引与历史演进：[specs/README.md](specs/README.md)
- 原始资料登记：[docs/source/README.md](docs/source/README.md)
- 系统架构：[系统概览](docs/architecture/system-overview.md)、[组件划分](docs/architecture/components.md)、[数据模型](docs/architecture/data-model.md)、[接口合同](docs/architecture/interfaces.md)、[开发者 README 信息架构](docs/architecture/developer-readme-design.md)

## 代码结构与双训练栈分工

仓库包含两个独立训练栈，各自独立维护 `comm/` 与 `models/`，互不混用运行时语义：

1. **`recommend_tf/train`（当前线上精排主力栈）**：Python 3.10 / TensorFlow 2.11 CPU，沿用已授权 Finder 标签与优化器语义，覆盖精排日更训练、推理产物导出（`recommend_tf/inference`）、S3 发布与 SageMaker Endpoint 更新（见 Spec 024/027/028/038/041–044）。
   - 权威配置合同：`recommend_tf/train/comm/config.schema.json`、`recommend_tf/train/models/rerank/config.schema.yml`、`recommend_tf/train/models/rerank/model_params.py`、`recommend_tf/train/comm/datasvr/prepared.py`、`recommend_tf/train/comm/input_pipeline.py`。
2. **`recommend/train`（PyTorch / XGBoost 栈）**：PyTorch CPU（DNN/FM 共用 `models/rerank`）与 XGBoost CPU `hist`（`models/rerank_tree`），用于对应树模型与 Torch 基线。

```text
recommend/train/ (及 recommend_tf/train/ 对等分层)
├── comm/                       # 公共合同、数据读取(datasvr)、训练流水线与评估
├── models/                     # 模型专属实现（如 rerank / rerank_tree）
├── tests/                      # 单元、合同与 smoke 测试
└── run.py                      # 统一 composition root
```

### 配置驱动、实验规范与模型代码组织

- **先改 Schema 与主仓实现，再写配置**：新增训练功能、特征能力或序列策略（如序列内容属性、时间/位置编码、新的 `histories.*.duplicates` 策略）时，必须先在目标训练栈的配置 schema（如 `config.schema.json`、`config.schema.yml`）中声明配置项及允许值，再在主仓实现并补单元测试，最后生成训练/实验配置。仅不改变训练行为的纯基础封装可省略 schema 变更。
- **实验与线上同构，禁止旁路脚本与私有配置协议**：
  - 需要通过实验验证的选择（模型结构、特征组合、序列增强等）必须通过同一份主仓代码和标准配置切换进行对比。
  - 离线对比实验必须复用目标训练栈的统一入口与标准配置格式（以线上最新冻结配置或主仓 schema 为基线做增量修改）。**禁止**为单次实验另写独立的旁路 `run.py`、私有数据读取器或自造顶层配置协议。
  - “实验配置、结果报告、权重和运行产物仅保留本地、不随源码发布”只约束文件存放位置，不豁免配置格式与 schema 约束；测试使用独立合成 fixture。
- **配置分层归属（严禁发明顶层旁路区块）**：
  - 训练配置顶层键必须严格对齐目标训练栈合同（以 `recommend_tf/train` 为例：`model_name`、`dataset_config` / `data_sources`、`dtypes`、`histories`、`input_pipeline`、`item_filter`、`online_config`、`model`、`selection`、`export_tasks` 及基础训练超参）。
  - **输入 Manifest、原始列清单、默认值与日期切分** → `dataset_config` / `data_sources` + `dtypes`（只接受不可变 `manifest_uri`，禁止自造 `data.root` 等非标路径字段）。
  - **序列长度、截断与去重策略** → `histories.<group>`（策略值必须使用代码已实现的枚举，例如 `preserve`+`tail`、`sum_weights`+`top_weight`；禁止臆造未实现枚举）。
  - **特征分组、Embedding 映射与维度、派生表达式、序列 Pooling / 内容属性 / 时间位置编码、FM/LHUC/网络与任务头** → 全部归入 `model.*`（如 `model.input_features.<group>`、`model.embed_name`、`model.embed_dim`、`model.feature_transformations`）。**禁止**在顶层新增 `features:` 汇总块，**禁止**把可由模型自动推导的维度统计（如 `dnn_width`）或上游 SQL/特征生产参数（如取数窗口天数、行为位图构造规则）写入训练配置。
- **配置校验必须 Fail-Closed**：训练与实验配置在执行前必须通过主仓配置加载器与 schema 校验；未声明的顶层键、未知的 `model.input_features` 属性或未支持的 `histories` 策略必须直接报错，禁止静默忽略。
- **模块与依赖规则**：
  - 各训练栈的 `models/` 承载模型专属实现；新增模型类型时在其下创建独立目录，扩展已有模型时复用原目录；跨模型共用的训练能力放在同一训练栈的 `comm/`。
  - `comm` 不反向依赖具体模型；`comm/datasvr` 只是历史对应名，不得实现常驻数据服务。
  - `models` 实现统一 Model 接口，不读取环境变量、不访问存储、不启动训练任务；`comm/training_pipeline.py` 通过接口装配，不按模型名写条件分支。
  - `run.py` 与入口脚本只做参数解析与用例装配，不包含特征算法或模型层定义；模型专属配置放在模型命名空间，公共配置不反向依赖模型实现细节。
- **命名规则**：与 Finder 可直接对应的文件优先沿用 `config.schema.yml`、`model_params.py`、`data_utils.py`、`feature_utils.py`、`training_pipeline.py`、`checkpoint_agent.py`、`model_exporter.py`、`rerank_model.py`；Python 标识与配置键使用 `snake_case`，类型使用 `CamelCase`；不沿用 Finder 私有基础设施缩写（如 `tfsvr`、`weps`、`psstor`、`uin`），不复制未授权私有源码、配置、参数或内部地址。

## CPU-first 与可扩展性

- 默认执行设备必须是 CPU；首阶段单机单训练进程，可使用受控的数据读取 worker 和 CPU 线程池。
- 依赖清单不得引入 CUDA wheel、NCCL、GPU-only 算子或要求 NVIDIA runtime 的镜像。
- 线程数、worker 数、batch size 和内存上限必须显式配置，不得通过探测生产机器后静默改变训练语义。
- 训练数据必须分片、流式或批量读取，不得要求把 28 天全量样本一次性装入内存。
- 多机 CPU/GPU、Embedding 分片或增量训练必须单独立 Spec，经容量证据证明有必要后再建设。

## 数据、特征与标签约束

- **Manifest 唯一输入（Spec 007）**：训练只接受不可变 Dataset Manifest 指向的数据分片；`dataset` 只声明 `manifest_uri`（或 `data_sources` 中的 `manifest_uri` / `manifest_uris`），禁止发现 `latest` 后直接训练。版本与摘要从 Manifest 读取并校验，缺失关键版本时 fail closed；每次 Run 冻结 Manifest/合同原文及摘要，`resume` / `test` 使用原冻结记录，不重新解析日更指针。
- **时间切分**：按配置显式声明训练、验证和测试日期及执行阶段；按事件时间切分，不随机穿越自然日。无强制 refit、固定天数或隐式回测窗口；成熟性依据版本化上游证据，不臆造等待小时数。
- **特征与默认值**：特征处理由版本化 Feature Schema 驱动；训练时拟合的词表、归一化统计和 OOV 策略随训练产物写出，线上不得自行重建。缺失输入按 `feature_default_values` 填充，不自动生成缺失指示特征或额外 embedding。
- **上游职责边界**：上游统计与行为序列特征必须满足事件时间 point-in-time 合同；本仓负责验证、截断与编码，不从原始行为日志重新聚合。
- **标识与样本**：用户和内容标识仅作为合同批准的特征使用；日志不得打印原始敏感特征、完整样本或凭据。不把原始 `user_id` 作为模型输入，不做负采样，以标签有效性 mask 处理多目标缺失。
- **评估与选模**：移除训练指标质量门禁——不因某指标不可评估、AUC 下限或下降幅度阻断训练；指标不可计算时记录 `null`、原因和样本统计并继续保存已完成训练产物（数据/执行错误仍如实失败）。选模指标及权重由配置声明，无法完成选模时显式记录状态并保留可用 checkpoint，不静默更换指标。

## 可复现性、训练产物与发布边界

- 每次训练必须记录 `run_id`、源码 revision、配置摘要、随机种子、Dataset Manifest digest、Feature Schema / Label Definition 版本与依赖锁文件 digest；时间戳等运行元数据不得参与模型逻辑版本计算。
- 相同冻结输入、配置、源码与运行环境应产生相同数据切分与逻辑训练结果；产物路径必须 run-scoped 且 create-only，训练失败不得覆盖已有输出。
- **各栈产物与发布边界**：
  - `recommend_tf/train`（Spec 027/028/030/038/039/042–044）：支持训练产物、TF SavedModel 推理导出、S3 发布、SageMaker Endpoint 更新及选模监控公开合同；基础设施归 `doku-iac`，看板归 `doku-monitoring`。
  - `recommend/train`（Torch / XGBoost）：DNN 产出 `checkpoint.pt`、XGBoost 产出 `checkpoint.xgb.zip`，并配套 `metrics.json`、`fitted-feature-state/state.json`、`lineage.json`；不提供 ONNX；树模型每日发布（Spec 009/010/033）遵循独立发布门禁、不可变版本与 7 天保留策略。

## 配置、安全与外部操作

- Python 项目使用 `pyproject.toml` 与锁文件管理依赖；新增依赖前先确认标准库或既有依赖不能满足。
- DTE/PROD、输入 Manifest、输出位置和身份都必须显式传入，不设置生产默认值；AWS 身份由启动环境提供。
- 仓库不保存 token、密码、云凭据、环境专属密钥或真实用户样本。
- 未经用户在当前请求中明确授权，不得启动云训练任务、上传模型、修改 S3/调度/IAM、发布模型或触碰 PROD。
- 不使用 shell 字符串拼接执行训练步骤；外部命令使用参数数组并检查退出码。
- AppConfig 运行开关（Spec 011）独立控制训练、发布、Redis 分发与清理；禁止将独立训练 timer 打开。

## 模型标准上线流程

- **SageMaker 训练角色严格分工（禁止混用）**：
  - `doku-prod-role-sagemaker-train`（`doku-exp-*`）**只用于线下实验训练**（输出限 `ml/sagemaker-experiments/environment=prod/runs/*`），不得用于生产日更。
  - `doku-prod-role-tf-rerank-training`（`doku-daily-*`）**只用于生产日更训练**，不得用于线下实验训练。
  - **已知遗留（待迁移）**：当前 `idea` 日更组复用 `doku-prod-role-sagemaker-train` 的历史问题尚未修复，不得作为新任务组或实验的参照，后续需迁移至 `doku-prod-role-tf-rerank-training`。
- 上线前按标准流程明确四项配置：所属任务组（TF 日更部署中称为 ECS 任务族）、上线模型名、需要导出的任务（`export_tasks`）列表，以及用于选择导出 checkpoint 的 epoch / `selection` 策略。
- 如果模型服务于与现有任务组完全不同的业务场景，Agent 必须主动询问用户是否需要新增任务组。
- 提议或决定新增任务组时，Agent 必须明确告知用户：现有任务组的线上失败报警和 AUC 监控不能直接复用，新组需要单独接入报警和 AUC 看板。TF 日更的任务族登记与监控接入见 [Spec 038](specs/038-tf-daily-deployment/design.md)。

## 验证与交付

- 根目录提供统一 `make check`，覆盖格式、lint、类型检查、单元测试、合同测试和最小 CPU smoke train；纯文档变更至少运行 `git diff --check` 并检查所有索引链接。
- 训练逻辑必须覆盖固定随机种子、时间切分、OOV/缺失、Checkpoint 恢复、指标不可计算记录及失败不声明完整输出。
- 涉及 28 天容量目标时记录机器 CPU、内存、数据量、吞吐、峰值 RSS 和总耗时；不把开发机偶然耗时声明为跨机器 SLA。
- 完成声明必须附刚运行的验证命令和结果，不得用“应该通过”代替证据。

## Git 约束

- 禁止直接更新远端 `main`/`master`；所有变更通过短生命周期分支和 PR 合入。
- 禁止 force push 覆盖远端历史；确需更新自己的 PR 分支时只使用 `--force-with-lease`。
- 不使用 `--no-verify` 绕过检查，不提交生成缓存、数据集、Checkpoint、模型权重或凭据。
