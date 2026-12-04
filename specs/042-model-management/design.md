# 设计：共享编排与模型运行版本隔离

Source: [需求](requirements.md)、2026-11-26 原模型管理方案及 2026-12-04 用户确认的模型级
运行版本隔离方案；`model_management/{contracts,runtime_release,requests,worker}.py`、
`sagemaker/daily_pipeline.py` 与 [Spec 044 验证](../044-struct-sagemaker-export/verification.md)。

2026-12-04 用户授权实施及随后合并部署，并明确不改动已上线模型。以下 v2 已合入主干，
FYP 兼容控制器与共享监控已部署，生产 v2 组和独立导出执行尚未启用；验证结果见
[verification](verification.md)。生产 v1 保持原流程，存量迁移延后。v2 取代组级训练
镜像覆盖及 worker 内导出约定；原 CAS、幂等、独立 Endpoint、权限边界和监控归属继续有效。

## 当前线上状态（保持不变）

共享管理器已提供模型登记、日更、请求冻结和发布；旧逐模型入口仍与新入口并存。每模型
ready ZIP、重复 ECS 配置和模型白名单是本 Spec 建设前的背景，不再作为新管理器的现状描述。

当前 `runtime-release.json` 随 controller 包发布，同时覆盖任务组的 `worker_task_definition`、
`training_image`、`source_sha256`、`lock_sha256`。`binding_for` 从组模板生成每模型 binding，
新模型的推理镜像也来自组模板；接管模型的 deployment 存在保留原绑定的路径。
`daily_pipeline` 在 worker 本机通过 `sys.executable -m recommend_tf.train.export_model` 导出，
controller 的模型配置校验也直接依赖当前打包的 `model_params`。

请求会冻结整个组运行时，因此已创建请求不跟随升级；但升级组运行时会改变旧模型后续新请求。
仅固定训练镜像不足以隔离导出代码。当前两个 profile 模型共用训练/worker 版本，生产证据见
Spec 044；本次不把源码检查或历史请求冻结测试视为新隔离目标已经达成。

## 目标状态与归属

模型登记及管理CLI由doku-rec-deploy负责；执行合同和TF runtime由doku-train负责；共享调度、权限和AppConfig基础设施由doku-iac一次性建设；多配置版本监控由doku-monitoring支持。跨仓只交换版本化JSON合同，不import另一仓实现。

稳定 model_name 独立于 config_revision/run_id/model_version。配方摘要 config_revision 和
recipe_sha256 保持原口径；增加 model_revision，覆盖完整配方、runtime_ref、服务声明和明确的
执行参数，不把时间戳或日更开关混入模型逻辑身份。登记另保留任务组、日更开关和准入所有者。
AppConfig 是生效登记的权威，S3 保存不可变运行描述、快照、请求和日志；发布使用 CAS 和操作 ID。

共享调度器读取模型登记中的 runtime_ref，按固定数据窗口合同采集不可变输入证据，冻结
ready/config/binding、运行描述和编排版本。重复 cutoff 不因配置或运行版本变化重复训练。
worker 只接受可信组内冻结请求，启动模型指定镜像的训练、导出作业并发布；不运行模型算法。
持久化执行状态，ECS 响应不明确时查原任务；恢复继续原版本，取消和重建保持原显式语义。

训练来源沿用ready_manifest与idea_mapped两种适配。首发可使用成功封存run或正常冻结输入训练。新模型服务发布仅更新其Endpoint和模型目录；不写消费者路由/AB。存量固定Endpoint可沿用现有特征合同、调用协议和合成探针。

## 配置与安全

管理合同先声明 schema 与允许操作。组 binding 提供 IAM、网络、KMS、可读范围、Endpoint
命名和允许的运行版本/资源范围；模型不能注入任意角色、任务定义或命令。模型三类镜像只取自
其受信 runtime_ref。CPU 资源等默认值在登记计划中展开为模型的显式 execution 字段，后续
组默认值变化不追溯应用；权限收窄或资源不可用时拒绝执行，不能换镜像或资源静默继续。
已有 Endpoint 接管是验证后的例外，不扩大权限。配置更新不得改变名字、组、Endpoint 和管理权。

共享编排发布、模型运行版本发布和模型配方发布分别操作。本次不修改调用方。未接管模型保留
已有发布路径；托管模型使用通用固定 Endpoint 合同守卫，不走带业务路由副作用的旧 publisher。

同名部署比较实际导出signature（忽略模型权重版本）及feature-config。不能以recipe_sha变化拒绝同名配置；服务合同不兼容则在更新Endpoint前失败。导出不可变产物及版本签名探针复用现有实现。

## 三类镜像与共享编排的边界

| 内容 | 权威来源 | 升级范围 |
| --- | --- | --- |
| controller/worker 代码、worker 精确任务 revision | 组的编排发布声明 | 可独立升级；新请求选新编排版本，旧请求保留冻结版本 |
| 训练镜像、源码/依赖摘要、模型配置及训练输入输出合同 | 模型 runtime_ref 指向的不可变运行描述 | 只能显式变更目标模型引用 |
| 导出镜像、源码/依赖摘要、checkpoint 消费和制品产出合同 | 同上 | 独立作业，不使用 worker 的 exporter |
| 推理镜像、制品合同、调用协议和协议必需的容器环境 | 同上；模型服务声明补充显式参数 | 创建 Model 时使用冻结值；不继承可变组默认镜像 |
| 训练/导出 CPU 资源、预算、推理资源与模型服务参数 | 模型 execution/service，登记时显式展开 | 只由该模型配置变更修改；组控制允许范围 |
| 角色、网络、KMS、存储权限和监控接线 | 平台组 binding | 继续共享，不属于模型可随意修改的字段 |

关键不变量：对模型 M，登记引用未显式改变时，其未来每次日更/首发请求固定的
`(training_image, export_image, inference_image)` 必须等于同一运行描述中的三元组。
发布运行版本 R2、登记其他模型、修改公共默认值或升级 W1→W2 均不能改变该等式。
worker 镜像也使用 digest 固定的任务定义；“可升级”指发布新 revision，不覆盖同名 tag。
历史权重回滚单独冻结历史发布记录及其推理镜像，不重新训练/导出，也不修改模型登记引用。

## 不可变运行描述与登记合同

Source: 用户接受的运行版本方案；字段与版本实现见 `contracts/model-management/` 及
`model_management/model_runtime.py`。

运行目录保存 `doku-model-runtime/v1` 描述，按内容 SHA256 create-only 写出。模型使用
`runtime_ref = {uri, sha256}`；展示名只便于选取，登记后不得继续解析别名或 latest。
运行描述不含可覆盖的 worker 版本，也不携带模型可指定的 IAM/VPC 权限。

| 字段 | 目标内容 |
| --- | --- |
| schema_version | `doku-model-runtime/v1` |
| training | image_uri（含 digest）、CPU 架构、source_revision、source_sha256、lock_sha256、配置/输入/训练产物合同，以及已发布的入口协议 |
| export | image_uri（含 digest）、CPU 架构、自身 source_revision/source_sha256/lock_sha256、接受的训练产物合同、导出选项和输出制品合同、入口协议 |
| inference | image_uri（含 digest）、CPU 架构、artifact_contract、inference_protocol、协议必需的容器环境 |
| compatibility | 训练/导出/推理组合的合同兼容声明及固定的验证证据引用；实际配置和产物仍逐次验证 |

训练与导出允许相同 digest，不要求为每个模型重复构建；不同 digest 必须有兼容证据。镜像
自身需包含其代码和依赖，不能启动后拉取未固定代码或安装可变依赖。上游官方推理镜像以
digest 和服务合同固定，不虚构其源码/锁文件摘要。训练启动 source_sha256 与 lineage 中
source_digest 的不同口径保留，不能互换，见 Spec 044。

模型登记、组 binding 和新执行请求升级为各自 `/v2` 合同，明确区分旧 `/v1` 读取/恢复。
模型新增必填 runtime_ref、execution、model_revision、validation_ref。controller 从受信目录
解析并保存 digest 核验后的 runtime/validation 内联快照，防止后续读取漂移；输入不能自带
任意快照。缺失时不从组自动补“当前版本”。
编排版本在请求内单独冻结。原 config_revision 保持算法配方口径，监控增加运行版本及
model_revision 证据，不把运行版本升级伪装成原配方或既有训练结果。

组 `/v2` 的编排发布声明只包含组身份、精确 worker revision/digest 和支持的请求合同。
删除组级 training_image/source_sha256/lock_sha256 覆盖能力及隐含 export/inference 镜像默认值。
组可列出受信运行描述目录和镜像仓库范围；登记仅引用已经发布且可校验的版本，不内联任意命令。
`binding_for` 从模型固定值构造三类执行请求，遇到组/环境变量/调用参数试图覆盖这些字段时拒绝。

运行目录发布新版本不会重写任何模型。已支持合同内的版本选择通过管理配置完成，无需改
controller 包或逐模型 IaC；只有新增算法运行实现、平台执行协议或权限范围才需要对应代码/平台发布。

## 模型校验、训练与导出执行

controller/worker 仅验证管理 envelope、权限、摘要、引用关系及版本化通用合同，不再调用
随 controller 发布的 model_params 去解释所有模型。模型专属配置校验由选定训练运行版本执行，
登记/升级保存与配方和 runtime_ref 摘要绑定的校验结果，训练启动再次校验；新配置不能复用
旧摘要的结果。数据窗口和输入选择必须遵循登记中固定的合同；通用调度不改写配方默认值、
特征变换、标签或历史截断逻辑，这些在固定的训练环境执行。

训练成功后，worker 冻结独立导出请求，交由通用 CPU 容器作业执行接口启动指定 export.image_uri。
导出阶段不再调用 worker 本地 Python exporter，也不需要每个模型创建一份专用任务定义。
接口只接受固定镜像、版本化入口、成功 run 清单/摘要、选定 checkpoint、导出任务/布局、
固定运行描述和显式资源；将角色/网络等平台接线与算法参数分别校验。当前后端为 SageMaker Processing，`AppSpecification.ImageUri` 使用固定导出镜像，
`ContainerEntrypoint` 固定 `python -m recommend_tf.train.cloud_export`，以冻结 JSON 输入
启动。`ProcessingResources` 是单实例 CPU，角色/网络来自组，预算来自模型；不创建逐模型 ECS
任务定义。SDK 结构验证覆盖 `CreateProcessingJob`，IAM 只允许组 `job_name_prefix + export-`
前缀。接口依据：[AWS CreateProcessingJob](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateProcessingJob.html)。

导出 job 的完整请求、确定性 job 身份、状态和结果清单持久化；响应丢失先协调原 job，恢复
不能换镜像或重复生成另一套制品。导出器验证密封产物和兼容合同后重建模型、执行 parity 并
写出独立密封导出结果。worker 验证完成状态、checksum/signature 后复用发布器，不解释模型图。
导出失败保留成功训练产物与 active 日志；显式 `retry-export` 先证实旧 worker 停止，固定原
运行版本、配置和 run inventory，新建确定性导出 attempt。普通 recover 只协调原 job，不能
自动重试明确失败。新增导出阶段不把失败改写为完整发布成功。

已有成功 run 的首发仍可使用与未来日更不同的训练配方/训练镜像：源 run 的真实 lineage 必须
保留，选定的模型导出版本必须明确兼容该产物；不能把未来训练镜像冒充源 run 的镜像。
不兼容时应显式选择有验证证据的运行版本，不回退 worker 自带 exporter。

部署 `CreateModel` 只使用冻结的 inference.image_uri、制品及容器环境。训练镜像、导出镜像、
推理镜像和模型版本均写入相应请求及发布证据。在线资源尚未更新前任何合同失败保留旧 Endpoint；
共享 worker 发布本身不触发模型重训、重新导出或 Endpoint 更新。

## 版本与恢复

registry 配置发布和训练执行分离。每次请求记录 registry/config/model revision、recipe 摘要、
固定数据、模型运行描述、三类镜像、实际编排版本及最终 binding 摘要。监控事件携带登记及
运行证据，collector 允许同名多配方/运行版本，保留环境、组、服务身份和指标合同校验；
历史事件不得把最新配置身份回退。

技术发布失败沿用旧 EndpointConfig 恢复。权重回滚使用该历史发布记录中的模型包、推理
镜像及 EndpointConfig，不使用当前模型/组的新镜像，不改下游路由或日更开关。它不改变
模型登记中的 runtime_ref；下一次日更仍按登记运行版本执行。恢复历史运行版本须另作
显式模型变更，只影响未来请求；恢复训练配方也不自动切换运行版本。

旧逐模型入口的所有权接管仍分为计划、停止旧准入、空闲/待执行请求核验、登记、激活和验证。
每阶段持久化、可恢复，原先 FYP/Idea 各一例的接管顺序保留；批量按模型独立记录。旧入口
未确认停止时不得激活新入口，不抢占在跑任务、不更新权重。已托管模型的本次运行版本迁移
使用后文独立步骤，不重复执行旧入口接管。

## 平台与监控

每任务组共享 dispatcher 和纯编排 worker，可同时调度引用不同固定运行版本的模型。
共享资源不因增加模型逐份复制。CPU 导出执行接口、角色和网络归平台接线；算法运行镜像与
合同归训练仓，版本选择归模型登记，epoch 等模型参数不写入 Terraform。权限仍限定组内
Endpoint/S3 前缀及指定角色。运行版本发布不能扩大平台权限。

`runtime_references` 输出保守保留清单，覆盖所有留存请求及发布历史；当前不提供删除器，
平台目录/镜像仓库不得开启会删除在用运行版本的按年龄清理。清理必须保护仍被模型登记、
未结束/可恢复请求和保留的回滚版本引用的运行描述、镜像及
任务 revision。此保护不改变训练输出的既有保留期；历史产物已经合法过期时明确报告不可恢复，
不能用新镜像或另一个产物伪装原版本恢复。

新模型通过登记进入监控，不逐模型手写IaC。保留现有任务组失败告警与按model_name发现的指标，Endpoint资源监控使用可自动登记的受控机制。新增任务组须独立完成告警接线。

## 验证与发布边界

使用内存AWS仿真及SDK契约测试验证CAS、配置冻结、并发、重试及迁移；真实CPU smoke验证训练到导出合同。运行仓库必需检查。生产验收另行记录：不以本地测试代替AWS部署、网络探针或线上无变化证明。

对应需求 A1–A8，断言实际构造的训练、导出和 `CreateModel` 请求，而非只比较登记文本。
核心回归必须先创建 A/B→R1，再上线 C→R2、升级 worker，最后创建 A/B 的新一天请求并验证
三类镜像仍为 R1。API 回归使用两个可区分的运行版本；CPU smoke 使用独立导出进程验证端到端合同。
还须覆盖 runtime-only 变更、配方单独变更、失败导出恢复、历史镜像回滚、默认值变化和引用清理。
新增用例位于 `test_runtime_isolation.py`，另有 CLI、监控及 Terraform mock 用例；结果见验证文档。
CPU smoke 是本机锁定 TF 环境中的真实训练与独立解释器导出/parity，镜像 digest 为合成标识；
实际 Docker/云端组合运行与部署验收不在本轮，不能将本地结果等同线上验收。

## 操作合同与流程

```mermaid
flowchart LR
  U[用户自然语言] --> S[doku-rec-model-manage skill]
  S --> C[统一 CLI / JSON API]
  C --> P[配置差异 plan → apply]
  P --> R[AppConfig 模型登记]
  V[不可变模型运行版本目录] --> R
  R --> Q[不可变请求：配置 / 数据 / 三类镜像 / 编排版本]
  Q --> W[任务组共享 ECS worker]
  W --> T[模型固定镜像：CPU 训练]
  T --> A[成功密封 run]
  A --> E[模型固定镜像：独立 CPU 导出]
  W --> E
  E --> D[模型固定推理镜像：独立 Endpoint 与版本探针]
  D --> M[监控模型目录]
```

| 操作 | 持久结果 | 线上影响 |
| --- | --- | --- |
| 发布运行版本 | 新不可变描述及兼容证据 | 不修改模型登记、不训练、不更新 Endpoint |
| register → apply | 独立名字、配方、runtime_ref、execution/service、合成探针；日更初始关闭 | 登记日志/告警，不训练、不替换权重 |
| configure / restore-config → apply | 新配方及 model_revision、前后差异 | 仅该模型新请求；runtime_ref 保持原值 |
| 修改/恢复模型运行版本 → apply | 目标模型、旧/新 runtime_ref、三类镜像及摘要差异、新 model_revision | 仅指定模型未来请求；不重训、不立即更新 Endpoint |
| controller/worker 发布 | 新共享编排版本与合同兼容证据 | 新请求可选新编排版本；不改变任一模型三类镜像 |
| publish | 冻结源 run 校验和清单、注册快照及运行时 | 从源 run 选择并导出到该名字；未来日更使用注册配方 |
| train / 日更触发 | 固定 cutoff 的唯一请求 | 首次创建独立 Endpoint；后续仅更新同名 Endpoint |
| enable/disable-daily → apply | 日更准入开关 | 禁用后不接受新日期；原请求保留 |
| cancel / rebuild | 未启动请求取消；新请求替换原槽位 | 重建是显式操作，不覆盖旧快照 |
| recover | 已确认停止的 worker 对应原请求再次执行 | 配置、数据、运行时不变 |
| retry-export | 失败导出的新 attempt，保留原封存训练及运行版本 | 不重新训练、不切换镜像 |
| rollback | 原名字内历史成功版本的模型包及推理镜像/EndpointConfig | 不改变日更开关、训练配方或登记的 runtime_ref |
| adopt / abort-adoption | 所有权日志与原入口快照 | 不更新 Endpoint 权重；未激活前可恢复旧入口 |

CLI plan 是可审查的完整差异。已授权操作可直接 apply，无二次审批要求。AppConfig发布未结束返回pending，重试同一个plan；并发/过期计划被拒绝。权重回滚后下一次成功日更仍可正常更新，工具明确展示此语义。

运行版本变更使用独立操作和 CAS；如同时调整配方，必须在同一目标模型计划中显式列出二者，
不能藏在普通 configure 中。旧/新运行版本的三类镜像即使部分相同，也全部展示。
批量变更列出每个目标模型，不能使用“更新组默认值”替代逐模型变更。

## 冻结、队列与恢复细节

- `registry-snapshots/`、`frozen/config|binding|ready/`、运行描述、编排快照、`requests/` 和 `run-inventories/` 按内容摘要 create-only 保存。首发源 run 即使之后被错误覆盖，也不能悄悄换成另一产物。
- 日更槽位为`slots/<model_name>/<cutoff>.json`；首发/回滚还要求显式operation_id。配置更新不导致同日重跑。`pending/<model_name>.json`在创建槽位前写入准入意图；调度只扫描待处理索引，不逐轮下载全部历史。
- 请求先CAS进入starting，再调用ECS clientToken。响应丢失继续原token；超过保守重试窗口则按startedBy查证，无法确认时报告需人工对账，不盲目重提。一个模型最多一个已提交请求，多个模型各自独立。
- 正常STOPPED的submitted/running或优雅deferred请求可由共享调度恢复；程序明确失败须显式recover/rebuild。worker、pipeline各自保留请求与发布日志互斥。查询不到旧执行器状态不能声称已经停止；优雅暂停已持久化释放执行权时，可依据该证据恢复，不依赖过期的ECS STOPPED记录。
- 请求分别冻结模型运行版本与组/编排快照。升级控制器后，原请求仍用原 worker revision、三类镜像和 binding；新请求可用新 worker，但继续读取该模型固定的 runtime_ref。平台升级须保留仍被引用的版本及权限。
- 请求构造、作业提交和恢复均校验镜像与运行描述一致。升级 worker 不得重写旧请求；无法支持原执行合同时显式失败/等待处理，不选最新版本。显式 rebuild 的计划须展示所用模型运行版本及编排版本，不能成为隐式升级入口。
- 源run首发的训练参数属于源run自身；不能把它的指标伪称为未来日更配方训练结果。导出头、日期和实际服务合同仍校验；首发源run可与未来日更窗口不同。v2 导出封存保留原训练事件，但首发不将其重新上报为当前登记的训练；只上报本次发布事件。当前请求实际启动的日更训练仍严格校验并转发原封存训练事件。

## 存量接管细节

计划读取旧任务定义中固定config/binding摘要，验证release journal、实际EndpointConfig、ModelDataUrl及制品manifest中的signature/feature-config。保持原Endpoint、部署参数、合成探针、state/work/model路径；推理角色必须符合预先登记的组边界。

只暂停专用旧worker rule，并移除旧模型在共享上游/恢复规则上的专属target，保留其他模型target。旧target必须有明确投递最大重试窗口。暂停后等待这些投递耗尽，再查旧family没有活动执行器、没有未消费请求、journal与计划一致及Endpoint仍InService；其间不激活新准入。若journal发生变化，撤销后重新计划，不忽略变化。旧入口没有完成停用，即使登记已写入，ownership门禁仍拒绝新调度。

默认先验收FYP与Idea各一个再批量，批量按模型串行并保留每项计划，pending时停止推进后续项。中断恢复重试原计划。abort在新所有者激活前恢复原target和开关；已激活则不能借abort绕过新请求排空。

## 模型运行版本隔离的迁移（本轮不执行）

Source: 用户最新指示“不用改动已经推上线的模型”。下列仅保留未来迁移设计；本轮 v2
拒绝 adopt，不修改现有登记、Endpoint、触发器或发布清单。可选平台接线仅供新 v2 组启用，
现有组默认仍为 v1，不自动升级登记合同。未迁移模型沿用原行为，不能声称其已被隔离。

未来经另行授权的首批迁移对象可为 `inner_watch_lhuc_profile1_main` 和
`inner_watch_lhuc_profile2_fallback_main`。这不是重新部署两份权重，也不自动接管其他旧模型。

1. 只读准备每模型证据：最新生效登记/组运行声明、实际训练 job 镜像与源码/锁摘要、实际执行
   导出的 worker 镜像 digest 及导出 lineage、当前 SageMaker Model 的推理镜像和服务参数。
   标签须与实际执行 digest 对账；不能仅把当前 tag 解析结果当成历史证据，不能假设三类镜像相同。
2. 将核实的三元组登记为不可变运行描述。若两个模型实际相同可共用 R1，但分别写明引用。
   保留配方、布局、导出任务/选模策略、执行资源、Endpoint、权重、日更开关、状态路径和 cutoff。
3. 发布支持新合同的共享编排及独立导出能力；先验证固定的旧导出镜像可由通用入口启动且合同
   匹配。若不能，报告需要单独的模型运行版本变更和验证，不能把换 exporter 镜像伪装成归属迁移。
4. 在每模型准入边界 CAS 切换到 `/v2` 登记；核对预期 registry/model revision 和执行 journal。
   保留原待执行/运行请求，只由原冻结协议完成或恢复；迁移不新建同 cutoff 训练，不重置 high_water。
   若必须短暂停止新准入，保存并恢复原开关，不停止已运行任务。
5. `/v2` 请求只接受模型运行描述，不再读取组镜像覆盖。`/v1` 仅保留尚未迁移模型的原路径和
   旧请求恢复适配；不得把缺少 runtime_ref 的新登记自动解释为组当前版本。旧请求原镜像证据
   不完整或 tag 已漂移时明确阻断，不能重写旧快照。未迁移模型不声称获得新保证。
6. 比对迁移前后实际构造/提交的三类镜像及服务身份，观察经授权的自然日更；验证升级共享
   worker 与登记 R2 模型后，两个旧模型新日更仍为 R1。全部验收后才移除不再被引用的旧适配。

迁移计划必须可恢复且逐模型记录。失败时保留原版本和执行证据；回退新登记不能丢失已创建的
新协议请求或重新打开另一套日更入口。平台权限、容器作业接口与监控证据跨仓接线另行实施。

Source: 2026-12-04 用户要求保留现有镜像的迁移方案及需求 R20；以上为目标步骤，尚未执行。

## 原模型管理平台落地顺序（历史设计）

1. 审核组级资源、基础角色、精确S3前缀、告警主题与已有接管入口；运行时和资源登记器只做一次平台发布。
2. 创建共享控制器和空登记，保持调度硬暂停；接入collector的managed_groups及snapshot只读权限。已有生产模块不自动实例化/迁移。
3. DTE验证新增名字首发、同名日更、配置15轮只影响新请求、故障恢复、取消重建、显式回滚；确认调用方/AB无变化。
4. 审核PROD计划，授权后启用共享触发并逐个接管。验证旧/新入口互斥、原模型权重没变，随后观察下一次日更及指标。

Source: 2026-11-26 原 Spec 042 需求；实施落点为本仓 model_management、doku-rec-deploy、
doku-iac/model_management_group 和 doku-monitoring/model_metrics_collector。此段保留原首次
建设顺序；实际完成状态以 production-rollout.md 及 Spec 044 验证为准，不代表本次迁移已执行。

### 生产接管身份补充（2026-11-26，历史）

Source: 用户授权“部署并接管线上”；生产只读 EventBridge/ECS/SageMaker 快照。

现有 FYP 的五个 Endpoint 使用不同推理角色，其中旧 official Endpoint 不在新 FYP 名称前缀内。平台用 `adoption_services` 精确登记既有 Endpoint→推理角色；仅接管已核验旧发布记录时使用，禁止任意角色或前缀通配。新增模型仍使用组的统一资源模板。接管不更换原 Endpoint、推理角色、权重或调用方配置。Idea 两个旧入口未显式配置 RetryPolicy，部署前将 AWS 默认最大投递窗口 86400 秒显式化，保持完整排空时间。

当时共享 CPU runtime 通过 tf-pipeline CodeBuild/main 发布通道构建，FYP/Idea 使用各自新
worker family 和共享固定镜像。新请求使用新 TD，旧触发器保持原 TD；SageMaker 显式使用
cloud_train 入口，配方从冻结输入读取。该历史共享镜像归属已被本次模型级运行版本目标取代，
不可再据此让未来新请求随组发布切换训练/导出/推理镜像。

## 本地实现与发布边界（2026-12-04）

Source: 用户本轮授权、实现文件及 [验证](verification.md)。

- 训练仓：v2 envelope/登记/冻结、纯编排版本发布、独立 Processing 导出、固定训练镜像校验
  回执、实际 worker revision/digest 对账、历史推理配置核验和保守引用清单。
- 管理仓：register/configure 的引用参数、独立 runtime plan、retry-export、runtime-references。
- 平台仓：`isolated_runtime` 默认 null，原 v1 组输出/权限保留；新 v2 组显式启用 Processing
  权限和 worker 镜像校验。无 envs 变化、无 apply、无新增线上组。
- 监控仓：校验 v2 登记运行描述及 model_revision；同配方不同运行版本并存，旧事件不回退最新身份。
- 已发布 Idea 源包摘要与当前源码解耦；发布清单保持原值。打包器仍在源码与选定发布 pin 不符
  时失败，只有显式重新固定并审查版本才能构建该发布。此次未执行 `--pin` 或改生产清单。

模型运行描述与验证回执只能由受信发布身份 create-only 上传；普通管理用户只调用 API。
校验入口 `python -m recommend_tf.train.runtime_validation` 必须在所选训练镜像执行，校验
本机源码/锁摘要后写出 config/service/runtime 三者绑定的回执。镜像中已有入口和合同满足时，
新增模型只提交配方、service、execution 与两个引用；不修改代码或每模型基础设施。
