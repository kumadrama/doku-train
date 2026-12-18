# 设计

Source: 用户 2026-11-17 的收敛指示；已执行的 FYP 生产发布材料 `content-rec/model-recovery-release-20261107/{provision_endpoints,prepare_release,publish_config}.py`，对应部署回执 435/436/437。

真实 FYP 业务使用独立版本 Endpoint `doku-prod-fyp-84eb07`。独立日训各配方仍更新自己的实验 Endpoint，没有自动覆盖该业务 Endpoint。树模型 `recommend/train/publish_model.py` 的 S3→Redis 分发是另一条发布实现，不能替代 TF 路由热更新。

## 最小接线

原 `daily_pipeline` 只在存在 `idea_appconfig` 资源接线时启用适配：

1. 沿用原训练、导出和单模型封包。由 `endpoint_prefix + model_version[:12]` 选择独立版本 Endpoint，12 位名称碰撞会拒绝覆盖。
   Idea 的就绪探测调用 Endpoint 默认模型。发布记录保留完整版本和 EndpointConfig，以便追溯。
2. 复制当前 Idea active 的配置模板；特征配置必须相同，模型签名除版本外必须相同。新合同文件与 manifest 逐项校验，保留当前 max_history、batch 和超时。模型配置保留上一版和候选，候选省略 `release.model_version`。发布器从摘要校验过的 active manifest 读取上一版版本，核对显式配置的旧版本字段。AI Engine 用候选 manifest 解析执行与日志身份。部署顺序为先升级 AI Engine，再发布 Idea 日更 worker。
3. 用现有 S3 immutable_put 冻结前后配置及其摘要。原 deploy_step 增加可选 create_only；默认行为保持不变。Idea 的该模式不更新或回滚已有 Endpoint。
4. 原部署器完成 InService 与默认模型合成探测后，先发布模型定义再发布模型列表。沿用既有 AI 双文档加载、合法性校验和原子 generation 替换。
5. 配置两个部署都 COMPLETE 且逐字节读回后，完成原日训 release 记录。未启用 `idea_appconfig` 的 FYP 路径不创建 AppConfig 客户端。

资源接线包含 app/environment/profile/strategy ID 与 endpoint_prefix；不加入观察窗口、排空参数、副本策略或额外开关。配置仍限于 AI 的 2 MiB 协议。

## 重入与失败

### 自动日更并发

Source: 2026-12-18 Idea 日包事件和定时补偿重复触发。

两路自动触发共用发布记录。新批次将冻结输入与执行器 ARN 一次条件写入。条件写竞争后只回读一次，
必须有同一 operation、截止日和冻结输入的其他执行器才能判重。同日不同配方不能跳过。
原执行器须与 ECS 返回的唯一任务匹配，当前和期望状态均为 RUNNING，业务容器正常且未超出运行预算。
训练阶段还要核对同一 SageMaker 训练作业。显式失败、状态不明或无法读取证据时保留失败路径。

重复任务写结构化跳过日志后退出 0，不进入训练发布循环，不更新发布水位。原执行器已停止时沿用
原恢复流程。显式重试、引导、回滚和其他业务仍执行原互斥检查。

现有任务没有配置 ECS 容器健康检查，因此允许健康标记为 `UNKNOWN`。任务和 `pipeline`
容器仍必须是 `RUNNING`，有退出记录或 `UNHEALTHY` 时拒绝跳过。训练阶段按原有规则对比
作业名及冻结的请求参数，接受 `InProgress` 和已完成、等待主任务推进的 `Completed`。
检查只能证明查询时的状态。后续失败和超时继续由主执行器上报。

### 已停止任务与发布恢复

hosted-version 使用 LatestVersionNumber CAS；StartDeployment 使用 LatestDeploymentNumber CAS。唯一版本 label 用于响应丢失后查回，不重复分配部署。固定 worker SDK 必须声明该字段，否则在训练/发布前拒绝。当前仓库锁定 botocore 1.43.120 已核验支持。

AppConfig 部署标记 COMPLETE 后，如果数据面仍返回冻结的上一版内容且部署号未变，保留 pending 并在同一操作内继续回读。数据面返回本次冻结内容后，才继续下一步。其他配置内容仍按外部更改处理。

原 worker 退出后，后续 Idea 定时或日包触发的 worker 接续同一发布记录。如果 ECS 已清理原任务详情，使用专用失败日志组中与原任务 ARN、集群和任务族匹配的 ECS STOPPED 事件确认停止。读取失败或缺少匹配事件时拒绝接管。启动绑定加入的日志资源定位不参与发布操作身份计算，既有 ETag 条件写继续保护并发接管。

并发外部改配置、签名变化或 AppConfig 自动回滚都会保留活动 journal 并拒绝标为成功。上一版 Endpoint 一直保留；AI 热加载拒绝时继续使用原 generation。回滚使用 FYP 既有配置路由恢复流程，禁止用旧的 --rollback-version 原地替换某个版本 Endpoint。

模型定义发布完成不冒充业务已全量采纳。首次由发布者做实际 RPC 与自然流量验收；后续自然日训后继续核对模型版本、真实打分和快照。旧 Endpoint 的退役仍沿用受审查的发布流程，本适配不自动删除资源。

如果需要回退到尚不支持省略版本的 AI Engine 镜像，先恢复带 `release.model_version` 的有效定义，
再回退镜像。可从对应定义的已校验 manifest 恢复显式版本。

## 固定 Endpoint

当 Idea binding 声明 `fixed_endpoint: true` 时，日更使用 binding 的 Endpoint 名称。
新模型复用原 `primary` variant 与 SageMaker 蓝绿更新。只有实时路由、上一版 EndpointConfig
及候选签名匹配才提交。发布完成需要默认模型探测回读候选实际版本。失败由 SageMaker 告警
或既有发布器恢复上一份 EndpointConfig。

当前 Idea 线上定义作为稳定特征合同。固定模式在日更期间读取 AppConfig 校验合同和路由，
更新只发生在 SageMaker 和 release journal。导出产物的额外模型版本字段用于实际打分和样本归因。
固定模式的上线顺序是 AI Engine、Endpoint 专属权限和告警、日更 worker 与其两个触发器。

[AppConfig StartDeployment CAS](https://docs.aws.amazon.com/appconfig/2019-10-09/APIReference/API_StartDeployment.html)
