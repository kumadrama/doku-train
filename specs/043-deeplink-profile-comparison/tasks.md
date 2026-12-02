# Spec 043：已确认输入方案实施

Source: 2026-12-01 用户确认 struct / sparse 公共输入技术方案并授权本地实现。

- [x] schema 声明及通用输入计划：默认值后展开，保留原始 YAML 路径。
- [x] prepare、行式/列式 sparse 编码、缓存/预取、placeholder/feed。
- [x] transformation 的固定补宽、log1p、divide_no_nan 与 sparse 对齐验证。
- [x] 合成 Manifest→训练→评估/恢复验证，空值/异常/跨批对齐和现有功能回归。
- [x] 更新本地 YAML 草案状态、文档和实际验证记录；更新文档索引。

## 单次云训练

Source: 2026-12-01 用户随后授权使用本次配置构建新 Docker 并提交一次训练。

- [x] 冻结完整配置、源码、依赖锁与新版本合同；分片内容保持原 backfill。
- [x] 现有 CodeBuild 构建独立 CPU 镜像并通过 Linux/amd64 输入回归。
- [x] 验证全部分片校验和/字段类型与画像分桶合同。
- [x] 发布不可变实验输入并提交一个 SageMaker 任务，确认启动状态。
- [x] 记录镜像 digest、任务链接与启动证据。

线上推理消费合同和发布不属于本次任务。

## 追加 LHUC 条件任务

Source: 用户追加授权再提交一个任务，将三个新增输入组加入 LHUC。

- [x] 从已提交任务冻结配置追加三个 LHUC 输入组，验证唯一配置差异。
- [x] 完整模型图验证条件新增 30 维、训练/评估和门控参数更新。
- [x] 复用镜像和冻结输入，提交一个独立任务并确认容器启动状态。

## 2026-12-02 struct 域与两项重跑

Source: 用户确认设计并授权新镜像及两项训练。

- [x] 声明域配置语义，基于 dtypes 校验引用、域冲突和拒绝旧输入组路径。
- [x] 公共图域视图、默认短名 embedding 共享，词表/训练/评估接线。
- [x] 域共享/隔离、递归路径与既有 struct 输入训练/恢复针对性验证。
- [x] 两份冻结配置的域迁移；真实分片公式校验和两套 LHUC 完整图单步验证。
- [x] 完整回归与原生 Linux/amd64 镜像验证。
- [x] 提交两个独立训练任务并确认启动；均已进入 prepare_split(train)，尚未完成训练。

## 年龄/性别 weighted_sum 实施与单次训练

Source: 用户确认当前六组 LHUC 条件的 YAML，并授权实现、验证、新 Docker 与一次训练。

- [x] schema、replace_values、公共 sparse 配对校验和加权 embedding。
- [x] 词表扫描与历史 prepare 分支接线。
- [x] 数值/梯度、空/OOV、错误配对、缓存 shuffle、训练/评估/恢复验证。
- [x] 新版本合同、原始 backfill 参数差异和真实数据校验。
- [x] 本地完整回归、原生 Linux 镜像验证及固定 digest。
- [x] 提交一次独立 4+4 维训练并确认容器进入 prepare_split(train)；同步证据与配置，联合方案仅 review。

## 联合 4 维单次训练

Source: 用户明确授权提交联合配置。

- [x] 原始 backfill 配置还原校验、联合字段合同与不可变输入冻结。
- [x] 当前源码/依赖与已验证镜像一致；联合概率数值 oracle、完整模型单步验证。
- [x] 发布联合实验输入并提交一次任务，容器已进入 prepare_split(train)，训练未完成。

## 2026-12-02 paid-only 单次训练

- [x] 从原始 backfill 重建配置，仅新增 paid_drama 并进入 NN/LHUC；移除新增项后严格还原基线。
- [x] 冻结仅新增 paid 字段的合同及 Manifest，所有 1,680 个原始分区保持不变。
- [x] 验证真实输入、训练/评估及 LHUC 条件宽度后，复用原镜像提交一个任务；API 返回 InProgress / Starting。


## 2026-12-02 远端代码交付

- [x] 原始六项实验全部完成15epochs；struct改写两组逐epoch训练/验证指标与改写前一致。
- [x] 从最新main隔离整理struct域、稀疏输入和加权embedding；保留远端已有LHUC及发布逻辑。
- [x] 完整检查各阶段通过；Idea源码摘要一致性失败修复后单独重跑37项推理测试通过。
- [x] 推送 codex/struct-domain-support，创建PR #89；主分支未直接更新。


## 三项 DNN 单组消融

- [x] 联合概率/可信度/paid分别单独进入DNN，原始backfill参数还原与LHUC不变校验通过。
- [x] 镜像对应源码上真实分片准备、概率/可信度oracle和三份完整模型train/eval通过。
- [x] 发布三份独立配方并提交三个任务，API均为InProgress（joint为Training，另两项Starting）。
