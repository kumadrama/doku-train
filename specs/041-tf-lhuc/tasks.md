# Spec 041 任务

Source: 已确认需求及直接复用 Finder 的实现决策，见 [设计](design.md)。

- [x] 创建分支并审计 Finder 来源与本仓现有 LHUC 分支。
- [x] 记录已确认需求、结构决策与验证计划。
- [x] 增加 schema 配置与参数校验，接通 core 模型调用。
- [x] 验证公式、梯度、正则及默认关闭兼容性。
- [x] 验证 CPU 训练、checkpoint 恢复、SavedModel 导出。
- [x] 更新来源与架构索引，记录实际验证证据。
- [x] 按既有构建合同同步本地 Idea 源码包摘要，重跑 inference 检查。
- [x] 按用户要求创建本地国家专用 LHUC 配方；条件仅 ctx_ip_country，保留主干次序及共享 embedding。
- [x] 按用户指定 other50 任务配置启动一次全国家 + 国家 LHUC 云实验；核验真实源码及进入 Training。
- [x] 按后续授权再启动 context + country LHUC 对照实验；仅变更条件输入列表，核验源码及进入 Training。
- [x] 按用户授权提交国家 LHUC + mlp256、+ e16、+ e16 + mlp256 三个容量实验，核验配置、冻结输入与提交回执。
- [x] 按 2026-11-22 用户确认提交三个独立实验：network+country LHUC、MLP [512,256]、全部 task 隐藏层64。
- [x] 按用户授权提交两组融合实验：MLP [512,256]/[256,128] + task64 + drama embedding16。
- [x] 按2026-11-23用户要求提交国家+渠道+deep link剧集三条件LHUC训练，基于03保持其他配置。
- [x] 按2026-11-23用户要求基于04提交256、512、e16、task64及两组三项组合，共六个训练任务。
- [x] 定位并校验inner_watch_lr003成功训练配置，保留原任务和LR0.003，加入04完整LHUC并对齐冻结日期后提交单次实验。
- [x] 基于inner-watch LHUC任务8651e039提交六组容量变体，保留8任务与LR0.003并核验回执。

## 2026-11-25：模型14上线

- [x] 核验原训练任务、封存配置和epoch4；记录五个导出任务及FYP家族。
- [x] 构建固定digest的CPU训练/发布镜像，通过LHUC测试及容器smoke。
- [x] 准备独立日更配置、绑定及任务定义，IaC管理候选Endpoint资源。
- [x] Endpoint版本签名探针通过；旧/新列表编译兼容性通过。
- [x] AppConfig定义与列表发布，所有实例加载、新旧别名RPC验证。
- [x] 日更触发器启用、首个日更训练启动、监控身份核验。
- [x] 发布证据与调用方绑定补丁交付；确认AB配置未变。

## 2026-11-26：日更15轮

- [x] 冻结当前配置、catalog、pipeline、Endpoint和AB快照。
- [x] 仅调整max_epochs，核验原监控代码支持新旧recipe兼容。
- [x] 审查两项更新计划，空闲时CAS迁移catalog，更新ready和worker后恢复触发。
- [x] 核验线上不变并记录发布证据。

## 2026-12-18：DNN pooling

- [x] 在 rerank schema 和参数校验增加可选 DNN pooling。
- [x] 在 scalar 输入分组执行可训练的固定宽度投影，处理缺失和非法宽度。
- [x] 覆盖训练梯度、普通预测、padded 预测及既有 LHUC/weighted pooling 回归。
- [ ] 审查并确定实际数据输入合同和正式训练配置；后续集成。
