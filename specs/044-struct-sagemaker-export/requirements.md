# Struct 模型 SageMaker 发布

Source: 2026-12-03 用户确认部署 13，验收截止 Endpoint InService 和真实 InvokeEndpoint 的版本、输出头、有限分数；明确不修改 ai-engine。此前授权加入 FYP 日更任务组保留。

复用已完成 13 的 epoch 3 权重、profile1-only 行为和五输出头。模型名采用 inner_watch_lhuc_profile1_main，独立 Endpoint，不修改既有服务绑定。日更沿用 28+1 天、15 epochs、batch2048、seed42、原加权 loss 选模。
