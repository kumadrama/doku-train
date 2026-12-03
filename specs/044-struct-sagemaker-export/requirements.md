# Struct 模型 SageMaker 发布

Source: 2026-12-03 用户确认部署 13，验收截止 Endpoint InService 和真实 InvokeEndpoint 的版本、输出头、有限分数；明确不修改 ai-engine。此前授权加入 FYP 日更任务组保留。

复用已完成 13 的 epoch 3 权重、profile1-only 行为和五输出头。模型名采用 inner_watch_lhuc_profile1_main，独立 Endpoint，不修改既有服务绑定。日更沿用 28+1 天、15 epochs、batch2048、seed42、原加权 loss 选模。

## 2026-12-04：16 profile2 优先模型独立发布

Source: 用户比较 16 与 13 后要求“那把这个模型也推到线上”。沿用已确认的 SageMaker 验收终点和 FYP 日更范围，不修改 ai-engine。

模型名 `inner_watch_lhuc_profile2_fallback_main`，FYP 任务组，独立 Endpoint，保留 13。首次使用已完成 16 的 epoch 3；日更沿用原加权 loss 选模、28+1 天、15 epochs、batch 2048、seed 42。输出 completion、fast_swipe、immersive_click、watch_seconds、inner_watch_seconds。profile2 非空优先，否则 profile1；两种画像概率与可信度统一选择。
