# Spec 029 实施任务

Source: 已确认 requirements/design；用户授权本地实施。未授权云操作。

- [x] 汇总需求、设计与 Finder 优先参考原则。
- [x] 抽取公共特征/参数能力，接入模型装配接口，保持 rerank 行为。
- [x] 迁移 cangen 双侧 DNN、四任务投影和 loss/双尺度指标。
- [x] 接入 Manifest/准备输入、早停、恢复与实验入口。
- [x] 合成配置、源码数学对照、共享梯度/独立性及失败边界测试。
- [x] CPU 端到端、重复训练/恢复与现有 rerank 回归。
- [x] 更新来源清单、文档与 verification；make check 通过（主仓 318 passed/3 skipped，TF 155 passed）。

## 2026-11-26 独立工作区恢复

- [x] 从保留的 stash 提取 Cangen 文件与公共接入，保留 stash 和原工作区。
- [x] 在当前已提交基线上兼容输入流水线、计时与逐指标评估过滤。
- [x] 增加双尺度预测与逐指标过滤组合的回归测试。
- [x] 完成本轮 make check 各目标、文档链接检查和原工作区内容一致性校验；分阶段命令及结果见 verification。

## 2026-12-16 Rebase 至最新 main

- [x] 将未提交的 cangen 改动提交并 rebase 至最新 `origin/main`（`7e36a9b`），解决 5 处合并冲突并适配 `dtypes`、`domain_view`、`weighted_sum`、LHUC 与 `validate` 参数。
- [x] 完成锁检查、ruff/mypy、共享特征 AST 校验、完整 TF 测试（393 passed）与 inference 测试（40 OK），记录见 verification。
