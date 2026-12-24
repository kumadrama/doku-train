# Spec 029 验证记录

状态：本地实现及完整仓库检查通过；未云训练、未导出向量、未发布。
Source: 本轮实际工具执行记录；对应需求/设计已由用户确认。

## 最终验收

2026-10-30 执行 `make check`，退出码 0：

- 根项目与 TF 项目锁文件检查通过。
- ruff format/check 通过；mypy：70 个源码文件无问题。
- 主仓：318 passed、3 skipped，171.99 秒。
- TF：155 passed、152 warnings，161.80 秒。包含 21 项 cangen 测试和现有 rerank/平台回归；warning 为测试运行报告，未作为错误或伪造零 warning。
- 测试环境：本地 macOS arm64、独立 Python 3.10 / TensorFlow 2.11 CPU 环境；不据此声称 amd64 或生产容量验收。
- 最终 `git diff --check`、ruff format/check 与本次文档本地链接检查通过。

## 分阶段执行

- 首轮公共重构回归：`env PYTHONPATH=. TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests/test_migration.py recommend_tf/train/tests/test_experiment.py -q --disable-warnings`：26 passed。
- cangen 首轮基础验证：同一 Python/环境执行 `pytest recommend_tf/train/tests/test_cangen.py -q --disable-warnings`：17 passed。
- 扩展后执行同文件：20 passed、1 个测试引用缺失（测试入口缺少 calc_logits import）；修复后单独执行 `test_selected_finder_functions_outputs_gradients_and_update`：1 passed。完整最终测试结果见下方。
- `make check` 主仓阶段：锁检查、ruff format/check、mypy 通过；主仓 318 passed、3 skipped。

## 验证覆盖

| 范围 | 证据 |
| --- | --- |
| Finder 数学对照 | 冻结原 dnn_layer/calc_logits/get_loss 函数与摘要，执行选定分支；前向、梯度、一步 Adam 更新逐值相等 |
| 双塔 | 固定权重独立 NumPy 参考；双侧任务投影；修改 item 不改变 user 表示，反向亦然；其他 batch 行不影响当前行 |
| 输入与共享表 | Manifest→准备→train-only 词表→train→validation→选模→test；缺失时长默认值、validation OOV 不扩表；四路历史含空/重复；共享表双侧梯度累加 |
| Loss 与指标 | 分类/回归公式及梯度、0/300截断边界、样本权重分母；对数 MSE 与秒数 MAE/RMSE、尾 batch 样本加权 |
| 早停与恢复 | 有效评估 patient、最佳 checkpoint 独立 test；epoch 恢复参数与 slots 一致；恢复已停 checkpoint 不继续训练 |
| 跨进程复现 | 三个独立 Python 进程：相同 seed 两次训练与恢复一致，不同 seed 的 checkpoint 不同；原始参数字节摘要比较 |
| 错误边界 | 不支持采样/归一化/温度/dropout、跨塔/标签依赖、投影维度不匹配拒绝；非有限 loss 不写成功 metrics/lineage；不匹配配置不能恢复 |
| rerank 回归 | 公共函数抽取后的现有迁移/实验、正则、学习率、早停、恢复和发布合同测试 |

## 限制

测试均为合成数据、本地 CPU。未运行真实训练数据容量基准，不声明生产 point-in-time 审计完成或全库召回质量。真实实验仍需独立声明字段/Manifest/日期/资源/优化器配置；现有运行任务不修改。完整云部署、embedding 导出、ANN 和 serving 均不在本次范围。

## 2026-11-26 独立 worktree 恢复验收

Source: 用户要求恢复并继续，且不影响原工作区未提交代码；本轮实际本地执行。

- 分支：`codex/cangen-resume-20261126`，基线 `912ded9`。
- 工作区：`/Users/yujiatang/doku/doku-train/.worktrees/cangen-resume-20261126`。
- stash：`fc84d54cb5124752f5f034e8888c50888bf3c3fb`，保留原记录；只恢复 Cangen 及相关公共接入。
- 当前基线的公共输入流水线、计时、混训和 rerank 逐指标过滤继续保留。
- 原工作区已有修改的 14 个文件 SHA-256 对比一致；原 stash 对象不变。
- 公共特征函数与基线 rerank 对应函数的 AST 对比一致。
- 原有 Cangen 专项：21 passed、107 warnings，33.21 秒。
- 使用原有 TF 解释器且设置 `PYTHONDONTWRITEBYTECODE=1` 执行
  `PYTHONPATH=. TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
  /Users/yujiatang/doku/doku-train/recommend_tf/.venv/bin/python -m pytest
  recommend_tf/train/tests -q -p no:cacheprovider --disable-warnings`：
  249 passed、200 warnings，282.68 秒。
- 独立环境由 `uv sync --offline --locked --project recommend_tf` 与
  `uv sync --offline --locked` 创建，未改动原工作区环境。
- `UV_CACHE_DIR=/tmp/cangen-uv-cache-20261126 UV_OFFLINE=1 make check`：
  根项目 lock、format、lint、mypy（70 文件）通过；主仓 329 passed、3 skipped，246.42 秒。
  TF lock 检查通过；随后 uv 试图从空的独立缓存下载 TensorFlow，因离线模式失败，
  此次完整命令退出码非零，不记为完整通过。
- 使用已安装环境继续剩余目标：
  `UV_CACHE_DIR=/tmp/cangen-uv-cache-20261126 UV_OFFLINE=1 UV_NO_SYNC=1
  make -o lockcheck -o format -o lint -o typecheck -o test check`。
  TF 250 passed、200 warnings，297.80 秒（含新增过滤/双尺度回归）。
  inference 首次 28 通过、1 失败：本地 Idea worker 源码摘要未随恢复更新。
  `-o` 仅跳过上述已通过的目标。
- `.venv/bin/python idea-mapped-daily/build/package_source.py --pin` 更新本地源码制品
  SHA/key：`d87d93903a5bbadefa41251a4a6b531f2f30a29980847455357eabaee8b36f99`。
  本地构建 83 文件、108675 bytes；未上传制品或部署。
- 最终执行 `UV_CACHE_DIR=/tmp/cangen-uv-cache-20261126 UV_OFFLINE=1 UV_NO_SYNC=1
  make -o lockcheck -o format -o lint -o typecheck -o test -o tf-check check`：
  inference 29 tests OK，退出码 0。所有 make check 目标分阶段通过；未宣称首次整条命令通过。
- 最终 `git diff --check`、文档链接检查和原工作区 14 文件 SHA-256 一致性校验通过。
- 文档本地链接检查：AGENTS、components 与 Spec 029 四份文档共 6 文件通过。

新增恢复回归覆盖逐指标预测尺度、不同过滤 mask 的有效行计数，以及预测长度不匹配拒绝。
本轮仅本地合成数据验证，未进行云训练、真实数据实验或发布。

## 2026-12-16 Rebase 至最新 main（7e36a9b）

Source: 用户要求将本 worktree rebase 到最新代码；本轮实际本地执行。

- 分支：`codex/cangen-resume-20261126`，新基线：`origin/main`（`7e36a9b`，PR #114）。
- 合并与适配要点：
  - 复用 `origin/main` 已提供的 `common_utils.expr_funcs["log1p"]`（移除重复定义）。
  - `comm/feature_utils.py` 同步 `origin/main` 的 `domain_view`（struct 域）与 `weighted_sum`（稀疏加权 embedding）实现，并校验 `transform_features`/`scalar_features`/`embedded_features`/`attention_layer` 与 `origin/main` `rerank_model.py` AST 完全一致。
  - `models/rerank/model_params.py` 保留 `origin/main` 的 LHUC、`weighted_sum`、`embed_name.setdefault` 与 `input_domain_plan` 逻辑。
  - `models/cangen/model_params.py` 的 `parameters` 签名对齐新增可选 `dtypes=None`，`comm/training_pipeline.py` 与 `comm/training_input.py` 保留 `validation_date=0`（`validate` 参数）与 `dtypes` 传递。
  - 保留 `AGENTS.md` 与 `docs/architecture/components.md` 中 Spec 041–044 与 Spec 029 记录；无需改动 `idea-mapped-daily/deploy/prod/task-definition.yml`。
- 实际本地检查结果：
  - 锁文件检查（`UV_OFFLINE=1 uv lock --check` 与 `recommend_tf`）：通过。
  - 静态检查（`.venv/bin/ruff format --check .`、`.venv/bin/ruff check .`、`.venv/bin/mypy recommend`）：全部通过。
  - 共享特征函数 AST 对比（vs `origin/main:recommend_tf/train/models/rerank/rerank_model.py`）：4/4 完全一致。
  - 完整 TF 回归（`PYTHONPATH=<worktree> TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 recommend_tf/.venv/bin/python -m pytest recommend_tf/train/tests -q -p no:cacheprovider --disable-warnings`）：393 passed、279 warnings，306.83 秒。
  - inference 测试（`.venv/bin/python -m unittest discover -s recommend_tf/inference/tests -p 'test_*.py' -v`）：40 tests OK，0.631 秒。
  - 本轮未改动 `recommend/`（主仓 PyTorch/XGBoost）源码；仍仅为本地合成数据验证，未云训练、未导出向量或发布。
