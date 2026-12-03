# 验证

已完成 SageMaker 部署验收及 FYP 日更接入。恢复后的首个日更任务已通过启动校验并进入数据准备，训练尚未完成。

## 本地验证（2026-12-03）

- 13 的118个密封产物文件，239,216,612字节，全部SHA256核验通过；源任务Completed，选择epoch3。
- 新增struct导出与既有推理测试首次11项通过，新增端到端测试补齐显式outputs后2项通过；模型管理与struct导出组合26项通过，新增model-scoped布局校验独立通过。
- 使用13原始冻结源码恢复epoch3，零known、14桶、12桶、乱序标签四个合成输入，与SavedModel的五个输出最大绝对差均0。
- Controller ZIP在python -S隔离环境导入成功，实际13配置校验通过，没有加载NumPy、TensorFlow或PyArrow。
- `make check` 通过：ruff 格式/lint、mypy 70 个源码文件；训练公共测试 329 passed / 3 skipped，TF 测试 347 passed，推理 unittest 37 passed。
- `git diff --check` 通过。此阶段尚未执行生产发布，实际发布见下文。

证据与脚本：本地 runs/fyp-profile13-release-20261203，不提交模型权重或真实样本。

## 生产发布准备

- PR 91 合入主线 aac8d66；model-management runtime release 的 26 项本地测试通过，保持历史请求的冻结运行时。
- 首次 CodeBuild 原生 amd64 校验 53 项通过，4 项因未打包推理测试 fixture 失败；为 verification stage 补齐该目录，最终 runtime image 不包含该测试目录。模型/训练实现不变。
- FYP IAM 只读 plan：0 add / 2 change / 0 destroy，仅现有任务族 revision 和现有镜像仓库权限。Terraform mock 5 项与资源/存储 Python 3 项测试通过。

- 修复后 CodeBuild `6590168d-6248-4536-8734-19d3c1317796` 成功，amd64 57 passed；主线镜像 `20261203.1-630349b`，digest `077dad74f2374bdf838017be0abd1b42329ad580891ea2b30cb1ab5dbe98e339`。
- 独立上下文 57 项通过；最终模型再次与原始 13 epoch 3 的四种画像核对，五个输出最大差均 0。
- DKD IaC apply `dj_6ba04252-8b6c-4b2d-a884-d3a1d1c63ae0` 成功，仅两项 FYP 权限。
- DKD worker apply `dj_e20727b1-838d-4b9b-b083-c9f7a52040af` 成功，实际 `doku-prod-model-worker-fyp:2` 的镜像、命令和日志组已核对。
- 最终 controller ZIP 的无 site-packages 隔离导入、实际模型配置与运行时覆盖校验通过；未加载 NumPy/TF/PyArrow。
- 此阶段完成发布准备；Controller、模型注册、Endpoint 和日更的实际结果见下文。

## SageMaker 实际验收（2026-12-03）

- Lambda DKD apply `dj_9098196e-0f39-4a91-a8bf-fe2d5d02d9fe` 成功，实际代码 SHA256 为 `294b6566f08974b78bfb3f4d3a90d218d3d14b4fe117a87e18d9cf6f2d7a76e9`；S3 FULL_OBJECT SHA256 与代码内容一致。
- FYP 注册模型 `inner_watch_lhuc_profile1_main`，复用 run 13 epoch 3；注册事务 revision 1 已完成。没有修改 ai-engine、业务路由或已有 Endpoint。
- 独立 Endpoint `doku-prod-fyp-inner-watch-lhuc-profile1-main-1e93bc8e` 为 InService；发布 worker 退出码 0。
- 真实 `InvokeEndpoint` 验收时间 2026-12-03 15:23:24（Asia/Shanghai），请求 ID `2bcf3ed1-b60b-4417-99af-bb094eec6e11`。四组合成输入全部返回 completion、fast_swipe、immersive_click、watch_seconds、inner_watch_seconds，行数正确且所有分数有限。
- 实际返回模型版本 `ffe083264011eb02e1cde8977fe228ce18a09460563773f6bbc15bcd1e171de3`，与原始 13 epoch 3 的本地校验及云端导出一致。
- 命令证据：本地 `runs/fyp-profile13-release-20261203/invoke_acceptance.py` 成功；`endpoint-acceptance.json` 保存响应、版本与请求回执。`manage.py status-model` 返回 bootstrap request `deployed`。
- FYP 日更仅将注册项 daily_enabled 设为 true；原 config revision `028e46aecdf160b5af43ba96823ab5a25d8246c812e6513794fb4aacdbc71475` 保持。首个 cutoff 2026-11-30 的 29 天输入（11/2–29 训练、11/30 验证）Manifest/合同 SHA256 预检通过。

## FYP 日更接入与启动修复（2026-12-03）

- AppConfig revision 2 的日更启用事务 COMPLETE，daily_enabled=true；沿用注册时的模型配置摘要，没有变更训练超参数。
- 首次日更任务在下载输入时因新工作目录缺少 s3:ListBucket 失败，未进入训练，已部署的 13 Endpoint 不受影响。IaC PR 1254 仅为 FYP 增加管理工作目录前缀的限定权限；Terraform 6 项测试通过，plan 0 add / 1 change / 0 destroy，DKD apply `dj_13f4c587-4b46-4ca9-b1b7-7b99fb69a19a` succeeded。
- 同时纠正运行时源码摘要：cloud_train 启动校验覆盖 train 下全部 96 个 Python 文件（含 tests），与实际镜像构建上下文逐项一致，摘要为 `38e7e26c18b271b18a85d7555a36f28e247ad985d7a673b432b7817eac316a37`。不能使用排除 tests 的 lineage 摘要。复用已验证镜像，不改变模型实现。
- PR 95 合入 `f50011f`；控制器 ZIP SHA256 `ea4061468cf1c5e9d4f34d0a30822d6de94678c69d160c495e85301d86a76067`，DKD Lambda apply `dj_b076cabc-7422-4f77-9c0a-8c76094f777b` succeeded，实际代码 hash 与期望一致。
- 通过管理器 rebuild / submit 恢复同一 cutoff 2026-11-30，保留失败请求审计记录；恢复 worker `73e513b1da264ca48565fa6d4f51b3fd`，新请求摘要 `4abadf30b01eaabbc8a4b91a74d59c0ce097a7dc0f68927634fd1be6729e28f5`。
- 恢复任务 `doku-daily-mm-fyp-6c0e6a92d79952fc8023f9af33a339952be49453` 在 2026-12-03 15:50:48（Asia/Shanghai）进入 InProgress / Training；`/aws/sagemaker/TrainingJobs` 日志出现 `{"event": "prepare_split", "split": "train"}`，证明已通过配置、源码、锁文件摘要校验并进入训练数据准备。尚未完成本次日更训练，不能据此声称日更训练/发布全周期已完成。
- 复验命令：`manage.py status-model` 显示 registry revision 2、daily_enabled=true、原 13 发布版本仍在线；`progress.py` 返回 Endpoint InService 和 AppConfig COMPLETE；`profile13-retry-status.py` / `profile13-training-logs.py` 保存上述启动状态与日志。证据保存在本地 runs/fyp-profile13-release-20261203，临时只读查询脚本保存在 /private/tmp。
- 最终文档 `git diff --check` 与文档索引链接校验通过。验收截止已确认的 SageMaker Endpoint，不修改 ai-engine 或业务路由。
