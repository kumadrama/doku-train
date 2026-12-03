# 验证

已完成 13 的 SageMaker 部署验收及 FYP 日更接入；2026-12-04 复查首个日更窗口已完成训练/导出/发布。16 的独立 Endpoint 实际调用验收及日更启用均完成，自动首轮已进入数据准备，详见末节。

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

## 16 profile2 优先独立发布（2026-12-04，已完成验收）

- 来源 `doku-exp-fyp-profile2-main-20261203-4105b335bd8e`，已 Completed，原选模 epoch 3；118 个密封文件、239,658,568 字节全部 SHA256 验证通过。部署配置与冻结配置仅 model_name 不同，名称 `inner_watch_lhuc_profile2_fallback_main`。
- 使用远端 main `9b61153` 的现有 exporter；复用已部署 worker:2 和控制器，不构建新镜像、不改变模型代码。
- 9 组合成输入覆盖双缺失、profile1-only、profile2-only、profile2 覆盖不同 profile1、零 known 的非空 profile2、14 桶、乱序标签及 JSON null 回退。SavedModel 与原冻结源码/epoch 3 训练图的五输出最大绝对差均 0；额外验证分支等价关系及不同画像确实改变预测。
- 本地导出版本 `2989bc2e710daff6fe165533c965d66340f961a255b3ffcd0cc1d33b56ad5ec2`，manifest SHA256 `70c2027fee5013a86220d616852cb4328bcb8270fbdff82b9cfbcf4a490a1346`。
- FYP register plan revision 2→3，仅新增此模型；注册时 daily_enabled=false。计划摘要 `a6f94e4a06960e2b8366649795aada6957ae61b9d178ea1a5d16fbd82e871237`。
- 执行证据：本地 `runs/fyp-profile16-release-20261204/download.py`、主线 `recommend_tf.train.export_model --include-discovery-serving-version`、`verify_export.py` 均通过；`download-receipt.json`、`parity.json` 保存结果。生产验收待下文补充，不将本地通过视为已部署。
- 云端 bootstrap request `a780a47abc41ce1ca3ce7f0c987fd90b19259ddc871d75f2ab556470bb0d28e7`，worker `bbb14e597ede4b17ad5ed35f50aff193`，复用原训练产物完成导出和发布，没有重新训练。
- Endpoint `doku-prod-fyp-inner-watch-lhuc-profile2-fallback-main-91d79f68` 在 2026-12-04 02:52:38（Asia/Shanghai）InService，EndpointConfig `mm-fyp-c8b0ad482a9d50a255a609d3704a702df817fae75d03db5e`。云端版本与上述本地版本一致，管理器状态 deployed。
- 独立真实调用验收时间 2026-12-04 02:54:33（Asia/Shanghai），请求 ID `05319be4-a34f-4608-8c40-e9cce294181d`。9 行、5 个输出头、正确模型版本、全部有限分数；与原训练图参考值在 rtol=1e-5 / atol=1e-6 内一致。`invoke_acceptance.py` 通过，回执在本地 `endpoint-acceptance.json`。
- 注册 AppConfig deployment 4、revision 3 COMPLETE；日更计划仅 `daily_enabled: false→true`，plan SHA256 `d259f4ef4fec6d3d9290a165f7d83eb633047b0c61dceaea13065357986341f8`，revision 3→4，正在按原策略完成观测。
- 首个 cutoff 2026-11-30 的 29 天输入（11/2–29 训练、11/30 验证）Manifest/合同摘要预检通过。13 注册配置逐字段保持不变。
- 发布 worker 两个容器退出码均 0。复查 13 的 cutoff 2026-11-30 已 deployed，在线版本 `e53c57265623ab3cb26f08659093cff41bfc364d9e732a8679f1550f8b0b6a9f`；下一 cutoff 2026-12-01 在训练。此为既有日更自行推进，没有改动 13 的模型配置。
- 首个日更由调度器自动创建，worker `b88bec197a4d44eab7268e9d7dedae3d`，训练任务 `doku-daily-mm-fyp-f3b1d27ab6ee2a615875647008b607f39ef47bd8`。2026-12-04 03:03:18（Asia/Shanghai）检查为 InProgress / Training，日志出现 prepare_split/train，已通过输入下载和启动摘要校验。首轮日更训练尚未完成，当前 Endpoint 继续提供已验收 epoch 3。
- 日更 AppConfig deployment 5、revision 4 COMPLETE，registry SHA256 `7ea40b993ea6b6dbd493f941adeb3c589198e1730cecc035151ff2ca4287e11c`；daily_enabled=true，模型配置 revision `3eb4a2d3363418e554a35ef2c71bc100bb51ac14136081441835b7f7dcebbad9` 保持。SageMaker 约定验收终点和日更接入均完成，不涉及 ai-engine。
- 最终文档 `git diff --check` 通过；6 个文档的 180 个本地索引链接校验通过。本次为配置和发布操作，没有修改训练/导出器代码或重建 Docker。
