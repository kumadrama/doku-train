# 验证

本地实现与验证完成；生产发布待执行。

## 本地验证（2026-12-03）

- 13 的118个密封产物文件，239,216,612字节，全部SHA256核验通过；源任务Completed，选择epoch3。
- 新增struct导出与既有推理测试首次11项通过，新增端到端测试补齐显式outputs后2项通过；模型管理与struct导出组合26项通过，新增model-scoped布局校验独立通过。
- 使用13原始冻结源码恢复epoch3，零known、14桶、12桶、乱序标签四个合成输入，与SavedModel的五个输出最大绝对差均0。
- Controller ZIP在python -S隔离环境导入成功，实际13配置校验通过，没有加载NumPy、TensorFlow或PyArrow。
- `make check` 通过：ruff 格式/lint、mypy 70 个源码文件；训练公共测试 329 passed / 3 skipped，TF 测试 347 passed，推理 unittest 37 passed。
- `git diff --check` 通过。生产 Endpoint 与日更接线尚未执行。

证据与脚本：本地 runs/fyp-profile13-release-20261203，不提交模型权重或真实样本。

## 生产发布准备

- PR 91 合入主线 aac8d66；model-management runtime release 的 26 项本地测试通过，保持历史请求的冻结运行时。
- 首次 CodeBuild 原生 amd64 校验 53 项通过，4 项因未打包推理测试 fixture 失败；为 verification stage 补齐该目录，最终 runtime image 不包含该测试目录。模型/训练实现不变。
- FYP IAM 只读 plan：0 add / 2 change / 0 destroy，仅现有任务族 revision 和现有镜像仓库权限。Terraform mock 5 项与资源/存储 Python 3 项测试通过。
