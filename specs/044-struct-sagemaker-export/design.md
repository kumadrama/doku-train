# 设计（用户已确认范围）

Source: 用户同意补齐训练仓导出并部署 SageMaker，不包含 ai-engine。

新增显式 export_input_layout：version=padded-struct/v1、array_widths 为完整叶路径到正整数。部署绑定提供，冻结训练配置不改变。13 的 labels/counts width=14。数组发送 dense values 和真实 lengths 两个输入，图内按 lengths 恢复 sparse，保留显式零值与空字符串；不截断。原归一化、标签归并、可信度在原模型图中执行。

结构输入导出 doku-tf-inference/v2、doku-tf-signature/v2，stage=organized_struct_features；v1 原模型行为保持。导出器复用训练字段校验与编码，EVAL 使用原 sparse feed，PREDICT 使用 dense wire 输入，恢复同一 checkpoint 后逐输出 parity。制品记录字段路径、数组宽度、组件和默认值。官方 TFS 无自定义处理器；请求直接提供张量。日更 binding 将同一布局传给 exporter，签名探针由导出合成输入生成。

新增推理能力只修改 doku-train。SageMaker 创建与回滚仍复用现有发布器，新增版本校验。CPU-only；不修改训练数学、已有 Endpoint、ai-engine 或业务流量。

FYP 共享控制器通过随代码打包的 `doku-model-runtime-release/v1` 固定 worker revision、训练镜像 digest 和源码/锁摘要。只覆盖原组同账号/区域/worker family 的代码版本；网络、角色、存储、推理资源仍由原受信组绑定提供。旧请求继续使用冻结 runtime，不重写。IaC 仅补新 worker revision 的 RunTask、训练 ECR 读取权限及管理工作目录的限定 ListBucket 权限；代码版本不迁入 AppConfig 或新增 Terraform 配置。

上述为 Spec 044 已部署实现的当前状态。2026-12-04 用户确认的
[Spec 042 修订](../042-model-management/design.md) 将其目标替换为模型级训练/导出/推理镜像
绑定与共享编排独立升级：运行描述不可变，模型登记引用明确版本，导出从 worker 隔离。
该改造尚未实施；本段的组级覆盖不能作为后续允许改变旧模型新日更镜像的依据。

运行时 `source_sha256` 使用 cloud_train 启动校验口径，覆盖镜像内全部 train/**/*.py（含 tests），路径相对 recommend_tf；训练 lineage 的 source_digest 排除 tests，二者分别记录，不能互换。Source: cloud_train.main / training_pipeline.source_identity。

16 复用主线现有 exporter、worker 和控制器，无需新增运行时能力。显式布局同时声明 profile1/profile2 的 labels 和 buckets 四个数组宽度为 14；使用已冻结 16 配置导出，部署注册配置仅修改 model_name。验收合成输入覆盖两者缺失、仅 profile1、profile2 覆盖不同 profile1、零 known 的非空 profile2、14 桶、乱序标签和 JSON null 回退；与原训练图逐输出核对，再实际 InvokeEndpoint。日更从原训练验证日期的次日开始顺序处理，保留窗口含义。
