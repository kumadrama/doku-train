# 验证

2026-12-03 合成诊断 `doku-exp-drama-null-probe-20261203-r2` 已完成：原镜像中 `[未知, 0, 1000]` 毫秒内流时长经原 YAML 计算后，loss 非有限、梯度含 101 个非有限元素；交叉熵前屏蔽零权重目标后 loss 和梯度均有限。全已知对照原实现也为有限。

真实 11/25 日包共 222,751 行；按原 `video_finish_seen > 0` 过滤后 205,988 行，其中 549 行内流时长未知，其余所查目标字段均非 NULL。这里只记录聚合计数，不保存真实样本。

17 日全量只读统计：5,048,366 行原始样本，原过滤后 4,685,791 行，内流时长未知 11,544 行（约 0.246%）；所查完播、非快划、外流时长、进入内流目标在过滤后均无 NULL 或非有限值。训练/验证过滤后分别为 4,482,789 / 203,002 行。

`doku-exp-drama-history-1ep-20261203-r3` 启动时在同一镜像运行 5 项 unittest 回归，全部通过，然后才启动全量训练。Ruff check、format 和 whitespace 检查通过。公共 loss 文件摘要：`9a3459cc7c69e9c1c34f3b7c50826187e6068474387140ea82ba5141e3d1afda`。

重新训练已完成终态验收；首次训练失败不计作通过一个 epoch 验收。r2 启动器混用了包含测试文件的源码摘要与不含测试文件的训练 lineage 摘要，在训练前被校验拒绝；r3 分别固定并核对两种摘要。

PR #90 首轮 CI 的 Idea 发布源码摘要检查发现公共训练源码已变化、清单仍固定旧摘要。使用仓库 `package_source.py --pin` 同步本地发布清单，随后 `python3 -m unittest recommend_tf.inference.tests.test_idea_worker_manifest` 两项通过。仅更新待评审清单，未上传 Idea bundle、注册 ECS 任务或变更线上 Idea 调度。

最终任务 `doku-exp-drama-history-1ep-20261203-r3` 状态 Completed，仅 epoch 1。实际训练 4,482,789 行、验证 203,002 行；训练/验证非空 loss 均有限，COMMITTED 覆盖的 20 个文件 SHA256、checkpoint epoch/identity、配置/输入摘要、原运行时与唯一 loss 补丁均核对通过。原 YAML 特征、目标表达式、权重、模型结构保持不变，未切换生产模型。完整数据侧报告：kumadrama/doku-rec-offline PR #148 的 `drama/docs/2026-12-03-fyp-history-and-epoch-acceptance.md`。

提交 `8582b51` 的全部 CI（make check、构建及静态分析）通过；后续最终结果记录仅修改文档。
