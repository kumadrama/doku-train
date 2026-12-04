# 验证

## 2026-12-04 四仓审查与 PR 验证

Source: 用户要求审查四仓改动，确认不会影响已上线模型后提交 PR。审查基线分别为
train `0405a4d`、管理 CLI `64dc180`、IaC `918f758`、monitoring `2ea27a4`；后三仓先同步主干。

审查发现并修复 v2 首发的边界问题：成功源 run 的训练事件可能属于旧配方/登记，不能要求它
等于新请求的身份，也不能冒充新登记的训练。独立导出保留原事件，首发只报告发布；本次请求
实际提交的日更训练继续严格核对并转发训练事件。真实 CPU 独立进程导出用例覆盖两种情况。

| 本轮重新执行 | 结果 |
| --- | --- |
| `UV_NO_SYNC=1 UV_OFFLINE=1 UV_CACHE_DIR=/private/tmp/doku-runtime-uv-cache make check` | 通过：原训练栈 329 passed / 3 既有 skipped，TF 363 passed，推理 38 tests OK；format/lint/type/lock 均通过 |
| `pytest recommend_tf/train/tests/test_runtime_isolation.py`（TF 环境，单线程） | 15 passed，含首发与日更的真实 CPU/独立进程导出 |
| 监控仓 `make test PYTHON=<Python3.12> PROMTOOL=/opt/homebrew/bin/promtool`（PATH 固定 Go 1.26.6） | 完整命令 exit 0：779 项 Python tests OK（1 既有 expected failure）、35 组 pattern 回放、跨语言 fixture、四个 Go 模块 check、33 项 dsh tests 通过 |
| 监控指标专项 `unittest discover -s tests -p 'test*model*metrics*.py'` | 28 tests OK |
| 管理 CLI `python3 -m unittest discover -s tests -v`、ruff、help | 7 tests OK；主干新增 fence-adoption 和 v1 命令保留 |
| IaC fmt、module/DTE/PROD `validate`、`terraform test -json -verbose` | 通过；7 个 mock tests；环境只执行 `init -backend=false` 和 validate，无远程 state |
| 主干模块与本次模块相同 mock 输入的状态对比 | 27 个资源地址完全一致；23 项关键值逐字节一致：组 content/key、registry、全部 IAM policy、调度和 Lambda 制品引用；未启用 isolated_runtime |
| IaC Python 资源/存储测试 | 2 + 1 tests OK |
| controller ZIP 与合同 | 使用锁定 SDK 打包；在源码目录外 `python -S` 从 ZIP 校验 v2 组和登记，无 TensorFlow/NumPy/PyArrow；12 个 schema 与 7 份生成对象通过，195 个本地文档链接/锚点有效 |

证据日志：`/private/tmp/runtime-review-train-full.log`、`runtime-review-isolation.log`、
`runtime-review-monitoring-full.log`、`runtime-review-metrics.log`、`runtime-review-cli.log`；
IaC 基准/本次 mock 的 `-json -verbose` 输出分别为 `runtime-review-iac-baseline.jsonl` 和
`runtime-review-iac-current.jsonl`。比较同名 `registry_discovery_includes_application_resource`
运行的 `test_state.root_module.resources`：地址集合及上述资源的原始字段完全相等。

IaC PR 自动 DTE 只读 plan 显示 `0 add / 1 change / 0 destroy`，仅现有 smoke controller IAM；
其权限定义与主干相同、默认渲染 policy 相同，属于 DTE 现状与主干的已有差异，不是本次新增
镜像/模型变更。PR 工作流跳过 PROD plan。已在 PR 标注，未执行 apply 或合并；不得把检查
成功解释为云端空计划。四仓生产部署清单、envs、运行发布 pin 均未修改；线上 v1 不迁移，
也不宣称其已取得 v2 隔离保证。IaC 的 main 合并仍会进入仓库原有发布流程。

## 2026-12-04 模型运行版本隔离：本地实施

Source: 用户授权“按更新后的 Spec 042 开始实施，不用改动已经推上线的模型”。
本节覆盖本次代码，不沿用下方历史验收数字。四仓在独立工作区修改，未上传镜像或模型、未触发云训练、
未更新 AppConfig/Endpoint/IAM、未改任何 envs 或生产部署清单。现有线上 v1 未迁移，也未被声明为已隔离。

| 验证 | 刚执行结果 |
| --- | --- |
| 训练仓 `UV_NO_SYNC=1 UV_OFFLINE=1 UV_CACHE_DIR=/private/tmp/doku-runtime-uv-cache make check` | 通过：lock、472 文件 format、ruff、70 文件 mypy；原训练栈 329 passed / 3 既有 skipped，TF 362 passed，推理 38 tests OK |
| 最终 `test_runtime_isolation.py test_model_management.py` | 40 passed；全量检查后补强导出来源证据与重试幂等，相关测试最终复跑通过 |
| 单独完整 TF 检查 | 362 passed，268 warnings；312.66 秒，本机结果不作为生产 SLA |
| 管理 CLI `python3 -m unittest discover -s tests -v` | 7 tests OK；runtime 只生成 plan，configure 不接受运行版本参数 |
| 管理 CLI ruff、四仓 diff/索引检查 | ruff 通过；文档本地链接及锚点 195 项通过，diff 无空白错误 |
| 模型监控 `PYTHONPATH=src <Python3.12> -m unittest discover -s tests -p 'test*model*metrics*.py'` | 28 tests OK；同配方运行版本升级与历史重放、伪造 runtime_ref 拒绝 |
| 监控仓全量 `make test` 分阶段补齐 | 773 项 Python 测试通过（1 既有 expected failure）、35 组 pattern 回放及跨语言 fixture 通过；切换指定 Go 1.26.6 后 notifier/investigator/release-observer/deploy-notify 的 check 全通过，dsh-agent/alert 33 tests OK |
| IaC `terraform validate`、`terraform test -no-color`（mock_provider） | validate 通过，7 passed；新 v2 组与原 v1 默认行为均通过，未使用云 backend |
| IaC `python -m unittest discover -s modules/model_management_group/tests -p 'test_resources.py'` | 2 tests OK；Endpoint 自动登记保持原合同 |
| JSON Schema | 全部管理 schema 通过 Draft202012Validator.check_schema，7 份实际生成的 v2 对象（组/登记/请求/runtime/兼容回执/校验回执/导出输入）通过 schema 验证 |

隔离专项命令（使用仓库既有锁定 Python 环境，仅本地）：

```sh
PYTHONPATH=. TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  <TF-python> -m pytest recommend_tf/train/tests/test_runtime_isolation.py \
  recommend_tf/train/tests/test_model_management.py -q -p no:cacheprovider --disable-warnings --tb=short
```

本机测试通过临时工作区中的环境符号链接复用已有依赖，并设置 `UV_NO_SYNC=1`；没有修改锁文件或同步原工作区依赖。
日志保留在本机 `/private/tmp/runtime-train-check.log`、`runtime-focused-final.log`、`runtime-cli-check.log`、
`runtime-iac-check.log`、`runtime-monitoring-check.log` 与各 Go 模块 `runtime-*-check.log`。日志和合成运行产物不进入源码。

监控全量初次在 Go 阶段因默认 go1.27.1 与要求 go1.26.6 不符中断；使用本机缓存的
`golang.org/toolchain@v0.0.1-go1.26.6.darwin-arm64/bin` 补齐 Makefile 剩余检查，未修改 Go 源码/依赖锁。
Terraform 本地 provider 初次受沙箱插件启动限制，允许本地插件执行后 validate/mock 测试通过；
下载的是 AWS provider 6.75.0，未使用环境 backend，也未执行真实 apply。

关键验收对应：

- A1/A2：先登记 A/B→R1，再增加 C→R2 并升级 worker；新一天请求的实际 `CreateTrainingJob`、
  `CreateProcessingJob`、`CreateModel.PrimaryContainer.Image` 分别仍来自各模型固定版本。
- A3/A6：显式 runtime 变更不改变 config_revision，新增 model_revision；普通 configure 保持 runtime_ref；
  原请求保持冻结版本。现有 CAS/槽位/取消/恢复回归通过；实际 worker revision 和镜像 digest 必须匹配。
- A4：真实 CPU 训练 → COMMITTED run → 另一 Python 进程导出/parity → 密封结果 → 原发布器；
  worker 本地 subprocess 被测试替身禁止，仍可完成发布准备。镜像名是合成 digest，未运行云 Docker。
- A5：缺字段、tag、越权仓库、错误校验摘要、源码摘要漂移、公共模板覆盖被拒绝；Processing 请求通过 AWS SDK 参数校验。
- 导出响应丢失先协调原作业；明确失败保留成功 run，`retry-export` 只创建新导出 attempt，重复恢复不重复递增 attempt。
- 历史回滚冻结原发布证据，核对旧 EndpointConfig、实际 Model 镜像和模型包；runtime_references 同时保护旧/新版本及 worker。
- A7/R20：按用户指示延后，未读写两个 profile 的生产状态或执行任何迁移。
- A8：受信目录与校验回执引用驱动登记，API 不逐模型生成代码或任务定义；无运行目录/镜像删除器，保守保护全部留存引用。

旧 Idea 清单的源码 pin 保持不变。其测试原来要求源码 HEAD 必须等于生产清单 pin，会迫使任何公共代码变化
修改旧发布清单；现改为验证清单 digest/key 自洽、保持原 worker 身份，并新增“源码不匹配时打包失败且不修改
清单”的测试。源码包确定性和测试文件不影响打包的原回归仍保留；本轮未执行 `package_source.py --pin`。

云端 Processing 网络/IAM、实际镜像兼容组合、官方推理容器运行及部署后自然日更仍需另行授权验收。
本地通过不代表已启用生产隔离。

## 2026-12-04 模型运行版本隔离：文档阶段

Source: 用户要求先更新 Spec 042 需求和设计，保证新模型上线及 worker 升级不改变旧模型
绑定的训练、导出、推理镜像。本文后续各节是原有实现/部署的历史证据。

本轮只修订需求、设计、关联架构与文档索引，并标注 Spec 044 组级覆盖的现状与新目标。
没有修改 schema 或运行代码，没有构建镜像、启动训练、更新模型登记或生产资源。
新增需求 R11–R21、验收 A1–A8 均为待实现目标；旧测试中“升级 worker 后旧请求使用原版本”
不能证明旧模型新一天请求也已隔离。新的实现任务和执行证据后续单独补充。

本轮执行结果：`git diff --check` 通过；以下相对链接与变更范围检查通过，7 个 Markdown
文件、195 个本地链接（包含 AGENTS.md 的全部索引链接），文件目标与锚点有效。未运行代码测试，
因为本轮没有运行逻辑变更。

```sh
git diff --check
python3 - <<'PY'
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

changed = subprocess.check_output(['git', 'diff', '--name-only'], text=True).splitlines()
assert changed and all(name.endswith('.md') for name in changed), changed
checked = 0
for name in changed:
    source = Path(name)
    content = re.sub(r'```.*?```', '', source.read_text(), flags=re.S)
    for destination in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', content):
        link = urlsplit(destination.strip('<>'))
        if link.scheme or link.netloc:
            continue
        target = source.parent / unquote(link.path) if link.path else source
        assert target.exists(), (name, destination)
        if link.fragment:
            headings = re.findall(r'^#{1,6}\s+(.+)$', target.read_text(), flags=re.M)
            anchors = {re.sub(r'[^\w\- ]', '', h.lower()).replace(' ', '-') for h in headings}
            assert unquote(link.fragment) in anchors, (name, destination)
        checked += 1
print(f'PASS: {len(changed)} Markdown files; {checked} local links; fragments valid')
PY
```

## 原实现验证记录

Source: 2026-11-26在四个隔离worktree执行的本地检查。所有AWS交互测试使用fake/stub或Terraform mock；没有启动云训练、上传制品、apply基础设施、更新线上Endpoint、切换AB或接管生产模型。

## 实现与证据

| 需求 | 验证入口 | 结果 |
| --- | --- | --- |
| 新配置仅影响新请求；冻结runtime/数据/源run | `recommend_tf/train/tests/test_model_management.py` | 旧配置保持1轮，新请求15轮；升级worker后旧请求仍使用原revision；首发COMMITTED inventory冻结 |
| 重复/并发/取消/重建/恢复 | 同上 | 同日唯一槽位、cancel与launch互斥、同模型先后请求串行、响应丢失复用token、失败重建解除旧gate、优雅暂停恢复、失败终态仍可显式重建 |
| AppConfig CAS | 同上 + 既有inference/tests | hosted version响应丢失后同计划恢复；一次deployment；过期计划拒绝 |
| 固定Endpoint服务合同 | 同上真实CPU smoke + 既有daily publication测试 | 实际训练、封存、下载、导出及身份signature通过；合同变化在Endpoint更新前拒绝 |
| 存量接管 | 同上 | 旧入口暂停后等待明确重试窗口；abort恢复旧入口并重置等待；接管后原state及Endpoint配置未变；激活后不能abort |
| 统一CLI与skill | doku-rec-deploy `tests/test_model_manage.py` | 6项通过；账号或远端环境不符时禁止变更，配置只生成plan，批量pending不推进下一模型 |
| 多配方监控与历史重放 | doku-monitoring `test_managed_model_metrics` + `test_model_metrics` | 14项通过；新旧配方并存，旧事件不回退目录；可信接管允许worker family转换；伪造组/摘要/配方被拒绝 |
| 资源与权限 | doku-iac `modules/model_management_group/tests` | Terraform validate通过、1个mock plan通过、2个资源登记测试通过；默认暂停、独立Endpoint前缀、无内嵌模型配方 |

## 命令及结果

训练仓原有统一入口已执行：`UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/model-management-uv-cache UV_OFFLINE=1 make check`。复用本机已锁定的Python环境，避免改动依赖。

- lock检查通过；ruff lint/format通过（最终445个Python文件）；mypy通过（70个source files）。
- 原训练栈：`pytest recommend/train/tests -q -m "not performance"`，329 passed、3 skipped。
- TF完整栈：`make tf-check`，283 passed；后续恢复边界补测使用下列管理测试，最终22 passed。
- 推理完整栈：`python -m unittest discover -s recommend_tf/inference/tests -p 'test_*.py' -q`，最终37 tests、OK。
- 管理最终测试：`PYTHONPATH=. TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 <TF-python> -m pytest recommend_tf/train/tests/test_model_management.py -q --disable-warnings --tb=short`，22 passed。
- 初次make check发现Idea共享worker源摘要需要更新；用`python3 idea-mapped-daily/build/package_source.py --pin`更新本地清单后，完整TF/推理检查通过。源bundle摘要：`fcb8c56f1359781a97f4b2fdaa3d833c1dedd9062ee03476920b7abbba6b3424`。这只是待发布清单，不代表已上传/部署。
- 四份JSON Schema通过Draft202012Validator.check_schema；文档相对链接与`git diff --check`通过。

控制器使用锁定boto3/botocore 1.43.120及其依赖，在隔离目录两次调用`scripts/package_model_management.py`。两个ZIP相同，SHA-256：`03855a8832546cd4a11e21551be731aac932ac5b2e075c441c5dd46ca9bf94e5`。解压后以`python -S`仅从制品导入API，通过SDK的AppConfig LatestVersionNumber CAS字段校验，且未加载TensorFlow/NumPy/PyArrow。制品只保留本地，不随源码提交。

管理仓：`python3 -m unittest discover -s tests -v`，6 tests、OK；新增skill和更新的部署skill通过skill-creator quick_validate，CLI ruff通过。

监控仓执行`make test PYTHON=<Python3.12> PROMTOOL=/opt/homebrew/bin/promtool`：766项Python测试通过（含1个已有expected failure），35组pattern回放通过，跨语言fixture生成无diff。随后Go阶段因本机默认Go版本不符中断；切换仓库要求的Go 1.26.6后，按Makefile顺序补齐notifier/investigator/release-observer/deploy-notify全部`make check`与dsh-agent/alert `make test`（33 tests、OK）。notifier缺失的CloudWatch v1.70.0依赖因官方代理/GitHub连接失败，改用公开Go镜像下载同一锁定版本，go.sum未改且`go mod verify`通过。未改这些无关Go模块源码。collector最后增补的历史重放用例独立复跑，14项通过。

IaC：`terraform -chdir=modules/model_management_group validate`、`terraform ... test`均通过（mock AWS，1 passed）；`python3 -m unittest discover -s modules/model_management_group/tests -v`，2 tests、OK。模块未在任何环境实例化。

## 尚未执行的生产验收

- 共享控制器、worker和资源登记器发布；collector组级接线；DTE真实AWS训练/推理闭环。
- 审查实际IAM、网络、旧target及重试窗口；PROD部署计划与授权。
- FYP/Idea各一例接管及下一次真实日更观察，再批量接管。

本地测试验证代码行为，不能证明AWS配额、实际网络、角色授权或现有生产状态；这些属于上述后续部署验收。

## 2026-11-26 生产预检补充

用户授权部署与接管；线上资源事实及未部署原因见 [生产记录](production-rollout.md)。
新增接管校验：精确 legacy Endpoint/role 保留、拒绝未登记角色/通配 Endpoint，以及 Idea 旧 monitoring 身份兼容。
`python -m pytest recommend_tf/train/tests/test_model_management.py -q --disable-warnings`：24 passed。
`ruff check`（contracts/adoption/tests）：通过。IaC group mock tests：2 passed；无 AWS 资源变更。
生产 DKD plan 在解析 GitHub main 时 EOF，未创建云端 job；不将本地 mock 作为生产验收。
