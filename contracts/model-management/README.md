# Model management v1

本目录是跨仓JSON合同权威；management runtime进一步执行语义校验。调用方只能通过API发送业务配置，不能传入任意执行角色、网络或任务定义。group为平台受信部署binding，registry为AppConfig运行配置，request为不可变执行快照。

API字段与语义参见Spec042和`recommend_tf/platforms/model_management/api.py`。管理端必须先status读取registry摘要、plan展示差异，再apply相同plan。apply返回pending时重试同一plan，不能重新创建意图。

存量adoption是显式资源所有权交接，不能通过register伪造已有Endpoint。已接管模型仍使用原调用地址。


请求同时包含runtime组快照pin和可选bootstrap_evidence pin。runtime升级不能重新解释旧请求；源run首发固定原始COMMITTED清单，worker验证每个文件摘要。配置摘要使用完整JSON对象的UTF-8 canonical序列化（sort_keys，紧凑分隔符，ensure_ascii=true，拒绝NaN），随后SHA-256。

监控recipe_sha256使用相同序列化：深拷贝config，移除顶层model_name/prepared_identity/export_tasks，移除dataset_config.dataset/execution及split下train_/validation_/test_开头字段；空split移除。其余所有字段保留。collector独立实现该版本化规范，不import训练仓。

### 控制器打包

`scripts/package_model_management.py` 从独立 vendor 目录打包锁定的 boto3、botocore、PyYAML、jsonschema 及其依赖。控制器在接收配置时执行与训练入口相同的校验。旧版只含 AWS SDK 的目录需要重建。请在与目标 Lambda 的 Python 版本和 CPU 架构一致的 Linux 环境中执行以下命令，确保 rpds 原生扩展兼容。

```sh
workdir="$(mktemp -d)"
uv export --project recommend_tf --frozen --no-dev --no-emit-project \
  --prune tensorflow-cpu --prune tensorflow-macos --prune numpy --prune pyarrow --prune psutil \
  --output-file "$workdir/requirements.txt"
python -m pip install --require-hashes --only-binary=:all: --no-compile \
  --target "$workdir/vendor" -r "$workdir/requirements.txt"
python scripts/package_model_management.py --sdk-directory "$workdir/vendor" --output "$workdir/controller.zip"
```

上述 wheel 哈希适用于训练栈锁定的 CPython 3.10。若控制器使用其他 Python 版本，先用同一条 `uv export` 命令加 `--no-hashes` 导出固定版本至 `"$workdir/pins.in"`，再在目标环境用 `uv pip compile --python "$(command -v python)" --generate-hashes "$workdir/pins.in" -o "$workdir/requirements.txt"` 生成并核对目标 wheel 哈希，再执行安装和打包。解压后在目标运行时用 `python -S` 检查控制器入口导入和配置校验。

脚本仅生成确定性 ZIP 和源码清单。worker 继续使用既有 CPU 容器构建。程序升级是平台发布，业务配方不进入构建。
