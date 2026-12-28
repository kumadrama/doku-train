"""Immutable model runtimes, independent of the shared orchestration release."""

import copy
import re
from datetime import date

from .contracts import (
    digest,
    exact,
    identifier,
    under,
    validate_content_delivery_prefixes,
)

GROUP = "doku-model-group/v2"
REGISTRY = "doku-model-registry/v2"
REQUEST = "doku-model-request/v2"
RUNTIME = "doku-model-runtime/v1"
IMAGE = r"[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9_./-]+@sha256:[a-f0-9]{64}"


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("explicit SHA256 required")
    return value


def image(value):
    if not isinstance(value, str) or not re.fullmatch(IMAGE, value):
        raise ValueError("immutable ECR image digest required")
    return value


def pin(value, prefixes):
    exact(value, ("uri", "sha256"))
    under(value["uri"], prefixes)
    sha(value["sha256"])
    return value


def positive(value):
    if type(value) is not int or value < 1:
        raise ValueError("positive execution resource required")


CANGEN_ALLOWED_DOKU_ENV = frozenset(
    {
        "DOKU_MAX_BATCH",
        "DOKU_MAX_HISTORY",
        "DOKU_MAX_REQUEST_BYTES",
        "DOKU_CONCURRENCY",
        "DOKU_INFERENCE_TIMEOUT_SECONDS",
        "DOKU_TF_THREADS",
        "DOKU_STARTUP_TIMEOUT_SECONDS",
        "DOKU_MAX_TOP_K",
    }
)


def environment(values, *, allow_cangen_budgets=False):
    if not isinstance(values, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in values.items()
    ):
        raise ValueError("string container environment required")
    allowed_doku = CANGEN_ALLOWED_DOKU_ENV if allow_cangen_budgets else frozenset()
    for k, v in values.items():
        if k in allowed_doku:
            try:
                parsed = int(v)
            except ValueError as exc:
                raise ValueError(f"cangen budget env {k} must be a positive integer") from exc
            if parsed <= 0 or (k == "DOKU_INFERENCE_TIMEOUT_SECONDS" and parsed > 50):
                raise ValueError(f"cangen budget env {k} out of range")
            continue
        if k.startswith(("DOKU_", "AWS_", "PYTHON", "LD_")):
            raise ValueError("reserved container environment override")


def images(runtime):
    return {key: runtime[key]["image_uri"] for key in ("training", "export", "inference")}


def validate_runtime(runtime):
    exact(runtime, ("schema_version", "training", "export", "inference", "compatibility"))
    if runtime["schema_version"] != RUNTIME:
        raise ValueError("unknown model runtime")
    for name in ("training", "export"):
        stage = runtime[name]
        exact(
            stage,
            (
                "image_uri",
                "architecture",
                "source_revision",
                "source_sha256",
                "lock_sha256",
                "entrypoint",
                "config_contract",
                "input_contract",
                "output_contract",
            ),
        )
        image(stage["image_uri"])
        sha(stage["source_sha256"])
        sha(stage["lock_sha256"])
        if not re.fullmatch(r"[a-f0-9]{40}", stage["source_revision"]):
            raise ValueError("full source revision required")
        if stage["architecture"] != "x86_64" or stage["config_contract"] != "doku-tf-config/v1":
            raise ValueError("unsupported CPU runtime/config contract")
        expected = (
            ("doku-tf-cloud-train/v1", "doku-tf-daily-input/v1", "doku-tf-run/v1")
            if name == "training"
            else ("doku-tf-cloud-export/v1", "doku-tf-run/v1", "doku-tf-export/v1")
        )
        if tuple(stage[k] for k in ("entrypoint", "input_contract", "output_contract")) != expected:
            raise ValueError("unsupported model execution contract")
    serving = runtime["inference"]
    exact(
        serving,
        (
            "image_uri",
            "architecture",
            "artifact_contract",
            "inference_protocol",
            "container_environment",
        ),
    )
    image(serving["image_uri"])
    is_cangen = (
        serving["inference_protocol"] == "doku-tf-cangen-request/v1"
        and serving["artifact_contract"] == "doku-tf-cangen-inference/v1"
    )
    if serving["architecture"] != "x86_64" or not (
        (
            serving["inference_protocol"] == "tensorflow-serving/v1"
            and serving["artifact_contract"] in {"doku-tf-inference/v1", "doku-tf-inference/v2"}
        )
        or is_cangen
    ):
        raise ValueError("unsupported inference runtime")
    environment(serving["container_environment"], allow_cangen_budgets=is_cangen)
    from urllib.parse import urlsplit

    reference = runtime["compatibility"]
    exact(reference, ("uri", "sha256"))
    pin(reference, ["s3://" + urlsplit(reference["uri"]).netloc])
    return runtime


def revision(model):
    return digest({k: model[k] for k in ("config", "runtime_ref", "service", "execution")})


def validate_group(group):
    """v2 keeps privileged resources in the group, never algorithm defaults."""
    from .contracts import validate_group as legacy_validate

    exact(
        group,
        (
            "schema_version",
            "environment",
            "region",
            "name",
            "registry",
            "storage_prefix",
            "kms_key",
            "endpoint_prefix",
            "binding_template",
            "worker",
            "data_source",
            "runtime_policy_contract",
            "execution_limits",
        ),
        ("read_prefixes", "resource_manager"),
    )
    if group["schema_version"] != GROUP:
        raise ValueError("explicit isolated task group required")
    policy = group["runtime_policy_contract"]
    exact(policy, ("runtime_prefixes", "validation_prefixes", "image_repositories"))
    for key, values in policy.items():
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(v, str) or not v for v in values)
        ):
            raise ValueError("explicit runtime trust boundary required: " + key)
    limits = group["execution_limits"]
    exact(
        limits,
        (
            "training_instance_types",
            "export_instance_types",
            "inference_instance_types",
            "max_volume_size_gb",
            "max_runtime_seconds",
            "max_inference_instances",
        ),
    )
    for key in ("max_volume_size_gb", "max_runtime_seconds", "max_inference_instances"):
        positive(limits[key])
    for key in ("training_instance_types", "export_instance_types", "inference_instance_types"):
        if (
            not isinstance(limits[key], list)
            or not limits[key]
            or any(
                not isinstance(v, str)
                or not re.fullmatch(r"ml\.(?:c|m|r)[0-9][a-z0-9]*\.[a-z0-9]+", v)
                or "g" in v.split(".")[1]
                for v in limits[key]
            )
        ):
            raise ValueError("explicit CPU instance allowlist required")
    worker = group["worker"]
    exact(worker, ("cluster", "task_definition", "container", "network_configuration", "image_uri"))
    image(worker["image_uri"])
    template = group["binding_template"]
    training = template["training_request"]
    exact(
        training,
        ("RoleArn", "OutputDataConfig"),
        ("VpcConfig", "EnableNetworkIsolation", "EnableInterContainerTrafficEncryption", "Tags"),
    )
    if {
        "image_uri",
        "artifact_contract",
        "inference_protocol",
        "container_environment",
        "instance_type",
        "instance_count",
    } & template["deployment"].keys():
        raise ValueError("group cannot override model inference runtime/resources")
    if {
        "model_runtime",
        "model_runtime_ref",
        "export_job",
        "export_input_layout",
        "item_catalog",
        "outputs",
        "probe",
    } & template.keys():
        raise ValueError("group cannot override model export/service")
    export = template["export_request"]
    exact(export, ("RoleArn", "NetworkConfig"), ("Tags",))
    if export["NetworkConfig"].get("EnableNetworkIsolation") is True:
        raise ValueError("export runtime requires its bounded S3 IO")
    # Reuse stable ownership checks without changing the legacy validator's behavior.
    compatible = copy.deepcopy(group)
    for key in ("runtime_policy_contract", "execution_limits"):
        compatible.pop(key)
    compatible["schema_version"] = "doku-model-group/v1"
    compatible["worker"].pop("image_uri")
    request = compatible["binding_template"]["training_request"]
    request["AlgorithmSpecification"] = {"TrainingImage": worker["image_uri"]}
    request["ResourceConfig"] = {
        "InstanceCount": 1,
        "InstanceType": limits["training_instance_types"][0],
    }
    legacy_validate(compatible)
    return group


def validate_execution(value, group, *, allow_cangen_budgets=False):
    exact(value, ("training", "export", "inference"))
    limits = group["execution_limits"]
    for key in ("training", "export"):
        resource = value[key]
        exact(resource, ("instance_type", "volume_size_gb", "max_runtime_seconds"))
        for field in ("volume_size_gb", "max_runtime_seconds"):
            positive(resource[field])
            if (
                resource[field]
                > limits[
                    "max_volume_size_gb" if field == "volume_size_gb" else "max_runtime_seconds"
                ]
            ):
                raise ValueError("model resource exceeds group budget")
        if resource["instance_type"] not in limits[key + "_instance_types"]:
            raise ValueError("model instance outside group allowlist")
    resource = value["inference"]
    exact(resource, ("instance_type", "instance_count", "container_environment"))
    positive(resource["instance_count"])
    if (
        resource["instance_type"] not in limits["inference_instance_types"]
        or resource["instance_count"] > limits["max_inference_instances"]
    ):
        raise ValueError("inference resource exceeds group allowance")
    environment(resource["container_environment"], allow_cangen_budgets=allow_cangen_budgets)


def validate_model(name, model, group):
    identifier(name)
    exact(
        model,
        (
            "group",
            "config",
            "config_revision",
            "service",
            "daily_enabled",
            "admission",
            "first_cutoff",
            "runtime_ref",
            "runtime",
            "validation_ref",
            "validation",
            "execution",
            "model_revision",
        ),
    )
    if (
        model["group"] != group["name"]
        or model["config"].get("model_name") != name
        or model["config_revision"] != digest(model["config"])
        or model["model_revision"] != revision(model)
    ):
        raise ValueError("model registration revision differs")
    if type(model["daily_enabled"]) is not bool or model["admission"] != "managed":
        raise ValueError("explicit managed admission required")
    date.fromisoformat(model["first_cutoff"])
    window = model["config"]["online_config"]
    positive(window["training_date"])
    if type(window["validation_date"]) is not int or window["validation_date"] < 0:
        raise ValueError("nonnegative integer validation_date required")
    if window["validation_date"] == 0 and (
        "early_stop" in model["config"] or "selection" in model["config"]
    ):
        raise ValueError("validation_date=0 cannot use validation-based early_stop or selection")
    policy = group["runtime_policy_contract"]
    pin(model["runtime_ref"], policy["runtime_prefixes"])
    pin(model["validation_ref"], policy["validation_prefixes"])
    runtime = validate_runtime(model["runtime"])
    pin(runtime["compatibility"], policy["runtime_prefixes"])
    if digest(runtime) != model["runtime_ref"]["sha256"]:
        raise ValueError("runtime snapshot differs from immutable reference")
    if any(v.split("@")[0] not in policy["image_repositories"] for v in images(runtime).values()):
        raise ValueError("runtime image outside trusted repositories")
    receipt = model["validation"]
    exact(
        receipt,
        (
            "schema_version",
            "runtime_sha256",
            "config_revision",
            "service_sha256",
            "training_image",
            "source_sha256",
            "lock_sha256",
            "status",
        ),
    )
    expected = {
        "schema_version": "doku-model-validation/v1",
        "status": "passed",
        "runtime_sha256": model["runtime_ref"]["sha256"],
        "config_revision": model["config_revision"],
        "service_sha256": digest(model["service"]),
        **{k: runtime["training"][k] for k in ("source_sha256", "lock_sha256")},
        "training_image": runtime["training"]["image_uri"],
    }
    if receipt != expected or digest(receipt) != model["validation_ref"]["sha256"]:
        raise ValueError("model validation receipt does not match pinned configuration/runtime")
    is_cangen = runtime["inference"]["artifact_contract"] == "doku-tf-cangen-inference/v1"
    validate_execution(model["execution"], group, allow_cangen_budgets=is_cangen)
    service = model["service"]
    exact(
        service,
        ("outputs", "probe"),
        ("broadcast_feat", "identity_signature", "export_input_layout", "item_catalog"),
    )
    if not service["outputs"] or service["probe"].get("fixture_kind") != "synthetic":
        raise ValueError("explicit outputs and synthetic probe required")
    if service.get("identity_signature", "serving_with_model_version") not in {
        "serving_with_model_version",
        "serving_default",
    }:
        raise ValueError("unsupported identity signature")
    if bool(service.get("export_input_layout")) != (
        runtime["inference"]["artifact_contract"] == "doku-tf-inference/v2"
    ):
        raise ValueError("runtime artifact contract and model layout differ")
    if bool(service.get("item_catalog")) != is_cangen:
        raise ValueError("runtime artifact contract and item_catalog differ")
    if "item_catalog" in service:
        from recommend_tf.train.models.cangen.item_catalog import validate_item_catalog_spec

        validate_item_catalog_spec(service["item_catalog"])
    validate_content_delivery_prefixes(model["config"], group)
    return model


def resolve(documents, group, model):
    """Only server-resolved, digest-checked catalog snapshots enter a registry."""
    policy = group["runtime_policy_contract"]
    for field, prefixes in (
        ("runtime", policy["runtime_prefixes"]),
        ("validation", policy["validation_prefixes"]),
    ):
        reference = pin(model[field + "_ref"], prefixes)
        model[field] = documents.pinned(reference)
    runtime = validate_runtime(model["runtime"])
    proof = documents.pinned(pin(runtime["compatibility"], policy["runtime_prefixes"]))
    if proof != {
        "schema_version": "doku-model-runtime-compatibility/v1",
        "images": images(runtime),
        "status": "passed",
    }:
        raise ValueError("runtime compatibility evidence differs")
    model["model_revision"] = revision(model)
    return model


def binding_for(group, name, model):
    """Assemble resources separately; no group default can replace model images."""
    from .contracts import binding_for as legacy_binding

    validate_group(group)
    validate_model(name, model, group)
    legacy_group = copy.deepcopy(group)
    legacy_group["schema_version"] = "doku-model-group/v1"
    binding = legacy_binding(legacy_group, name, model)
    runtime = model["runtime"]
    training = binding["training_request"]
    resource = model["execution"]["training"]
    training["AlgorithmSpecification"] = {
        "TrainingImage": runtime["training"]["image_uri"],
        "TrainingInputMode": "File",
        "ContainerEntrypoint": ["python", "-m", "recommend_tf.train.cloud_train"],
    }
    training["ResourceConfig"] = {
        "InstanceCount": 1,
        "InstanceType": resource["instance_type"],
        "VolumeSizeInGB": resource["volume_size_gb"],
    }
    training["StoppingCondition"] = {"MaxRuntimeInSeconds": resource["max_runtime_seconds"]}
    training["Environment"] = {
        "DOKU_SOURCE_SHA256": runtime["training"]["source_sha256"],
        "DOKU_LOCK_SHA256": runtime["training"]["lock_sha256"],
    }
    serving = runtime["inference"]
    binding["deployment"].update(
        {
            k: copy.deepcopy(serving[k])
            for k in (
                "image_uri",
                "artifact_contract",
                "inference_protocol",
                "container_environment",
            )
        }
    )
    inference = model["execution"]["inference"]
    if serving["container_environment"].keys() & inference["container_environment"].keys():
        raise ValueError("model cannot override runtime container environment")
    binding["deployment"].update({k: inference[k] for k in ("instance_type", "instance_count")})
    binding["deployment"]["container_environment"].update(inference["container_environment"])
    binding["export_job"] = {
        "request": binding.pop("export_request"),
        "resource": copy.deepcopy(model["execution"]["export"]),
    }
    binding["model_runtime"] = copy.deepcopy(runtime)
    binding["model_runtime_ref"] = copy.deepcopy(model["runtime_ref"])
    binding["managed_model"].update(
        model_revision=model["model_revision"], runtime_ref=model["runtime_ref"]
    )
    from ..sagemaker.runtime_binding import validate_binding

    validate_binding(binding)
    return binding


def check_binding(binding):
    """Reject image drift even when called outside the management worker."""
    runtime = validate_runtime(binding["model_runtime"])
    if digest(runtime) != binding["model_runtime_ref"]["sha256"]:
        raise ValueError("bound model runtime digest differs")
    if (
        binding["training_request"]["AlgorithmSpecification"]["TrainingImage"]
        != runtime["training"]["image_uri"]
    ):
        raise ValueError("training image differs from model runtime")
    for key in ("image_uri", "artifact_contract", "inference_protocol"):
        if binding["deployment"][key] != runtime["inference"][key]:
            raise ValueError("inference binding differs from model runtime")
    for key in ("source_sha256", "lock_sha256"):
        if (
            binding["training_request"]["Environment"]["DOKU_" + key.upper()]
            != runtime["training"][key]
        ):
            raise ValueError("training provenance differs from model runtime")
    return runtime


def verify_worker(ecs, worker, *, task_arn=None):
    if ecs is None:
        raise ValueError("worker identity verification client required")
    definition = ecs.describe_task_definition(taskDefinition=worker["task_definition"])[
        "taskDefinition"
    ]
    containers = [c for c in definition["containerDefinitions"] if c["name"] == worker["container"]]
    if (
        definition["taskDefinitionArn"] != worker["task_definition"]
        or len(containers) != 1
        or containers[0]["image"] != worker["image_uri"]
    ):
        raise ValueError("worker revision/image differs from frozen orchestration")
    if task_arn:
        response = ecs.describe_tasks(cluster=worker["cluster"], tasks=[task_arn])
        tasks = response.get("tasks", [])
        if (
            response.get("failures")
            or len(tasks) != 1
            or tasks[0]["taskDefinitionArn"] != worker["task_definition"]
        ):
            raise ValueError("running worker revision differs")
        containers = [c for c in tasks[0]["containers"] if c["name"] == worker["container"]]
        if (
            len(containers) != 1
            or containers[0].get("imageDigest") != worker["image_uri"].split("@")[1]
        ):
            raise ValueError("running worker image differs")
