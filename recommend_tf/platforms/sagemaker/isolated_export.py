"""Durable Processing jobs for model-owned exporters; no local model execution."""

import copy
import json

from recommend_tf.platforms.model_management.contracts import canonical, digest
from recommend_tf.platforms.model_management.model_runtime import check_binding, images
from recommend_tf.train.comm.artifact_integrity import checksum

from .publish_model import contains, describe, immutable_put, publish_package, read


def prepare(s3, binding, active, config, work, evidence=None):
    runtime = check_binding(binding)
    inventory = (
        active.get("export_run_inventory")
        or evidence
        or json.loads(read(s3, active["run_uri"].rstrip("/") + "/COMMITTED.json")[0])
    )
    if inventory.get("version") != "doku-tf-run/v1":
        raise ValueError("sealed training inventory required")
    prefix = (
        binding["work_prefix"].rstrip("/")
        + "/"
        + active["operation"]
        + "/export/"
        + str(active.get("export_attempt", 0))
    )
    payload = {
        "schema_version": "doku-model-export-request/v1",
        "runtime": runtime,
        "runtime_sha256": binding["model_runtime_ref"]["sha256"],
        "config": config,
        "service": {
            "outputs": binding["outputs"],
            "probe": binding["probe"],
            "identity_signature": binding["managed_model"]["identity_signature"],
            **{k: binding[k] for k in ("export_input_layout", "item_catalog") if k in binding},
            **{
                k: binding["managed_model"][k]
                for k in ("broadcast_feat",)
                if k in binding["managed_model"]
            },
        },
        "run_uri": active["run_uri"],
        "run_inventory": inventory,
        "cutoff": active["cutoff"],
        "verify_selection": bool(binding.get("verify_selection") and "training_request" in active),
        "output_prefix": prefix + "/result",
        "kms_key": binding["kms_key"],
        "download_limit_bytes": binding["download_limit_bytes"],
        **({"item_catalog": binding["item_catalog"]} if "item_catalog" in binding else {}),
    }
    path = work / "export-request.json"
    path.write_bytes(canonical(payload))
    uri = prefix + "/input/request.json"
    immutable_put(s3, uri, path, binding["kms_key"])
    resource = binding["export_job"]["resource"]
    request = copy.deepcopy(binding["export_job"]["request"])
    request.update(
        ProcessingJobName=binding.get("job_name_prefix", "doku-daily-")
        + "export-"
        + digest(payload)[: min(40, 56 - len(binding.get("job_name_prefix", "doku-daily-")))],
        AppSpecification={
            "ImageUri": runtime["export"]["image_uri"],
            "ContainerEntrypoint": ["python", "-m", "recommend_tf.train.cloud_export"],
            "ContainerArguments": [
                "--request",
                "/opt/ml/processing/request/request.json",
                "--sha256",
                digest(payload),
            ],
        },
        ProcessingInputs=[
            {
                "InputName": "request",
                "S3Input": {
                    "S3Uri": uri,
                    "LocalPath": "/opt/ml/processing/request",
                    "S3DataType": "S3Prefix",
                    "S3InputMode": "File",
                    "S3DataDistributionType": "FullyReplicated",
                },
            }
        ],
        ProcessingResources={
            "ClusterConfig": {
                "InstanceCount": 1,
                "InstanceType": resource["instance_type"],
                "VolumeSizeInGB": resource["volume_size_gb"],
            }
        },
        StoppingCondition={"MaxRuntimeInSeconds": resource["max_runtime_seconds"]},
        Environment={"TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1"},
    )
    return request, {"uri": uri, "sha256": digest(payload)}, payload["output_prefix"]


def advance(
    s3, sm, state, binding, config, work, *, evidence=None, policy=None, model_publication=None
):
    from .daily_pipeline import fetch_run

    runtime = check_binding(binding)
    active = state.value["active"]
    if active["stage"] == "trained":
        if policy and not policy.allowed("publication"):
            return "deferred_publication"
        request, pin, prefix = prepare(s3, binding, active, config, work, evidence)
        active.update(
            stage="exporting",
            export_retry_pending=False,
            export_request=request,
            export_input=pin,
            export_prefix=prefix,
            model_runtime_ref=binding["model_runtime_ref"],
            runtime_images=images(runtime),
            model_revision=binding["managed_model"]["model_revision"],
        )
        state.save()  # Durable intent before any create API.
    request = active["export_request"]
    if request["AppSpecification"]["ImageUri"] != runtime["export"]["image_uri"]:
        raise ValueError("export request differs from frozen runtime")
    observed = describe(
        sm, "describe_processing_job", ProcessingJobName=request["ProcessingJobName"]
    )
    if observed is None:
        if policy and not policy.allowed("publication"):
            return "deferred_publication"
        sm.create_processing_job(**request)
        return "pending"
    if any(not contains(observed.get(k), v) for k, v in request.items() if k != "Tags"):
        raise ValueError("export job identity differs")
    status = observed["ProcessingJobStatus"]
    if status in {"Failed", "Stopped"}:
        active.update(stage="export_failed", failure_reason=status)
        state.save()
        return "export_failed"
    if status != "Completed":
        return "pending"
    # A resumed worker downloads the original sealed output, never reruns its own exporter.
    result = json.loads(read(s3, active["export_prefix"] + "/COMMITTED.json")[0])
    input_payload = json.loads(read(s3, active["export_input"]["uri"])[0])
    if digest(input_payload) != active["export_input"]["sha256"]:
        raise ValueError("frozen export input changed")
    if (
        result.get("version") != "doku-tf-export/v1"
        or result.get("request_sha256") != active["export_input"]["sha256"]
        or result.get("runtime_sha256") != binding["model_runtime_ref"]["sha256"]
        or result.get("export_image") != runtime["export"]["image_uri"]
        or result.get("provenance")
        != {k: runtime["export"][k] for k in ("source_sha256", "lock_sha256")}
        or result.get("source_run")
        != {"uri": active["run_uri"], "inventory_sha256": digest(input_payload["run_inventory"])}
    ):
        raise ValueError("export completion evidence differs")
    # Bootstrap keeps the source run's original training identity. Its metrics must
    # not be attributed to this registration or prevent an otherwise valid export.
    if (
        "training_request" in active
        and binding.get("monitoring")
        and result.get("monitoring_event")
    ):
        from recommend_tf.platforms.monitoring.report_metrics import put_event

        event = result["monitoring_event"]
        if (
            event["model_name"] != binding["model_name"]
            or event["run_uri"] != active["run_uri"]
            or event.get("managed_model") != binding["managed_model"]
        ):
            raise ValueError("sealed monitoring event differs from frozen request")
        put_event(s3, event, binding["monitoring"])
    output = work / "package"
    fetch_run(
        s3,
        active["export_prefix"],
        output,
        binding["download_limit_bytes"],
        result,
        contract="doku-tf-export/v1",
    )
    (
        output / "COMMITTED.json"
    ).unlink()  # Transport seal is retained in state, outside the canonical inference package.
    manifest = json.loads((output / "manifest.json").read_text())
    signature = json.loads((output / "signature.json").read_text())
    if (
        manifest["version"] != runtime["inference"]["artifact_contract"]
        or signature.get("output_units") != binding["outputs"]
        or set(signature.get("outputs", {})) != set(binding["outputs"])
    ):
        raise ValueError("export output differs from bound inference contract")
    export_digest = checksum(output / "manifest.json")
    if active.get("export_manifest_sha256", export_digest) != export_digest:
        raise ValueError("export result changed during recovery")
    active.update(
        model_version=manifest["model_version"],
        export_manifest_sha256=export_digest,
        export_evidence=result,
        stage="exported",
    )
    state.save()
    active["model_uri"] = publish_package(
        s3,
        output,
        binding["model_prefix"],
        binding["kms_key"],
        inference_protocol=runtime["inference"]["inference_protocol"],
    )
    if model_publication:
        model_publication.prepare(state, output, work)
    active["stage"] = "uploaded"
    state.save()
    return "uploaded"
