"""Conservative retention inventory. This module never deletes runtime resources."""

from ..sagemaker.publish_model import ReleaseState
from .contracts import binding_for, validate_registry
from .requests import validate_request


def inventory(documents, group, registry):
    validate_registry(registry, group)
    runtimes, images, workers, documents_to_keep = {}, set(), {}, {}

    def retain(reference, value):
        runtimes[reference["sha256"]] = reference
        for item in (reference, value["compatibility"]):
            documents_to_keep[item["uri"]] = item
        images.update(value[stage]["image_uri"] for stage in ("training", "export", "inference"))

    for name, model in registry["models"].items():
        if "runtime_ref" not in model:
            continue
        retain(model["runtime_ref"], model["runtime"])
        documents_to_keep[model["validation_ref"]["uri"]] = model["validation_ref"]
        binding = binding_for(group, name, model)
        state = ReleaseState(documents.s3, binding["state_uri"], group["kms_key"]).value
        for record in [*state["history"], state["active"], state.get("online")]:
            if record and record.get("model_runtime_ref"):
                reference = record["model_runtime_ref"]
                retain(reference, documents.pinned(reference))
    for uri in documents.list("requests/"):
        request, _ = documents.read(uri)
        from .contracts import digest

        if request["schema_version"] != "doku-model-request/v2":
            continue
        request, values = validate_request(
            documents, group, {"uri": uri, "sha256": digest(request)}
        )
        binding = values["binding"]
        if historical := values.get("rollback_evidence"):
            ref = historical["model_runtime_ref"]
            retain(ref, documents.pinned(ref))
        retain(binding["model_runtime_ref"], binding["model_runtime"])
        worker = values["group"]["worker"]
        workers[worker["task_definition"]] = worker["image_uri"]
        images.add(worker["image_uri"])
    # Retain the current orchestrator even before its first request.
    if "image_uri" in group["worker"]:
        workers[group["worker"]["task_definition"]] = group["worker"]["image_uri"]
        images.add(group["worker"]["image_uri"])
    return {
        "schema_version": "doku-model-runtime-references/v1",
        "runtimes": list(runtimes.values()),
        "images": sorted(images),
        "documents": list(documents_to_keep.values()),
        "workers": workers,
        "retention": "all_retained_requests_and_release_history",
        "deletion_enabled": False,
    }
