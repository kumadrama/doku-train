"""Code-owned runtime pins; platform bindings retain roles, networks and storage."""

import copy
import re

from .contracts import exact, identifier, validate_group


def validate(release):
    if release.get("schema_version") == "doku-model-orchestration-release/v2":
        exact(
            release,
            (
                "schema_version",
                "environment",
                "group",
                "region",
                "worker_task_definition",
                "worker_image",
                "request_contract",
            ),
        )
        from .model_runtime import image

        image(release["worker_image"])
        if release["request_contract"] != "doku-model-request/v2":
            raise ValueError("unsupported request contract")
        if not re.fullmatch(
            r"arn:aws:ecs:[a-z0-9-]+:[0-9]{12}:task-definition/[a-zA-Z0-9_-]+:[1-9][0-9]*",
            release["worker_task_definition"],
        ):
            raise ValueError("immutable worker revision required")
        return release
    exact(
        release,
        (
            "schema_version",
            "environment",
            "group",
            "region",
            "worker_task_definition",
            "training_image",
            "source_sha256",
            "lock_sha256",
        ),
    )
    if release["schema_version"] != "doku-model-runtime-release/v1":
        raise ValueError("unsupported managed runtime release")
    identifier(release["group"])
    for field in ("source_sha256", "lock_sha256"):
        if not isinstance(release[field], str) or not re.fullmatch(r"[0-9a-f]{64}", release[field]):
            raise ValueError("immutable runtime digest required")
    if not re.fullmatch(
        r"arn:aws:ecs:[a-z0-9-]+:[0-9]{12}:task-definition/[a-zA-Z0-9_-]+:[1-9][0-9]*",
        release["worker_task_definition"],
    ):
        raise ValueError("immutable worker revision required")
    if not re.fullmatch(
        r"[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9_./-]+@sha256:[0-9a-f]{64}",
        release["training_image"],
    ):
        raise ValueError("immutable training image required")
    return release


def apply(group, release):
    validate(release)
    if (
        any(release[k] != group[k] for k in ("environment", "region"))
        or release["group"] != group["name"]
    ):
        raise ValueError("runtime release crosses task group")
    isolated = group["schema_version"] == "doku-model-group/v2"
    if isolated != (release["schema_version"] == "doku-model-orchestration-release/v2"):
        raise ValueError("orchestration release and group versions differ")
    previous = group["worker"]["task_definition"]
    desired = release["worker_task_definition"]
    if previous.rsplit(":", 1)[0] != desired.rsplit(":", 1)[0]:
        raise ValueError("runtime release changes worker family")
    image_prefix = previous.split(":")[4] + ".dkr.ecr." + group["region"] + ".amazonaws.com/"
    if not release["worker_image" if isolated else "training_image"].startswith(image_prefix):
        raise ValueError("runtime image crosses account or region")
    result = copy.deepcopy(group)
    result["worker"]["task_definition"] = desired
    if isolated:
        result["worker"]["image_uri"] = release["worker_image"]
        return validate_group(result)
    request = result["binding_template"]["training_request"]
    request["AlgorithmSpecification"]["TrainingImage"] = release["training_image"]
    request.setdefault("Environment", {}).update(
        DOKU_SOURCE_SHA256=release["source_sha256"], DOKU_LOCK_SHA256=release["lock_sha256"]
    )
    return validate_group(result)
