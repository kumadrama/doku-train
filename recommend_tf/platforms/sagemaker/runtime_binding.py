"""Pure validation of platform resources before a job is admitted."""

from recommend_tf.inference import official
from recommend_tf.train.comm.export_tasks import export_outputs


def validate_binding(binding, config=None):
    if "model_runtime" in binding:
        from ..model_management.model_runtime import check_binding

        check_binding(binding)
        config = None  # Model semantics were validated in the pinned training runtime.
    if "export_input_layout" in binding:
        from recommend_tf.inference.input_layout import validate

        validate(binding["export_input_layout"])
        if binding["deployment"].get("artifact_contract") != "doku-tf-inference/v2":
            raise ValueError("structured export requires artifact contract v2")
    for name in (
        "environment",
        "region",
        "ecs_cluster",
        "state_uri",
        "work_prefix",
        "model_prefix",
        "kms_key",
    ):
        if not isinstance(binding.get(name), str) or not binding[name]:
            raise ValueError("explicit platform binding required: " + name)
    if "executor_stop_events" in binding:
        evidence = binding["executor_stop_events"]
        if (
            not ("idea_appconfig" in binding or "managed_model" in binding)
            or not isinstance(evidence, dict)
            or any(
                not isinstance(evidence.get(name), str) or not evidence[name]
                for name in ("log_group", "cluster_arn", "task_group")
            )
        ):
            raise ValueError("explicit Idea executor stop event binding required")
    for name in (
        "poll_seconds",
        "max_wait_seconds",
        "download_limit_bytes",
        "export_timeout_seconds",
    ):
        if type(binding.get(name)) is not int or binding[name] <= 0:
            raise ValueError("positive execution budget required: " + name)
    deployment = binding["deployment"]
    if "item_catalog" in binding:
        from recommend_tf.train.models.cangen.item_catalog import validate_item_catalog_spec

        validate_item_catalog_spec(binding["item_catalog"])
    if deployment.get("inference_protocol") == "doku-tf-cangen-request/v1":
        from ..model_management.model_runtime import CANGEN_ALLOWED_DOKU_ENV, environment

        if deployment.get("artifact_contract") != "doku-tf-cangen-inference/v1":
            raise ValueError(
                "cangen serving requires doku-tf-cangen-inference/v1 artifact_contract"
            )
        if "item_catalog" not in binding:
            raise ValueError("cangen serving requires item_catalog binding")
        env = deployment.get("container_environment")
        environment(env, allow_cangen_budgets=True)
        missing_env = CANGEN_ALLOWED_DOKU_ENV - set(env)
        if missing_env:
            raise ValueError(
                "cangen deployment missing required budget env: " + str(sorted(missing_env))
            )
        probe_request = binding["probe"].get("request")
        if (
            not isinstance(probe_request, dict)
            or probe_request.get("schema_version") != "doku-tf-cangen-request/v1"
        ):
            raise ValueError("cangen probe requires doku-tf-cangen-request/v1 request")
        top_k = probe_request.get("top_k")
        max_top_k = int(env["DOKU_MAX_TOP_K"])
        if type(top_k) is not int or not 1 <= top_k <= max_top_k:
            raise ValueError("cangen probe top_k outside configured DOKU_MAX_TOP_K")
        instances = probe_request.get("instances")
        if (
            not isinstance(instances, list)
            or not instances
            or any(not isinstance(row, dict) for row in instances)
            or (
                "expected_rows" in binding["probe"]
                and len(instances) != binding["probe"]["expected_rows"]
            )
        ):
            raise ValueError("cangen probe requires non-empty instances matching expected_rows")
        req_tasks = probe_request.get("tasks")
        if req_tasks is not None and (
            not isinstance(req_tasks, list)
            or not req_tasks
            or len(set(req_tasks)) != len(req_tasks)
            or not set(req_tasks) <= set(binding["outputs"])
        ):
            raise ValueError("cangen probe tasks must be a valid subset of outputs")
    elif official.protocol(deployment) == official.PROTOCOL:
        # Reject legacy/hook environment settings before any training is submitted.
        # The placeholder digest is used only for validation, never deployment.
        official.environment(deployment, "0" * 64)
        probe_request = binding["probe"]["request"]
        if probe_request.get("signature_name") != "serving_default" or not probe_request.get(
            "inputs"
        ):
            raise ValueError("official probe requires prepared tensors")
    if (
        type(deployment["instance_count"]) is not int
        or deployment["instance_count"] < 1
        or deployment["instance_type"].startswith(("ml.p", "ml.g", "ml.inf", "ml.trn"))
    ):
        raise ValueError("explicit positive CPU inference capacity required")
    if config is not None and "export_tasks" in config:
        export_outputs(config, binding.get("outputs", {}))
    elif set(binding["probe"]["tasks"]) != set(binding["outputs"]):
        raise ValueError("probe must verify all configured primary tasks")
    if binding["probe"].get("fixture_kind") != "synthetic":
        raise ValueError("deployment probe must be explicitly synthetic")
