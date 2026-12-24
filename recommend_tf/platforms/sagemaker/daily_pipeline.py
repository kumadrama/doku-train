"""One-shot ECS orchestrator. Explicit bindings only; never starts a local timer."""

import argparse
import copy
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from recommend_tf.inference import official
from recommend_tf.train.comm.artifact_integrity import checksum
from recommend_tf.train.comm.datasvr.daily_dataset import freeze
from recommend_tf.train.comm.datasvr.daily_window import split_cutoff
from recommend_tf.train.comm.early_stop import validate_early_stop
from recommend_tf.train.comm.export_tasks import publication_outputs

from .monitoring_context import attach_context, validate_environment
from .operation_identity import operation_identity
from .publish_model import (
    CANGEN_PROTOCOL,
    ReleaseState,
    _resolve_protocol,
    contains,
    deploy_step,
    describe,
    immutable_put,
    location,
    publish_package,
    read,
    request_rollback,
    rollback_step,
    verify_probe,
)
from .runtime_binding import validate_binding


def fetch_run(s3, prefix, target, limit, evidence=None, *, contract="doku-tf-run/v1"):
    """Fetch the checksum inventory first; refuse traversal and bound local disk use."""
    if evidence is None:
        body, _ = read(s3, prefix.rstrip("/") + "/COMMITTED.json")
        record = json.loads(body)
    else:
        record = evidence
        body = json.dumps(record, sort_keys=True).encode()
    if record.get("version") != contract:
        raise ValueError("successful sealed training output required")
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=False)
    used = 0
    for name, expected in record["files"].items():
        path = target / name
        if not path.resolve().is_relative_to(target) or Path(name).is_absolute():
            raise ValueError("invalid artifact path")
        bucket, key = location(prefix.rstrip("/") + "/" + name)
        response = s3.get_object(Bucket=bucket, Key=key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with response["Body"] as stream, path.open("xb") as out:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                used += len(chunk)
                if used > limit:
                    raise ValueError("run download exceeds explicit disk budget")
                out.write(chunk)
        if checksum(path) != expected:
            raise ValueError("downloaded training output checksum differs")
    (target / "COMMITTED.json").write_bytes(body)


def freeze_input(config, ready, target, binding, s3):
    source = binding.get("data_source", {"freeze": "ready_manifest"})
    if source["freeze"] == "ready_manifest":
        return freeze(config, ready, target)
    if source["freeze"] == "idea_mapped":
        from .idea_mapped_input import freeze as freeze_mapped

        return freeze_mapped(s3, config, ready, source, target)
    raise ValueError("unknown data_source.freeze")


def prepare_job(s3, config, ready, binding, operation, work):
    if "model_runtime" in binding:
        from ..model_management.model_runtime import check_binding

        check_binding(binding)
    frozen = work / "frozen"
    resolved = freeze_input(config, ready, frozen, binding, s3)
    prefix = binding["work_prefix"].rstrip("/") + "/" + operation
    manifest_uri = prefix + "/daily/input/manifest.json"
    resolved["dataset_config"]["dataset"] = {"manifest_uri": manifest_uri}
    record_path = frozen / "input/record.json"
    record = json.loads(record_path.read_text())
    record["manifest_uri"] = manifest_uri
    record_path.write_text(json.dumps(record, sort_keys=True))
    config_path = frozen / "config.json"
    config_path.write_text(json.dumps(resolved, sort_keys=True))
    for path in sorted((frozen / "input").rglob("*")):
        if path.is_file():
            immutable_put(
                s3,
                prefix + "/daily/input/" + path.relative_to(frozen / "input").as_posix(),
                path,
                binding["kms_key"],
            )
    immutable_put(s3, prefix + "/daily/config.json", config_path, binding["kms_key"])
    immutable_put(s3, prefix + "/ready.json", frozen / "ready.json", binding["kms_key"])
    request = copy.deepcopy(binding["training_request"])
    if (
        request["ResourceConfig"].get("InstanceCount") != 1
        or not request["AlgorithmSpecification"]["TrainingImage"]
    ):
        raise ValueError("single instance explicit training image required")
    instance = request["ResourceConfig"]["InstanceType"]
    if instance.startswith(("ml.p", "ml.g", "ml.trn", "ml.inf")):
        raise ValueError("daily training requires CPU")
    if "@sha256:" not in request["AlgorithmSpecification"]["TrainingImage"]:
        raise ValueError("training image must be immutable")
    name_prefix = binding.get("job_name_prefix", "doku-daily-")
    request["TrainingJobName"] = name_prefix + operation[: min(40, 63 - len(name_prefix))]
    run_uri = (
        (binding["runs_prefix"].rstrip("/") + "/" + request["TrainingJobName"] + "/live")
        if "runs_prefix" in binding
        else prefix + "/run"
    )
    if "runs_prefix" in binding:
        request["OutputDataConfig"]["S3OutputPath"] = run_uri.rsplit("/", 1)[0] + "/artifacts/"
    if any(c["ChannelName"] == "daily" for c in request.get("InputDataConfig", [])):
        raise ValueError("daily channel is reserved")
    request.setdefault("InputDataConfig", []).append(
        {
            "ChannelName": "daily",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": prefix + "/daily/",
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
            "InputMode": "File",
        }
    )
    request.setdefault("Environment", {}).update(
        {
            "DOKU_MODE": "daily",
            "DOKU_CONFIG": "/opt/ml/input/data/daily/config.json",
            "DOKU_CONFIG_SHA256": checksum(config_path),
            "DOKU_FROZEN_INPUT": "/opt/ml/input/data/daily/input",
            "DOKU_CUTOFF": ready["cutoff"],
            "DOKU_RUN_ROOT": "/opt/ml/work/run",
            "DOKU_ARTIFACT_URI": run_uri,
            "DOKU_KMS_KEY": binding["kms_key"],
        }
    )
    if binding.get("monitoring"):
        from recommend_tf.platforms.monitoring.report_metrics import monitoring_outputs

        outputs, mapping = monitoring_outputs(config, binding)
        context = {key: binding[key] for key in ("environment", "region")}
        context["model_name"] = binding.get("model_name") or config["model_name"]
        if "task_family" in binding["monitoring"]:
            context["task_family"] = binding["monitoring"]["task_family"]
        context["outputs"] = outputs
        context["training_job_name"] = request["TrainingJobName"]
        context["deployment"] = {"endpoint_name": binding["deployment"]["endpoint_name"]}
        context["monitoring"] = {"metric_mapping": mapping}
        if "managed_model" in binding:
            context["managed_model"] = binding["managed_model"]
        attach_context(
            s3, request, context, prefix=prefix + "/daily", work=work, kms_key=binding["kms_key"]
        )
    for name in ("DOKU_SOURCE_SHA256", "DOKU_LOCK_SHA256"):
        if not request["Environment"].get(name):
            raise ValueError("training image provenance required: " + name)
    validate_environment(request)
    return request, run_uri


def step(
    s3,
    sm,
    runtime,
    state,
    config,
    ready,
    binding,
    *,
    work,
    bootstrap_run=None,
    bootstrap_evidence=None,
    policy=None,
    model_publication=None,
):
    active = state.value["active"]
    stage = active["stage"]
    if stage == "claimed":
        if not bootstrap_run and policy and not policy.allowed("training"):
            return "deferred_training"
        if bootstrap_run:
            active.update(stage="trained", run_uri=bootstrap_run)
        else:
            try:
                request, run_uri = prepare_job(
                    s3, config, ready, binding, active["operation"], work
                )
            except ValueError as error:
                # No training API call is possible before the durable training stage.
                active.update(stage="input_failed", error_type=type(error).__name__)
                state.save()
                return "input_failed"
            active.update(stage="training", training_request=request, run_uri=run_uri)
        state.save()
    return advance_release(
        s3,
        sm,
        runtime,
        state,
        binding,
        work=work,
        config=config,
        evidence=bootstrap_evidence,
        policy=policy,
        model_publication=model_publication,
        selection_options=validate_early_stop(config)
        if binding.get("verify_selection") and not bootstrap_run and "model_runtime" not in binding
        else None,
    )


def training_job_matches(observed, request):
    """DescribeTrainingJob omits tags and can add defaults to the frozen request."""
    return all(contains(observed.get(k), v) for k, v in request.items() if k != "Tags")


def advance_release(
    s3,
    sm,
    runtime,
    state,
    binding,
    *,
    work,
    config,
    evidence=None,
    policy=None,
    broadcast_feat=None,
    selection_options=None,
    model_publication=None,
):
    active = state.value["active"]
    isolated = "model_runtime" in binding
    if isolated:
        from ..model_management.model_runtime import check_binding, images

        model_runtime = check_binding(binding)
        active.update(
            model_runtime_ref=binding["model_runtime_ref"],
            runtime_images=images(model_runtime),
            model_revision=binding["managed_model"]["model_revision"],
        )
    if active["stage"] == "training":
        request = active["training_request"]
        if (
            isolated
            and request["AlgorithmSpecification"]
            != binding["training_request"]["AlgorithmSpecification"]
        ):
            raise ValueError("training request differs from frozen model runtime")
        observed = describe(sm, "describe_training_job", TrainingJobName=request["TrainingJobName"])
        if observed is None:
            if policy and not policy.allowed("training"):
                return "deferred_training"
            validate_environment(request)
            sm.create_training_job(**request)
            return "pending"
        # Reconcile deterministic names against the actual submitted configuration.
        if not training_job_matches(observed, request):
            raise ValueError("training job identity differs")
        if observed["TrainingJobStatus"] in {"Failed", "Stopped"}:
            active.update(stage="training_failed", failure_reason=observed["TrainingJobStatus"])
            state.save()
            return active["stage"]
        if observed["TrainingJobStatus"] != "Completed":
            return "pending"
        active["stage"] = "trained"
        if "TrainingEndTime" in observed:
            active["training_completed_at_ms"] = int(observed["TrainingEndTime"].timestamp() * 1000)
        state.save()
    managed = binding.get("managed_model")
    fixed_idea = binding.get("idea_appconfig", {}).get("fixed_endpoint") is True
    managed_default = managed and managed["identity_signature"] == "serving_default"
    if fixed_idea and model_publication is None:
        raise ValueError("fixed Idea deployment requires the compatibility guard")
    if isolated and active["stage"] in {"trained", "exporting", "exported"}:
        from .isolated_export import advance

        outcome = advance(
            s3,
            sm,
            state,
            binding,
            config,
            work,
            evidence=evidence,
            policy=policy,
            model_publication=model_publication,
        )
        if outcome != "uploaded":
            return outcome
    if not isolated and active["stage"] in {"trained", "exported"}:
        if model_publication and model_publication.lock:
            if policy and not policy.allowed("publication"):
                return "deferred_publication"
            if not model_publication.acquire(state):
                return "pending"
        run = work / "run"
        fetch_run(s3, active["run_uri"], run, binding["download_limit_bytes"], evidence)
        run_config = json.loads((run / "experiment-config.json").read_text())
        if split_cutoff(run_config) != active["cutoff"]:
            raise ValueError("release cutoff differs from the selected run cutoff")
        statuses = list(run.glob("*-status.json"))
        if not statuses or any(
            json.loads(p.read_text()).get("status") != "completed" for p in statuses
        ):
            active["stage"] = "no_selected_model"
            state.save()
            return active["stage"]
        if selection_options is not None:
            status = json.loads((run / "daily-status.json").read_text())
            selection = json.loads((run / "training/selection.json").read_text())
            if (
                status["cutoff"] != active["cutoff"]
                or status["selection"] != selection
                or any(selection.get(key) != selection_options[key] for key in ("metric", "weight"))
            ):
                raise ValueError("daily selection differs from the configured validation objective")
            active.update(selected_epoch=selection["epoch"], score=selection["score"])
        expected = publication_outputs(config, binding)
        if publication_outputs(run_config, binding) != expected:
            active.update(stage="export_contract_failed", error_type="RunOutputsMismatch")
            state.save()
            return active["stage"]
        if binding.get("monitoring"):
            try:
                from recommend_tf.platforms.monitoring.report_metrics import report

                report(s3, run, binding, run_uri=active["run_uri"])
            except Exception as error:
                print(
                    json.dumps(
                        {
                            "event": "monitoring_failed",
                            "operation": active["operation"],
                            "error_type": type(error).__name__,
                        }
                    ),
                    flush=True,
                )
        output = work / "package"
        options = work / "outputs.json"
        options.write_text(json.dumps(expected))
        layout_path = work / "export-input-layout.json"
        if "export_input_layout" in binding:
            layout_path.write_text(json.dumps(binding["export_input_layout"], sort_keys=True))
        split_signature = "fyp_split_appconfig" in binding and active.get(
            "export_has_identity_signature", active["stage"] == "trained"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "recommend_tf.train.export_model",
                "--run",
                str(run),
                "--output",
                str(output),
                "--outputs",
                str(options),
                *(["--input-layout", str(layout_path)] if "export_input_layout" in binding else []),
                *(
                    ["--broadcast-feat", broadcast_feat or managed.get("broadcast_feat")]
                    if broadcast_feat or (managed and managed.get("broadcast_feat"))
                    else []
                ),
                *(["--include-serving-version"] if fixed_idea or managed_default else []),
                *(
                    ["--include-discovery-serving-version"]
                    if "discovery_appconfig" in binding
                    or split_signature
                    or (managed and not managed_default)
                    else []
                ),
            ],
            check=True,
            timeout=binding.get("export_timeout_seconds"),
        )
        manifest = json.loads((output / "manifest.json").read_text())
        export_digest = checksum(output / "manifest.json")
        if active.get("export_manifest_sha256", export_digest) != export_digest:
            raise ValueError("retry produced a different export; retain original evidence")
        signature = json.loads((output / "signature.json").read_text())
        if (
            set(signature.get("outputs", {})) != set(expected)
            or signature.get("output_units") != expected
        ):
            active.update(stage="export_contract_failed", error_type="SignatureOutputsMismatch")
            state.save()
            return active["stage"]
        active.update(
            stage="exported",
            model_version=manifest["model_version"],
            export_manifest_sha256=export_digest,
        )
        if split_signature:
            active["export_has_identity_signature"] = True
        state.save()
        active["model_uri"] = publish_package(
            s3,
            output,
            binding["model_prefix"],
            binding["kms_key"],
            inference_protocol=_resolve_protocol(
                binding["deployment"].get("inference_protocol", official.LEGACY_PROTOCOL)
            ),
        )
        if model_publication:
            model_publication.prepare(state, output, work)
        active.update(stage="uploaded", model_version=manifest["model_version"])
        state.save()
    if model_publication and active["stage"] in {
        model_publication.endpoint_ready_stage,
        "deployed",
    }:
        if active["stage"] == "deployed" and (fixed_idea or model_publication.lock):
            return "deployed"
        if not model_publication.acquire(state):
            return "pending"
        return model_publication.publish(state)
    if active["stage"] in {"uploaded", "deploying"}:
        if active["stage"] == "uploaded" and policy and not policy.allowed("publication"):
            return "deferred_publication"
        if model_publication and (
            not model_publication.acquire(state) or not model_publication.before_endpoint(state)
        ):
            return "pending"
        deployment = binding["deployment"]
        if model_publication:
            deployment = model_publication.deployment_for_state(active)
        fyp_release = active.get("fyp_online") or active.get("fyp_split_online") or {}

        def probe(client, endpoint, version):
            fixture = {
                **binding["probe"],
                "tasks": list(
                    binding["outputs"] if isolated else publication_outputs(config, binding)
                ),
            }
            protocol = _resolve_protocol(
                binding["deployment"].get("inference_protocol", official.LEGACY_PROTOCOL)
            )
            verify_probe(
                client,
                endpoint,
                version,
                fixture,
                inference_protocol=protocol,
                use_endpoint_default="idea_appconfig" in binding or bool(managed_default),
                require_serving_version=fixed_idea or bool(managed_default),
            )
            if protocol != CANGEN_PROTOCOL and (
                signature := (
                    managed["identity_signature"]
                    if managed and not managed_default
                    else fyp_release.get("serving_signature")
                )
            ):
                verify_probe(
                    client,
                    endpoint,
                    version,
                    fixture,
                    inference_protocol=protocol,
                    use_endpoint_default=True,
                    require_serving_version=True,
                    serving_signature=signature,
                )

        result = deploy_step(
            sm,
            runtime,
            state,
            deployment,
            create_only=bool(
                model_publication and model_publication.creates_versioned_endpoint(deployment)
            ),
            completion_stage=model_publication.endpoint_ready_stage
            if model_publication and not fixed_idea
            else "deployed",
            require_existing=fixed_idea
            or fyp_release.get("reuse_route", False)
            or bool(managed and not active.get("managed_first_deployment", False)),
            probe=probe,
        )
        return (
            "pending"
            if model_publication and result == model_publication.endpoint_ready_stage
            else result
        )
    if active["stage"] == "rollback_pending":
        deployment = (
            model_publication.deployment_for_state(active)
            if model_publication
            else binding["deployment"]
        )
        return rollback_step(sm, state, deployment)
    return active["stage"]


def stopped_executor_event(logs, binding, task_arn):
    """Find the exact ECS stop event after DescribeTasks has expired."""
    pages = logs.get_paginator("filter_log_events").paginate(
        logGroupName=binding["log_group"],
        filterPattern=f"{{ $.detail.taskArn = {json.dumps(task_arn)} }}",
    )
    for page in pages:
        for entry in page["events"]:
            event = json.loads(entry["message"])
            detail = event.get("detail", {})
            if (
                event.get("source") == "aws.ecs"
                and event.get("detail-type") == "ECS Task State Change"
                and event.get("id")
                and detail.get("taskArn") == task_arn
                and detail.get("clusterArn") == binding["cluster_arn"]
                and detail.get("group") == binding["task_group"]
                and detail.get("lastStatus") == "STOPPED"
            ):
                return event["id"]
    return None


def healthy_idea_executor(task, active, binding, sm):
    """Verify the journal owner, not just the presence of a running ECS task."""
    evidence = binding.get("executor_stop_events")
    if evidence and (
        task.get("clusterArn") != evidence["cluster_arn"]
        or task.get("group") != evidence["task_group"]
    ):
        return False
    started = task.get("startedAt")
    if (
        task.get("desiredStatus") != "RUNNING"
        or task.get("healthStatus") == "UNHEALTHY"
        or task.get("stopCode")
        or not started
        or not 0 <= time.time() - started.timestamp() < binding["max_wait_seconds"]
    ):
        return False
    # This task has no ECS health check. UNKNOWN is normal, but the pipeline
    # itself must still be running (the telemetry sidecar can outlive it).
    worker = next((c for c in task.get("containers", []) if c["name"] == "pipeline"), None)
    if (
        not worker
        or worker.get("lastStatus") != "RUNNING"
        or worker.get("healthStatus") == "UNHEALTHY"
        or "exitCode" in worker
    ):
        return False
    if active["stage"] == "training":
        request = active["training_request"]
        job = describe(sm, "describe_training_job", TrainingJobName=request["TrainingJobName"])
        return (
            job is not None
            and job.get("TrainingJobStatus") in {"InProgress", "Completed"}
            and training_job_matches(job, request)
        )
    return active["stage"] in {
        "claimed",
        "trained",
        "exported",
        "uploaded",
        "deploying",
        "idea_endpoint_ready",
        "deployed",
    }


def claim_idea_daily(state, operation, ready, task_arn):
    """Bind the first executor atomically. A CAS loser may only inspect a matching owner."""
    try:
        result = state.claim(operation, ready["cutoff"], ready=ready, executor=task_arn)
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code not in {"ConditionalRequestConflict", "409", "PreconditionFailed", "412"}:
            raise
        state = ReleaseState(state.s3, state.uri, state.kms_key)
        result = state.value["active"]
        if not result or not result.get("executor") or result["executor"] == task_arn:
            raise
    if state.value["active"] and (
        result["operation"] != operation
        or result["cutoff"] != ready["cutoff"]
        or result["ready"] != ready
    ):
        raise ValueError("active Idea release differs from the requested operation")
    return state, result


def acquire_executor(
    state, ecs, cluster, task_arn, *, logs=None, stop_events=None, running_check=None
):
    """Return False for a verified duplicate. Only a confirmed stop permits takeover."""
    active = state.value["active"]
    old = active.get("executor")
    if running_check and old == task_arn:
        return True
    recovered_event = None
    if old and old != task_arn:
        response = ecs.describe_tasks(cluster=cluster, tasks=[old])
        tasks = response.get("tasks", [])
        failures = response.get("failures", [])
        task = tasks[0] if not failures and len(tasks) == 1 else {}
        if (
            running_check
            and task.get("taskArn") == old
            and task.get("lastStatus") == "RUNNING"
            and running_check(task, active)
        ):
            return False
        stopped = task.get("lastStatus") == "STOPPED" and (
            not running_check or task.get("taskArn") == old
        )
        if (
            stop_events
            and not tasks
            and len(failures) == 1
            and failures[0].get("arn") == old
            and failures[0].get("reason") == "MISSING"
        ):
            recovered_event = stopped_executor_event(logs, stop_events, old)
        if not stopped and not recovered_event:
            raise ValueError("previous ECS executor is not confirmed stopped")
    active["executor"] = task_arn
    state.save()
    if recovered_event:
        print(
            json.dumps(
                {"event": "executor_recovered", "old_executor": old, "ecs_event": recovered_event}
            ),
            flush=True,
        )
    return True


def preflight_ready(state, config, ready, operation, *, skip=False, binding=None, s3=None):
    active = state.value["active"]
    if skip or any(r["operation"] == operation for r in state.value["history"]):
        return
    if active and (active["operation"] != operation or active["stage"] != "claimed"):
        return
    # A missing day must not strand an Endpoint claim. Completed/resuming jobs
    # use their frozen input and never reread an upstream daily publication.
    with tempfile.TemporaryDirectory(prefix="tf-ready-preflight-") as directory:
        freeze_input(config, ready, Path(directory) / "frozen", binding or {}, s3)


def main():
    parser = argparse.ArgumentParser()
    for key in ("config", "ready", "binding", "executor-arn"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument(
        "--bootstrap-run", help="Sealed run S3 prefix; bypass daily training for first release"
    )
    parser.add_argument(
        "--bootstrap-evidence", help="Audited local checksum inventory for historical run"
    )
    parser.add_argument("--rollback-version", help="Explicit retained model version to restore")
    parser.add_argument(
        "--retry-id", default="", help="Explicit new attempt after a terminal training failure"
    )
    args = parser.parse_args()
    return execute(args)


def execute(args):
    """Run the same durable workflow from CLI or an ECS adapter."""
    evidence = (
        json.loads(Path(args.bootstrap_evidence).read_text()) if args.bootstrap_evidence else None
    )
    config, binding = [json.loads(Path(p).read_text()) for p in (args.config, args.binding)]
    ready = json.loads(Path(args.ready).read_text()) if args.ready else None
    validate_binding(binding, config)
    if binding.get("monitoring"):
        from recommend_tf.train.comm.model_identity import model_name

        if model_name(config, required=True) != binding.get(
            "model_name", binding["monitoring"].get("model_name")
        ):
            raise ValueError("monitoring binding and configuration model_name differ")
    if evidence is not None and not args.bootstrap_run:
        raise ValueError("bootstrap evidence requires bootstrap run")
    import fcntl

    import boto3

    # Prevent two local processes in the same ECS executor from sharing its identity.
    with open("/tmp/doku-tf-daily-executor.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = boto3.Session(region_name=binding["region"])
        s3, sm, runtime, ecs = [
            session.client(name) for name in ("s3", "sagemaker", "sagemaker-runtime", "ecs")
        ]
        policy = None
        if binding.get("runtime_policy"):
            from botocore.config import Config

            from recommend_tf.platforms.runtime_policy import RuntimePolicy

            policy = RuntimePolicy(
                session.client(
                    "appconfigdata",
                    config=Config(
                        connect_timeout=3,
                        read_timeout=5,
                        retries={"mode": "standard", "max_attempts": 2},
                    ),
                ),
                binding["runtime_policy"],
            )
        model_publication = None
        if "fyp_appconfig" in binding and "discovery_appconfig" not in binding:
            raise ValueError(
                "FYP daily publication requires the existing Discovery publication binding"
            )
        if any(
            key in binding
            for key in ("idea_appconfig", "discovery_appconfig", "fyp_split_appconfig")
        ):
            from .discovery_appconfig import DiscoveryPublication
            from .fyp_appconfig import FypAndDiscoveryPublication, SplitFypPublication
            from .idea_publication import IdeaPublication

            if (
                sum(
                    key in binding
                    for key in ("idea_appconfig", "discovery_appconfig", "fyp_split_appconfig")
                )
                > 1
            ):
                raise ValueError("a daily job can use only one AppConfig publication path")
            if args.rollback_version:
                raise ValueError(
                    "restore the corresponding AppConfig route for an online-model rollback"
                )
            if "fyp_appconfig" in binding:
                publication = FypAndDiscoveryPublication
            elif "fyp_split_appconfig" in binding:
                publication = SplitFypPublication
            else:
                publication = (
                    DiscoveryPublication if "discovery_appconfig" in binding else IdeaPublication
                )
            model_publication = publication.from_session(session, s3, binding)
        if "managed_model" in binding:
            if model_publication is not None:
                raise ValueError("managed services cannot publish consumer routes")
            from recommend_tf.platforms.model_management.publication import ManagedPublication

            model_publication = ManagedPublication(s3, binding)
        state = ReleaseState(s3, binding["state_uri"], binding["kms_key"])
        if ready is None and binding.get("data_source", {}).get("freeze") != "idea_mapped":
            raise ValueError("this source requires a pinned ready envelope")
        if ready is None and not args.rollback_version:
            from .idea_mapped_input import next_ready

            source = binding["data_source"]
            if (state.value["active"] or {}).get("rollback_target"):
                return "rollback_in_progress"
            ready = next_ready(s3, state, source, config)
            if ready is None:
                return "caught_up"
        if binding.get("monitoring", {}).get("catalog_uri"):
            from recommend_tf.train.comm.model_identity import recipe_sha256

            catalog_uri = (
                binding["monitoring"]["catalog_uri"].rstrip("/")
                + "/"
                + config["model_name"]
                + ".json"
            )
            catalog = None
            try:
                catalog = json.loads(read(s3, catalog_uri)[0])
            except Exception as error:
                print(
                    json.dumps(
                        {
                            "event": "monitoring_catalog_unavailable",
                            "error_type": type(error).__name__,
                        }
                    ),
                    flush=True,
                )
            if (
                not binding.get("managed_model")
                and catalog
                and catalog.get("recipe_sha256", recipe_sha256(config)) != recipe_sha256(config)
            ):
                raise ValueError(
                    "model_name already identifies a different recipe; use a new model_name"
                )
        operation = operation_identity(
            config,
            ready,
            binding,
            bootstrap_run=args.bootstrap_run,
            evidence=evidence,
            rollback_version=args.rollback_version,
            retry_id=args.retry_id,
        )
        active = state.value["active"]
        automatic_idea = (
            binding.get("data_source", {}).get("freeze") == "idea_mapped"
            and "managed_model" not in binding
            and not (args.ready or args.rollback_version or args.bootstrap_run or args.retry_id)
        )
        if (
            args.rollback_version
            and policy
            and not (active and active["operation"] == operation)
            and not policy.allowed("publication")
        ):
            return "deferred_publication"
        preflight_ready(
            state,
            config,
            ready,
            operation,
            skip=bool(
                args.bootstrap_run
                or args.rollback_version
                or (automatic_idea and active and active.get("executor"))
            ),
            binding=binding,
            s3=s3,
        )
        if automatic_idea:
            state, result = claim_idea_daily(state, operation, ready, args.executor_arn)
        elif args.rollback_version:
            result = request_rollback(
                state,
                sm,
                binding["deployment"]["endpoint_name"],
                args.rollback_version,
                operation,
                evidence=json.loads(Path(args.rollback_evidence).read_text())
                if getattr(args, "rollback_evidence", None)
                else None,
            )
        else:
            result = state.claim(
                operation,
                ready["cutoff"],
                ready=ready
                if binding.get("data_source", {}).get("freeze") == "idea_mapped"
                else None,
            )
        if state.value["active"] is None:
            print(json.dumps(result))
            if result["stage"] != "deployed" and not (
                args.rollback_version and result["stage"] == "rolled_back"
            ):
                raise RuntimeError("previous attempt failed; explicit retry-id required")
            return result["stage"]
        stop_events = binding.get("executor_stop_events")
        acquired = acquire_executor(
            state,
            ecs,
            binding["ecs_cluster"],
            args.executor_arn,
            logs=session.client("logs") if stop_events else None,
            stop_events=stop_events,
            running_check=(lambda task, owner: healthy_idea_executor(task, owner, binding, sm))
            if automatic_idea
            else None,
        )
        if not acquired:
            print(
                json.dumps(
                    {
                        "event": "duplicate_executor_skipped",
                        "operation": operation,
                        "cutoff": ready["cutoff"],
                        "executor": result["executor"],
                        "duplicate": args.executor_arn,
                        "stage": result["stage"],
                    }
                ),
                flush=True,
            )
            return "skipped_duplicate"
        started = time.monotonic()
        while time.monotonic() - started < binding["max_wait_seconds"]:
            with tempfile.TemporaryDirectory(prefix="doku-tf-daily-") as directory:
                outcome = step(
                    s3,
                    sm,
                    runtime,
                    state,
                    config,
                    ready,
                    binding,
                    work=Path(directory),
                    bootstrap_run=args.bootstrap_run,
                    bootstrap_evidence=evidence,
                    policy=policy,
                    model_publication=model_publication,
                )
            if outcome.startswith("deferred_"):
                # A graceful pause owns no in-flight AWS operation. Release only this
                # executor, so recovery after a long pause does not require expired
                # ECS STOPPED metadata. Journal CAS still protects concurrent resumes.
                if state.value["active"].get("executor") != args.executor_arn:
                    raise ValueError("cannot defer another executor")
                state.value["active"].pop("executor")
                state.save()
                print(json.dumps({"operation": operation, "status": outcome}), flush=True)
                return outcome
            if outcome == "export_failed" and "model_runtime" in binding:
                # Preserve successful training and the failed job for explicit export-only retry.
                state.value["active"].pop("executor", None)
                state.save()
                raise RuntimeError("export failed; retry-export keeps the sealed training run")
            if outcome != "pending":
                if model_publication and not model_publication.release(state):
                    time.sleep(binding["poll_seconds"])
                    continue
                state.finish(state.value["active"], binding if binding.get("monitoring") else None)
                if binding.get("monitoring"):
                    try:
                        from recommend_tf.platforms.monitoring.report_metrics import report_release

                        report_release(s3, state, binding)
                    except Exception as error:
                        print(
                            json.dumps(
                                {
                                    "event": "monitoring_failed",
                                    "operation": operation,
                                    "error_type": type(error).__name__,
                                }
                            ),
                            flush=True,
                        )
                print(json.dumps({"operation": operation, "status": outcome}))
                if outcome != "deployed" and not (
                    args.rollback_version and outcome == "rolled_back"
                ):
                    raise RuntimeError("daily pipeline did not deploy: " + outcome)
                return outcome
            time.sleep(binding["poll_seconds"])
        raise TimeoutError(
            "execution budget exhausted; persistent state retained for reconciliation"
        )


if __name__ == "__main__":
    main()
