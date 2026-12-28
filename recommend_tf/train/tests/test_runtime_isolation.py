"""Regression for new model/worker releases, actual job requests and sealed export recovery."""

import copy
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from recommend_tf.platforms.model_management import model_runtime as mr
from recommend_tf.platforms.model_management.contracts import (
    binding_for,
    digest,
    validate_group,
    validate_registry,
)
from recommend_tf.platforms.model_management.registry import Registry
from recommend_tf.platforms.model_management.requests import enqueue, validate_request
from recommend_tf.platforms.model_management.runtime_release import apply
from recommend_tf.platforms.sagemaker import isolated_export
from recommend_tf.platforms.sagemaker.daily_pipeline import prepare_job
from recommend_tf.platforms.sagemaker.publish_model import ReleaseState, deploy_step
from recommend_tf.train.runtime_validation import provenance, receipt
from recommend_tf.train.tests.test_daily_publication import deployment_fixture
from recommend_tf.train.tests.test_model_management import setup  # noqa: F401

REPO = "123456789012.dkr.ecr.us-east-2.amazonaws.com/runtime"


def runtime(docs, mark="1"):
    value = {"schema_version": mr.RUNTIME}
    for stage, entry, input_contract, output_contract in (
        ("training", "train", "doku-tf-daily-input/v1", "doku-tf-run/v1"),
        ("export", "export", "doku-tf-run/v1", "doku-tf-export/v1"),
    ):
        value[stage] = {
            "image_uri": REPO + "@sha256:" + mark * 64,
            "architecture": "x86_64",
            "source_revision": mark * 40,
            **provenance(),
            "entrypoint": "doku-tf-cloud-" + entry + "/v1",
            "config_contract": "doku-tf-config/v1",
            "input_contract": input_contract,
            "output_contract": output_contract,
        }
    value["inference"] = {
        "image_uri": REPO + "@sha256:" + mark * 64,
        "architecture": "x86_64",
        "artifact_contract": "doku-tf-inference/v1",
        "inference_protocol": "tensorflow-serving/v1",
        "container_environment": {},
    }
    value["compatibility"] = docs.immutable(
        "catalog",
        {
            "schema_version": "doku-model-runtime-compatibility/v1",
            "images": mr.images(value),
            "status": "passed",
        },
    )
    return value


def pin_model(docs, group, model, value):
    model["runtime_ref"] = docs.immutable("catalog", value)
    model["validation_ref"] = docs.immutable(
        "validations", receipt(value, model["config"], model["service"])
    )
    return mr.resolve(docs, group, model)


@pytest.fixture
def isolated(setup):  # noqa: F811
    docs, group, registry, name, ready = setup
    group["schema_version"] = mr.GROUP
    group["worker"]["image_uri"] = REPO + "@sha256:" + "9" * 64
    group["runtime_policy_contract"] = {
        "runtime_prefixes": [docs.uri("catalog")],
        "validation_prefixes": [docs.uri("validations")],
        "image_repositories": [REPO],
    }
    group["execution_limits"] = {
        "training_instance_types": ["ml.c5.xlarge"],
        "export_instance_types": ["ml.c5.xlarge"],
        "inference_instance_types": ["ml.c5.xlarge"],
        "max_volume_size_gb": 100,
        "max_runtime_seconds": 600,
        "max_inference_instances": 2,
    }
    template = group["binding_template"]
    template["training_request"] = {
        "RoleArn": "arn:aws:iam::123456789012:role/train",
        "OutputDataConfig": {"S3OutputPath": "s3://bucket/artifacts"},
    }
    template["export_request"] = {
        "RoleArn": "arn:aws:iam::123456789012:role/train",
        "NetworkConfig": {"EnableNetworkIsolation": False},
    }
    for k in (
        "image_uri",
        "artifact_contract",
        "instance_type",
        "instance_count",
        "container_environment",
        "inference_protocol",
    ):
        template["deployment"].pop(k, None)
    registry["schema_version"] = mr.REGISTRY
    model = registry["models"][name]
    model["execution"] = {
        k: {"instance_type": "ml.c5.xlarge", "volume_size_gb": 10, "max_runtime_seconds": 120}
        for k in ("training", "export")
    }
    model["execution"]["inference"] = {
        "instance_type": "ml.c5.xlarge",
        "instance_count": 1,
        "container_environment": {},
    }
    model["service"]["probe"]["request"] = {
        "signature_name": "serving_default",
        "inputs": {"synthetic": [0]},
    }
    pin_model(docs, group, model, runtime(docs))
    validate_group(group)
    validate_registry(registry, group)
    return docs, group, registry, name, ready


def freeze(docs, group, registry, name, cutoff):
    record = enqueue(
        docs, group, registry, name, cutoff=cutoff, ready_builder=lambda *a: {"cutoff": cutoff}
    )
    return record, validate_request(docs, group, record["request"])


def test_new_model_and_worker_do_not_change_existing_next_day_jobs(isolated, tmp_path):
    docs, group, registry, name, ready = isolated
    model = registry["models"][name]
    second = copy.deepcopy(model)
    second["config"]["model_name"] = "model_b"
    second["config_revision"] = digest(second["config"])
    pin_model(docs, group, second, model["runtime"])
    registry["models"]["model_b"] = second
    old_record, (_, old) = freeze(docs, group, registry, name, "2026-12-01")
    newer = copy.deepcopy(second)
    newer["config"]["model_name"] = "model_c"
    newer["config_revision"] = digest(newer["config"])
    pin_model(docs, group, newer, runtime(docs, "2"))
    registry["models"]["model_c"] = newer
    changed = apply(
        group,
        {
            "schema_version": "doku-model-orchestration-release/v2",
            "environment": "dte",
            "region": group["region"],
            "group": "fyp",
            "worker_task_definition": group["worker"]["task_definition"].rsplit(":", 1)[0] + ":2",
            "worker_image": REPO + "@sha256:" + "8" * 64,
            "request_contract": mr.REQUEST,
        },
    )
    assert validate_request(docs, changed, old_record["request"])[1] == old
    for i, model_name in enumerate((name, "model_b", "model_c")):
        _, (_, values) = freeze(docs, changed, registry, model_name, "2026-12-02")
        binding = values["binding"]
        assert values["group"]["worker"] == changed["worker"]
        expected = registry["models"][model_name]["runtime"]
        work = tmp_path / str(i)
        work.mkdir()
        config = registry["models"][model_name]["config"]
        training, _ = prepare_job(docs.s3, config, ready, binding, str(i) * 64, work)
        assert (
            training["AlgorithmSpecification"]["TrainingImage"] == expected["training"]["image_uri"]
        )
        export, _, _ = isolated_export.prepare(
            docs.s3,
            binding,
            {"operation": str(i) * 64, "run_uri": "s3://bucket/run", "cutoff": ready["cutoff"]},
            config,
            work,
            {"version": "doku-tf-run/v1", "files": {}},
        )
        assert export["AppSpecification"]["ImageUri"] == expected["export"]["image_uri"]
        state, sm, _ = deployment_fixture()
        state.value["active"].update(
            stage="uploaded", model_uri="s3://bucket/model", model_version="a" * 64
        )
        deploy_step(sm, None, state, binding["deployment"], probe=lambda *a: None)
        assert (
            next(iter(sm.models.values()))["PrimaryContainer"]["Image"]
            == expected["inference"]["image_uri"]
        )
    assert mr.images(model["runtime"]) != mr.images(newer["runtime"])


def store(docs, group, registry):
    result = Registry(docs, group, None, None)
    result.read = lambda: copy.deepcopy(registry)
    return result


def test_runtime_change_is_explicit_and_config_revision_unchanged(isolated):
    docs, group, registry, name, _ = isolated
    original = registry["models"][name]
    old_record, (_, old_values) = freeze(docs, group, registry, name, "2026-12-01")
    value = runtime(docs, "2")
    payload = {
        "runtime_ref": docs.immutable("catalog", value),
        "validation_ref": docs.immutable(
            "validations", receipt(value, original["config"], original["service"])
        ),
    }
    manager = store(docs, group, registry)
    with pytest.raises(ValueError):
        manager.plan("configure", name, {"config": original["config"], **payload}, digest(registry))
    result = manager.plan("runtime", name, payload, digest(registry))
    updated = docs.pinned(result["plan"])["after"]["models"][name]
    assert updated["config_revision"] == original["config_revision"]
    assert updated["model_revision"] != original["model_revision"]
    assert result["runtime_images"]["before"] == original["runtime"]
    after = docs.pinned(result["plan"])["after"]
    _, (_, next_values) = freeze(docs, group, after, name, "2026-12-02")
    assert next_values["binding"]["model_runtime"] == value
    assert validate_request(docs, group, old_record["request"])[1] == old_values
    config = copy.deepcopy(original["config"])
    config["batch_size"] *= 2
    validation = docs.immutable(
        "validations", receipt(original["runtime"], config, original["service"])
    )
    planned = manager.plan(
        "configure", name, {"config": config, "validation_ref": validation}, digest(registry)
    )
    assert (
        docs.pinned(planned["plan"])["after"]["models"][name]["runtime_ref"]
        == original["runtime_ref"]
    )
    with patch(
        "recommend_tf.platforms.model_management.contracts.validate_config",
        side_effect=AssertionError("controller must not validate model semantics"),
    ):
        validate_registry(registry, group)


@pytest.mark.parametrize("mutation", ["missing", "tag", "receipt", "repo", "override", "source"])
def test_invalid_runtime_or_override_is_rejected(isolated, mutation):
    docs, group, registry, name, _ = isolated
    model = registry["models"][name]
    if mutation == "missing":
        del model["runtime_ref"]
    elif mutation == "tag":
        model["runtime"]["training"]["image_uri"] = REPO + ":latest"
    elif mutation == "receipt":
        model["validation"]["config_revision"] = "0" * 64
    elif mutation == "repo":
        group["runtime_policy_contract"]["image_repositories"] = ["other"]
    elif mutation == "override":
        group["binding_template"]["training_request"]["Environment"] = {
            "DOKU_SOURCE_SHA256": "0" * 64
        }
    elif mutation == "source":
        model["runtime"]["export"]["source_sha256"] = "0" * 64
    with pytest.raises((ValueError, KeyError)):
        validate_group(group)
        validate_registry(registry, group)


def test_export_ambiguous_create_and_failure_keep_successful_training(isolated, tmp_path):
    docs, group, registry, name, ready = isolated
    binding = binding_for(group, name, registry["models"][name])
    state = ReleaseState(docs.s3, binding["state_uri"], group["kms_key"])
    state.claim("1" * 64, ready["cutoff"])
    state.value["active"].update(stage="trained", run_uri="s3://bucket/run")
    jobs = {}
    calls = []

    def create(**request):
        jobs[request["ProcessingJobName"]] = {**request, "ProcessingJobStatus": "InProgress"}
        calls.append(request)
        raise TimeoutError("accepted, response lost")

    sm = SimpleNamespace(
        describe_processing_job=lambda ProcessingJobName: jobs.get(ProcessingJobName),
        create_processing_job=create,
    )
    kwargs = {"evidence": {"version": "doku-tf-run/v1", "files": {}}}
    args = (docs.s3, sm, state, binding, registry["models"][name]["config"], tmp_path)
    with pytest.raises(TimeoutError):
        isolated_export.advance(*args, **kwargs)
    assert state.value["active"]["stage"] == "exporting"
    assert isolated_export.advance(*args, **kwargs) == "pending"
    assert len(calls) == 1
    jobs[calls[0]["ProcessingJobName"]]["ProcessingJobStatus"] = "Failed"
    assert isolated_export.advance(*args, **kwargs) == "export_failed"
    assert state.value["active"]["run_uri"] == "s3://bucket/run"


@pytest.mark.parametrize("bootstrap", [False, True])
def test_pinned_export_real_cpu_in_separate_process(isolated, tmp_path, bootstrap):
    from recommend_tf.platforms.model_management.publication import ManagedPublication
    from recommend_tf.train.comm.datasvr.daily_dataset import freeze as freeze_input
    from recommend_tf.train.daily_train_model import execute as train

    docs, group, registry, name, ready = isolated
    config = registry["models"][name]["config"]
    binding = binding_for(group, name, registry["models"][name])
    binding["monitoring"] = {"event_prefix": "s3://bucket/metrics"}
    frozen = tmp_path / "frozen"
    resolved = freeze_input(config, ready, frozen)
    run = tmp_path / "trained"
    train(resolved, run, cutoff=ready["cutoff"], frozen_input=frozen / "input")
    inventory = json.loads((run / "COMMITTED.json").read_text())
    # A sealed bootstrap run may belong to another recipe/runtime/registry. Keep
    # that evidence, but never report its training as the new registration's run.
    event = {
        "model_name": name,
        "run_uri": "s3://bucket/runs/one",
        "managed_model": {"config_revision": "old-source-recipe"}
        if bootstrap
        else binding["managed_model"],
    }
    event_path = run / "training/monitoring-event.json"
    event_path.write_text(json.dumps(event))
    from recommend_tf.train.comm.artifact_integrity import checksum

    inventory["files"]["training/monitoring-event.json"] = checksum(event_path)
    (run / "COMMITTED.json").write_text(json.dumps(inventory))
    for filename in [*inventory["files"], "COMMITTED.json"]:
        docs.s3.put_object(
            Bucket="bucket", Key="runs/one/" + filename, Body=(run / filename).read_bytes()
        )
    state = ReleaseState(docs.s3, binding["state_uri"], group["kms_key"])
    state.claim("1" * 64, ready["cutoff"])
    state.value["active"].update(stage="trained", run_uri="s3://bucket/runs/one")
    if not bootstrap:
        state.value["active"]["training_request"] = {"TrainingJobName": "synthetic"}
    jobs = {}
    sm = SimpleNamespace(
        describe_processing_job=lambda ProcessingJobName: jobs.get(ProcessingJobName),
        create_processing_job=lambda **r: jobs.update(
            {r["ProcessingJobName"]: {**r, "ProcessingJobStatus": "InProgress"}}
        ),
    )
    work = tmp_path / "worker"
    work.mkdir()
    assert isolated_export.advance(docs.s3, sm, state, binding, config, work) == "pending"
    # Transport only synthetic S3 bytes to a fresh interpreter; no worker exporter import.
    import base64

    transport = tmp_path / "s3.json"
    transport.write_text(
        json.dumps(
            [[b, k, base64.b64encode(v[0]).decode()] for (b, k), v in docs.s3.objects.items()]
        )
    )
    script = """
import base64, json, sys
from pathlib import Path
from recommend_tf.train.tests.test_model_management import S3
from recommend_tf.train.cloud_export import execute
s3=S3()
for b,k,v in json.loads(Path(sys.argv[1]).read_text()):s3.put_object(Bucket=b,Key=k,Body=base64.b64decode(v))
work=Path(sys.argv[3]);work.mkdir()
execute(s3,json.loads(Path(sys.argv[2]).read_text()),work)
Path(sys.argv[1]).write_text(json.dumps([[b,k,base64.b64encode(v[0]).decode()] for (b,k),v in s3.objects.items()]))
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(transport),
            str(work / "export-request.json"),
            str(tmp_path / "exporter"),
        ],
        check=True,
        timeout=120,
    )
    for b, k, value in json.loads(transport.read_text()):
        if (b, k) not in docs.s3.objects:
            docs.s3.put_object(Bucket=b, Key=k, Body=base64.b64decode(value))
    job = next(iter(jobs.values()))
    job["ProcessingJobStatus"] = "Completed"
    with (
        patch("subprocess.run", side_effect=AssertionError("shared worker cannot export")),
        patch("recommend_tf.platforms.monitoring.report_metrics.put_event") as report,
    ):
        assert (
            isolated_export.advance(
                docs.s3,
                sm,
                state,
                binding,
                config,
                work,
                model_publication=ManagedPublication(docs.s3, binding),
            )
            == "uploaded"
        )
        if bootstrap:
            report.assert_not_called()
        else:
            report.assert_called_once_with(docs.s3, event, binding["monitoring"])
    assert state.value["active"]["export_evidence"]["monitoring_event"] == event
    assert state.value["active"]["export_evidence"]["source_run"]["inventory_sha256"] == digest(
        inventory
    )
    assert state.value["active"]["runtime_images"] == mr.images(registry["models"][name]["runtime"])
    assert state.value["managed_contract"]["signature"]["outputs"]


def test_worker_revision_and_actual_digest_must_match(isolated):
    _, group, _, _, _ = isolated
    worker = group["worker"]
    definition = {
        "taskDefinitionArn": worker["task_definition"],
        "containerDefinitions": [{"name": worker["container"], "image": worker["image_uri"]}],
    }
    task = {
        "taskDefinitionArn": worker["task_definition"],
        "containers": [
            {"name": worker["container"], "imageDigest": worker["image_uri"].split("@")[1]}
        ],
    }
    ecs = SimpleNamespace(
        describe_task_definition=lambda **k: {"taskDefinition": definition},
        describe_tasks=lambda **k: {"tasks": [task]},
    )
    mr.verify_worker(ecs, worker, task_arn="task")
    task["containers"][0]["imageDigest"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="running worker image"):
        mr.verify_worker(ecs, worker, task_arn="task")
    definition["containerDefinitions"][0]["image"] = REPO + ":latest"
    with pytest.raises(ValueError, match="revision/image"):
        mr.verify_worker(ecs, worker)


def test_historical_inference_rollback_and_runtime_retention(isolated):
    from recommend_tf.platforms.model_management.runtime_references import inventory
    from recommend_tf.platforms.sagemaker.publish_model import request_rollback

    docs, group, registry, name, ready = isolated
    model = registry["models"][name]
    old = copy.deepcopy(model)
    binding = binding_for(group, name, model)
    freeze(docs, group, registry, name, ready["cutoff"])
    state = ReleaseState(docs.s3, binding["state_uri"], group["kms_key"])
    historic = {
        "stage": "deployed",
        "operation": "old",
        "cutoff": ready["cutoff"],
        "model_version": "a" * 64,
        "endpoint_config": "old-config",
        "model_uri": "s3://bucket/models/old",
        "model_runtime_ref": old["runtime_ref"],
        "runtime_images": mr.images(old["runtime"]),
        "model_revision": old["model_revision"],
    }
    state.value["history"] = [historic]
    state.save()
    pin_model(docs, group, model, runtime(docs, "2"))
    record = enqueue(
        docs,
        group,
        registry,
        name,
        cutoff=ready["cutoff"],
        rollback_version=historic["model_version"],
        operation_id="restore",
    )
    request, values = validate_request(docs, group, record["request"])
    assert values["rollback_evidence"] == historic
    assert request["model_runtime"] != historic["model_runtime_ref"]
    sm = SimpleNamespace(
        describe_endpoint=lambda **k: {
            "EndpointStatus": "InService",
            "EndpointConfigName": "new-config",
        },
        describe_endpoint_config=lambda **k: {"ProductionVariants": [{"ModelName": "old-model"}]},
        describe_model=lambda **k: {
            "PrimaryContainer": {
                "Image": historic["runtime_images"]["inference"],
                "ModelDataUrl": historic["model_uri"],
            }
        },
    )
    result = request_rollback(
        state,
        sm,
        binding["deployment"]["endpoint_name"],
        historic["model_version"],
        "restore",
        evidence=values["rollback_evidence"],
    )
    assert result["previous_config"] == "old-config"
    assert result["rollback_target"]["runtime_images"] == historic["runtime_images"]
    protected = inventory(docs, group, registry)
    assert {old["runtime_ref"]["sha256"], model["runtime_ref"]["sha256"]} <= {
        r["sha256"] for r in protected["runtimes"]
    }
    assert group["worker"]["task_definition"] in protected["workers"]
    assert not protected["deletion_enabled"]


def test_explicit_export_retry_reuses_frozen_run_without_training(isolated, tmp_path):
    from recommend_tf.platforms.model_management.dispatch import recover
    from recommend_tf.platforms.sagemaker.operation_identity import operation_identity

    docs, group, registry, name, ready = isolated
    record, (request, values) = freeze(docs, group, registry, name, ready["cutoff"])
    binding = values["binding"]
    operation = operation_identity(
        values["config"],
        values["ready"],
        binding,
        bootstrap_run=None,
        evidence=None,
        rollback_version=None,
        retry_id="",
    )
    state = ReleaseState(docs.s3, binding["state_uri"], group["kms_key"])
    state.claim(operation, ready["cutoff"])
    active = state.value["active"]
    active.update(stage="trained", run_uri="s3://bucket/run")
    training_inventory = {
        "version": "doku-tf-run/v1",
        "files": {"training/checkpoint.json": "f" * 64},
    }
    job, pin, prefix = isolated_export.prepare(
        docs.s3, binding, active, values["config"], tmp_path, training_inventory
    )
    active.update(
        stage="export_failed",
        export_request=job,
        export_input=pin,
        export_prefix=prefix,
        failure_reason="Failed",
    )
    state.save()
    _, etag = docs.read(request["slot_uri"])
    docs.put(request["slot_uri"], {**record, "status": "failed", "task_arn": "stopped"}, etag)
    ecs = SimpleNamespace(describe_tasks=lambda **k: {"tasks": [{"lastStatus": "STOPPED"}]})
    with patch(
        "recommend_tf.platforms.model_management.dispatch.launch", return_value={"status": "queued"}
    ):
        with pytest.raises(ValueError, match="retry-export"):
            recover(docs, group, ecs, request["slot_uri"], record["request"])
        recover(docs, group, ecs, request["slot_uri"], record["request"], retry_export=True)
    restored = ReleaseState(docs.s3, binding["state_uri"], group["kms_key"]).value["active"]
    assert restored["stage"] == "trained"
    assert restored["run_uri"] == active["run_uri"]
    assert restored["export_run_inventory"] == training_inventory
    assert restored["export_attempt"] == 1
    with patch(
        "recommend_tf.platforms.model_management.dispatch.launch", return_value={"status": "queued"}
    ):
        recover(docs, group, ecs, request["slot_uri"], record["request"], retry_export=True)
    assert (
        ReleaseState(docs.s3, binding["state_uri"], group["kms_key"]).value["active"][
            "export_attempt"
        ]
        == 1
    )
    retry_job, _, retry_prefix = isolated_export.prepare(
        docs.s3, binding, restored, values["config"], tmp_path
    )
    assert retry_prefix != prefix
    assert retry_job["AppSpecification"]["ImageUri"] == job["AppSpecification"]["ImageUri"]


def test_export_request_matches_aws_sdk_contract(isolated, tmp_path):
    import botocore.session
    from botocore.validate import validate_parameters

    docs, group, registry, name, ready = isolated
    binding = binding_for(group, name, registry["models"][name])
    request, _, _ = isolated_export.prepare(
        docs.s3,
        binding,
        {"operation": "a" * 64, "cutoff": ready["cutoff"], "run_uri": "s3://bucket/run"},
        registry["models"][name]["config"],
        tmp_path,
        {"version": "doku-tf-run/v1", "files": {}},
    )
    shape = (
        botocore.session.get_session()
        .get_service_model("sagemaker")
        .operation_model("CreateProcessingJob")
        .input_shape
    )
    validate_parameters(request, shape)


def test_v2_validate_model_enforces_content_delivery_read_prefixes(isolated):
    from recommend_tf.platforms.model_management.contracts import validate_model

    docs, group, registry, name, _ = isolated
    model = copy.deepcopy(registry["models"][name])
    model["config"]["content_delivery"] = {
        "daily_root_uri": "s3://bucket/content-embeddings/v1",
        "use_sample_version": True,
    }
    model["config"]["model"]["input_features"]["content_emb"] = {
        "input_type": "pretrained_vector",
        "from": "item",
        "features": ["cu4plus9plus5"],
        "projection": {"dims": [32], "acts": ["relu"], "norms": ["ln"]},
    }
    model["config"]["model"]["dnn_inputs"] = [
        *model["config"]["model"]["dnn_inputs"],
        "content_emb",
    ]
    model["config_revision"] = digest(model["config"])
    pin_model(docs, group, model, model["runtime"])

    # Group read_prefixes does not yet include content-embeddings/v1 -> fail closed.
    with pytest.raises(ValueError, match="URI outside task group resources"):
        validate_model(name, model, group)

    allowed_group = copy.deepcopy(group)
    allowed_group["read_prefixes"] = [
        *allowed_group["read_prefixes"],
        "s3://bucket/content-embeddings/v1",
    ]
    validate_model(name, model, allowed_group)
