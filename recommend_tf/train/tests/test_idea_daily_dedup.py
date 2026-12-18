"""Synthetic Idea event and timer deliveries through the daily executor."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recommend_tf.inference.tests.test_idea_publication import APIError, MemoryS3
from recommend_tf.inference.tests.test_official_pipeline import binding
from recommend_tf.platforms.sagemaker import daily_pipeline as pipeline
from recommend_tf.platforms.sagemaker.publish_model import ReleaseState


@pytest.fixture
def daily(tmp_path, monkeypatch):
    options = binding()
    options["data_source"] = {"freeze": "idea_mapped", "uri": "s3://synthetic/mapped"}
    options["idea_appconfig"] = {
        "endpoint_prefix": "idea-",
        "model_list_profile": "list",
        "models_config_profile": "models",
    }
    options["executor_stop_events"] = {
        "cluster_arn": "cluster",
        "task_group": "family:idea",
        "log_group": "/events/idea",
    }
    options["max_wait_seconds"] = 3600
    args = SimpleNamespace(
        config=tmp_path / "config",
        binding=tmp_path / "binding",
        executor_arn="timer",
        ready=None,
        bootstrap_run=None,
        bootstrap_evidence=None,
        rollback_version=None,
        retry_id="",
    )
    args.binding.write_text(json.dumps(options))
    args.config.write_text("{}")
    ready = {"version": "idea-mapped-ready/v1", "cutoff": "2026-12-17", "sources": []}
    operation = pipeline.operation_identity({}, ready, options)
    s3, ecs, sm = MemoryS3(), Mock(), Mock()
    state = ReleaseState(s3, options["state_uri"], options["kms_key"])
    active = state.claim(operation, ready["cutoff"], ready=ready)
    active.update(executor="event", stage="training", training_request={"TrainingJobName": "job"})
    state.save()
    task = {
        "taskArn": "event",
        "clusterArn": "cluster",
        "group": "family:idea",
        "lastStatus": "RUNNING",
        "desiredStatus": "RUNNING",
        "startedAt": datetime.now(timezone.utc) - timedelta(minutes=1),
        "healthStatus": "UNKNOWN",
        "containers": [{"name": "pipeline", "lastStatus": "RUNNING"}],
    }
    ecs.describe_tasks.return_value = {"tasks": [task], "failures": []}
    sm.describe_training_job.return_value = {
        "TrainingJobName": "job",
        "TrainingJobStatus": "InProgress",
    }
    clients = {"s3": s3, "ecs": ecs, "sagemaker": sm, "appconfig": SimpleNamespace()}
    session = Mock()
    session.client.side_effect = lambda name: clients.get(name, Mock())
    monkeypatch.setattr("boto3.Session", Mock(return_value=session))
    step = Mock(side_effect=AssertionError("duplicate entered the release loop"))
    monkeypatch.setattr(pipeline, "step", step)
    return SimpleNamespace(
        args=args, state=state, active=active, ecs=ecs, task=task, sm=sm, s3=s3, step=step
    )


def test_running_duplicate_exits_without_publication_or_writes(daily, capsys):
    before = daily.s3.data.copy()
    assert pipeline.execute(daily.args) == "skipped_duplicate"
    record = json.loads(capsys.readouterr().out)
    assert record["event"] == "duplicate_executor_skipped"
    assert record["operation"] == daily.active["operation"]
    assert record["executor"] == "event"
    assert record["cutoff"] == "2026-12-17"
    assert daily.s3.data == before
    daily.ecs.describe_tasks.assert_called_once_with(cluster="synthetic", tasks=["event"])
    daily.sm.describe_training_job.assert_called_once_with(TrainingJobName="job")
    daily.step.assert_not_called()


@pytest.mark.parametrize("stage", ["claimed", "trained", "deploying"])
def test_duplicate_outside_training_never_starts_another_job(daily, stage):
    daily.active["stage"] = stage
    daily.state.save()
    before = daily.s3.data.copy()
    assert pipeline.execute(daily.args) == "skipped_duplicate"
    daily.sm.describe_training_job.assert_not_called()
    assert daily.s3.data == before


@pytest.mark.parametrize(
    "changes",
    [
        {"taskArn": "unrelated"},
        {"group": "family:other"},
        {"clusterArn": "other"},
        {"lastStatus": "PENDING"},
        {"desiredStatus": "STOPPED"},
        {"healthStatus": "UNHEALTHY"},
        {"startedAt": datetime.now(timezone.utc) - timedelta(hours=2)},
        {"containers": [{"name": "pipeline", "lastStatus": "STOPPED", "exitCode": 1}]},
    ],
)
def test_unverified_or_unhealthy_executor_still_blocks(daily, changes):
    daily.task.update(changes)
    before = daily.s3.data.copy()
    with pytest.raises(ValueError, match="previous ECS executor is not confirmed stopped"):
        pipeline.execute(daily.args)
    assert daily.s3.data == before


@pytest.mark.parametrize("status", ["Failed", "Stopped", "Stopping", "Unknown"])
def test_bad_training_state_still_blocks(daily, status):
    daily.sm.describe_training_job.return_value["TrainingJobStatus"] = status
    with pytest.raises(ValueError, match="not confirmed stopped"):
        pipeline.execute(daily.args)


@pytest.mark.parametrize("stage", ["training_failed", "rollback_pending", "unknown"])
def test_running_task_does_not_hide_a_bad_journal(daily, stage):
    daily.active["stage"] = stage
    daily.state.save()
    with pytest.raises(ValueError, match="not confirmed stopped"):
        pipeline.execute(daily.args)


def test_running_job_has_to_match_frozen_request(daily):
    daily.active["training_request"]["RoleArn"] = "expected"
    daily.state.save()
    daily.sm.describe_training_job.return_value["RoleArn"] = "unexpected"
    with pytest.raises(ValueError, match="not confirmed stopped"):
        pipeline.execute(daily.args)


def test_explicit_retry_still_requires_stopped_owner(daily):
    daily.args.retry_id = "recovery"
    daily.active["operation"] = pipeline.operation_identity(
        {}, daily.active["ready"], json.loads(daily.args.binding.read_text()), retry_id="recovery"
    )
    daily.state.save()
    with pytest.raises(ValueError, match="not confirmed stopped"):
        pipeline.execute(daily.args)


def test_another_recipe_on_same_day_is_a_conflict(daily):
    daily.args.config.write_text('{"model_name":"another"}')
    with pytest.raises(ValueError, match="already has an active release"):
        pipeline.execute(daily.args)
    daily.ecs.describe_tasks.assert_not_called()


def test_confirmed_stop_resumes_original_operation_and_surfaces_failure(daily):
    daily.task["lastStatus"] = "STOPPED"
    daily.step.side_effect = RuntimeError("real pipeline failure")
    with pytest.raises(RuntimeError, match="real pipeline failure"):
        pipeline.execute(daily.args)
    active = daily.step.call_args.args[3].value["active"]
    assert active == {**daily.active, "executor": "timer"}


def test_first_claim_persists_owner_and_input_together(daily):
    daily.s3.data.clear()
    state = ReleaseState(daily.s3, daily.state.uri, daily.state.kms_key)
    before = daily.s3.number
    state, _ = pipeline.claim_idea_daily(
        state, daily.active["operation"], daily.active["ready"], "timer"
    )
    written = ReleaseState(daily.s3, state.uri, state.kms_key).value["active"]
    assert written["executor"] == "timer"
    assert written["ready"] == daily.active["ready"]
    assert daily.s3.number == before + 1


@pytest.mark.parametrize("same_operation", [True, False])
def test_simultaneous_claim_rechecks_winning_executor(daily, monkeypatch, same_operation):
    # The event wins the initial conditional write after the timer reads an empty journal.
    if not same_operation:
        daily.active["operation"] = "other"
        daily.state.save()
    previous = daily.s3.data.copy()
    daily.s3.data.clear()
    monkeypatch.setattr(
        "recommend_tf.platforms.sagemaker.idea_mapped_input.next_ready",
        lambda *_: daily.active["ready"],
    )

    def competing_claim(*_):
        daily.s3.data.update(previous)

    monkeypatch.setattr(pipeline, "freeze_input", competing_claim)
    if same_operation:
        assert pipeline.execute(daily.args) == "skipped_duplicate"
    else:
        with pytest.raises(ValueError, match="differs from the requested operation"):
            pipeline.execute(daily.args)
        daily.ecs.describe_tasks.assert_not_called()
    assert daily.s3.data == previous


def test_read_failure_propagates(daily):
    daily.ecs.describe_tasks.side_effect = APIError("AccessDenied")
    with pytest.raises(APIError):
        pipeline.execute(daily.args)
