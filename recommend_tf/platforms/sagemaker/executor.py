"""ECS adapter for the existing publisher; explicit, digest-bound S3 inputs."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from .publish_model import location


def execute(args):
    from .daily_pipeline import execute as invoke

    return invoke(args)


def validate_binding(binding, config=None):
    from .runtime_binding import validate_binding as validate

    return validate(binding, config)


MAX_INPUT_BYTES = 8 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("metadata redirect forbidden")


def task_identity(metadata_uri, *, opener=None):
    """Only query the ECS task metadata endpoint, without proxies or redirects."""
    uri = urlsplit(metadata_uri)
    if (
        uri.scheme != "http"
        or uri.hostname != "169.254.170.2"
        or uri.port not in (None, 80)
        or uri.username
        or uri.password
        or uri.query
        or uri.fragment
        or not uri.path.startswith("/v4/")
    ):
        raise ValueError("ECS v4 metadata URI required")
    opener = opener or build_opener(ProxyHandler({}), NoRedirect())
    target = metadata_uri.rstrip("/") + "/task"
    with opener.open(target, timeout=5) as response:
        if response.geturl() != target:
            raise ValueError("metadata redirect forbidden")
        body = response.read(MAX_INPUT_BYTES + 1)
    if len(body) > MAX_INPUT_BYTES:
        raise ValueError("metadata too large")
    record = json.loads(body)
    arn = record["TaskARN"]
    if not isinstance(arn, str) or ":ecs:" not in arn or ":task/" not in arn:
        raise ValueError("invalid ECS TaskARN")
    return arn, record["Cluster"], record["Family"]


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


def download_json(s3, uri, expected, output):
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("explicit input SHA256 required")
    bucket, key = location(uri)
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as stream:
        body = stream.read(MAX_INPUT_BYTES + 1)
    if len(body) > MAX_INPUT_BYTES or hashlib.sha256(body).hexdigest() != expected:
        raise ValueError("input size or SHA256 mismatch")
    value = json.loads(body)
    Path(output).write_bytes(body)
    return value


def run(args, *, s3, metadata_uri, invoke=execute, identity=task_identity):
    arn, cluster, family = identity(metadata_uri)
    with tempfile.TemporaryDirectory(prefix="tf-executor-") as directory:
        root = Path(directory)
        values = {}
        for name in ("config", "ready", "binding"):
            if name == "ready" and not args.ready_uri:
                values[name] = {}
                continue
            values[name] = download_json(
                s3, getattr(args, name + "_uri"), getattr(args, name + "_sha256"), root / name
            )
        binding = values["binding"]
        if values["ready"].get("version") == "doku-tf-deferred/v1":
            if not binding.get("deferred_uri") or not args.ready_uri.startswith(
                binding["deferred_uri"].rstrip("/") + "/requests/"
            ):
                raise ValueError("untrusted deferred execution")
            original = values["ready"]["arguments"]
            current_policy = binding.get("runtime_policy")
            current_deferred = binding["deferred_uri"]
            for name in ("config", "ready", "binding"):
                values[name] = download_json(
                    s3, original[name + "_uri"], original[name + "_sha256"], root / name
                )
            if values["ready"].get("version") == "doku-tf-deferred/v1":
                raise ValueError("nested deferred execution forbidden")
            binding = values["binding"]
            if (
                binding.get("deferred_uri") != current_deferred
                or binding.get("runtime_policy") != current_policy
            ):
                raise ValueError("deferred execution policy ownership changed")
            for name, value in original.items():
                setattr(args, name, value)
        ready_recipe = values["ready"].get("config_sha256")
        if ready_recipe and ready_recipe != args.config_sha256:
            raise ValueError("ready and execution recipe differ")
        if (
            binding.get("runtime_policy")
            and not ready_recipe
            and (binding.get("legacy_ready_config_sha256") != args.config_sha256)
        ):
            raise ValueError("legacy ready recipe not explicitly allowed")
        expected_family = binding.get("monitoring", {}).get("task_family")
        if expected_family and family != expected_family:
            raise ValueError("ECS task family differs from the daily deployment")
        validate_binding(binding, values["config"])
        cluster_name = cluster.rsplit("/", 1)[-1]
        if binding["region"] != args.region or binding["ecs_cluster"] not in {
            cluster,
            cluster_name,
        }:
            raise ValueError("task environment differs from binding")
        if arn.split(":")[3] != args.region:
            raise ValueError("task region differs from binding")
        evidence = None
        if args.bootstrap_evidence_uri:
            if not args.bootstrap_run:
                raise ValueError("bootstrap evidence requires run")
            evidence = str(root / "evidence")
            download_json(s3, args.bootstrap_evidence_uri, args.bootstrap_evidence_sha256, evidence)
        receipt = None
        if binding.get("runtime_policy"):
            if not binding.get("deferred_uri"):
                raise ValueError("runtime policy requires deferred storage")
            from .recover_daily import enqueue, set_status

            receipt = enqueue(s3, binding, args, root)[1]
        try:
            result = invoke(
                SimpleNamespace(
                    **{
                        name: str(root / name) if name != "ready" or args.ready_uri else None
                        for name in values
                    },
                    executor_arn=arn,
                    bootstrap_run=args.bootstrap_run,
                    bootstrap_evidence=evidence,
                    rollback_version=args.rollback_version,
                    retry_id=args.retry_id,
                )
            )
        except Exception:
            # Keep the immutable request available for explicit recovery. Do not turn
            # a failed training attempt into an implicit retrain with a new retry id.
            raise
        if receipt:
            set_status(s3, binding, receipt, result or "completed")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    for name in ("config", "ready", "binding"):
        parser.add_argument(
            "--" + name + "-uri",
            default=os.environ.get("DOKU_" + name.upper() + "_URI"),
            required=name != "ready" and not os.environ.get("DOKU_" + name.upper() + "_URI"),
        )
        parser.add_argument(
            "--" + name + "-sha256",
            default=os.environ.get("DOKU_" + name.upper() + "_SHA256"),
            required=name != "ready" and not os.environ.get("DOKU_" + name.upper() + "_SHA256"),
        )
    parser.add_argument("--bootstrap-run")
    parser.add_argument("--bootstrap-evidence-uri")
    parser.add_argument("--bootstrap-evidence-sha256")
    parser.add_argument("--rollback-version")
    parser.add_argument("--retry-id", default="")
    args = parser.parse_args()
    import boto3

    if bool(args.ready_uri) != bool(args.ready_sha256):
        parser.error("ready URI and digest must be supplied together")
    s3 = boto3.Session(region_name=args.region).client("s3")
    while True:
        result = run(args, s3=s3, metadata_uri=os.environ["ECS_CONTAINER_METADATA_URI_V4"])
        if args.ready_uri or result != "deployed":
            return result


if __name__ == "__main__":
    main()
