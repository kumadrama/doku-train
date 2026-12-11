"""Execute the fixed exporter in a separate CPU job; seal output only after success."""

import argparse
import json
import tempfile
from pathlib import Path

from recommend_tf.platforms.model_management.contracts import canonical, digest, exact
from recommend_tf.platforms.model_management.model_runtime import validate_runtime
from recommend_tf.platforms.sagemaker.daily_pipeline import fetch_run
from recommend_tf.platforms.sagemaker.publish_model import immutable_put

from .comm.artifact_integrity import checksum
from .runtime_validation import validate_service, verify_provenance


def execute(s3, payload, work):
    exact(
        payload,
        (
            "schema_version",
            "runtime",
            "runtime_sha256",
            "config",
            "service",
            "run_uri",
            "run_inventory",
            "cutoff",
            "verify_selection",
            "output_prefix",
            "kms_key",
            "download_limit_bytes",
        ),
    )
    if payload["schema_version"] != "doku-model-export-request/v1":
        raise ValueError("unknown export request")
    runtime = validate_runtime(payload["runtime"])
    if digest(runtime) != payload["runtime_sha256"]:
        raise ValueError("export runtime digest differs")
    actual = verify_provenance(runtime["export"])
    validate_service(payload["config"], payload["service"])
    run, output = work / "run", work / "package"
    fetch_run(
        s3, payload["run_uri"], run, payload["download_limit_bytes"], payload["run_inventory"]
    )
    run_config = json.loads((run / "experiment-config.json").read_text())
    from .comm.datasvr.daily_window import split_cutoff

    if split_cutoff(run_config) != payload["cutoff"]:
        raise ValueError("export cutoff differs from source run")
    from .comm.export_tasks import publication_outputs

    if publication_outputs(run_config, payload["service"]) != payload["service"]["outputs"]:
        raise ValueError("source run export tasks differ")
    selection = json.loads((run / "training/selection.json").read_text())
    if payload["verify_selection"]:
        from .comm.early_stop import validate_early_stop

        options = validate_early_stop(payload["config"])
        if options is not None:
            status = json.loads((run / "daily-status.json").read_text())
            if status["selection"] != selection or any(
                selection.get(k) != options[k] for k in ("metric", "weight")
            ):
                raise ValueError("source run selection differs")
    from .export_model import execute as export

    service = payload["service"]
    export(
        run,
        output,
        outputs=service["outputs"],
        evidence=payload["run_inventory"],
        broadcast_feat=service.get("broadcast_feat"),
        input_layout=service.get("export_input_layout"),
        include_serving_version=service["identity_signature"] == "serving_default",
        include_discovery_serving_version=service["identity_signature"]
        == "serving_with_model_version",
    )
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["version"] != runtime["inference"]["artifact_contract"]:
        raise ValueError("exported artifact incompatible with bound inference runtime")
    result = {
        "version": "doku-tf-export/v1",
        "request_sha256": digest(payload),
        "runtime_sha256": payload["runtime_sha256"],
        "export_image": runtime["export"]["image_uri"],
        "provenance": actual,
        "source_run": {
            "uri": payload["run_uri"],
            "inventory_sha256": digest(payload["run_inventory"]),
        },
        "selected_epoch": selection["epoch"],
        "files": {
            p.relative_to(output).as_posix(): checksum(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    }
    source_event = run / "training/monitoring-event.json"
    if source_event.exists():
        event = json.loads(source_event.read_text())
        if (
            event["model_name"] == payload["config"]["model_name"]
            and event["run_uri"] == payload["run_uri"]
        ):
            result["monitoring_event"] = event
    prefix = payload["output_prefix"].rstrip("/")
    for name in result["files"]:
        immutable_put(s3, prefix + "/" + name, output / name, payload["kms_key"])
    committed = work / "COMMITTED.json"
    committed.write_bytes(canonical(result))
    immutable_put(s3, prefix + "/COMMITTED.json", committed, payload["kms_key"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text())
    if digest(payload) != args.sha256:
        raise ValueError("export request digest differs")
    import boto3

    with tempfile.TemporaryDirectory(prefix="doku-export-") as work:
        result = execute(boto3.client("s3"), payload, Path(work))
    print(json.dumps({"status": "completed", "request_sha256": result["request_sha256"]}))


if __name__ == "__main__":
    main()
