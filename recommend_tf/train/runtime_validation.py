"""Run inside the selected training image; emit a digest-bound validation receipt."""

import argparse
import hashlib
import json
from pathlib import Path

from recommend_tf.platforms.model_management.contracts import digest, validate_config
from recommend_tf.platforms.model_management.model_runtime import validate_runtime


def provenance():
    package = Path(__file__).resolve().parents[1]
    sources = {
        str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((package / "train").rglob("*.py"))
    }
    return {
        "source_sha256": digest(sources),
        "lock_sha256": hashlib.sha256((package / "uv.lock").read_bytes()).hexdigest(),
    }


def verify_provenance(stage):
    actual = provenance()
    if any(stage[k] != v for k, v in actual.items()):
        raise ValueError("runtime source/lock differs from installed image")
    return actual


def validate_service(config, service):
    from recommend_tf.inference.input_layout import validate
    from recommend_tf.train.comm.export_tasks import publication_outputs
    from recommend_tf.train.comm.input_types import input_leaves

    validate_config(config, config["model_name"])
    if publication_outputs(config, service) != service["outputs"]:
        raise ValueError("service must explicitly resolve every export output")
    if set(service["probe"]["tasks"]) != set(service["outputs"]):
        raise ValueError("probe must cover all exported tasks")
    if service["probe"]["fixture_kind"] != "synthetic":
        raise ValueError("synthetic probe required")
    if "item_catalog" in service:
        from recommend_tf.train.models.cangen.item_catalog import validate_item_catalog_spec

        validate_item_catalog_spec(service["item_catalog"])
    if "export_input_layout" in service:
        widths = validate(service["export_input_layout"])
        arrays = {
            ".".join(path)
            for path, spec in input_leaves(config["dtypes"])
            if isinstance(spec, dict)
        }
        if set(widths) != arrays:
            raise ValueError("serving layout does not match declared variable arrays")


def receipt(runtime, config, service):
    validate_runtime(runtime)
    actual = verify_provenance(runtime["training"])
    validate_service(config, service)
    return {
        "schema_version": "doku-model-validation/v1",
        "runtime_sha256": digest(runtime),
        "config_revision": digest(config),
        "service_sha256": digest(service),
        "training_image": runtime["training"]["image_uri"],
        **actual,
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("runtime", "config", "service", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    result = receipt(
        *(json.loads(p.read_text()) for p in (args.runtime, args.config, args.service))
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True)


if __name__ == "__main__":
    main()
