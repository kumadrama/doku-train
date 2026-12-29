"""Export sealed successful runs without running training or implementing serving."""

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from recommend_tf.inference.input_layout import validate as validate_layout

from .comm.artifact_integrity import checksum, files, reserve_output, verify_run
from .comm.datasvr.content_delivery import (
    CONTENT_VERSION_COLUMN,
    content_flag_references,
    has_history_pretrained_vectors,
    inject_content_dtypes,
    required_dictionaries,
    target_content_source_field,
)
from .comm.datasvr.prepared import digest, organize, tensor_batch
from .comm.export_tasks import DISCOVERY_SERVING_SIGNATURE, export_outputs
from .comm.input_types import input_leaves, preparation_types, project_columns
from .models import resolve_model
from .models.rerank.export_adapter import (
    expand_pretrained_batches,
    export,
    synthetic_pretrained_tables,
)


def exporter_identity():
    return digest(
        {
            str(p.relative_to(Path(__file__).parent)): checksum(p)
            for p in sorted(Path(__file__).parent.rglob("*.py"))
            if "tests" not in p.parts
        }
    )


def synthetic_batches(config, vocabs, feature_contract, input_layout=None):
    """Non-user fixtures for empty/default, OOV, duplicate and truncated histories."""
    model = resolve_model(config.get("model_type", "rerank"))
    params = model.parameters(config["model"], vocabs, dtypes=config["dtypes"])
    definitions = {f["name"]: f["dtype"] for f in feature_contract["features"]}
    defaults = config["dataset_config"]["feature_default_values"]
    row = {}
    for name, dtype in config["dtypes"].items():
        row[name] = (
            [] if definitions.get(name, "").startswith("list<") else "" if dtype == "str" else 0
        )
    batches = []
    for case in range(3):
        rows = []
        for index in range(case + 1):
            current = copy.deepcopy(row)
            for name in defaults:
                if name in current:
                    current[name] = None
            for group_name, group in params.input_features.items():
                for name in group["features"]:
                    if name not in current:
                        continue  # Derived in graph.
                    dtype = config["dtypes"][name]
                    value = "__synthetic_oov__" if dtype == "str" else 987654321
                    table = vocabs.get(params.embed_name.get(name), {})
                    if case == 2 and table.get("keys"):
                        value = table["keys"][0]
                        if group.get("value_features") and value <= 0:
                            value = next((x for x in table["keys"] if x > 0), 987654321)
                    if group.get("history_pooling"):
                        cap = config["histories"].get(group_name, {}).get("max_hist_size", 2)
                        if cap > 10000:
                            raise ValueError("synthetic verification history budget exceeded")
                        current[name] = [] if case == 0 else [value] * (cap + 1)
                        if "weight_feature" in group:
                            current[group["weight_feature"]] = [1.0] * len(current[name])
                    elif definitions.get(name, "").startswith("list<"):
                        current[name] = [value]
                    elif case:
                        current[name] = value
            if "content_index" in current:
                cidx = 0 if (case == 0 or index == 0) else (1 if index % 2 == 1 else 2)
                current["content_index"] = cidx
                if "content_present" in current:
                    current["content_present"] = 1.0 if cidx > 0 else 0.0
                if "has_episode_outlines" in current:
                    current["has_episode_outlines"] = 1.0 if cidx == 2 else 0.0
            for group in params.input_features.values():
                raw = group.get("raw_value_fields", [])
                if not raw:
                    continue
                n = len(current[group["features"][0]])
                time = params.history_times.get(group["from"])
                if time:
                    current[time.clock] = 1_700_000_001_000
                for field in raw:
                    spec = group.get("input_ops", {}).get(field, {})
                    if "pad_ids" in spec:
                        value = [1]
                    elif "encode_bitmap" in spec:
                        value = [spec["encode_bitmap"][0]]
                    elif time and time.timestamp == field:
                        value = 1_700_000_000
                    else:
                        value = False if config["dtypes"][field] == "bool" else 1
                    current[field] = [value] * n
            current = organize(current, defaults, params.input_features, config["histories"])
            if input_layout is not None and case:
                for path, spec in input_leaves(config["dtypes"]):
                    if len(path) == 1 and isinstance(spec, str):
                        continue
                    parent = current
                    for field in path[:-1]:
                        parent = parent[field]
                    if isinstance(spec, dict):
                        width = input_layout["array_widths"][".".join(path)]
                        size = 1 if case == 1 else width
                        empty, full = (
                            ("", "__synthetic_oov__") if spec["dtype"] == "str" else (0, 1)
                        )
                        parent[path[-1]] = [empty if i % 2 == 0 else full for i in range(size)]
                    else:
                        parent[path[-1]] = (
                            "__synthetic_oov__" if spec == "str" else True if spec == "bool" else 1
                        )
            rows.append(current)
        if preparation_types(config["dtypes"]):
            # Use the same validated struct projection as training, after defaults.
            columns = project_columns({k: [r[k] for r in rows] for k in rows[0]}, config["dtypes"])
            rows = [{k: v[i] for k, v in columns.items()} for i in range(len(rows))]
        encoded = tensor_batch(rows, params, config["dtypes"])
        if CONTENT_VERSION_COLUMN in encoded["item"]:
            encoded["item"].pop(CONTENT_VERSION_COLUMN)
            cidx = np.asarray(
                [
                    0 if (case == 0 or i == 0) else (1 if i % 2 == 1 else 2)
                    for i in range(len(rows))
                ],
                dtype=np.int32,
            )
            flags = content_flag_references(config["model"])
            if target_content_source_field(params) is not None or "content_index" in flags:
                encoded["item"]["content_index"] = cidx
            if "content_present" in flags:
                encoded["item"]["content_present"] = (cidx > 0).astype(np.float32)
            if "has_episode_outlines" in flags:
                encoded["item"]["has_episode_outlines"] = (cidx == 2).astype(np.float32)
        batches.append(encoded)
    return batches


def execute(
    run_dir,
    output,
    *,
    outputs=None,
    evidence=None,
    broadcast_feat=None,
    include_serving_version=False,
    include_discovery_serving_version=False,
    input_layout=None,
    catalog_rows=None,
    catalog_lineage=None,
    catalog_gate=None,
):
    if include_serving_version and include_discovery_serving_version:
        raise ValueError("expected exactly one serving metadata signature")
    serving_version_signature = (
        DISCOVERY_SERVING_SIGNATURE
        if include_discovery_serving_version
        else "serving_default"
        if include_serving_version
        else None
    )
    root, output = Path(run_dir).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sealed = verify_run(root, evidence)
    status_name = (
        "daily-status.json" if (root / "daily-status.json").exists() else "experiment-status.json"
    )
    status = json.loads((root / status_name).read_text())
    legacy_selected = status.get("status") == "selected"
    if status.get("status") != "completed" and not legacy_selected:
        raise ValueError("export requires a successful selected run")
    selection = json.loads((root / "training/selection.json").read_text())
    if legacy_selected:
        from .comm.epoch_metrics import read_selected_metrics

        selected_path = "training/selected-model-metrics.json"
        if (
            selected_path not in sealed["files"]
            or status.get("test") != "not_requested"
            or status.get("selection") != selection
        ):
            raise ValueError("legacy selected run lacks sealed completion evidence")
        selected = json.loads((root / selected_path).read_text())
        config = json.loads((root / "experiment-config.json").read_text())
        if selected.get("status") != "selected" or selected != read_selected_metrics(root, config):
            raise ValueError("legacy selected metrics differ from checkpoint evidence")
    epoch = selection["epoch"]
    if type(epoch) is not int or epoch < 1:
        raise ValueError("invalid selected epoch")
    expected_name = f"epoch-{epoch:04d}"
    if (
        Path(selection["checkpoint"]).name != expected_name
        or ".." in Path(selection["checkpoint"]).parts
    ):
        raise ValueError("invalid checkpoint selection path")
    checkpoint = root / "training" / expected_name
    config = json.loads((root / "experiment-config.json").read_text())
    structured = bool(preparation_types(config["dtypes"]))
    if structured and input_layout is None:
        raise ValueError(
            "Struct/variable-array inputs require a new inference input contract; v1 export is unsupported"
        )
    if input_layout is not None:
        widths = validate_layout(input_layout)
        arrays = {
            ".".join(path)
            for path, spec in input_leaves(config["dtypes"])
            if isinstance(spec, dict)
        }
        if set(widths) != arrays:
            raise ValueError("export input layout must cover exactly the variable array fields")
    runtime = json.loads((root / "resolved-config.json").read_text())
    vocabs = json.loads((root / "training/feature-state.json").read_text())
    model = resolve_model(config.get("model_type", "rerank"))
    params = model.parameters(
        runtime["model"],
        vocabs,
        dtypes=runtime.get("dtypes"),
        histories=config.get("histories", {}),
    )
    pretrained_dicts = required_dictionaries(params)
    if has_history_pretrained_vectors(params):
        raise NotImplementedError("History pretrained_vector export is not yet implemented")
    content_delivery_meta = None
    pretrained_vector_dims = None
    if pretrained_dicts:
        content_meta_path = root / "input/content-delivery.json"
        if not content_meta_path.exists():
            raise ValueError("pretrained_vector export requires sealed input/content-delivery.json")
        content_delivery_meta = json.loads(content_meta_path.read_text())
        primary_meta = content_delivery_meta["primary"]
        primary_dicts = primary_meta.get("dictionaries", {})
        pretrained_vector_dims = {}
        for name in pretrained_dicts:
            if name not in primary_dicts:
                raise ValueError(
                    f"Sealed content-delivery.json missing pretrained dictionary {name!r}"
                )
            shape = primary_dicts[name].get("shape")
            pretrained_vector_dims[name] = (
                int(shape[-1]) if shape else int(primary_meta["dimension"])
            )
    lineage = json.loads((root / "training/lineage.json").read_text())
    record = json.loads((checkpoint / "checkpoint.json").read_text())
    is_daily_content = "daily_root_uri" in (config.get("content_delivery") or {})
    expected_dtypes = (
        inject_content_dtypes(
            config["dtypes"],
            config["model"],
            has_pretrained_vectors=bool(pretrained_dicts),
            is_daily=is_daily_content,
        )
        if pretrained_dicts
        else dict(config["dtypes"])
    )
    expected_runtime = {
        **{
            k: v
            for k, v in config.items()
            if k not in ("dataset_config", "histories", "item_filter", "online_config")
            and (k != "export_tasks" or k in runtime)
        },
        "dtypes": expected_dtypes,
        "prepared_identity": runtime["prepared_identity"],
    }
    if getattr(params, "history_times", None):
        expected_runtime["histories"] = config["histories"]
    if runtime != expected_runtime:
        raise ValueError("export config differs from resolved training config")
    source = {k: lineage[k] for k in ("source_digest", "lock_digest", "python", "tensorflow")}
    if (
        record["epoch"] != epoch
        or record["identity"] != lineage["identity"]
        or digest({"config": runtime, "vocabs": vocabs, "source": source}) != record["identity"]
    ):
        raise ValueError("checkpoint/config/feature state identity mismatch")
    outputs = export_outputs(config, outputs if outputs is not None else {})
    required = {
        status_name,
        "experiment-config.json",
        "resolved-config.json",
        "training/selection.json",
        "training/feature-state.json",
        "training/lineage.json",
        "training/metrics.json",
        "input/record.json",
        "input/manifest.json",
        "input/contracts/features.json",
        "input/contracts/labels.json",
    }
    if content_delivery_meta is not None:
        required.add("input/content-delivery.json")
    required.update(
        f"training/{expected_name}/{p.name}" for p in checkpoint.iterdir() if p.is_file()
    )
    if (
        not required <= sealed["files"].keys()
        or not (checkpoint / "model.index").exists()
        or not list(checkpoint.glob("model.data-*"))
    ):
        raise ValueError("incomplete sealed run evidence")
    manifest = json.loads((root / "input/manifest.json").read_text())
    frozen = json.loads((root / "input/record.json").read_text())
    prepared_identity_payload = {
        "manifest": manifest,
        "source": source,
        "model": config["model"],
        **({"model_type": config["model_type"]} if "model_type" in config else {}),
        "defaults": config["dataset_config"]["feature_default_values"],
        "histories": config["histories"],
        "item_filter": config["item_filter"],
        **preparation_types(expected_dtypes),
    }
    if content_delivery_meta is not None:
        prepared_identity_payload["content_delivery"] = content_delivery_meta
    prepared_identity = digest(prepared_identity_payload)
    if (
        prepared_identity != runtime["prepared_identity"]
        or prepared_identity != lineage["prepared_identity"]
    ):
        raise ValueError("frozen feature preparation differs from training identity")
    if frozen["manifest_file_sha256"] != checksum(root / "input/manifest.json") or any(
        frozen["contract_digests"][k] != checksum(root / f"input/contracts/{k}.json")
        for k in ("features", "labels")
    ):
        raise ValueError("frozen input record differs from sealed input")
    if broadcast_feat is not None:
        runtime = {**runtime, "model": {**runtime["model"], "broadcast_feat": broadcast_feat}}
    exporter_source = exporter_identity()
    feature_contract = json.loads((root / "input/contracts/features.json").read_text())
    labels = json.loads((root / "input/contracts/labels.json").read_text())["labels"]
    batches = synthetic_batches(
        {**config, "dtypes": expected_dtypes}, vocabs, feature_contract, input_layout
    )
    model_type = config.get("model_type", "rerank")
    is_cangen = model_type == "cangen"
    if is_cangen:
        if input_layout is not None:
            raise ValueError("cangen export does not support structured input_layout")
        if not catalog_rows:
            raise ValueError("cangen export requires full-catalog drama rows")
    version = digest(
        {
            "identity": record["identity"],
            "checkpoint": {
                k: v
                for k, v in sealed["files"].items()
                if k.startswith(f"training/{expected_name}/model.")
            },
            "outputs": outputs,
            **({"broadcast_feat": broadcast_feat} if broadcast_feat else {}),
            **({"include_serving_version": True} if include_serving_version else {}),
            **(
                {"include_discovery_serving_version": True}
                if include_discovery_serving_version
                else {}
            ),
            "exporter_source_digest": exporter_source,
            **(
                {"pretrained_vector_dims": pretrained_vector_dims}
                if pretrained_vector_dims is not None
                else {}
            ),
            **({"input_layout": input_layout} if input_layout is not None else {}),
            **(
                {"item_catalog_lineage": catalog_lineage}
                if is_cangen and catalog_lineage is not None
                else {}
            ),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        reserve_output(output),
        tempfile.TemporaryDirectory(prefix=".export-", dir=output.parent) as directory,
    ):
        package = Path(directory) / "package"
        package.mkdir()
        gates_report = None
        if is_cangen:
            from .models.cangen.export_adapter import export_cangen

            gate_cfg = catalog_gate or {}
            signature, gates_report = export_cangen(
                runtime,
                config,
                vocabs,
                checkpoint,
                package / "saved_model",
                package / "item_embeddings.npz",
                batches,
                catalog_rows,
                outputs,
                set(labels) - set(config["dataset_config"]["features"]),
                version,
                serving_version_signature=serving_version_signature,
                min_item_count=gate_cfg.get("min_item_count", 1),
                max_drop_ratio=gate_cfg.get("max_drop_ratio", 0.2),
                previous_item_count=gate_cfg.get("previous_item_count"),
            )
            signature.update(
                version="doku-tf-cangen-signature/v1",
                output_units=outputs,
                model_version=version,
                input_stage="organized_padded_features",
                response_order="request_order",
            )
        else:
            signature = export(
                runtime,
                vocabs,
                checkpoint,
                package / "saved_model",
                batches,
                outputs,
                set(labels) - set(config["dataset_config"]["features"]),
                version,
                serving_version_signature=serving_version_signature,
                input_layout=input_layout,
                pretrained_vector_dims=pretrained_vector_dims,
            )
            signature.update(
                version="doku-tf-signature/v2"
                if input_layout is not None
                else "doku-tf-signature/v1",
                output_units=outputs,
                model_version=version,
                input_stage="organized_struct_features"
                if input_layout is not None
                else "organized_padded_features",
                response_order="request_order",
            )
        raw_fields = {value["source_field"] for value in signature["inputs"].values()} - {"length"}
        if input_layout is not None:
            raw_fields = {field.split(".", 1)[0] for field in raw_fields}
        # Sorting/truncation can depend on a companion field that is not itself
        # reachable in the graph (for example weights used only for top-k order).
        active_groups = {v["source_group"] for v in signature["inputs"].values()}
        # Export resolved physical fields for both timed and untimed value lists.
        raw_groups = (
            params.input_features
            if any("value_features" in g for g in params.input_features.values())
            else config["model"]["input_features"]
        )
        for group in raw_groups.values():
            if group.get("history_pooling") and group["from"] in active_groups:
                raw_fields.update(group["features"])
                raw_fields.update(group.get("raw_value_fields", []))
                if "weight_feature" in group:
                    raw_fields.add(group["weight_feature"])
        feature_dtypes = {k: v for k, v in expected_dtypes.items() if k != CONTENT_VERSION_COLUMN}
        if pretrained_vector_dims is not None:
            feature_dtypes.setdefault("content_present", "float32")
            if "has_episode_outlines" in raw_fields:
                feature_dtypes.setdefault("has_episode_outlines", "float32")
        if is_cangen:
            user_group_names = set(params.user_tower_inputs)
            exported_input_features = {
                k: v for k, v in config["model"]["input_features"].items() if k in user_group_names
            }
            exported_histories = {
                k: v for k, v in config["histories"].items() if k in user_group_names
            }
            exported_transformations = list(getattr(params, "user_transformations", []))
        else:
            exported_input_features = raw_groups
            exported_histories = config["histories"]
            exported_transformations = config["model"].get("feature_transformations", [])
        feature_config = {
            "required_raw_fields": sorted(raw_fields),
            "defaults": {
                k: v
                for k, v in config["dataset_config"]["feature_default_values"].items()
                if k in raw_fields
            },
            "histories": exported_histories,
            "input_features": exported_input_features,
            "dtypes": {k: v for k, v in feature_dtypes.items() if k in raw_fields},
            "transformations_in_graph": exported_transformations,
            **(
                {"pretrained_vectors": pretrained_vector_dims}
                if pretrained_vector_dims is not None
                else {}
            ),
        }
        if input_layout is not None:
            feature_config["input_layout"] = input_layout
            from .models.rerank.export_adapter import wire_values

            probe_batches = (
                expand_pretrained_batches(
                    batches,
                    runtime["model"],
                    synthetic_pretrained_tables(pretrained_vector_dims),
                )
                if pretrained_vector_dims is not None
                else batches
            )
            probes = []
            for batch in probe_batches:
                values = wire_values(batch, input_layout["array_widths"])
                tensors = {}
                for key, spec in signature["inputs"].items():
                    field = spec["source_field"] + (
                        "__length" if spec.get("component") == "lengths" else ""
                    )
                    tensors[key] = values[spec["source_group"]][field].tolist()
                probes.append({"signature_name": "serving_default", "inputs": tensors})
            (package / "synthetic-probes.json").write_text(json.dumps(probes, sort_keys=True))
        extra_files = {}
        recall_eval_summary = None
        if is_cangen:
            ep_metrics_path = root / "training/epoch-metrics" / f"{epoch:04d}.json"
            if ep_metrics_path.exists():
                ep_record = json.loads(ep_metrics_path.read_text())
                recall_eval_summary = ep_record.get("validation_recall_metrics")
            extra_files["export-report.json"] = {
                "schema_version": "doku-tf-cangen-export-report/v1",
                "model_version": version,
                "selected_epoch": epoch,
                "selection": selection,
                "gates": gates_report,
                "item_catalog_lineage": catalog_lineage,
                "recall_eval_summary": recall_eval_summary,
            }
        for name, value in {
            "signature.json": signature,
            "feature-state.json": vocabs,
            "feature-config.json": feature_config,
            "lineage.json": {
                **lineage,
                "selected_epoch": epoch,
                "source_evidence_digest": digest(sealed),
                "input": json.loads((root / "input/record.json").read_text()),
                "dataset": {
                    k: json.loads((root / "input/manifest.json").read_text())[k]
                    for k in (
                        "dataset_id",
                        "dataset_version",
                        "feature_schema_version",
                        "label_definition_version",
                        "as_of_ms",
                    )
                },
                "exporter_source_digest": exporter_source,
                **(
                    {"item_catalog_lineage": catalog_lineage}
                    if is_cangen and catalog_lineage is not None
                    else {}
                ),
            },
            **extra_files,
        }.items():
            (package / name).write_text(json.dumps(value, sort_keys=True, allow_nan=False))
        manifest = {
            "version": (
                "doku-tf-cangen-inference/v1"
                if is_cangen
                else "doku-tf-inference/v2"
                if input_layout is not None
                else "doku-tf-inference/v1"
            ),
            "model_version": version,
            "files": files(package),
            "verification": {
                "kind": (
                    "cangen_dual_tower_integrity_v1"
                    if is_cangen
                    else "synthetic_eval_savedmodel_parity"
                ),
                "batches": len(batches),
                "rtol": 1e-5 if is_cangen else 1e-6,
                "atol": 1e-5 if is_cangen else 1e-7,
                **(
                    {"serving_version_signature": serving_version_signature}
                    if serving_version_signature
                    else {}
                ),
            },
            **(
                {
                    "item_count": len(catalog_rows),
                    "item_catalog_lineage": catalog_lineage,
                    "recall_eval_summary": recall_eval_summary,
                }
                if is_cangen
                else {}
            ),
        }
        (package / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
        # Replace only our exclusively reserved empty directory with the complete package.
        os.rename(package, output)
    return {
        "model_version": version,
        "manifest_sha256": checksum(output / "manifest.json"),
        "path": str(output),
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("run", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--outputs", help="Output units and legacy task selection (JSON file)")
    parser.add_argument("--broadcast-feat")
    parser.add_argument("--input-layout", help="Explicit structured serving input layout JSON")
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--include-serving-version", action="store_true")
    identity.add_argument("--include-discovery-serving-version", action="store_true")
    parser.add_argument(
        "--evidence", help="Audited checksum inventory for historical unsealed runs"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            execute(
                args.run,
                args.output,
                outputs=json.loads(Path(args.outputs).read_text()) if args.outputs else None,
                broadcast_feat=args.broadcast_feat,
                include_serving_version=args.include_serving_version,
                include_discovery_serving_version=args.include_discovery_serving_version,
                input_layout=json.loads(Path(args.input_layout).read_text())
                if args.input_layout
                else None,
                evidence=json.loads(Path(args.evidence).read_text()) if args.evidence else None,
            )
        )
    )


if __name__ == "__main__":
    main()
