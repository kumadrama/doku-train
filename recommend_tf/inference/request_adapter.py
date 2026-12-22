"""Versioned raw-feature wire protocol; no train imports or feature-state fitting."""

import math

from recommend_tf.history_values import apply_input_op, history_fields, organize_history


def scalar(value, dtype):
    if dtype in {"str", "string"}:
        if not isinstance(value, str):
            raise ValueError("string feature required")
    elif dtype == "bool":
        if not isinstance(value, bool):
            raise ValueError("boolean feature required")
    elif dtype in {"int32", "int64"}:
        bits = 32 if dtype == "int32" else 64
        if type(value) is not int or not -(2 ** (bits - 1)) <= value < 2 ** (bits - 1):
            raise ValueError("integer feature out of range")
    elif dtype in {"float32", "float64"}:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("finite numeric feature required")
        if dtype == "float32" and abs(value) > 3.4028235e38:
            raise ValueError("float32 overflow")
    else:
        raise ValueError("unsupported input dtype")
    return value


def prepare(payload, artifact, *, max_batch, max_history):
    if artifact.get("signature", {}).get("version") == "doku-tf-signature/v2":
        raise ValueError("structured signature requires prepared tensor requests")
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "instances"}:
        raise ValueError("request requires schema_version and instances")
    if payload["schema_version"] != "doku-tf-request/v1":
        raise ValueError("unsupported request version")
    rows = payload["instances"]
    if not isinstance(rows, list) or not 0 < len(rows) <= max_batch:
        raise ValueError("batch outside configured limit")
    cfg, signature = artifact["config"], artifact["signature"]
    groups = cfg["input_features"]
    # Only groups reachable from the serving signature are evaluated.
    active = {v["source_group"] for v in signature["inputs"].values()} - {"item"}
    histories = {
        n: g for n, g in groups.items() if g.get("history_pooling") and g["from"] in active
    }
    for group in histories.values():
        if "value_features" in group and not {"raw_value_fields", "input_ops"} <= group.keys():
            raise ValueError("Use the adapter matching this history artifact")
    required = set(cfg["required_raw_fields"])
    fields = {f: group for group in histories.values() for f in history_fields(group)}
    required.update(fields)
    nested = {f: group.get("input_ops", {}).get(f, {}) for f, group in fields.items()}
    organized = []
    for original in rows:
        if not isinstance(original, dict) or set(original) - required:
            raise ValueError("unknown input fields")
        row = dict(original)
        for group in histories.values():
            if "weight_feature" in group:
                ids, weights = row.get(group["features"][0]), row.get(group["weight_feature"])
                if (ids is None) != (weights is None):
                    raise ValueError("history IDs and weights must be supplied together")
        for name in required:
            value = row.get(name)
            if value is None:
                value = cfg["defaults"].get(name)
            dtype = cfg["dtypes"].get(name)
            if name in fields:
                if not isinstance(value, list) or len(value) > max_history:
                    raise ValueError("invalid history size or type")
                if nested[name]:
                    # Defer nested encoding until after the common alignment policy.
                    row[name] = value
                else:
                    row[name] = [scalar(v, dtype) for v in value]
            else:
                row[name] = scalar(value, dtype)
        lengths = {}
        for name, group in histories.items():
            size = organize_history(row, group, cfg["histories"].get(name))
            for field in group.get("input_ops", {}):
                row[field] = apply_input_op(nested[field], row[field])
            if "weight_feature" in group:
                field = group["weight_feature"]
                row[field] = [scalar(v, cfg["dtypes"][field]) for v in row[field]]
            source = group["from"]
            if source in lengths and lengths[source] != size:
                raise ValueError("ambiguous shared history length")
            lengths[source] = size
        organized.append((row, lengths))
    tensors = {}
    for key, spec in signature["inputs"].items():
        field, group = spec["source_field"], spec["source_group"]
        if group == "item":
            values = [row[field] for row, _ in organized]
        elif field == "length":
            values = [lengths[group] for _, lengths in organized]
        else:
            width = max(1, max(lengths[group] for _, lengths in organized))
            pad = {"string": "", "bool": False}.get(spec["dtype"], 0)
            if "pad_ids" in nested.get(field, {}):
                pad = [0] * nested[field]["pad_ids"]
            values = [row[field] + [pad] * (width - len(row[field])) for row, _ in organized]
        rank = 2 if group != "item" and field != "length" else 1
        if "pad_ids" in nested.get(field, {}):
            rank = 3
        if len(spec["shape"]) != rank:
            raise ValueError("unsupported signature input rank")
        tensors[key] = values
    return {"signature_name": "serving_default", "inputs": tensors}, len(rows)
