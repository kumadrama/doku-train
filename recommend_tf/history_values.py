"""Data-only history contract shared by the TF trainer and the request adapter.

No storage, TensorFlow, NumPy or training imports. Raw nested attributes are
aligned before padding. Raw dependencies and nested layouts come from the frozen artifact.
"""

import math


def history_fields(group):
    if group.get("input_type") == "pretrained_vector" and "pretrained_source_field" in group:
        fields = [group["pretrained_source_field"]]
    else:
        fields = list(group["features"])
    if "weight_feature" in group:
        fields.append(group["weight_feature"])
    return fields + group.get("raw_value_fields", [])


def effective_history_policy(name, group, histories):
    if not histories:
        return None
    if name in histories:
        return histories[name]
    return histories.get(group.get("from"))


def policy_kind(policy):
    cap = policy.get("max_hist_size")
    if type(cap) is not int or cap < 1:
        raise ValueError("Invalid history cap")
    keys = {"max_hist_size", "truncate", "duplicates"}
    kind = policy.get("truncate"), policy.get("duplicates")
    if kind == ("tail", "preserve") and set(policy) == keys:
        return "tail"
    if (
        kind == ("top_weight", "sum_weights")
        and set(policy) == keys | {"tie_break"}
        and policy["tie_break"] == "raw_id_ascending"
    ):
        return "top_weight"
    raise ValueError("Unsupported history policy")


def organize_history(row, group, policy):
    fields = history_fields(group)
    ids = row[fields[0]]
    if ids is None or any(x is None for x in ids):
        raise ValueError("History must be defaulted and contain no null elements")
    if any(row.get(f) is None or len(row[f]) != len(ids) for f in fields):
        raise ValueError("Unaligned history fields")
    if not policy:
        return len(ids)
    cap = policy["max_hist_size"]
    if policy_kind(policy) == "tail":
        for field in fields:
            row[field] = row[field][-cap:]
        return len(row[fields[0]])
    if len(group["features"]) != 1 or "weight_feature" not in group:
        raise ValueError("Weighted history requires one ID field and weights")
    merged, first = {}, {}
    weight_field = group["weight_feature"]
    sides = group.get("raw_value_fields", [])
    for idx, key in enumerate(ids):
        weight = row[weight_field][idx]
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("History weight must be finite and nonnegative")
        origin = first.setdefault(key, idx)
        if origin != idx and any(row[f][origin] != row[f][idx] for f in sides):
            raise ValueError("Conflicting side information for a duplicate history ID")
        merged[key] = merged.get(key, 0.0) + weight
        if not math.isfinite(merged[key]):
            raise ValueError("Merged history weight overflow")
    keys = sorted(merged, key=lambda k: (-merged[k], k))[:cap]
    row[fields[0]] = keys
    row[weight_field] = [merged[key] for key in keys]
    for field in sides:
        row[field] = [row[field][first[key]] for key in keys]
    return len(keys)


def apply_input_op(spec, sequence):
    """Execute a compiled feature transformation before model input padding."""
    if "pad_ids" in spec:
        width = spec["pad_ids"]
        result = []
        for ids in sequence:
            if (
                not isinstance(ids, (list, tuple))
                or len(ids) > width
                or any(type(k) is not int or not 0 < k < 2**63 for k in ids)
            ):
                raise ValueError("Invalid nested ID sequence")
            result.append([*ids] + [0] * (width - len(ids)))
        return result
    if "encode_bitmap" in spec:
        names = spec["encode_bitmap"]
        table = {name: 1 << i for i, name in enumerate(names)}
        result = []
        for labels in sequence:
            if not isinstance(labels, (list, tuple)):
                raise ValueError("Expected a list of labels per position")
            code = 0
            for label in labels:
                if not isinstance(label, str) or not label:
                    raise ValueError("Invalid nested label")
                code |= table.get(label, 1 << len(names))
            result.append(code)
        return result
    if spec:
        raise ValueError("Unsupported history input operation")
    return sequence
