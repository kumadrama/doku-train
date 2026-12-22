"""Compile ordered history values into data dependencies and table bindings."""

import ast
import math

from .time_config import indexed_tables, time_fields


def _expressions(transforms, domain):
    result = {}
    for trans in transforms:
        if domain not in trans["apply_to"]:
            continue
        for field in trans["apply_to_features"] or [""]:
            body = ast.parse(trans["expr"].replace("[*]", field)).body
            if (
                len(body) != 1
                or not isinstance(body[0], ast.Assign)
                or len(body[0].targets) != 1
                or not isinstance(body[0].targets[0], ast.Name)
            ):
                raise ValueError("Expected one named history transformation")
            key = body[0].targets[0].id
            if key in result:
                raise ValueError("Duplicate history transformation: " + key)
            result[key] = body[0].value
    return result


def _raw_fields(group, expressions, dtypes):
    # Input columns are the leaves of the value expressions, in first-use order.
    raw = {}
    reserved = {*group["features"], group.get("weight_feature"), "length"}
    done = set()

    def require(field):
        if field in reserved or field in done:
            return
        if field in expressions:
            raise ValueError("Out-of-order history transformation: " + field)
        if dtypes is not None and not isinstance(dtypes.get(field), str):
            raise ValueError("Unknown value_features input: " + field)
        raw[field] = None

    for key, expr in expressions.items():
        if key in reserved or key in (dtypes or {}):
            raise ValueError("Derived value cannot overwrite an input: " + key)
        excluded = set()
        for node in ast.walk(expr):
            if isinstance(node, ast.Call):
                excluded.add(node.func)
            if isinstance(node, ast.Attribute):
                if (
                    not isinstance(node.value, ast.Name)
                    or node.value.id != "item"
                    or (dtypes is not None and node.attr not in dtypes)
                ):
                    raise ValueError("Invalid external history reference")
                excluded.add(node.value)
            if isinstance(node, ast.Name) and node not in excluded:
                require(node.id)
        done.add(key)
    for field in group["value_features"]:
        if field in reserved:
            raise ValueError("History keys and weights cannot be repeated in value_features")
        require(field)
    return list(raw)


_HISTORY_OPS = {"pad_ids", "encode_bitmap", "masked_id"}


def _calls(node):
    return (
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    )


def _input_ops(group, expressions, embed_name, dtypes):
    """Compile raw list packing and bind masked aliases. Never mutate the recipe."""
    inputs, bit_widths, masked = {}, {}, {}
    for target, expression in expressions.items():
        for call in _calls(expression):
            op = call.func.id
            if op not in _HISTORY_OPS:
                continue
            if (
                call is not expression
                or call.keywords
                or len(call.args) != 2
                or not isinstance(call.args[0], ast.Name)
            ):
                raise ValueError(op + " requires a separate assignment with two arguments")
            source, option = call.args[0].id, call.args[1]
            if op == "masked_id":
                if (
                    not isinstance(option, ast.Name)
                    or target not in group["value_features"]
                    or target not in embed_name
                ):
                    raise ValueError("masked_id requires a named gate and an embedded value output")
                if source in masked or option.id in masked:
                    raise ValueError("Cannot reuse masked_id as an ID or gate")
                masked[target] = (source, option.id)
                continue
            if source not in group["raw_value_fields"] or source in inputs:
                raise ValueError("Use a single input operation per raw history field")
            if op == "pad_ids":
                if (
                    not isinstance(option, ast.Constant)
                    or type(option.value) is not int
                    or option.value < 1
                ):
                    raise ValueError("pad_ids requires a positive literal width")
                inputs[source] = {op: option.value}
            else:
                if (
                    not isinstance(option, ast.List)
                    or not 1 <= len(option.elts) <= 62
                    or any(
                        not isinstance(x, ast.Constant)
                        or not isinstance(x.value, str)
                        or not x.value
                        for x in option.elts
                    )
                ):
                    raise ValueError("encode_bitmap requires 1 to 62 string labels")
                labels = [x.value for x in option.elts]
                if len(set(labels)) != len(labels):
                    raise ValueError("encode_bitmap requires unique labels")
                inputs[source] = {op: labels}
                bit_widths[target] = len(labels) + 1

    if set(inputs).intersection(group["value_features"]):
        raise ValueError("Use the packed alias in value_features")
    for expression in expressions.values():
        for call in _calls(expression):
            if (
                call.func.id == "multi_hot"
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in bit_widths
            ):
                if (
                    len(call.args) != 2
                    or not isinstance(call.args[1], ast.Constant)
                    or type(call.args[1].value) is not int
                    or call.args[1].value != bit_widths[call.args[0].id]
                ):
                    raise ValueError("Bitset width must include exactly one OOV bit")
        for node in ast.walk(expression):
            if isinstance(node, ast.Name) and node.id in masked:
                raise ValueError("masked_id outputs can only be consumed by embedding lookup")
    if dtypes is not None:
        for field in group["raw_value_fields"]:
            dtype = dtypes[field]
            if "encode_bitmap" in inputs.get(field, {}):
                if dtype not in ("str", "string"):
                    raise ValueError("encode_bitmap expects nested string labels")
            elif "pad_ids" in inputs.get(field, {}):
                if dtype != "int64":
                    raise ValueError("pad_ids requires int64")
            elif dtype not in ("int64", "int32", "float32", "float64", "bool"):
                raise ValueError("Unsupported numeric history dtype: " + field)
            elif (
                field in group["value_features"]
                and field in embed_name
                and dtype not in ("int64", "int32")
            ):
                raise ValueError("Embedding inputs must be integer IDs: " + field)
    group["input_ops"] = inputs
    return masked


def bind_values(cfg, dtypes, histories):
    groups = cfg["input_features"]
    domains = {name for name, g in groups.items() if g.get("value_features")}
    for trans in cfg["feature_transformations"]:
        if not trans["apply_to"] or set(trans["apply_to"]) - domains:
            expr = trans["expr"].replace("[*]", "field")
            if any(op in expr for op in _HISTORY_OPS) and any(
                call.func.id in _HISTORY_OPS for call in _calls(ast.parse(expr))
            ):
                raise ValueError("History input operators require aligned value_features")
    times = {}
    used = {f for g in groups.values() for f in [*g["features"], g.get("weight_feature")]}
    values = set()
    for name, g in groups.items():
        fields = g.get("value_features", [])
        if not fields:
            continue
        if (
            g["input_type"] != "embed"
            or g["from"] != name
            or len(g["features"]) != 1
            or g.get("history_pooling") not in ("weighted_mean", "attention")
        ):
            raise ValueError("Aligned values require a named, single-ID pooled history")
        key = g["features"][0]
        if g["history_pooling"] == "attention":
            scale = cfg["attn_scale"]
            if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("Expected positive attn_scale")
            if "weight_feature" in g:
                raise ValueError("ID attention does not use external weights")
            query = groups.get(g.get("hist_attn_query"), {})
            if (
                len(query.get("features", [])) != 1
                or query.get("input_type") != "embed"
                or query["from"] != "item"
                or cfg["embed_name"][query["features"][0]] != cfg["embed_name"][key]
            ):
                raise ValueError("Query and history must share the ID embedding")
        elif "weight_feature" not in g or "hist_attn_query" in g:
            raise ValueError("Missing history weights")
        if dtypes is not None and dtypes.get(key) != "int64":
            raise ValueError("Expected int64 history ID")
        for pair in cfg.get("fm_layers", []):
            if name in pair and (
                len(pair) != 2
                or pair[1] != name
                or pair[0] not in groups
                or groups[pair[0]]["from"] != "item"
                or groups[pair[0]]["input_type"] != "embed"
                or len(groups[pair[0]]["features"]) != 1
                or cfg["embed_name"][groups[pair[0]]["features"][0]] != cfg["embed_name"][key]
            ):
                raise ValueError("Use [candidate ID, history] to cross only the ID prefix")
        expressions = _expressions(cfg["feature_transformations"], name)
        raw = _raw_fields(g, expressions, dtypes)
        if used.intersection(raw):
            raise ValueError("value_features columns must be distinct across groups")
        used.update(raw)
        values.update(fields)
        g["raw_value_fields"] = raw
        masked = _input_ops(g, expressions, cfg["embed_name"], dtypes)
        time = time_fields(g, expressions, dtypes, masked)
        if time:
            times[name] = time
    if any(not cfg["embed_name"][f] for f in values & cfg["embed_name"].keys()):
        raise ValueError("Empty embedding table name")
    cfg["history_times"] = times
    cfg["indexed_sizes"], cfg["position_count"] = indexed_tables(cfg, times, histories)
