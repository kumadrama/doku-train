"""Schema-derived graph domains; prepared columns and feed values stay flat."""

import ast

from recommend_tf.history_values import history_fields

from .content_delivery_contract import CONTENT_DERIVED_COLUMNS, CONTENT_VERSION_COLUMN
from .input_types import input_leaves


def domain_plan(dtypes, groups, transformations):
    leaves = input_leaves(dtypes)
    plan = {".".join(path): (path[0], ".".join(path[1:])) for path, _ in leaves if len(path) > 1}
    domains = {domain for domain, _ in plan.values()}
    histories = {g["from"] for g in groups.values() if g.get("history_pooling")}
    if domains & ({"item"} | histories):
        raise ValueError("Struct domain collides with item/history domain")
    available = {"item": {path[0] for path, _ in leaves if len(path) == 1}}
    if CONTENT_VERSION_COLUMN in available["item"]:
        available["item"].update(CONTENT_DERIVED_COLUMNS)
    for domain, field in plan.values():
        available.setdefault(domain, set()).add(field)
    for group in groups.values():
        if group.get("history_pooling"):
            available.setdefault(group["from"], set()).update(
                [
                    "length",
                    *history_fields(group),
                ]
            )
            if (
                group.get("input_type") == "pretrained_vector"
                and "pretrained_source_field" in group
            ):
                available[group["from"]].add(group["pretrained_source_field"] + "__content_index")
    for transformation in transformations:
        for domain in transformation["apply_to"]:
            if domain not in available:
                raise ValueError("Unknown transformation domain: " + domain)
            expressions = [
                transformation["expr"].replace("[*]", f)
                for f in transformation["apply_to_features"]
            ] or [transformation["expr"]]
            for expression in expressions:
                statement = ast.parse(expression).body
                if (
                    len(statement) != 1
                    or not isinstance(statement[0], ast.Assign)
                    or len(statement[0].targets) != 1
                    or not isinstance(statement[0].targets[0], ast.Name)
                ):
                    raise ValueError("Transformation must assign one domain field")
                available[domain].add(statement[0].targets[0].id)
    for group in groups.values():
        domain = group["from"]
        if domain not in available:
            raise ValueError("Unknown input domain: " + domain)
        if group.get("input_type") == "pretrained_vector":
            if group.get("history_pooling"):
                fields = [
                    group["pretrained_source_field"],
                    *group["features"],
                    *([group["weight_feature"]] if "weight_feature" in group else []),
                ]
            elif group.get("pretrained_explicit_mapping"):
                fields = [
                    "content_index",
                    group["pretrained_source_field"],
                    *group["features"],
                ]
            else:
                fields = ["content_index"]
        else:
            fields = group["features"] + (
                [group["weight_feature"]] if "weight_feature" in group else []
            )
        for field in fields:
            if domain == "item" and field in plan:
                raise ValueError("Use struct domain and relative field, not item/" + field)
            if field not in available[domain]:
                raise ValueError("Unknown input field: " + domain + "/" + field)
    return plan


def domain_view(features, plan):
    """Copy dictionaries only; never mutate the placeholder/feed mapping."""
    result = {domain: dict(fields) for domain, fields in features.items()}
    for flat, (domain, field) in plan.items():
        if flat not in result["item"] and field in result.get(domain, {}):
            continue
        if domain in features:
            raise ValueError("Struct domain already exists: " + domain)
        result.setdefault(domain, {})[field] = result["item"].pop(flat)
    return result
