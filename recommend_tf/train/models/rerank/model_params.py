"""Explicit current-path Finder config; reject silently ignored branches."""

import ast
import math
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml
from jsonschema import Draft202012Validator

from recommend_tf.history_values import effective_history_policy, history_fields

from ...comm.config_contract import validate_schema
from ...comm.input_domains import domain_plan
from ...comm.input_types import flat_dtypes
from ...comm.learning_rate import validate_schedules
from .value_config import bind_values


def layer(value, target=False):
    cfg = {
        "dims": [],
        "acts": [],
        "norms": [],
        "regs": [],
        "use_silu": False,
        "use_film": False,
        "layer_dropout": 1.0,
        "stop_grad": False,
    }
    allowed = set(cfg) | (
        {
            "num_outputs",
            "label",
            "from",
            "loss_type",
            "loss_weight",
            "loss_by_weight",
            "predict_fn",
            "soft_label",
            "metrics",
            "metric_label",
        }
        if target
        else set()
    )
    if set(value) - allowed:
        raise ValueError("Unsupported layer settings: " + str(set(value) - allowed))
    cfg.update(value)
    if len(cfg["dims"]) != len(cfg["acts"]) or any(a != "relu" for a in cfg["acts"]):
        raise ValueError("Current path requires one ReLU per dense layer")
    if cfg["use_film"] or cfg["use_silu"]:
        raise ValueError("Current path does not enable FiLM/SiLU")
    if not isinstance(cfg["regs"], list):
        raise ValueError("regs must be a list")
    if cfg["regs"] and (
        len(cfg["regs"]) != 2
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
            for x in cfg["regs"]
        )
        or cfg["regs"][0] != 0
    ):
        raise ValueError("regs must be [] or [0.0, finite nonnegative L2]")
    if not 0 < cfg["layer_dropout"] <= 1:
        raise ValueError("layer_dropout is a keep probability")
    if not cfg["norms"]:
        cfg["norms"] = [""] * len(cfg["dims"])
    if len(cfg["norms"]) != len(cfg["dims"]) or any(
        norm not in ("", "ln") for norm in cfg["norms"]
    ):
        raise ValueError("Expected one supported norm per hidden layer")
    if target:
        cfg.setdefault("from", "features")
        cfg.setdefault("loss_weight", "1.0")
        cfg.setdefault("loss_by_weight", False)
        if cfg["num_outputs"] < 1:
            raise ValueError("num_outputs must be positive")
    return cfg


@lru_cache(maxsize=1)
def model_schema():
    return Draft202012Validator(
        yaml.safe_load(Path(__file__).with_name("config.schema.yml").read_text())
    )


def _normalize_pretrained_embed_name(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("pretrained_embed_name must be a mapping")
    normalized = {}
    for field, target in raw.items():
        if not isinstance(field, str) or not field:
            raise ValueError("pretrained_embed_name keys must be nonempty strings")
        if isinstance(target, str):
            if not target:
                raise ValueError(f"pretrained_embed_name[{field!r}] must be nonempty")
            normalized[field] = [target]
        elif isinstance(target, list) and target:
            if any(not isinstance(item, str) or not item for item in target):
                raise ValueError(f"pretrained_embed_name[{field!r}] entries must be nonempty")
            if len(set(target)) != len(target):
                raise ValueError(f"pretrained_embed_name[{field!r}] contains duplicate entries")
            normalized[field] = list(target)
        else:
            raise ValueError(
                f"pretrained_embed_name[{field!r}] must be a nonempty string or list of strings"
            )
    return normalized


def _parse_pretrained_transforms(transformations):
    rename_aliases = {}
    non_rename = set()
    for trans in transformations:
        exprs = (
            [trans["expr"].replace("[*]", feat) for feat in trans["apply_to_features"]]
            if len(trans["apply_to_features"]) > 0
            else [trans["expr"]]
        )
        for expr in exprs:
            body = ast.parse(expr).body
            if (
                len(body) != 1
                or not isinstance(body[0], ast.Assign)
                or len(body[0].targets) != 1
                or not isinstance(body[0].targets[0], ast.Name)
            ):
                continue
            target = body[0].targets[0].id
            value = body[0].value
            for domain in trans["apply_to"]:
                key = (domain, target)
                if isinstance(value, ast.Name):
                    if key in rename_aliases or key in non_rename:
                        non_rename.add(key)
                        rename_aliases.pop(key, None)
                    else:
                        rename_aliases[key] = value.id
                else:
                    non_rename.add(key)
                    rename_aliases.pop(key, None)
    return rename_aliases, non_rename


def _resolve_pretrained_source(domain, field, rename_aliases, non_rename, flat_dtype_map):
    key = (domain, field)
    if key in non_rename:
        raise ValueError(
            f"pretrained_vector transformation for {domain}/{field} must be a single-step rename"
        )
    if key in rename_aliases:
        if flat_dtype_map is not None and field in flat_dtype_map:
            raise ValueError(
                f"pretrained_vector rename alias cannot overwrite input column: {field}"
            )
        source = rename_aliases[key]
        if (domain, source) in rename_aliases or (domain, source) in non_rename:
            raise ValueError(
                f"pretrained_vector rename alias cannot be chained: {domain}/{field} -> {source}"
            )
    else:
        source = field
    if flat_dtype_map is not None:
        if source not in flat_dtype_map:
            raise ValueError(f"Unknown pretrained_vector source field: {domain}/{source}")
        spec = flat_dtype_map[source]
        dtype = spec["dtype"] if isinstance(spec, Mapping) else spec
        if dtype not in ("int32", "int64"):
            raise ValueError(
                f"pretrained_vector source field {domain}/{source} must have integer dtype, got {dtype}"
            )
    return source


def parameters(config, vocabs=None, dtypes=None, *, histories=None):
    validate_schema(model_schema(), config)
    cfg = deepcopy(config)
    known = {
        "dense_use_weight_decay",
        "sparse_use_weight_decay",
        "sparse_weight_decay",
        "sparse_weight_decay_vars",
        "input_features",
        "feature_transformations",
        "embed_name",
        "pretrained_embed_name",
        "embed_dim",
        "embed_initializer_args",
        "dnn_inputs",
        "lhuc_inputs",
        "lhuc_share_embed",
        "target_layer_use_lhuc",
        "fm_layers",
        "output_layer",
        "tasks",
        "eval_tasks",
        "optimizer",
        "learning_rate",
        "learning_rate_schedule",
        "optimizer_args",
        "sparse_optimizer",
        "sparse_learning_rate",
        "sparse_learning_rate_schedule",
        "sparse_optimizer_args",
        "attn_scale",
        "output_layer_prefix",
        "target_layer_prefix",
        "target_scope_names",
        "broadcast_feat",
        "debug_tensor_histogram",
        "debug_sample_age",
        "embed_combiner",
    }
    unknown = set(cfg) - known
    if unknown:
        raise ValueError("Unsupported model settings: " + str(unknown))
    defaults = dict(
        dense_use_weight_decay=False,
        sparse_use_weight_decay=False,
        sparse_weight_decay=0.0,
        sparse_weight_decay_vars=[],
        attn_scale=1.0,
        output_layer_prefix="",
        target_layer_prefix="",
        target_scope_names={},
        broadcast_feat="item/i_drama_id",
        debug_tensor_histogram=[],
        debug_sample_age=[],
        embed_combiner="concat",
        optimizer="adam",
        learning_rate=0.001,
        optimizer_args={},
        sparse_optimizer="",
        sparse_learning_rate=0.001,
        sparse_optimizer_args={},
        fm_layers=[],
        lhuc_inputs=[],
        lhuc_share_embed=True,
        target_layer_use_lhuc=False,
        feature_transformations=[],
        pretrained_embed_name={},
        embed_initializer_args={"minval": -0.01, "maxval": 0.01},
    )
    defaults.update(cfg)
    cfg = defaults
    lhuc_inputs = cfg["lhuc_inputs"]
    if not isinstance(lhuc_inputs, list) or any(
        not isinstance(name, str) or not name for name in lhuc_inputs
    ):
        raise ValueError("lhuc_inputs must be a list of nonempty input group names")
    if len(set(lhuc_inputs)) != len(lhuc_inputs):
        raise ValueError("lhuc_inputs must contain unique input group names")
    if set(lhuc_inputs) - cfg["input_features"].keys():
        raise ValueError("lhuc_inputs must reference existing input_features groups")
    for key in ("lhuc_share_embed", "target_layer_use_lhuc"):
        if not isinstance(cfg[key], bool):
            raise ValueError(key + " must be boolean")
    validate_schedules(cfg)
    for trans in cfg["feature_transformations"]:
        trans.setdefault("apply_to_features", [])
        trans.setdefault("apply_to", ["item"])
    pretrained_map = _normalize_pretrained_embed_name(cfg.get("pretrained_embed_name"))
    cfg["pretrained_embed_name"] = pretrained_map
    rename_aliases, non_rename_transforms = _parse_pretrained_transforms(
        cfg["feature_transformations"]
    )
    flat_dtype_map = flat_dtypes(dtypes) if dtypes is not None else None
    used_pretrained_keys = set()
    declared_tables = set(cfg["embed_name"])
    for name, group in cfg["input_features"].items():
        group.setdefault("input_type", "embed")
        group.setdefault("combiner", "concat")
        group.setdefault("from", "item")
        if group["input_type"] not in ("scalar", "embed", "pretrained_vector") or (
            group["combiner"] != "concat"
        ):
            raise ValueError("Only scalar/embed/pretrained_vector concat groups are supported")
        if group["input_type"] == "pretrained_vector":
            if not group.get("features") or any(
                not isinstance(f, str) or not f for f in group["features"]
            ):
                raise ValueError("pretrained_vector requires nonempty features")
            if "projection" in group and group["projection"] is not None:
                group["projection"] = layer(group["projection"])
            mapped = [f in pretrained_map for f in group["features"]]
            if group.get("history_pooling"):
                if group["from"] == "item":
                    raise ValueError("History pretrained_vector requires a separate feature group")
                if group.get("value_features"):
                    raise ValueError("pretrained_vector history does not support value_features")
                if len(group["features"]) != 1:
                    raise ValueError(
                        "History pretrained_vector requires exactly one source feature"
                    )
                if not all(mapped):
                    raise ValueError(
                        "History pretrained_vector features must be declared in pretrained_embed_name"
                    )
                if group["history_pooling"] not in ("mean", "weighted_mean", "attention"):
                    raise ValueError(
                        "Unsupported history pooling: " + str(group["history_pooling"])
                    )
                if group["history_pooling"] == "weighted_mean" and not group.get("weight_feature"):
                    raise ValueError("weighted_mean history requires weight_feature")
                if group["history_pooling"] == "attention":
                    query = group.get("hist_attn_query")
                    if not query or query not in cfg["input_features"]:
                        raise ValueError(
                            f"History pretrained_vector group {name!r} requires valid hist_attn_query"
                        )
                feat = group["features"][0]
                raw_source = _resolve_pretrained_source(
                    group["from"],
                    feat,
                    rename_aliases,
                    non_rename_transforms,
                    flat_dtype_map,
                )
                group["pretrained_dictionaries"] = list(pretrained_map[feat])
                group["pretrained_source_field"] = raw_source
                group["pretrained_explicit_mapping"] = True
                used_pretrained_keys.add(feat)
            else:
                if group["from"] != "item":
                    raise ValueError("Non-history pretrained_vector must read from item")
                if any(mapped):
                    if not all(mapped):
                        raise ValueError(
                            "Cannot mix legacy dictionary names and pretrained_embed_name fields"
                        )
                    sources = []
                    dicts = []
                    for feat in group["features"]:
                        src = _resolve_pretrained_source(
                            "item",
                            feat,
                            rename_aliases,
                            non_rename_transforms,
                            flat_dtype_map,
                        )
                        if src not in sources:
                            sources.append(src)
                        for dict_name in pretrained_map[feat]:
                            if dict_name in dicts:
                                raise ValueError(
                                    f"Duplicate pretrained dictionary {dict_name!r} in group {name!r}"
                                )
                            dicts.append(dict_name)
                        used_pretrained_keys.add(feat)
                    if len(sources) != 1:
                        raise ValueError(
                            f"Target pretrained_vector group {name!r} must share one source column"
                        )
                    group["pretrained_dictionaries"] = dicts
                    group["pretrained_source_field"] = sources[0]
                    group["pretrained_explicit_mapping"] = True
                else:
                    group["pretrained_dictionaries"] = list(group["features"])
                    group["pretrained_source_field"] = "i_drama_id"
                    group["pretrained_explicit_mapping"] = False
        elif "projection" in group:
            raise ValueError("projection is only supported for pretrained_vector groups")
        if "pooling" in group:
            if (
                group["pooling"] != "weighted_sum"
                or group["input_type"] != "embed"
                or group.get("history_pooling")
                or len(group["features"]) != 1
                or not isinstance(group.get("weight_feature"), str)
                or not group["weight_feature"]
            ):
                raise ValueError(
                    "weighted_sum requires one embed field, weights, and no history_pooling"
                )
        elif "weight_feature" in group and not group.get("history_pooling"):
            raise ValueError("weight_feature requires weighted_sum or history_pooling")
        if group["input_type"] == "embed":
            for field in group["features"]:
                cfg["embed_name"].setdefault(field, field)
    unused_pretrained = sorted(set(pretrained_map) - used_pretrained_keys)
    if unused_pretrained:
        raise ValueError(f"Unused pretrained_embed_name entries: {unused_pretrained}")
    by_history_domain = {}
    for gname, group in cfg["input_features"].items():
        if group.get("history_pooling"):
            by_history_domain.setdefault(group["from"], []).append((gname, group))
    for dom, dom_groups in by_history_domain.items():
        if len(dom_groups) <= 1:
            continue
        if any(g["input_type"] == "pretrained_vector" for _, g in dom_groups):
            primary_fields = {history_fields(g)[0] for _, g in dom_groups}
            if len(primary_fields) > 1:
                raise ValueError(
                    f"Shared history domain {dom!r} requires matching source ID field: "
                    f"{sorted(primary_fields)}"
                )
        if histories is not None:
            effective_policies = [
                effective_history_policy(gname, g, histories) for gname, g in dom_groups
            ]
            if any(p != effective_policies[0] for p in effective_policies[1:]):
                raise ValueError(f"Conflicting histories policies for shared domain {dom!r}")
    # Key lookup may use an implicit name. Values must opt in explicitly.
    implicit = cfg["embed_name"].keys() - declared_tables
    if any(
        implicit.intersection(g.get("value_features", [])) for g in cfg["input_features"].values()
    ):
        raise ValueError("Ambiguous value_features alias of an implicit key table")
    bind_values(cfg, dtypes, histories)
    cfg["input_domain_plan"] = (
        domain_plan(dtypes, cfg["input_features"], cfg["feature_transformations"])
        if dtypes is not None
        else {}
    )
    cfg["output_layer"] = layer(cfg["output_layer"])
    cfg["tasks"] = {name: layer(head, True) for name, head in cfg["tasks"].items()}
    evaluation = cfg.get("eval_tasks")
    if evaluation is None:
        cfg["eval_tasks"] = deepcopy(cfg["tasks"])
    else:
        if not isinstance(evaluation, dict) or set(evaluation) - cfg["tasks"].keys():
            raise ValueError("eval_tasks must reference existing tasks")
        for name, override in evaluation.items():
            if not isinstance(override, dict) or set(override) - {"metrics", "metric_label"}:
                raise ValueError("eval_tasks only overrides metrics and metric_label")
        cfg["eval_tasks"] = {
            name: dict(cfg["tasks"][name], **override) for name, override in evaluation.items()
        }
    for key in ("dense_use_weight_decay", "sparse_use_weight_decay"):
        if not isinstance(cfg[key], bool):
            raise ValueError(key + " must be boolean")
    coefficient = cfg["sparse_weight_decay"]
    if (
        isinstance(coefficient, bool)
        or not isinstance(coefficient, (int, float))
        or not math.isfinite(coefficient)
        or coefficient < 0
    ):
        raise ValueError("sparse_weight_decay must be finite and nonnegative")
    names = cfg["sparse_weight_decay_vars"]
    if not isinstance(names, list) or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("sparse_weight_decay_vars must be a list of nonempty substrings")
    projection_layers = [
        group["projection"]
        for group in cfg["input_features"].values()
        if group["input_type"] == "pretrained_vector" and group.get("projection")
    ]
    layers = [cfg["output_layer"], *cfg["tasks"].values(), *projection_layers]
    configured = any(x["regs"] and x["regs"][1] > 0 and x["dims"] for x in layers)
    if cfg["dense_use_weight_decay"] != configured:
        raise ValueError(
            "Dense L2 requires both its enable flag and a positive hidden-layer regs L2"
        )
    if not cfg["sparse_use_weight_decay"] and (coefficient or names):
        raise ValueError("Sparse L2 settings require sparse_use_weight_decay")
    if cfg["dense_use_weight_decay"] or cfg["sparse_use_weight_decay"]:
        if cfg["optimizer"] != "adam" or cfg["sparse_optimizer"] not in ("", "adam"):
            raise ValueError("Loss regularization currently requires Adam for dense and sparse")
    if cfg["sparse_use_weight_decay"]:
        tables = {
            cfg["embed_name"][field]
            for group in cfg["input_features"].values()
            if group["input_type"] == "embed"
            for field in group["features"]
        }
        if not any(not names or any(n in table for n in names) for table in tables):
            raise ValueError("Sparse L2 selection matches no input embedding table")
    cfg["vocabs"] = vocabs or {}
    return SimpleNamespace(**cfg)
