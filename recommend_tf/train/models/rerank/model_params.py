"""Explicit current-path Finder config; reject silently ignored branches."""

import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml
from jsonschema import Draft202012Validator

from ...comm.config_contract import validate_schema
from ...comm.input_domains import domain_plan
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
    declared_tables = set(cfg["embed_name"])
    for group in cfg["input_features"].values():
        group.setdefault("input_type", "embed")
        group.setdefault("combiner", "concat")
        group.setdefault("from", "item")
        if group["input_type"] not in ("scalar", "embed", "pretrained_vector") or (
            group["combiner"] != "concat"
        ):
            raise ValueError("Only scalar/embed/pretrained_vector concat groups are supported")
        if group["input_type"] == "pretrained_vector":
            if group.get("history_pooling"):
                raise ValueError("pretrained_vector does not support history_pooling")
            if not group.get("features") or any(
                not isinstance(f, str) or not f for f in group["features"]
            ):
                raise ValueError("pretrained_vector requires nonempty dictionary names")
            if "projection" in group and group["projection"] is not None:
                group["projection"] = layer(group["projection"])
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
