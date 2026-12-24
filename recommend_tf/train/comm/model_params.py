"""Shared input/optimizer configuration from the TF rerank CPU adapter."""

import math

from .learning_rate import validate_schedules

EXPR_FUNC_NAMES = frozenset(
    {
        "pad_ids",
        "encode_bitmap",
        "masked_id",
        "nonnegative",
        "multi_hot",
        "age_bucket",
        "reverse_position",
        "stack",
        "to_sparse",
        "reduce_sum",
        "replace_values",
        "to_dense",
        "log1p",
        "divide_no_nan",
        "stable_hash",
        "float",
        "int",
        "cast",
        "where",
        "maximum",
        "minimum",
        "round",
        "clip",
        "log2",
    }
)


def normalize_shared(cfg):
    defaults = dict(
        dense_use_weight_decay=False,
        sparse_use_weight_decay=False,
        sparse_weight_decay=0.0,
        sparse_weight_decay_vars=[],
        debug_tensor_histogram=[],
        debug_sample_age=[],
        embed_combiner="concat",
        optimizer="adam",
        learning_rate=0.001,
        optimizer_args={},
        sparse_optimizer="",
        sparse_learning_rate=0.001,
        sparse_optimizer_args={},
        feature_transformations=[],
        embed_initializer_args={"minval": -0.01, "maxval": 0.01},
    )
    defaults.update(cfg)
    cfg = defaults
    validate_schedules(cfg)
    for trans in cfg["feature_transformations"]:
        trans.setdefault("apply_to_features", [])
        trans.setdefault("apply_to", ["item"])
    for group in cfg["input_features"].values():
        group.setdefault("input_type", "embed")
        group.setdefault("combiner", "concat")
        group.setdefault("from", "item")
        if group["input_type"] not in ("scalar", "embed") or group["combiner"] != "concat":
            raise ValueError("Only scalar/embed concat groups are supported")
    return cfg


def validate_regularization(cfg, layers):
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
