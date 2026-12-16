"""Explicit cangen CPU contract; reject sampling and unsupported Finder branches."""

import ast
import math
import re
from copy import deepcopy
from types import SimpleNamespace

from ...comm.common_utils import expr_funcs
from ...comm.model_params import normalize_shared, validate_regularization


def finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def layer(value, projection=False):
    if not isinstance(value, dict) or set(value) - {"dims", "acts", "norms", "regs"}:
        raise ValueError("Unsupported cangen layer settings")
    cfg = {"regs": [], "norms": [], **deepcopy(value)}
    dims, acts = cfg.get("dims"), cfg.get("acts")
    if not isinstance(dims, list) or not dims or any(type(x) is not int or x < 1 for x in dims):
        raise ValueError("cangen dims must be nonempty positive integers")
    if (
        not isinstance(acts, list)
        or len(acts) != len(dims)
        or any(x not in ("relu", "") for x in acts)
    ):
        raise ValueError("cangen acts must match dims and be relu or linear ('')")
    if acts[-1] != "" or (projection and (len(dims) != 1 or acts != [""])):
        raise ValueError("cangen requires a linear output and one linear task projection")
    if cfg["norms"] and (len(cfg["norms"]) != len(dims) or any(cfg["norms"])):
        raise ValueError("cangen first version does not normalize outputs or hidden layers")
    cfg["norms"] = [""] * len(dims)
    regs = cfg["regs"]
    if not isinstance(regs, list) or (
        regs and (len(regs) != 2 or regs[0] != 0 or not all(finite_nonnegative(x) for x in regs))
    ):
        raise ValueError("regs must be [] or [0, nonnegative L2]")
    return cfg


def _validate_feature_roles(cfg):
    # Roles are explicit raw-field contracts, not guesses based on naming prefixes.
    # Propagate dependencies through assignments in execution order so a derived
    # user feature cannot hide a candidate dependency behind another field name.
    roles = cfg["feature_roles"]
    if not isinstance(roles, dict) or any(
        v not in ("user", "item", "label") for v in roles.values()
    ):
        raise ValueError("feature_roles must map raw fields to user/item/label")
    sources = {"item", *(g["from"] for g in cfg["input_features"].values())}
    dependencies = {(source, field): {role} for source in sources for field, role in roles.items()}

    def refs(node, source):
        if isinstance(node, ast.Name):
            key = (source, node.id)
            if key not in dependencies:
                raise ValueError("Missing feature role: " + node.id)
            return dependencies[key]
        if isinstance(node, ast.Attribute):
            if (
                not isinstance(node.value, ast.Name)
                or (node.value.id, node.attr) not in dependencies
            ):
                raise ValueError("Unsupported feature reference")
            return dependencies[node.value.id, node.attr]
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in expr_funcs:
                raise ValueError("Unsupported feature expression function")
            children = [*node.args, *(kw.value for kw in node.keywords)]
        elif isinstance(node, ast.Subscript):
            # Group dictionary access is supported only with a literal field.
            if isinstance(node.value, ast.Name) and node.value.id in sources:
                if not isinstance(node.slice, ast.Constant) or not isinstance(
                    node.slice.value, str
                ):
                    raise ValueError("Feature group indexing requires a literal field")
                return refs(ast.Attribute(value=node.value, attr=node.slice.value), source)
            children = list(ast.iter_child_nodes(node))
        else:
            children = list(ast.iter_child_nodes(node))
        return set().union(*(refs(child, source) for child in children))

    for trans in cfg["feature_transformations"]:
        if set(trans) - {"expr", "apply_to", "apply_to_features"}:
            raise ValueError("Unsupported feature transformation")
        expressions = (
            [trans["expr"].replace("[*]", f) for f in trans["apply_to_features"]]
            if trans["apply_to_features"]
            else [trans["expr"]]
        )
        for expression in expressions:
            statements = ast.parse(expression).body
            if (
                len(statements) != 1
                or not isinstance(statements[0], ast.Assign)
                or len(statements[0].targets) != 1
                or not isinstance(statements[0].targets[0], ast.Name)
            ):
                raise ValueError("Expected one named feature assignment")
            assignment = statements[0]
            for source in trans["apply_to"]:
                if source not in sources:
                    raise ValueError("Unknown transformation source")
                dependencies[source, assignment.targets[0].id] = refs(assignment.value, source)
    for side in ("user", "item"):
        for name in cfg[side + "_tower_inputs"]:
            group = cfg["input_features"][name]
            fields = group["features"] + (
                [group["weight_feature"]] if "weight_feature" in group else []
            )
            for field in fields:
                role = dependencies.get((group["from"], field))
                if role is None or role - {side}:
                    raise ValueError(f"Cross-tower or undeclared feature: {side}/{name}/{field}")


def parameters(config, vocabs=None, dtypes=None, histories=None):
    cfg = deepcopy(config)
    known = {
        "input_features",
        "feature_transformations",
        "feature_roles",
        "embed_name",
        "embed_dim",
        "embed_initializer_args",
        "user_tower_inputs",
        "item_tower_inputs",
        "user_tower_layer",
        "item_tower_layer",
        "tasks",
        "optimizer",
        "optimizer_args",
        "learning_rate",
        "learning_rate_schedule",
        "sparse_optimizer",
        "sparse_optimizer_args",
        "sparse_learning_rate",
        "sparse_learning_rate_schedule",
        "dense_use_weight_decay",
        "sparse_use_weight_decay",
        "sparse_weight_decay",
        "sparse_weight_decay_vars",
    }
    required = {
        "input_features",
        "feature_roles",
        "embed_name",
        "embed_dim",
        "tasks",
        "user_tower_inputs",
        "item_tower_inputs",
        "user_tower_layer",
        "item_tower_layer",
    }
    if set(cfg) - known or required - set(cfg):
        raise ValueError(
            "Unsupported or missing cangen model settings: "
            + str((set(cfg) - known) | (required - set(cfg)))
        )
    cfg = normalize_shared(cfg)
    all_inputs = []
    for side in ("user", "item"):
        names = cfg[side + "_tower_inputs"]
        if (
            not isinstance(names, list)
            or not names
            or len(names) != len(set(names))
            or any(n not in cfg["input_features"] for n in names)
        ):
            raise ValueError("Each tower must declare distinct valid input groups")
        all_inputs.extend(names)
        cfg[side + "_tower_layer"] = layer(cfg[side + "_tower_layer"])
    if len(set(all_inputs)) != len(all_inputs) or set(all_inputs) != set(cfg["input_features"]):
        raise ValueError("Each input group must belong to exactly one tower")
    history_sources = set()
    for group in cfg["input_features"].values():
        if set(group) - {
            "from",
            "features",
            "input_type",
            "combiner",
            "history_pooling",
            "weight_feature",
        }:
            raise ValueError("Unsupported cangen input group settings")
        if not group["features"] or len(group["features"]) != len(set(group["features"])):
            raise ValueError("Input features must be nonempty and distinct")
        pooling = group.get("history_pooling")
        if pooling not in (None, "mean", "weighted_mean"):
            raise ValueError("cangen supports candidate-independent mean/weighted_mean only")
        if pooling and (group["input_type"] != "embed" or group["from"] == "item"):
            raise ValueError("Sequence features require an explicit prepared history group")
        if pooling:
            if group["from"] in history_sources:
                raise ValueError("History groups require distinct sources and lengths")
            history_sources.add(group["from"])
        elif group["from"] != "item":
            raise ValueError("Non-history fields use the prepared item record")
        if (pooling == "weighted_mean") != ("weight_feature" in group):
            raise ValueError("weighted_mean requires its weight_feature")
        if group["input_type"] == "embed" and any(
            f not in cfg["embed_name"] for f in group["features"]
        ):
            raise ValueError("Missing embedding table declaration")
    if "*" not in cfg["embed_dim"] or any(
        type(x) is not int or x < 1 for x in cfg["embed_dim"].values()
    ):
        raise ValueError("Embedding dimensions must be positive integers with a '*' default")
    if not cfg["tasks"]:
        raise ValueError("At least one task required")
    layers = [cfg["user_tower_layer"], cfg["item_tower_layer"]]
    for name, head in cfg["tasks"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Task names must be snake_case")
        if set(head) - {
            "user_projection",
            "item_projection",
            "label",
            "from",
            "loss_type",
            "predict_fn",
            "loss_weight",
            "loss_by_weight",
            "task_weight",
            "metrics",
            "metric_label",
        }:
            raise ValueError("Unsupported cangen task settings")
        for side in ("user", "item"):
            head[side + "_projection"] = layer(head[side + "_projection"], projection=True)
            layers.append(head[side + "_projection"])
        if head["user_projection"]["dims"] != head["item_projection"]["dims"]:
            raise ValueError("Task projection dimensions must match")
        if (head["loss_type"], head["predict_fn"]) not in (
            ("logloss", "sigmoid"),
            ("mseloss", "softplus"),
        ):
            raise ValueError("Supported loss/prediction pairs: logloss/sigmoid, mseloss/softplus")
        if not isinstance(head["label"], str):
            raise ValueError("Task label must be an expression")
        head.setdefault("from", "features")
        head.setdefault("loss_weight", "1.0")
        head.setdefault("loss_by_weight", False)
        head.setdefault("task_weight", 1.0)
        head.setdefault("metrics", {})
        if (
            head["from"] not in ("features", "raw_features")
            or type(head["loss_by_weight"]) is not bool
        ):
            raise ValueError("Invalid task source or loss_by_weight")
        if not finite_nonnegative(head["task_weight"]):
            raise ValueError("task_weight must be finite and nonnegative")
        if not isinstance(head["loss_weight"], str) and not finite_nonnegative(head["loss_weight"]):
            raise ValueError("loss_weight must be an expression or finite nonnegative number")
        for option in head["metrics"].values():
            if set(option) - {"func", "label", "prediction"} or option.get("func") not in {
                "auc",
                "logloss",
                "mae",
                "mse",
                "rmse",
                "valid_rows",
                "mean",
                "positive_rate",
            }:
                raise ValueError("Unsupported metric settings")
            if option.get("prediction", "prediction") not in ("prediction", "expm1"):
                raise ValueError("Unsupported metric prediction transform")
            if head["loss_type"] == "mseloss" and option["func"] in ("auc", "logloss"):
                raise ValueError("Regression cannot declare classification metrics")
            if head["loss_type"] != "mseloss" and option.get("prediction") == "expm1":
                raise ValueError("expm1 metric prediction is only for regression")
    _validate_feature_roles(cfg)
    validate_regularization(cfg, layers)
    cfg["eval_tasks"] = deepcopy(cfg["tasks"])
    cfg["vocabs"] = vocabs or {}
    return SimpleNamespace(**cfg)
