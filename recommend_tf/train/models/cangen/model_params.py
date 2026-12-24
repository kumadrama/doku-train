"""Explicit cangen CPU contract; fail-closed validation for Spec 029 & Spec 045."""

import ast
import math
import re
from copy import deepcopy
from types import SimpleNamespace

from ...comm.common_utils import expr_funcs
from ...comm.input_types import flat_dtypes
from ...comm.model_params import normalize_shared, validate_regularization

MULTICLASS_LOSSES = ("softmax_multiclass", "logloss_multiclass", "wlogloss_multiclass")
ALLOWED_NORMS = ("", "bn", "ln", "bnr", "l2")
LOGQ_STATE_KEY = "__cangen_logq__"


def is_multiclass(loss_type):
    return loss_type in MULTICLASS_LOSSES


def finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def layer(value, projection=False, require_linear_output=True):
    if not isinstance(value, dict) or set(value) - {"dims", "acts", "norms", "dropouts", "regs"}:
        raise ValueError("Unsupported cangen layer settings")
    cfg = {"regs": [], "norms": [], "dropouts": [], **deepcopy(value)}
    dims, acts = cfg.get("dims"), cfg.get("acts")
    if not isinstance(dims, list) or not dims or any(type(x) is not int or x < 1 for x in dims):
        raise ValueError("cangen dims must be nonempty positive integers")
    if (
        not isinstance(acts, list)
        or len(acts) != len(dims)
        or any(x not in ("relu", "") for x in acts)
    ):
        raise ValueError("cangen acts must match dims and be relu or linear ('')")
    if projection and (len(dims) != 1 or acts != [""]):
        raise ValueError("cangen requires one linear task projection")
    if require_linear_output and acts[-1] != "":
        raise ValueError("cangen requires a linear output when no task projection follows")
    if "norms" in value:
        norms = value["norms"]
        if (
            not isinstance(norms, list)
            or len(norms) != len(dims)
            or any(x not in ALLOWED_NORMS for x in norms)
        ):
            raise ValueError("cangen norms must match dims and be in ['', 'bn', 'ln', 'bnr', 'l2']")
        norms = list(norms)
    else:
        norms = [""] * len(dims)
    cfg["norms"] = norms
    if "dropouts" in value:
        dropouts = value["dropouts"]
        if (
            not isinstance(dropouts, list)
            or len(dropouts) != len(dims)
            or any(not finite_nonnegative(x) or x >= 1.0 for x in dropouts)
        ):
            raise ValueError("cangen dropouts must match dims and be in [0.0, 1.0)")
        dropouts = [float(x) for x in dropouts]
    else:
        dropouts = [0.0] * len(dims)
    cfg["dropouts"] = dropouts
    for norm, drop in zip(norms, dropouts):
        if norm == "l2" and drop > 0.0:
            raise ValueError("Cannot apply dropout on a layer with l2 normalization")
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
    raw_fields = {(source, field): {(source, field)} for source in sources for field in roles}
    producer = {}
    step_records = []
    overwritten_targets = set()

    def refs(node, source):
        if isinstance(node, ast.Name):
            key = (source, node.id)
            if key not in dependencies:
                raise ValueError("Missing feature role: " + node.id)
            prod = {producer[key]} if key in producer else set()
            return dependencies[key], raw_fields[key], prod
        if isinstance(node, ast.Attribute):
            if (
                not isinstance(node.value, ast.Name)
                or (node.value.id, node.attr) not in dependencies
            ):
                raise ValueError("Unsupported feature reference")
            key = (node.value.id, node.attr)
            prod = {producer[key]} if key in producer else set()
            return dependencies[key], raw_fields[key], prod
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
        role_acc, field_acc, step_acc = set(), set(), set()
        for child in children:
            child_roles, child_fields, child_steps = refs(child, source)
            role_acc |= child_roles
            field_acc |= child_fields
            step_acc |= child_steps
        return role_acc, field_acc, step_acc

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
            target_name = assignment.targets[0].id
            for source in trans["apply_to"]:
                if source not in sources:
                    raise ValueError("Unknown transformation source")
                dep_roles, dep_fields, dep_steps = refs(assignment.value, source)
                step_id = len(step_records)
                step_records.append((source, target_name, expression, dep_steps))
                dependencies[source, target_name] = dep_roles
                raw_fields[source, target_name] = dep_fields
                producer[source, target_name] = step_id
                overwritten_targets.add((source, target_name))

    item_sources = {
        "item",
        *(cfg["input_features"][name]["from"] for name in cfg["item_tower_inputs"]),
    }
    user_sources = {
        "item",
        *(cfg["input_features"][name]["from"] for name in cfg["user_tower_inputs"]),
    }
    item_raw_deps = set()
    needed_item_steps = set()
    user_raw_deps = set()
    needed_user_steps = set()
    for side in ("user", "item"):
        for name in cfg[side + "_tower_inputs"]:
            group = cfg["input_features"][name]
            fields = group["features"] + (
                [group["weight_feature"]] if "weight_feature" in group else []
            )
            for field in fields:
                key = (group["from"], field)
                role = dependencies.get(key)
                if role is None or role - {side}:
                    raise ValueError(f"Cross-tower or undeclared feature: {side}/{name}/{field}")
                if side == "item":
                    item_raw_deps |= raw_fields.get(key, set())
                    if key in producer:
                        needed_item_steps.add(producer[key])
                else:
                    user_raw_deps |= raw_fields.get(key, set())
                    if key in producer:
                        needed_user_steps.add(producer[key])

    stack = list(needed_item_steps)
    while stack:
        sid = stack.pop()
        for prev in step_records[sid][3]:
            if prev not in needed_item_steps:
                needed_item_steps.add(prev)
                stack.append(prev)

    stack = list(needed_user_steps)
    while stack:
        sid = stack.pop()
        for prev in step_records[sid][3]:
            if prev not in needed_user_steps:
                needed_user_steps.add(prev)
                stack.append(prev)

    for src, fld in item_raw_deps:
        if src not in item_sources:
            raise ValueError(f"Item tower feature depends on non-item source group: {src}.{fld}")
    for src, fld in user_raw_deps:
        if src not in user_sources:
            raise ValueError(f"User tower feature depends on non-user source group: {src}.{fld}")

    item_transformations = []
    for sid in sorted(needed_item_steps):
        src, _target, expression, _deps = step_records[sid]
        if src not in item_sources:
            raise ValueError(f"Item tower transformation targets non-item source group: {src}")
        item_transformations.append(
            {
                "expr": expression,
                "apply_to": [src],
                "apply_to_features": [],
            }
        )
    user_transformations = []
    for sid in sorted(needed_user_steps):
        src, _target, expression, _deps = step_records[sid]
        if src not in user_sources:
            raise ValueError(f"User tower transformation targets non-user source group: {src}")
        user_transformations.append(
            {
                "expr": expression,
                "apply_to": [src],
                "apply_to_features": [],
            }
        )
    return item_raw_deps, item_transformations, user_transformations, overwritten_targets


def _validate_recall_eval(cfg, has_multiclass):
    raw = cfg.get("recall_eval")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("recall_eval must be a mapping or null")
    allowed = {
        "enabled",
        "corpus_source",
        "ks",
        "chunk_size",
        "max_queries",
        "query_sample_ratio",
        "in_pool_top_k",
        "tasks",
    }
    if set(raw) - allowed:
        raise ValueError("Unsupported recall_eval settings: " + str(set(raw) - allowed))
    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("recall_eval.enabled must be boolean")
    if not enabled:
        return None
    corpus_source = raw.get("corpus_source", "eval_only")
    if corpus_source != "eval_only":
        raise ValueError("recall_eval.corpus_source must be 'eval_only'")
    ks = raw.get("ks", [20, 50, 100])
    if (
        not isinstance(ks, list)
        or not ks
        or len(ks) != len(set(ks))
        or any(type(k) is not int or k < 1 for k in ks)
    ):
        raise ValueError("recall_eval.ks must be nonempty distinct positive integers")
    chunk_size = raw.get("chunk_size", 2048)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("recall_eval.chunk_size must be a positive integer")
    max_queries = raw.get("max_queries")
    if max_queries is not None and (type(max_queries) is not int or max_queries < 1):
        raise ValueError("recall_eval.max_queries must be a positive integer or null")
    query_sample_ratio = raw.get("query_sample_ratio")
    if query_sample_ratio is not None and (
        not finite_positive(query_sample_ratio) or query_sample_ratio > 1.0
    ):
        raise ValueError("recall_eval.query_sample_ratio must be in (0, 1]")
    if max_queries is not None and query_sample_ratio is not None:
        raise ValueError("recall_eval.max_queries and query_sample_ratio are mutually exclusive")
    in_pool_top_k = raw.get("in_pool_top_k", [])
    if (
        not isinstance(in_pool_top_k, list)
        or len(in_pool_top_k) != len(set(in_pool_top_k))
        or any(type(k) is not int or k < 1 for k in in_pool_top_k)
    ):
        raise ValueError("recall_eval.in_pool_top_k must be distinct positive integers")
    tasks_cfg = raw.get("tasks")
    if tasks_cfg is None:
        selected = [
            name
            for name, head in cfg["tasks"].items()
            if (is_multiclass(head["loss_type"]) or not has_multiclass)
        ]
        tasks_out = {name: {} for name in selected}
    else:
        if not isinstance(tasks_cfg, dict) or not tasks_cfg:
            raise ValueError("recall_eval.tasks must be a nonempty mapping")
        tasks_out = {}
        for name, opts in tasks_cfg.items():
            if name not in cfg["tasks"]:
                raise ValueError("Unknown recall_eval task: " + str(name))
            if not isinstance(opts, dict) or set(opts) - {"filter"}:
                raise ValueError("Unsupported recall_eval task settings")
            if "filter" in opts:
                flt = opts["filter"]
                if not isinstance(flt, str) or not flt.strip():
                    raise ValueError("recall_eval task filter must be a nonempty expression")
                try:
                    ast.parse(flt, mode="eval")
                except SyntaxError as exc:
                    raise ValueError(f"Invalid recall_eval filter syntax: {flt}") from exc
            tasks_out[name] = dict(opts)
    return {
        "enabled": True,
        "corpus_source": corpus_source,
        "ks": list(ks),
        "chunk_size": chunk_size,
        "max_queries": max_queries,
        "query_sample_ratio": float(query_sample_ratio) if query_sample_ratio is not None else None,
        "in_pool_top_k": list(in_pool_top_k),
        "tasks": tasks_out,
    }


def parameters(config, vocabs=None, dtypes=None, histories=None):
    cfg = deepcopy(config)
    known = {
        "user_share_bottom",
        "item_share_bottom",
        "candidate_key",
        "candidate_item_features",
        "candidate_item_sampling",
        "sample_candidate_cnt",
        "sample_candidate_method",
        "logq_clip_min",
        "logq_clip_max",
        "recall_eval",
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
    cfg.setdefault("user_share_bottom", True)
    cfg.setdefault("item_share_bottom", True)
    if type(cfg["user_share_bottom"]) is not bool or type(cfg["item_share_bottom"]) is not bool:
        raise ValueError("user_share_bottom and item_share_bottom must be boolean")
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
        cfg[side + "_tower_layer"] = layer(cfg[side + "_tower_layer"], require_linear_output=False)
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
            "logits_tao",
            "logq_scale",
            "loss_weight",
            "loss_by_weight",
            "task_weight",
            "metrics",
            "metric_label",
        }:
            raise ValueError("Unsupported cangen task settings")
        if "user_projection" not in head:
            raise ValueError("Task requires user_projection")
        head["user_projection"] = layer(head["user_projection"], projection=True)
        layers.append(head["user_projection"])
        if "item_projection" in head:
            if head["item_projection"] is None:
                raise ValueError(
                    "item_projection cannot be null; omit it to reuse item_tower output"
                )
            head["item_projection"] = layer(head["item_projection"], projection=True)
            layers.append(head["item_projection"])
            item_dim = head["item_projection"]["dims"][-1]
        else:
            head["item_projection"] = None
            item_dim = cfg["item_tower_layer"]["dims"][-1]
        if head["user_projection"]["dims"][-1] != item_dim:
            raise ValueError("Task user/item output dimensions must match")
        loss_type = head.get("loss_type")
        predict_fn = head.get("predict_fn")
        valid_pointwise = (loss_type, predict_fn) in (
            ("logloss", "sigmoid"),
            ("mseloss", "softplus"),
        )
        valid_multiclass = is_multiclass(loss_type) and predict_fn in ("sigmoid", "")
        if not (valid_pointwise or valid_multiclass):
            raise ValueError("Unsupported loss_type/predict_fn pair")
        if not isinstance(head.get("label"), str):
            raise ValueError("Task label must be an expression")
        head.setdefault("from", "features")
        head.setdefault("loss_weight", "1.0")
        head.setdefault("loss_by_weight", False)
        head.setdefault("task_weight", 1.0)
        head.setdefault("metrics", {})
        head.setdefault("logits_tao", None)
        head.setdefault("logq_scale", 0.0)
        if head["logits_tao"] is not None and not finite_positive(head["logits_tao"]):
            raise ValueError("logits_tao must be a positive finite number or null")
        if not finite_nonnegative(head["logq_scale"]):
            raise ValueError("logq_scale must be finite and nonnegative")
        if head["logq_scale"] > 0 and not is_multiclass(loss_type):
            raise ValueError("logq_scale > 0 is only supported on multiclass tasks")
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
            if loss_type == "mseloss" and option["func"] in ("auc", "logloss"):
                raise ValueError("Regression cannot declare classification metrics")
            if loss_type != "mseloss" and option.get("prediction") == "expm1":
                raise ValueError("expm1 metric prediction is only for regression")
            if predict_fn == "" and option["func"] in ("logloss",):
                raise ValueError("logloss metric requires probability predict_fn")
    if (
        any(head["item_projection"] is None for head in cfg["tasks"].values())
        and cfg["item_tower_layer"]["acts"][-1] != ""
    ):
        raise ValueError(
            "item_tower_layer requires a linear output ('') when any task omits item_projection"
        )
    item_raw_deps, item_transformations, user_transformations, overwritten_targets = (
        _validate_feature_roles(cfg)
    )
    cfg["item_transformations"] = item_transformations
    cfg["user_transformations"] = user_transformations
    has_multiclass = any(is_multiclass(h["loss_type"]) for h in cfg["tasks"].values())
    has_logq = any(h["logq_scale"] > 0 for h in cfg["tasks"].values())
    recall_eval = _validate_recall_eval(cfg, has_multiclass)
    cfg["recall_eval"] = recall_eval

    if "candidate_item_sampling" in cfg:
        sampling = cfg["candidate_item_sampling"]
        if not isinstance(sampling, dict):
            raise ValueError("candidate_item_sampling must be a mapping")
    else:
        sampling = {}
    if set(sampling) - {
        "candidate_batch_count",
        "random_candidate_cnt",
        "candidate_sample_ratio",
    }:
        raise ValueError("Unsupported candidate_item_sampling settings")
    batch_count = sampling.get("candidate_batch_count", 0)
    random_cnt = sampling.get("random_candidate_cnt", 0)
    sample_ratio = sampling.get("candidate_sample_ratio")
    if type(batch_count) is not int or batch_count < 0:
        raise ValueError("candidate_batch_count must be a nonnegative integer")
    if type(random_cnt) is not int or random_cnt < 0:
        raise ValueError("random_candidate_cnt must be a nonnegative integer")
    if sample_ratio is not None and (not finite_positive(sample_ratio) or sample_ratio > 1.0):
        raise ValueError("candidate_sample_ratio must be in (0, 1]")
    if random_cnt > 0 and sample_ratio is not None:
        raise ValueError("random_candidate_cnt and candidate_sample_ratio are mutually exclusive")
    if (random_cnt > 0 or sample_ratio is not None) and batch_count == 0:
        raise ValueError("Queue subsampling requires candidate_batch_count > 0")
    cfg["candidate_item_sampling"] = {
        "candidate_batch_count": batch_count,
        "random_candidate_cnt": random_cnt,
        "candidate_sample_ratio": float(sample_ratio) if sample_ratio is not None else None,
    }

    sample_candidate_cnt = cfg.get("sample_candidate_cnt", 0)
    sample_candidate_method = cfg.get("sample_candidate_method", "random")
    if type(sample_candidate_cnt) is not int or sample_candidate_cnt < 0:
        raise ValueError("sample_candidate_cnt must be a nonnegative integer")
    if sample_candidate_method not in ("random", "rotate"):
        raise ValueError("sample_candidate_method must be 'random' or 'rotate'")
    cfg["sample_candidate_cnt"] = sample_candidate_cnt
    cfg["sample_candidate_method"] = sample_candidate_method

    if (batch_count > 0 or sample_candidate_cnt > 0) and not has_multiclass:
        raise ValueError("Candidate sampling requires at least one multiclass task")

    raw_clip_min = cfg.get("logq_clip_min", -10.0)
    raw_clip_max = cfg.get("logq_clip_max", 0.0)
    if type(raw_clip_min) not in (int, float) or type(raw_clip_max) not in (int, float):
        raise ValueError("logq_clip_min and logq_clip_max must be finite numbers")
    logq_clip_min = float(raw_clip_min)
    logq_clip_max = float(raw_clip_max)
    if not (math.isfinite(logq_clip_min) and math.isfinite(logq_clip_max)):
        raise ValueError("logq_clip_min and logq_clip_max must be finite")
    if logq_clip_min >= logq_clip_max:
        raise ValueError("logq_clip_min must be strictly less than logq_clip_max")
    cfg["logq_clip_min"] = logq_clip_min
    cfg["logq_clip_max"] = logq_clip_max

    if "candidate_key" in cfg:
        candidate_key = cfg["candidate_key"]
        if not isinstance(candidate_key, str) or not candidate_key:
            raise ValueError("candidate_key must be a nonempty string")
    else:
        candidate_key = ""
    if "candidate_item_features" in cfg:
        candidate_features = cfg["candidate_item_features"]
        if (
            not isinstance(candidate_features, list)
            or any(not isinstance(f, str) or not f for f in candidate_features)
            or len(candidate_features) != len(set(candidate_features))
        ):
            raise ValueError("candidate_item_features must be a list of distinct nonempty strings")
    else:
        candidate_features = []
    needs_candidates = has_multiclass or (recall_eval is not None)
    item_seq_groups = {}
    for gname in cfg["item_tower_inputs"]:
        group = cfg["input_features"][gname]
        if group["from"] != "item":
            item_seq_groups[group["from"]] = group
    seq_group_fields = {
        field: source
        for source, group in item_seq_groups.items()
        for field in (
            group["features"] + ([group["weight_feature"]] if "weight_feature" in group else [])
        )
    }
    if needs_candidates:
        if not candidate_key:
            raise ValueError("candidate_key is required for multiclass or recall_eval")
        if not candidate_features or candidate_key not in candidate_features:
            raise ValueError("candidate_item_features must include candidate_key")
        if candidate_key in seq_group_fields:
            raise ValueError("candidate_key must be a scalar/ID field in item, not a sequence")
        if ("item", candidate_key) in overwritten_targets:
            raise ValueError("candidate_key cannot be overwritten by feature_transformations")
        roles = cfg["feature_roles"]
        for field in candidate_features:
            if roles.get(field) != "item":
                raise ValueError(f"candidate_item_features field must have item role: {field}")
        required_item_fields = {field for _, field in item_raw_deps}
        missing = required_item_fields - set(candidate_features)
        if missing:
            raise ValueError(
                "candidate_item_features must cover all item tower raw dependencies: "
                + str(sorted(missing))
            )
        if dtypes is not None:
            declared = flat_dtypes(dtypes)
            for field in candidate_features:
                if field not in declared:
                    raise ValueError(f"candidate_item_features field missing from dtypes: {field}")
            key_dtype = declared[candidate_key]
            if not isinstance(key_dtype, str) or key_dtype not in {"int32", "int64", "str"}:
                raise ValueError(
                    f"candidate_key must have scalar int32/int64/str dtype, got: {key_dtype}"
                )
    elif candidate_key or candidate_features:
        # Reject dangling candidate configuration when neither multiclass nor recall_eval is used.
        raise ValueError(
            "candidate_key/candidate_item_features require multiclass tasks or recall_eval"
        )
    cfg["candidate_key"] = candidate_key
    cfg["candidate_item_features"] = list(candidate_features)
    cfg["candidate_item_record_fields"] = [
        f for f in candidate_features if f not in seq_group_fields
    ]
    cfg["candidate_item_seq_groups"] = sorted(item_seq_groups) if needs_candidates else []
    cfg["has_multiclass"] = has_multiclass
    cfg["has_logq"] = has_logq

    validate_regularization(cfg, layers)
    cfg["eval_tasks"] = deepcopy(cfg["tasks"])
    raw_vocabs = dict(vocabs or {})
    cfg["logq_state"] = raw_vocabs.pop(LOGQ_STATE_KEY, None)
    cfg["vocabs"] = raw_vocabs
    return SimpleNamespace(**cfg)
