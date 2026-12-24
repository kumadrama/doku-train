"""Finder pointwise & multiclass dual tower with Spec 045 sampling/debias/norms."""

from types import SimpleNamespace

import tensorflow.compat.v1 as tf

from ...comm import graph_helper
from ...comm.common_utils import eval_expr
from ...comm.feature_utils import (
    attention_layer,
    embedded_features,
    scalar_features,
)
from ...comm.feature_utils import (
    transform_features as transform_features,
)
from ...comm.regularization import loss_terms
from . import dense_utils
from .candidate_item_utils import process_candidate_item
from .cangen_utils import get_loss, get_multiclass_loss, get_predictions
from .logq import lookup_logq
from .model_params import is_multiclass

TRAIN = tf.estimator.ModeKeys.TRAIN
EVAL = tf.estimator.ModeKeys.EVAL
PREDICT = tf.estimator.ModeKeys.PREDICT


def calc_logits(src, dst, loss_type):
    if is_multiclass(loss_type):
        return tf.linalg.matmul(src, dst, transpose_b=True)
    if loss_type in ("logloss", "mseloss"):
        return tf.reduce_sum(src * dst, axis=-1)
    raise ValueError("Unsupported cangen loss_type: " + str(loss_type))


def _subset_params(params, group_names, transformations=None):
    data = dict(vars(params))
    data["input_features"] = {name: params.input_features[name] for name in group_names}
    if transformations is not None:
        data["feature_transformations"] = transformations
    return SimpleNamespace(**data)


def _merge_ps_embeddings(target, extra):
    for table, values in extra.items():
        target.setdefault(table, []).extend(values)


def core_model(params, mode, inputs, item_inputs=None, batch_indices=None):
    """Build user/item towers and per-task projections (shared or per-task bottoms)."""
    item_inputs = inputs if item_inputs is None else item_inputs
    user_share = getattr(params, "user_share_bottom", True)
    item_share = getattr(params, "item_share_bottom", True)

    xu_shared = None
    if user_share:
        with tf.variable_scope("core_user_model", reuse=tf.AUTO_REUSE):
            xu_shared = dense_utils.user_tower(mode, params, inputs)

    xi_shared = None
    if item_share:
        with tf.variable_scope("core_item_model", reuse=tf.AUTO_REUSE):
            xi_shared = dense_utils.item_tower(mode, params, item_inputs)

    outputs = {}
    for task, head in params.tasks.items():
        if user_share:
            xu = xu_shared
        else:
            with tf.variable_scope(f"core_user_model_{task}", reuse=tf.AUTO_REUSE):
                xu = dense_utils.user_tower(mode, params, inputs)

        if item_share:
            xi = xi_shared
        else:
            with tf.variable_scope(f"core_item_model_{task}", reuse=tf.AUTO_REUSE):
                xi = dense_utils.item_tower(mode, params, item_inputs)

        with tf.variable_scope(f"target_layer_{task}", reuse=tf.AUTO_REUSE):
            with tf.variable_scope("user", reuse=tf.AUTO_REUSE):
                u = dense_utils.dnn_layer(head["user_projection"], xu, mode, task + "_user")
            if head.get("item_projection") is not None:
                with tf.variable_scope("item", reuse=tf.AUTO_REUSE):
                    v = dense_utils.dnn_layer(head["item_projection"], xi, mode, task + "_item")
            else:
                v = xi

        if batch_indices is not None:
            v_cand = v
            v_row = tf.gather(v_cand, batch_indices)
        else:
            v_cand = None
            v_row = v

        row_logits = tf.reduce_sum(u * v_row, axis=-1)
        tao = head.get("logits_tao")
        if tao is not None:
            row_logits = row_logits / tf.cast(tao, tf.float32)

        entry = {
            "user_embeddings": u,
            "item_embeddings": v_row,
            "logits": row_logits,
        }
        if v_cand is not None:
            entry["candidate_item_embeddings"] = v_cand
        outputs[task] = entry
    return outputs


def _build_group_inputs(features, feature_mode, sub_params):
    inputs, lengths, sparse_lengths, ps_embeddings = embedded_features(
        features, feature_mode, sub_params
    )
    inputs.update(scalar_features(features, feature_mode, sub_params))
    attention_layer(sub_params, feature_mode, inputs, lengths, sparse_lengths, features)
    return inputs, ps_embeddings


def model_fn(features, labels, mode, params):
    before_reg = {id(x) for x in tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)}
    before_upd = {id(x) for x in tf.get_collection(tf.GraphKeys.UPDATE_OPS)}
    raw_features = features
    transformed = transform_features(raw_features, params)
    feature_mode = EVAL if mode == PREDICT else mode

    has_multiclass = getattr(params, "has_multiclass", False)
    use_candidates = has_multiclass and mode != PREDICT

    batch_indices = None
    cand_keys = None
    ps_embeddings = {}
    if use_candidates:
        cand_raw, batch_indices, cand_keys = process_candidate_item(raw_features, params)
        item_trans = getattr(params, "item_transformations", [])
        item_params = _subset_params(params, params.item_tower_inputs, item_trans)
        cand_transformed = transform_features(cand_raw, item_params)
        user_params = _subset_params(params, params.user_tower_inputs)
        user_inputs, user_ps = _build_group_inputs(transformed, feature_mode, user_params)
        item_inputs, item_ps = _build_group_inputs(cand_transformed, feature_mode, item_params)
        _merge_ps_embeddings(ps_embeddings, user_ps)
        _merge_ps_embeddings(ps_embeddings, item_ps)
        outputs = core_model(
            params, mode, user_inputs, item_inputs=item_inputs, batch_indices=batch_indices
        )
    else:
        inputs, ps_embeddings = _build_group_inputs(transformed, feature_mode, params)
        outputs = core_model(params, mode, inputs)

    logits = {name: out["logits"] for name, out in outputs.items()}
    predictions = {name: get_predictions(head, logits[name]) for name, head in params.tasks.items()}
    result = {"predictions": predictions, "logits": logits, "embeddings": outputs}
    if mode == PREDICT:
        return result

    candidate_logq = None
    if mode == TRAIN and getattr(params, "has_logq", False) and cand_keys is not None:
        candidate_logq = lookup_logq(cand_keys, params)

    losses, task_labels, weights, denominators = {}, {}, {}, {}
    metric_values, metric_predictions, contributions = {}, {}, {}
    for name, head in params.tasks.items():
        source = transformed if head["from"] == "features" else raw_features
        task_labels[name] = eval_expr(head["label"], source["item"])
        if is_multiclass(head["loss_type"]):
            losses[name], weights[name] = get_multiclass_loss(
                head,
                outputs[name]["user_embeddings"],
                outputs[name]["candidate_item_embeddings"],
                logits[name],
                task_labels[name],
                batch_indices,
                raw_features,
                params,
                mode,
                candidate_logq=candidate_logq,
            )
        else:
            losses[name], weights[name] = get_loss(
                head, logits[name], task_labels[name], raw_features
            )
        contributions[name] = head["task_weight"] * losses[name]
        denominators[name] = (
            tf.math.count_nonzero(weights[name], dtype=tf.float32)
            if head["loss_by_weight"]
            else tf.cast(tf.size(task_labels[name]), tf.float32)
        )
        metric_values[name], metric_predictions[name] = {}, {}
        for metric, option in head["metrics"].items():
            metric_values[name][metric] = eval_expr(
                option.get("label", head.get("metric_label", head["label"])), source["item"]
            )
            prediction = predictions[name]
            if option.get("prediction") == "expm1":
                prediction = tf.math.expm1(tf.cast(prediction, tf.float64))
            metric_predictions[name][metric] = tf.check_numerics(
                prediction, "Non-finite metric prediction"
            )

    data_loss = tf.add_n(list(contributions.values()))
    regularization = (
        loss_terms(
            params,
            ps_embeddings,
            [
                x
                for x in tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
                if id(x) not in before_reg
            ],
        )
        if mode == TRAIN
        else {}
    )
    loss = tf.add_n([data_loss, *regularization.values()]) if regularization else data_loss
    result.update(
        loss=loss,
        losses=losses,
        labels=task_labels,
        weights=weights,
        loss_denominators=denominators,
        metric_values=metric_values,
        metric_predictions=metric_predictions,
        objective_losses={
            "data_loss": data_loss,
            **regularization,
            "optimization_loss": loss,
            **{name + "_weighted_loss": value for name, value in contributions.items()},
        },
    )
    if mode == EVAL and getattr(params, "recall_eval", None) is not None:
        batch_size = tf.shape(raw_features["item"][params.candidate_key])[0]
        recall_masks = {}
        for name, opts in params.recall_eval["tasks"].items():
            head = params.tasks[name]
            source = transformed if head["from"] == "features" else raw_features
            if "filter" in opts:
                raw_mask = eval_expr(opts["filter"], source["item"])
                if isinstance(raw_mask, bool):
                    mask_tensor = tf.fill([batch_size], tf.constant(raw_mask, dtype=tf.bool))
                elif tf.is_tensor(raw_mask) and raw_mask.dtype == tf.bool:
                    if raw_mask.shape.ndims == 0:
                        mask_tensor = tf.fill([batch_size], raw_mask)
                    elif raw_mask.shape.ndims == 1:
                        mask_tensor = raw_mask
                    else:
                        raise ValueError(
                            f"recall_eval filter for task {name} must be scalar or 1D bool"
                        )
                else:
                    raise ValueError(
                        f"recall_eval filter for task {name} must evaluate to a boolean"
                    )
                recall_masks[name] = mask_tensor
            else:
                recall_masks[name] = tf.greater(tf.cast(task_labels[name], tf.float32), 0.0)
        result["recall_eval_masks"] = recall_masks
        result["candidate_key_tensor"] = raw_features["item"][params.candidate_key]

    if mode == TRAIN:
        train_op = graph_helper.optimize_loss(loss, params)
        new_updates = [
            op for op in tf.get_collection(tf.GraphKeys.UPDATE_OPS) if id(op) not in before_upd
        ]
        if new_updates:
            with tf.control_dependencies(new_updates):
                train_op = tf.identity(train_op, name="train_op_with_updates")
        result["train_op"] = train_op
    return result
