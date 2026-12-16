"""Finder pointwise dual tower with independent task projections on both sides."""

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
from .cangen_utils import get_loss, get_predictions

TRAIN = tf.estimator.ModeKeys.TRAIN
PREDICT = tf.estimator.ModeKeys.PREDICT


def calc_logits(src, dst, loss_type):
    if loss_type not in ("logloss", "mseloss"):
        raise ValueError("Only pointwise losses are supported")
    return tf.reduce_sum(src * dst, axis=-1)


def core_model(params, mode, inputs):
    with tf.variable_scope("core_user_model", reuse=tf.AUTO_REUSE):
        xu = dense_utils.user_tower(mode, params, inputs)
    with tf.variable_scope("core_item_model", reuse=tf.AUTO_REUSE):
        xi = dense_utils.item_tower(mode, params, inputs)
    outputs = {}
    for task, head in params.tasks.items():
        with tf.variable_scope(f"target_layer_{task}", reuse=tf.AUTO_REUSE):
            with tf.variable_scope("user", reuse=tf.AUTO_REUSE):
                u = dense_utils.dnn_layer(head["user_projection"], xu, mode, task + "_user")
            with tf.variable_scope("item", reuse=tf.AUTO_REUSE):
                v = dense_utils.dnn_layer(head["item_projection"], xi, mode, task + "_item")
        outputs[task] = {
            "user_embeddings": u,
            "item_embeddings": v,
            "logits": calc_logits(u, v, head["loss_type"]),
        }
    return outputs


def model_fn(features, labels, mode, params):
    before = {id(x) for x in tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)}
    raw_features, features = features, transform_features(features, params)
    # No serving-time broadcasting: both towers operate on explicit row batches.
    feature_mode = tf.estimator.ModeKeys.EVAL if mode == PREDICT else mode
    inputs, lengths, sparse_lengths, ps_embeddings = embedded_features(
        features, feature_mode, params
    )
    inputs.update(scalar_features(features, feature_mode, params))
    attention_layer(params, feature_mode, inputs, lengths, sparse_lengths, features)
    outputs = core_model(params, mode, inputs)
    logits = {name: out["logits"] for name, out in outputs.items()}
    predictions = {name: get_predictions(head, logits[name]) for name, head in params.tasks.items()}
    result = {"predictions": predictions, "logits": logits, "embeddings": outputs}
    if mode == PREDICT:
        return result
    losses, labels, weights, denominators = {}, {}, {}, {}
    metric_values, metric_predictions, contributions = {}, {}, {}
    for name, head in params.tasks.items():
        source = features if head["from"] == "features" else raw_features
        labels[name] = eval_expr(head["label"], source["item"])
        losses[name], weights[name] = get_loss(head, logits[name], labels[name], raw_features)
        contributions[name] = head["task_weight"] * losses[name]
        denominators[name] = (
            tf.math.count_nonzero(weights[name], dtype=tf.float32)
            if head["loss_by_weight"]
            else tf.cast(tf.size(labels[name]), tf.float32)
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
                if id(x) not in before
            ],
        )
        if mode == TRAIN
        else {}
    )
    loss = tf.add_n([data_loss, *regularization.values()]) if regularization else data_loss
    result.update(
        loss=loss,
        losses=losses,
        labels=labels,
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
    if mode == TRAIN:
        result["train_op"] = graph_helper.optimize_loss(loss, params)
    return result
