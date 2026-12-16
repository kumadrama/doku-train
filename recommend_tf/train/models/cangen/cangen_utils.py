"""Finder pointwise logloss reduction plus explicitly approved scalar regression."""

import tensorflow.compat.v1 as tf

from ...comm.common_utils import eval_expr


def get_predictions(head, logits):
    return tf.sigmoid(logits) if head["predict_fn"] == "sigmoid" else tf.nn.softplus(logits)


def get_loss(head, logits, labels, features):
    predictions = get_predictions(head, logits)
    weight = head["loss_weight"]
    if isinstance(weight, str):
        weight = eval_expr(
            weight,
            {
                "logits": logits,
                "labels": labels,
                "predictions": predictions,
                **features["item"],
                **features,
            },
        )
    weight = tf.cast(weight, tf.float32)
    labels = tf.cast(labels, tf.float32)
    losses = (
        tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)
        if head["loss_type"] == "logloss"
        else tf.square(predictions - labels)
    )
    losses = tf.check_numerics(losses, "Non-finite cangen per-example loss")
    weight = tf.check_numerics(weight, "Non-finite cangen loss weight")
    if head["loss_by_weight"]:
        loss = tf.cond(
            tf.equal(tf.size(losses), 0),
            lambda: 0.0,
            lambda: (
                tf.reduce_sum(weight * losses)
                / (tf.math.count_nonzero(weight, dtype=tf.float32) + 1e-10)
            ),
        )
    else:
        loss = tf.cond(
            tf.equal(tf.size(losses), 0), lambda: 0.0, lambda: tf.reduce_mean(weight * losses)
        )
    return tf.check_numerics(loss, "Non-finite cangen loss"), weight
