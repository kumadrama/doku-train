"""Finder pointwise & multiclass losses with zero-loss B_pos x C optimization."""

import tensorflow.compat.v1 as tf

from ...comm.common_utils import eval_expr
from .candidate_item_utils import sample_candidate_indices
from .model_params import is_multiclass

TRAIN = tf.estimator.ModeKeys.TRAIN


def get_predictions(head, logits):
    fn = head["predict_fn"]
    if fn == "sigmoid":
        return tf.sigmoid(logits)
    if fn == "softplus":
        return tf.nn.softplus(logits)
    if fn == "":
        return logits
    raise ValueError("Unsupported cangen predict_fn: " + str(fn))


def _resolve_loss_weight(head, logits, labels, features):
    weight = head["loss_weight"]
    if isinstance(weight, str):
        predictions = get_predictions(head, logits)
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
    return tf.check_numerics(weight, "Non-finite cangen loss weight")


def get_loss(head, logits, labels, features):
    """Pointwise logloss / scalar softplus MSE loss (Spec 029 parity)."""
    predictions = get_predictions(head, logits)
    weight = _resolve_loss_weight(head, logits, labels, features)
    labels = tf.cast(labels, tf.float32)
    losses = (
        tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)
        if head["loss_type"] == "logloss"
        else tf.square(predictions - labels)
    )
    losses = tf.check_numerics(losses, "Non-finite cangen per-example loss")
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


def get_multiclass_loss(
    head,
    user_emb,
    cand_item_emb,
    row_logits,
    labels,
    label_indices,
    features,
    params,
    mode,
    candidate_logq=None,
):
    """Finder multiclass loss with sparse B_pos x C evaluation and static LogQ debias."""
    loss_type = head["loss_type"]
    if not is_multiclass(loss_type):
        raise ValueError("Expected multiclass loss_type, got " + str(loss_type))
    labels_f = tf.cast(labels, tf.float32)
    base_weight = _resolve_loss_weight(head, row_logits, labels_f, features)
    base_weight = tf.broadcast_to(base_weight, tf.shape(labels_f))
    active_mask = tf.logical_and(tf.greater(labels_f, 0.0), tf.greater(base_weight, 0.0))
    eff_weight = tf.where(active_mask, base_weight * labels_f, tf.zeros_like(labels_f))
    eff_weight = tf.check_numerics(eff_weight, "Non-finite cangen multiclass weight")
    total_rows = tf.shape(labels_f)[0]
    active_count = tf.math.count_nonzero(active_mask, dtype=tf.int32)
    tao = head.get("logits_tao")
    logq_scale = float(head.get("logq_scale", 0.0))

    def _compute_active():
        u_active = tf.boolean_mask(user_emb, active_mask)
        idx_active = tf.boolean_mask(label_indices, active_mask)
        w_active = tf.boolean_mask(eff_weight, active_mask)
        y_active = tf.boolean_mask(labels_f, active_mask)
        cand_size = tf.shape(cand_item_emb)[0]

        def _full_logits():
            logits = tf.linalg.matmul(u_active, cand_item_emb, transpose_b=True)
            if tao is not None:
                logits = logits / tf.cast(tao, tf.float32)
            if mode == TRAIN and logq_scale > 0.0 and candidate_logq is not None:
                bias = candidate_logq[tf.newaxis, :] * tf.cast(logq_scale, tf.float32)
                logits = logits - bias
            return logits, idx_active

        if mode == TRAIN and params.sample_candidate_cnt > 0:

            def _subsampled_logits():
                sample_idx = sample_candidate_indices(
                    idx_active,
                    cand_size,
                    params.sample_candidate_cnt,
                    method=params.sample_candidate_method,
                )

                def _gather_emb_matmul():
                    sampled_items = tf.gather(cand_item_emb, sample_idx)
                    return tf.einsum("bd,bkd->bk", u_active, sampled_items)

                def _matmul_then_gather():
                    all_logits = tf.linalg.matmul(u_active, cand_item_emb, transpose_b=True)
                    return tf.gather(all_logits, sample_idx, batch_dims=1)

                logits = tf.cond(
                    tf.greater(params.sample_candidate_cnt * 2, cand_size),
                    _matmul_then_gather,
                    _gather_emb_matmul,
                )
                if tao is not None:
                    logits = logits / tf.cast(tao, tf.float32)
                if logq_scale > 0.0 and candidate_logq is not None:
                    bias = tf.gather(candidate_logq, sample_idx) * tf.cast(logq_scale, tf.float32)
                    logits = logits - bias
                return logits, tf.zeros_like(idx_active)

            logits_active, target_idx = tf.cond(
                tf.greater(cand_size, params.sample_candidate_cnt),
                _subsampled_logits,
                _full_logits,
            )
        else:
            logits_active, target_idx = _full_logits()

        if loss_type == "softmax_multiclass":
            per_row = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=target_idx, logits=logits_active
            )
        elif loss_type == "logloss_multiclass":
            one_hot = tf.one_hot(target_idx, depth=tf.shape(logits_active)[1], dtype=tf.float32)
            per_row = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=one_hot, logits=logits_active),
                axis=-1,
            )
        elif loss_type == "wlogloss_multiclass":
            one_hot = tf.one_hot(target_idx, depth=tf.shape(logits_active)[1], dtype=tf.float32)
            pos_loss = (
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.ones_like(logits_active), logits=logits_active
                )
                * one_hot
                * y_active[:, tf.newaxis]
            )
            neg_loss = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.zeros_like(logits_active), logits=logits_active
            )
            per_row = tf.reduce_mean(pos_loss + neg_loss, axis=-1)
        else:
            raise ValueError("Unsupported multiclass loss_type: " + str(loss_type))

        per_row = tf.check_numerics(per_row, "Non-finite cangen multiclass per-example loss")
        if head["loss_by_weight"]:
            return tf.reduce_sum(w_active * per_row) / (tf.cast(active_count, tf.float32) + 1e-10)
        return tf.reduce_sum(w_active * per_row) / tf.cast(total_rows, tf.float32)

    loss = tf.cond(
        tf.equal(active_count, 0),
        lambda: tf.constant(0.0, dtype=tf.float32),
        _compute_active,
    )
    return tf.check_numerics(loss, "Non-finite cangen multiclass loss"), eff_weight
