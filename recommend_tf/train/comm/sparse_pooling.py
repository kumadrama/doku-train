"""Paired sparse labels/weights shared by vocabulary fitting and embedding pooling."""

import tensorflow.compat.v1 as tf


def validated_pair(labels, weights):
    if not isinstance(labels, tf.SparseTensor) or not isinstance(weights, tf.SparseTensor):
        raise ValueError("weighted_sum requires sparse labels and weights")
    if labels.shape.ndims != 2 or weights.shape.ndims != 2:
        raise ValueError("weighted_sum requires rank-2 sparse inputs")
    if labels.dtype != tf.string and not labels.dtype.is_integer:
        raise ValueError("weighted_sum labels must be strings or integers")
    if not weights.dtype.is_floating:
        raise ValueError("weighted_sum weights must be floating point")
    checks = [
        tf.assert_equal(labels.dense_shape, weights.dense_shape),
        tf.assert_equal(tf.shape(labels.indices), tf.shape(weights.indices)),
        tf.assert_equal(labels.indices, weights.indices),
        tf.assert_equal(tf.shape(labels.values), tf.shape(weights.values)),
        tf.assert_non_negative(labels.dense_shape),
        tf.assert_non_negative(labels.indices),
        tf.assert_less(labels.indices, labels.dense_shape[tf.newaxis, :]),
        tf.debugging.assert_all_finite(weights.values, "Nonfinite weighted_sum weights"),
        tf.assert_non_negative(weights.values),
    ]
    with tf.control_dependencies(checks):
        return (
            tf.SparseTensor(
                tf.identity(labels.indices),
                tf.identity(labels.values),
                tf.identity(labels.dense_shape),
            ),
            tf.identity(weights.values),
        )


def weighted_sum(embeddings, labels, weights):
    """Reduce validated lookup occurrences to rows, including empty rows."""
    weights = tf.cast(weights, embeddings.dtype)
    with tf.control_dependencies(
        [tf.debugging.assert_all_finite(weights, "weighted_sum weights overflow embedding dtype")]
    ):
        result = tf.math.unsorted_segment_sum(
            embeddings * weights[:, tf.newaxis], labels.indices[:, 0], labels.dense_shape[0]
        )
    result.set_shape([None, embeddings.shape.as_list()[-1]])
    return result
