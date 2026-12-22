"""Dense history operators shared by training, evaluation and serving graphs."""

import tensorflow.compat.v1 as tf


def _valid(timestamps, length):
    width = tf.shape(timestamps, out_type=tf.int64)[1]
    length = tf.cast(length, tf.int64)
    checks = [
        tf.assert_equal(tf.shape(timestamps)[:1], tf.shape(length)),
        tf.assert_non_negative(length),
        tf.assert_less_equal(length, width),
    ]
    with tf.control_dependencies(checks):
        return tf.sequence_mask(length, maxlen=width)


def age_bucket(request_ms, timestamps, length, lower_seconds):
    """Bucket 0 denotes unknown/padding. The first real bucket begins at zero age."""
    valid = _valid(timestamps, length)
    # Compare with the last admissible second without multiplying timestamps.
    last = (request_ms[:, None] - 1) // 1000
    checks = [
        tf.assert_positive(request_ms),
        tf.assert_equal(tf.shape(request_ms), tf.shape(length)),
        tf.assert_equal(tf.reduce_all(~valid | ((timestamps >= 0) & (timestamps <= last))), True),
    ]
    with tf.control_dependencies(checks):
        known = valid & (timestamps > 0)
        age = request_ms[:, None] // 1000 - tf.where(known, timestamps, tf.zeros_like(timestamps))
        bucket = tf.reduce_sum(
            tf.cast(age[:, :, None] >= tf.constant(lower_seconds, tf.int64), tf.int32), axis=-1
        )
        return tf.where(known, bucket, tf.zeros_like(bucket))


def reverse_position(timestamps, ids, length, tie_break):
    """Return recency ranks at the original positions. Equal IDs preserve order."""
    directions = {"id_ascending": "ASCENDING", "id_descending": "DESCENDING"}
    if tie_break not in directions:
        raise ValueError("Invalid reverse_position tie break")
    with tf.control_dependencies([tf.assert_equal(tf.shape(ids), tf.shape(timestamps))]):
        known = _valid(timestamps, length) & (timestamps > 0)
        clean = tf.where(known, timestamps, tf.zeros_like(timestamps))
    by_id = tf.argsort(ids, axis=1, direction=directions[tie_break], stable=True)
    seconds = tf.gather(clean, by_id, axis=1, batch_dims=1)
    order = tf.argsort(seconds, axis=1, direction="DESCENDING", stable=True)
    ranks = tf.argsort(tf.gather(by_id, order, axis=1, batch_dims=1), axis=1)
    return tf.where(known, ranks, tf.zeros_like(ranks))
