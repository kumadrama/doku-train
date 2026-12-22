"""Candidate scores use keys only. Concatenate ordered value columns before pooling."""

import tensorflow.compat.v1 as tf

from ...comm.common_utils import MaskedID
from ...comm.vocab_manager import lookup


def _embedding(params, table, values):
    if isinstance(values, MaskedID):
        # Neither masked IDs nor their gradients may touch a vocabulary or table row.
        selected = _embedding(params, table, tf.boolean_mask(values.ids, values.valid))
        shape = tf.stack([tf.size(values.valid), tf.shape(selected)[1]])
        result = tf.scatter_nd(tf.cast(tf.where(values.valid), tf.int32), selected, shape)
        result.set_shape([None, selected.shape.as_list()[1]])
        return result
    if not values.dtype.is_integer:
        raise ValueError("Expected integer history embedding keys: " + table)
    if table in params.indexed_sizes:
        size = params.indexed_sizes[table]
        if size is None:
            raise ValueError("Position embeddings require frozen history limits")
        with tf.variable_scope("history_time", reuse=tf.AUTO_REUSE):
            weights = tf.get_variable(
                table,
                [size, params.embed_dim[table]],
                initializer=tf.random_uniform_initializer(**params.embed_initializer_args),
            )
            return tf.gather(weights, values)
    values = tf.cast(values, tf.int64)
    if values.shape.ndims == 1:
        return lookup(values, table, params)
    # Zero denotes padding within a nested ID list. An empty list contributes zero.
    nonzero = values > 0
    vectors = lookup(tf.boolean_mask(values, nonzero), table, params)
    return tf.math.unsorted_segment_mean(vectors, tf.where(nonzero)[:, 0], tf.shape(values)[0])


def pool_values(params, group, features, keys, weights, mask):
    """Use the same valid coordinates for all values and keep the ID prefix for FM."""
    history = features[group["from"]]
    pos = tf.where(tf.cast(mask, tf.bool))

    def aligned(field):
        value = history[field]
        if isinstance(value, MaskedID):
            with tf.control_dependencies([tf.assert_equal(tf.shape(value.ids), tf.shape(mask))]):
                return MaskedID(tf.gather_nd(value.ids, pos), tf.gather_nd(value.valid, pos))
        if value.shape.ndims not in (2, 3):
            raise ValueError("Expected aligned scalar or vector history: " + field)
        with tf.control_dependencies([tf.assert_equal(tf.shape(value)[:2], tf.shape(mask))]):
            return tf.gather_nd(value, pos)

    with tf.control_dependencies([tf.assert_positive(aligned(group["features"][0]))]):
        parts = [tf.gather_nd(keys, pos)]
    for field in group["value_features"]:
        values = aligned(field)
        if field in params.embed_name:
            values = _embedding(params, params.embed_name[field], values)
        else:
            values = tf.cast(values, tf.float32)
            if values.shape.ndims == 1:
                values = values[:, None]
            elif values.shape.as_list()[1] is None:
                raise ValueError("Value vector width must be known: " + field)
        parts.append(values)
    values = tf.concat(parts, axis=1, name=group["from"] + "_value")
    alpha = tf.gather_nd(weights, pos)
    result = tf.math.unsorted_segment_sum(values * alpha[:, None], pos[:, 0], tf.shape(keys)[0])
    result.set_shape([None, values.shape.as_list()[-1]])
    return result
