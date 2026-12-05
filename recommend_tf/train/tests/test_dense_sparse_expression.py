"""Explicit masks preserve labels/zero weights through profile selection."""

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.common_utils import eval_expr, to_sparse
from recommend_tf.train.comm.sparse_pooling import validated_pair, weighted_sum


def test_selected_profile_labels_and_weights_share_coordinates_and_zero_weights():
    with tf.Graph().as_default(), tf.Session() as sess:
        labels = tf.constant([["young", "old", ""], ["", "", ""], ["old", "old", ""]])
        weights = tf.constant([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.75, 0.0]])
        mask = tf.not_equal(labels, "")
        variables = dict(labels=labels, weights=weights, mask=mask)
        sparse_labels = eval_expr("to_sparse(labels, mask)", variables)
        sparse_weights = eval_expr("to_sparse(weights, mask)", variables)
        checked, values = validated_pair(sparse_labels, sparse_weights)
        embeddings = tf.where(
            tf.tile(tf.equal(checked.values[:, None], "old"), [1, 4]),
            tf.ones([tf.shape(checked.values)[0], 4]) * 7,
            tf.ones([tf.shape(checked.values)[0], 4]) * 3,
        )
        result = weighted_sum(embeddings, checked, values)
        actual, lab, wei = sess.run([result, sparse_labels, sparse_weights])
        np.testing.assert_array_equal(lab.indices, wei.indices)
        assert wei.values.tolist() == [0.0, 1.0, 0.25, 0.75]
        np.testing.assert_allclose(actual, [[7] * 4, [0] * 4, [7] * 4])


def test_to_sparse_empty_batch_and_invalid_masks():
    with tf.Graph().as_default(), tf.Session() as sess:
        empty = to_sparse(tf.zeros([0, 14]), tf.zeros([0, 14], tf.bool))
        np.testing.assert_array_equal(sess.run(empty).dense_shape, [0, 14])
        with pytest.raises(ValueError, match="rank-2"):
            to_sparse(tf.zeros([4]), tf.zeros([4], tf.bool))
        with pytest.raises(ValueError, match="boolean"):
            to_sparse(tf.zeros([1, 2]), tf.zeros([1, 2]))
        value = tf.placeholder(tf.float32, [None, None])
        mask = tf.placeholder(tf.bool, [None, None])
        result = to_sparse(value, mask)
        with pytest.raises(tf.errors.InvalidArgumentError):
            sess.run(result, {value: [[1, 2]], mask: [[True]]})


def test_stack_expression_builds_marginals_without_duplicate_lookup():
    with tf.Graph().as_default(), tf.Session() as sess:
        variables = {"young": tf.constant([0.3, 0.0]), "old": tf.constant([0.7, 0.0])}
        weights = eval_expr("stack([young, old], axis=1)", variables)
        sparse = to_sparse(weights, tf.constant([[True, True], [False, False]]))
        actual = sess.run(sparse)
        np.testing.assert_array_equal(actual.indices, [[0, 0], [0, 1]])
        np.testing.assert_allclose(actual.values, [0.3, 0.7])
