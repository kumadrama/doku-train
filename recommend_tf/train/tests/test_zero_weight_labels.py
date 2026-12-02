"""Zero task weights exclude unknown labels without changing active supervision."""

import unittest

import numpy as np
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.nn_utils import get_loss, soft_label

tf.disable_eager_execution()


class ZeroWeightLabelsTest(unittest.TestCase):
    def test_unknown_inner_watch_has_zero_gradient(self):
        head = dict(
            predict_fn="expectation",
            num_outputs=101,
            soft_label=dict(func="normal", scale=30, sigma=12),
            loss_type="softmax_soft",
            loss_weight='0.2 * cast(series_watch_duration_ms > 0, "float32")',
            loss_by_weight=True,
        )
        with tf.Graph().as_default(), tf.Session() as sess:
            duration = tf.constant([float("nan"), 0.0, 1000.0])
            labels = soft_label(tf.clip_by_value(duration / 1000, 0, 3000), head)
            logits = tf.Variable(tf.zeros([3, 101]))
            features = {"item": {"series_watch_duration_ms": duration}}
            loss, weight = get_loss(head, logits, labels, features)
            gradient = tf.gradients(loss, logits)[0]
            expected = (
                0.2
                * tf.nn.softmax_cross_entropy_with_logits(labels=labels[2:], logits=logits[2:])[0]
            )
            sess.run(tf.global_variables_initializer())
            actual, grad, weights, reference = sess.run([loss, gradient, weight, expected])
        self.assertTrue(np.isfinite(actual))
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_array_equal(grad[:2], 0)
        np.testing.assert_array_equal(weights[:2], 0)
        np.testing.assert_allclose(actual, reference, rtol=1e-6)

    def test_known_labels_keep_loss_and_gradients(self):
        for kind in ("logloss", "softmax_soft"):
            for by_weight in (False, True):
                with self.subTest(kind=kind, by_weight=by_weight):
                    with tf.Graph().as_default(), tf.Session() as sess:
                        labels = tf.constant([0.0, 1.0, 1.0])
                        logits = tf.Variable([0.2, -0.3, 1.0])
                        weight = tf.constant([0.0, 1.0, 0.2])
                        if kind == "softmax_soft":
                            labels = tf.one_hot(tf.cast(labels, tf.int32), 2)
                            logits = tf.stack([logits, -logits], axis=1)
                            raw = tf.nn.softmax_cross_entropy_with_logits(
                                labels=labels, logits=logits
                            )
                        else:
                            raw = tf.nn.sigmoid_cross_entropy_with_logits(
                                labels=labels, logits=logits
                            )
                        head = dict(loss_type=kind, loss_weight=weight, loss_by_weight=by_weight)
                        actual, _ = get_loss(head, logits, labels, {"item": {}})
                        expected = (
                            tf.reduce_sum(weight * raw)
                            / (tf.math.count_nonzero(weight, dtype=tf.float32) + 1e-10)
                            if by_weight
                            else tf.reduce_mean(weight * raw)
                        )
                        gradients = [tf.gradients(x, logits)[0] for x in (actual, expected)]
                        sess.run(tf.global_variables_initializer())
                        a, b, ga, gb = sess.run([actual, expected, *gradients])
                    np.testing.assert_allclose(a, b, rtol=1e-7)
                    np.testing.assert_allclose(ga, gb, rtol=1e-7, atol=1e-8)

    def test_scalar_zero_weight_excludes_nonfinite_labels(self):
        for kind in ("logloss", "softmax_soft"):
            with self.subTest(kind=kind):
                with tf.Graph().as_default(), tf.Session() as sess:
                    shape = [2, 3] if kind == "softmax_soft" else [2]
                    labels = tf.fill(shape, float("nan"))
                    logits = tf.Variable(tf.zeros(shape))
                    loss, _ = get_loss(
                        dict(loss_type=kind, loss_weight=0.0, loss_by_weight=True),
                        logits,
                        labels,
                        {"item": {}},
                    )
                    gradient = tf.gradients(loss, logits)[0]
                    sess.run(tf.global_variables_initializer())
                    value, grad = sess.run([loss, gradient])
                self.assertEqual(value, 0)
                np.testing.assert_array_equal(grad, 0)

    def test_active_nonfinite_label_is_not_hidden(self):
        with tf.Graph().as_default(), tf.Session() as sess:
            loss, _ = get_loss(
                dict(loss_type="logloss", loss_weight=1.0),
                tf.zeros([1]),
                tf.constant([float("nan")]),
                {"item": {}},
            )
            self.assertFalse(np.isfinite(sess.run(loss)))

    def test_empty_batch_keeps_zero_loss(self):
        for kind in ("logloss", "softmax_soft"):
            for by_weight in (False, True):
                with self.subTest(kind=kind, by_weight=by_weight):
                    with tf.Graph().as_default(), tf.Session() as sess:
                        shape = [0, 3] if kind == "softmax_soft" else [0]
                        loss, _ = get_loss(
                            dict(loss_type=kind, loss_weight=1.0, loss_by_weight=by_weight),
                            tf.zeros(shape),
                            tf.zeros(shape),
                            {"item": {}},
                        )
                        self.assertEqual(sess.run(loss), 0)


if __name__ == "__main__":
    unittest.main()
