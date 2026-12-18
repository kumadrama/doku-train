"""Config-driven numeric-vector projection through the rerank model."""

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.tensor_values import encode_column, feed, placeholders
from recommend_tf.train.models.rerank.export_adapter import build, wire_values
from recommend_tf.train.models.rerank.model_params import parameters
from recommend_tf.train.models.rerank.rerank_model import model_fn, scalar_features
from recommend_tf.train.tests.test_migration import config


def projection_config():
    model = config()
    model["input_features"] = {
        "scalar": model["input_features"]["scalar"],
        "content": {
            "features": ["content_vector"],
            "input_type": "scalar",
            "pooling": "dnn",
            "pooling_input_dim": 1024,
            "pooling_output_dim": 16,
        },
    }
    model["dnn_inputs"] = ["scalar", "content"]
    model["fm_layers"] = []
    model["broadcast_feat"] = "item/id"
    model["tasks"] = {"a": model["tasks"]["a"]}
    return model


def test_projection_mask_and_trainable_weights():
    model = projection_config()
    params = parameters(model)
    values = {
        "item": {
            "id": np.array([1, 2, 3], dtype=np.int64),
            "value": np.ones(3, dtype=np.float32),
            "content_vector": encode_column(
                [[1.0] * 1024, [], [2.0] * 1024], {"dtype": "float32", "shape": [None]}
            ),
        }
    }
    with tf.Graph().as_default(), tf.Session() as sess:
        ph = placeholders(values)
        projected = scalar_features(ph, tf.estimator.ModeKeys.TRAIN, params)["content"]
        variables = tf.trainable_variables()
        assert [v.shape.as_list() for v in variables] == [[1024, 16], [16]]
        sess.run(tf.global_variables_initializer())
        sess.run(
            [
                tf.assign(variables[0], tf.ones_like(variables[0])),
                tf.assign(variables[1], tf.ones_like(variables[1])),
            ]
        )
        actual = sess.run(projected, feed(ph, values))
        np.testing.assert_array_equal(actual[0], 1025.0)
        np.testing.assert_array_equal(actual[1], 0.0)
        np.testing.assert_array_equal(actual[2], 2049.0)
        gradients = tf.gradients(tf.reduce_sum(projected), variables)
        kernel_grad, bias_grad = sess.run(gradients, feed(ph, values))
        np.testing.assert_array_equal(kernel_grad, 3.0)
        np.testing.assert_array_equal(bias_grad, 2.0)
        bad = {
            "item": dict(
                values["item"],
                content_vector=encode_column(
                    [[1.0], [], [2.0] * 1024], {"dtype": "float32", "shape": [None]}
                ),
            )
        }
        with pytest.raises(tf.errors.InvalidArgumentError):
            sess.run(projected, feed(ph, bad))
        logits = model_fn(ph, None, tf.estimator.ModeKeys.PREDICT, params)["logits"]["a"]
        sess.run(tf.variables_initializer([v for v in tf.global_variables() if v not in variables]))
        prediction = sess.run(logits, feed(ph, values))
        assert prediction.shape == (3,) and np.isfinite(prediction).all()


@pytest.mark.parametrize(
    "patch",
    [
        {"pooling_input_dim": 0},
        {"pooling_output_dim": True},
        {"input_type": "embed"},
        {"features": ["content_vector", "value"]},
        {"history_pooling": "mean"},
        {"weight_feature": "weights"},
    ],
)
def test_projection_invalid_options(patch):
    model = projection_config()
    model["input_features"]["content"].update(patch)
    with pytest.raises(ValueError, match="dnn pooling"):
        parameters(model)


def test_projection_padded_predict_all_missing():
    model = projection_config()
    values = {
        "item": {
            "id": np.array([1, 2], dtype=np.int64),
            "value": np.ones(2, dtype=np.float32),
            "content_vector": encode_column([[], []], {"dtype": "float32", "shape": [None]}),
        }
    }
    widths = {"content_vector": 1024}
    with tf.Graph().as_default(), tf.Session() as sess:
        inputs, predictions = build(model, {}, values, tf.estimator.ModeKeys.PREDICT, widths=widths)
        sess.run(tf.global_variables_initializer())
        result = sess.run(predictions["a"], feed(inputs, wire_values(values, widths)))
        assert result.shape == (2,) and np.isfinite(result).all()
