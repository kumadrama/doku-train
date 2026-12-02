"""Probability weighted embeddings: exact math, sparse contracts and full runtime."""

import json

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.common_utils import eval_expr, replace_values
from recommend_tf.train.comm.datasvr.prepared import prepare, rows, tensor_batch
from recommend_tf.train.comm.input_pipeline import InputPipeline
from recommend_tf.train.comm.sparse_pooling import validated_pair
from recommend_tf.train.comm.tensor_values import encode_column, feed, placeholders
from recommend_tf.train.comm.training_pipeline import evaluate_checkpoint, fit_vocabulary, run
from recommend_tf.train.models.rerank.model_params import parameters
from recommend_tf.train.models.rerank.rerank_model import embedded_features, transform_features
from recommend_tf.train.tests.test_migration import config


def spec(dtype):
    return {"dtype": dtype, "shape": [None]}


def weighted_config():
    model = config()
    model["input_features"]["weighted"] = {
        "from": "profile",
        "input_type": "embed",
        "features": ["labels"],
        "weight_feature": "weights",
        "pooling": "weighted_sum",
    }
    model["feature_transformations"] = [
        {"apply_to": ["profile"], "expr": "labels = replace_values(labels, {'old': 'a'})"}
    ]
    model["dnn_inputs"].append("weighted")
    model["lhuc_inputs"] = ["weighted"]
    model["target_layer_use_lhuc"] = True
    model["tasks"] = {"a": model["tasks"]["a"]}
    dtypes = dict(id="int64", history="int64", value="float32", click="int64", scene="int64")
    dtypes["profile"] = {
        "dtype": "struct",
        "fields": {"labels": spec("str"), "weights": spec("float32")},
    }
    return model, dtypes


def test_replace_is_simultaneous_and_preserves_sparse_coordinates():
    with tf.Graph().as_default(), tf.Session() as sess:
        raw = tf.SparseTensor([[0, 0], [0, 1], [2, 0]], ["a", "b", "other"], [4, 2])
        mapped = replace_values(raw, {"a": "b", "b": "c"})
        assert mapped.indices is raw.indices and mapped.dense_shape is raw.dense_shape
        got = sess.run(mapped)
        assert got.values.tolist() == [b"b", b"c", b"other"]
        np.testing.assert_array_equal(got.dense_shape, [4, 2])
        dense = eval_expr(
            "replace_values(x, {1: 2, 2: 3})", {"x": tf.constant([1, 2, 0], tf.int64)}
        )
        assert dense.dtype == tf.int64
        np.testing.assert_array_equal(sess.run(dense), [2, 3, 0])


def test_weighted_sum_values_gradients_duplicates_empty_oov_and_zero_weight():
    model, dtypes = weighted_config()
    model["input_features"] = {"weighted": model["input_features"]["weighted"]}
    model["embed_dim"] = {"*": 2}
    vocabs = {"labels": {"dtype": "string", "keys": ["a", "b"]}}
    params = parameters(model, vocabs, dtypes=dtypes)
    values = {
        "item": {
            "profile.labels": encode_column(
                [["old", "a", "b"], [], ["missing", "b"], []], spec("str")
            ),
            "profile.weights": encode_column(
                [[0.2, 0.3, 0.5], [], [2.0, 0.0], []], spec("float32")
            ),
        }
    }
    with tf.Graph().as_default(), tf.Session() as sess:
        ph = placeholders(values)
        output = embedded_features(
            transform_features(ph, params), tf.estimator.ModeKeys.TRAIN, params
        )[0]["weighted"]
        table = tf.trainable_variables()[0]
        gradient = tf.convert_to_tensor(tf.gradients(tf.reduce_sum(output), table)[0])
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        sess.run(table.assign([[10.0, 20.0], [1.0, 2.0], [3.0, 4.0]]))
        actual, grad = sess.run([output, gradient], feed(ph, values))
        np.testing.assert_allclose(actual, [[2.0, 3.0], [0.0, 0.0], [20.0, 40.0], [0.0, 0.0]])
        np.testing.assert_allclose(grad, [[2.0, 2.0], [0.5, 0.5], [0.5, 0.5]])
        assert output.shape.as_list() == [None, 2]
        empty = {
            "item": {
                "profile.labels": encode_column([[], []], spec("str")),
                "profile.weights": encode_column([[], []], spec("float32")),
            }
        }
        np.testing.assert_array_equal(sess.run(output, feed(ph, empty)), np.zeros((2, 2)))


@pytest.mark.parametrize("case", ["indices", "shape", "length", "negative", "nan", "inf"])
def test_bad_pair_fails_in_value_fetch(case):
    labels = tf.SparseTensorValue(
        np.array([[0, 0], [0, 1]], np.int64), np.array(["a", "b"]), np.array([2, 2], np.int64)
    )
    weights = tf.SparseTensorValue(
        labels.indices.copy(), np.array([0.5, 0.5], np.float32), labels.dense_shape.copy()
    )
    if case == "indices":
        weights.indices[1] = [1, 0]
    if case == "shape":
        weights.dense_shape[0] = 3
    if case == "length":
        weights = tf.SparseTensorValue(weights.indices[:1], weights.values[:1], weights.dense_shape)
    if case == "negative":
        weights.values[0] = -1
    if case == "nan":
        weights.values[0] = np.nan
    if case == "inf":
        weights.values[0] = np.inf
    values = {"item": {"labels": labels, "weights": weights}}
    with tf.Graph().as_default(), tf.Session() as sess:
        ph = placeholders(values)
        checked, _ = validated_pair(ph["item"]["labels"], ph["item"]["weights"])
        with pytest.raises(tf.errors.InvalidArgumentError):
            sess.run(checked.values, feed(ph, values))


@pytest.mark.parametrize(
    "patch",
    [
        {"pooling": "mean"},
        {"history_pooling": "mean"},
        {"features": ["labels", "second"]},
        {"input_type": "scalar"},
        {"weight_feature": ""},
    ],
)
def test_invalid_pooling_configuration(patch):
    model, dtypes = weighted_config()
    model["input_features"]["weighted"].update(patch)
    with pytest.raises(ValueError, match="weighted_sum"):
        parameters(model, dtypes=dtypes)


def prepare_fixture(tmp_path):
    model, dtypes = weighted_config()
    params = parameters(model, dtypes=dtypes)
    for split in ["train", "validation", "test"]:
        examples = []
        for i in range(8):
            profile = (
                None
                if i % 3 == 0
                else {
                    "labels": ["old", "b" if split == "train" else "unseen"],
                    "weights": [0.25, 0.75],
                }
            )
            examples.append(
                dict(
                    id=i % 3,
                    history=[0, 1][: i % 3],
                    value=float(i % 3),
                    click=i % 2,
                    scene=i % 2,
                    profile=profile,
                )
            )
        prepare(
            [examples[:3], examples[3:]],
            tmp_path / "input" / split,
            {"profile": {"labels": [], "weights": []}},
            params,
            {},
            "True",
            "weighted-fixture",
            1000000,
            dtypes=dtypes,
        )
    runtime = dict(
        model=model,
        dtypes=dtypes,
        prepared_identity="weighted-fixture",
        batch_size=4,
        seed=42,
        max_epochs=2,
        selection={"mode": "min", "task_losses": {"a": 1.0}},
        shuffle_buffer_size=8,
        intra_op_threads=1,
        inter_op_threads=1,
    )
    return runtime


def test_training_cache_eval_resume_and_train_only_vocabulary(tmp_path):
    cfg = prepare_fixture(tmp_path)
    cfg["input_pipeline"] = {
        "batch_encoding": "columns",
        "encoded_cache_bytes": 1000000,
        "prefetch_batches": 1,
    }
    full = run(cfg, tmp_path / "input", tmp_path / "full")
    state = json.loads((tmp_path / "full/feature-state.json").read_text())
    assert state["labels"]["keys"] == ["a", "b"]
    assert len(full) == 2
    run(cfg, tmp_path / "input", tmp_path / "resumed", resume=tmp_path / "full/epoch-0001")
    a = tf.train.load_checkpoint(str(tmp_path / "full/epoch-0002/model"))
    b = tf.train.load_checkpoint(str(tmp_path / "resumed/epoch-0002/model"))
    for name in a.get_variable_to_shape_map():
        np.testing.assert_array_equal(a.get_tensor(name), b.get_tensor(name))
    evaluate_checkpoint(
        cfg, tmp_path / "input", tmp_path / "full/epoch-0002", tmp_path / "evaluation"
    )


@pytest.mark.parametrize("encoding,cache", [("rows", 0), ("columns", 0), ("columns", 1000000)])
def test_weighted_outputs_survive_shuffle_and_duplicate_rows(tmp_path, encoding, cache):
    cfg = prepare_fixture(tmp_path)
    params = parameters(cfg["model"], dtypes=cfg["dtypes"])
    vocabs = fit_vocabulary(tmp_path / "input/train", "weighted-fixture", params, cfg["dtypes"], 4)
    params = parameters(cfg["model"], vocabs, dtypes=cfg["dtypes"])
    ordered = list(rows(tmp_path / "input/train", "weighted-fixture"))
    chosen = [ordered[7], ordered[0], ordered[2], ordered[7], ordered[3]]
    pipe = InputPipeline(
        {"input_pipeline": {"batch_encoding": encoding, "encoded_cache_bytes": cache}},
        params,
        cfg["dtypes"],
    )
    with tf.Graph().as_default(), tf.Session() as sess:
        ph = placeholders(pipe.encode(chosen))
        output = embedded_features(
            transform_features(ph, params), tf.estimator.ModeKeys.EVAL, params
        )[0]["weighted"]
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        expected = sess.run(output, feed(ph, tensor_batch(chosen, params, cfg["dtypes"])))
        for _ in range(2):
            np.testing.assert_array_equal(sess.run(output, feed(ph, pipe.encode(chosen))), expected)


def test_all_empty_train_vocabulary_and_invalid_pair_fail_before_training(tmp_path):
    model, dtypes = weighted_config()
    params = parameters(model, dtypes=dtypes)
    for name, profile in [
        ("empty", {"labels": [], "weights": []}),
        ("bad", {"labels": ["a"], "weights": []}),
    ]:
        row = dict(id=1, history=[], value=0.0, click=1, scene=1, profile=profile)
        prepare([[row]], tmp_path / name, {}, params, {}, "True", "fixture", 1000000, dtypes=dtypes)
        if name == "bad":
            with pytest.raises(tf.errors.InvalidArgumentError):
                fit_vocabulary(tmp_path / name, "fixture", params, dtypes, 4)
        else:
            state = fit_vocabulary(tmp_path / name, "fixture", params, dtypes, 4)
            assert state["labels"]["keys"] == []
            encoded = tensor_batch(list(rows(tmp_path / name, "fixture")), params, dtypes)
            with tf.Graph().as_default(), tf.Session() as sess:
                ph = placeholders(encoded)
                params = parameters(model, state, dtypes=dtypes)
                output = embedded_features(
                    transform_features(ph, params), tf.estimator.ModeKeys.TRAIN, params
                )[0]["weighted"]
                sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
                np.testing.assert_array_equal(sess.run(output, feed(ph, encoded)), np.zeros((1, 4)))
