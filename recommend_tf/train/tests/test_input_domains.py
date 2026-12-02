"""Domains share leaf tensors and vocabularies without changing physical input."""

import copy

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.datasvr.prepared import prepare
from recommend_tf.train.comm.input_domains import domain_plan, domain_view
from recommend_tf.train.comm.tensor_values import placeholders
from recommend_tf.train.comm.training_pipeline import fit_vocabulary
from recommend_tf.train.models.rerank.model_params import parameters
from recommend_tf.train.models.rerank.rerank_model import embedded_features, transform_features
from recommend_tf.train.tests.test_migration import config


def setup():
    dtypes = {name: {"dtype": "struct", "fields": {"id": "str"}} for name in ("left", "right")}
    model = config()
    model.update(
        input_features={name: {"from": name, "features": ["id"]} for name in dtypes}, embed_name={}
    )
    model["feature_transformations"] = [
        {"apply_to": ["right"], "expr": "private_id = id"},
        {"apply_to": ["left"], "expr": "cross_id = right.id"},
    ]
    model["input_features"]["private"] = {"from": "right", "features": ["private_id"]}
    return model, dtypes


def test_shared_vocabulary_and_renamed_table_isolation(tmp_path):
    cfg, dtypes = setup()
    params = parameters(cfg, dtypes=dtypes)
    assert params.embed_name == {"id": "id", "private_id": "private_id"}
    prepare(
        [[{"left": {"id": "a"}, "right": {"id": "b"}}]],
        tmp_path / "prepared",
        {},
        params,
        {},
        "True",
        "fixture",
        100000,
        dtypes=dtypes,
    )
    vocabs = fit_vocabulary(tmp_path / "prepared", "fixture", params, dtypes, 2)
    assert vocabs == {
        "id": {"dtype": "string", "keys": ["a", "b"]},
        "private_id": {"dtype": "string", "keys": ["b"]},
    }
    params = parameters(cfg, vocabs, dtypes=dtypes)
    with tf.Graph().as_default(), tf.Session() as sess:
        ph = placeholders({"item": {"left.id": np.array(["b"]), "right.id": np.array(["b"])}})
        view = domain_view(ph, params.input_domain_plan)
        assert view["left"]["id"] is ph["item"]["left.id"]
        assert set(ph["item"]) == {"left.id", "right.id"} and view["item"] == {}
        transformed = transform_features(ph, params)
        assert transformed["left"]["cross_id"] is ph["item"]["right.id"]
        output, _, _, _ = embedded_features(transformed, tf.estimator.ModeKeys.TRAIN, params)
        assert len(tf.trainable_variables()) == 2
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        left, right = sess.run(
            [output["left"], output["right"]],
            {ph["item"]["left.id"]: ["b"], ph["item"]["right.id"]: ["b"]},
        )
        np.testing.assert_array_equal(left, right)


def test_domain_validation_and_nested_relative_path():
    cfg, dtypes = setup()
    bad = copy.deepcopy(cfg)
    bad["input_features"]["left"] = {"from": "item", "features": ["left.id"]}
    with pytest.raises(ValueError, match="relative field"):
        parameters(bad, dtypes=dtypes)
    bad["input_features"]["left"] = {"from": "missing", "features": ["id"]}
    with pytest.raises(ValueError, match="Unknown input domain"):
        parameters(bad, dtypes=dtypes)
    with pytest.raises(ValueError, match="collides"):
        domain_plan({"item": dtypes["left"]}, {}, [])
    with pytest.raises(ValueError, match="collides"):
        domain_plan(
            dtypes, {"h": {"from": "left", "history_pooling": "mean", "features": ["id"]}}, []
        )
    nested = {"outer": {"dtype": "struct", "fields": {"inner": dtypes["left"]}}}
    plan = domain_plan(nested, {"g": {"from": "outer", "features": ["inner.id"]}}, [])
    value = object()
    assert domain_view({"item": {"outer.inner.id": value}}, plan)["outer"]["inner.id"] is value


def test_shared_vocabulary_rejects_dtype_conflict(tmp_path):
    cfg, dtypes = setup()
    dtypes["right"]["fields"]["id"] = "int64"
    params = parameters(cfg, dtypes=dtypes)
    prepare(
        [[{"left": {"id": "a"}, "right": {"id": 1}}]],
        tmp_path / "prepared",
        {},
        params,
        {},
        "True",
        "fixture",
        100000,
        dtypes=dtypes,
    )
    with pytest.raises(ValueError, match="dtype conflict"):
        fit_vocabulary(tmp_path / "prepared", "fixture", params, dtypes, 2)
