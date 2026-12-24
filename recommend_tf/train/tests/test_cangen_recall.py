"""Spec 045 tests: cangen negative sampling, static LogQ, tower norms/dropouts, recall eval."""

import copy
import json

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm import timing
from recommend_tf.train.comm.datasvr.prepared import organize, prepare, tensor_batch
from recommend_tf.train.comm.training_pipeline import evaluate_checkpoint, run, seed_graph
from recommend_tf.train.models.cangen.candidate_item_utils import (
    process_candidate_item,
    sample_candidate_indices,
)
from recommend_tf.train.models.cangen.candidate_queue import (
    CANDIDATE_ITEM_GROUP,
    candidate_seq_group_name,
    make_batch_adapter,
)
from recommend_tf.train.models.cangen.cangen_model import core_model, model_fn
from recommend_tf.train.models.cangen.cangen_utils import get_multiclass_loss
from recommend_tf.train.models.cangen.dense_utils import dnn_layer
from recommend_tf.train.models.cangen.logq import lookup_logq
from recommend_tf.train.models.cangen.model_params import LOGQ_STATE_KEY, parameters
from recommend_tf.train.models.cangen.recall_eval import _score_chunk
from recommend_tf.train.tests.cangen_fixture import (
    examples,
    model_config,
    prepare_fixture,
    runtime_config,
)


def recall_model_config():
    cfg = model_config()
    cfg["user_share_bottom"] = True
    cfg["item_share_bottom"] = True
    cfg["candidate_key"] = "id"
    cfg["candidate_item_features"] = ["id", "tags", "stable"]
    cfg["candidate_item_sampling"] = {
        "candidate_batch_count": 6,
        "random_candidate_cnt": 4,
    }
    cfg["logq_clip_min"] = -10.0
    cfg["logq_clip_max"] = 0.0
    cfg["user_tower_layer"] = {
        "dims": [16, 8],
        "acts": ["relu", ""],
        "norms": ["ln", ""],
        "dropouts": [0.1, 0.0],
        "regs": [],
    }
    cfg["item_tower_layer"] = {
        "dims": [16, 8],
        "acts": ["relu", ""],
        "norms": ["bn", "l2"],
        "dropouts": [0.0, 0.0],
        "regs": [],
    }
    cfg["tasks"] = {
        "completion": {
            "user_projection": {"dims": [8], "acts": [""], "norms": ["l2"]},
            "label": "completion",
            "loss_type": "softmax_multiclass",
            "predict_fn": "sigmoid",
            "logits_tao": 0.2,
            "logq_scale": 0.8,
            "task_weight": 1.0,
            "metrics": {"auc": {"func": "auc"}},
        },
        "immersive_click": {
            "user_projection": {"dims": [8], "acts": [""], "norms": ["l2"]},
            "label": "immersive_click",
            "loss_type": "wlogloss_multiclass",
            "predict_fn": "sigmoid",
            "logits_tao": 0.2,
            "logq_scale": 1.0,
            "task_weight": 1.0,
            "metrics": {"auc": {"func": "auc"}},
        },
        "watch_seconds": {
            "user_projection": {"dims": [8], "acts": [""]},
            "item_projection": {"dims": [8], "acts": [""]},
            "label": "log1p(clip(seconds, 0.0, 300.0))",
            "loss_type": "mseloss",
            "predict_fn": "softplus",
            "task_weight": 0.3,
            "metrics": {
                "log_mse": {"func": "mse"},
                "mae": {
                    "func": "mae",
                    "prediction": "expm1",
                    "label": "clip(seconds, 0.0, 300.0)",
                },
            },
        },
    }
    cfg["recall_eval"] = {
        "enabled": True,
        "corpus_source": "eval_only",
        "ks": [1, 2, 3],
        "chunk_size": 3,
        "in_pool_top_k": [1, 2],
        "tasks": {
            "completion": {"filter": "completion > 0"},
            "immersive_click": {},
        },
    }
    return cfg


def recall_runtime_config():
    cfg = runtime_config()
    cfg["model"] = recall_model_config()
    cfg["max_epochs"] = 2
    cfg["batch_size"] = 4
    cfg.pop("early_stop", None)
    cfg["selection"] = {
        "mode": "min",
        "task_losses": {"completion": 1.0, "immersive_click": 1.0, "watch_seconds": 0.3},
    }
    return cfg


def test_schema_declares_spec045_fields_and_parses_cleanly():
    from pathlib import Path

    schema_path = Path(__file__).resolve().parents[1] / "models" / "cangen" / "config.schema.yml"
    schema = json.loads(schema_path.read_text())
    props = schema["properties"]
    for key in (
        "user_share_bottom",
        "item_share_bottom",
        "candidate_key",
        "candidate_item_features",
        "candidate_item_sampling",
        "sample_candidate_cnt",
        "sample_candidate_method",
        "logq_clip_min",
        "logq_clip_max",
        "recall_eval",
    ):
        assert key in props
    layer_props = schema["$defs"]["layer"]["properties"]
    assert set(layer_props["norms"]["items"]["enum"]) == {"", "bn", "ln", "bnr", "l2"}
    assert "dropouts" in layer_props
    task_props = props["tasks"]["additionalProperties"]["properties"]
    assert set(task_props["loss_type"]["enum"]) == {
        "logloss",
        "mseloss",
        "softmax_multiclass",
        "logloss_multiclass",
        "wlogloss_multiclass",
    }
    assert "logits_tao" in task_props and "logq_scale" in task_props
    assert parameters(model_config()) is not None
    assert parameters(recall_model_config()) is not None


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c["item_tower_layer"].update(norms=["bn", "l2"], dropouts=[0.0, 0.1]),
        lambda c: c["user_tower_layer"].update(dropouts=[1.0, 0.0]),
        lambda c: c["user_tower_layer"].update(dropouts=[-0.1, 0.0]),
        lambda c: c["tasks"]["completion"].update(logits_tao=0.0),
        lambda c: c["tasks"]["completion"].update(logits_tao=-0.5),
        lambda c: c["tasks"]["watch_seconds"].update(logq_scale=0.5),
        lambda c: c["candidate_item_sampling"].update(candidate_sample_ratio=0.5),
        lambda c: c["candidate_item_sampling"].update(
            candidate_batch_count=0, random_candidate_cnt=2
        ),
        lambda c: c.update(candidate_item_features=["id", "tags", "stable", "profile"]),
        lambda c: c.update(candidate_item_features=["id", "stable"]),
        lambda c: c.update(candidate_key="tags"),
        lambda c: c["recall_eval"].update(corpus_source="train_and_eval"),
        lambda c: c["recall_eval"].update(max_queries=5, query_sample_ratio=0.5),
        lambda c: c["tasks"]["completion"]["user_projection"].update(dims=[4]),
    ],
)
def test_spec045_fail_closed_validation(mutation):
    cfg = recall_model_config()
    mutation(cfg)
    with pytest.raises(ValueError):
        parameters(cfg)


def test_tower_norms_dropouts_modern_mlp_order_and_bn_update_ops():
    tf.disable_eager_execution()
    x_np = np.array([[1.0, -2.0], [2.0, 1.0], [-1.5, 0.5], [0.5, -0.5]], dtype=np.float32)
    kernel = np.array([[0.5, -0.2], [0.3, 0.4]], dtype=np.float32)
    bias = np.array([0.1, -0.1], dtype=np.float32)

    # 1. Verify Modern MLP order for LN: Linear -> LN -> ReLU
    pre = x_np @ kernel + bias
    mean = pre.mean(axis=-1, keepdims=True)
    var = pre.var(axis=-1, keepdims=True)
    expected_ln_relu = np.maximum((pre - mean) / np.sqrt(var + 1e-6), 0.0)

    with tf.Graph().as_default(), tf.Session() as sess:
        layer_cfg = {"dims": [2], "acts": ["relu"], "norms": ["ln"], "dropouts": [0.0], "regs": []}
        out = dnn_layer(layer_cfg, tf.constant(x_np), tf.estimator.ModeKeys.EVAL, "ln_test")
        sess.run(tf.global_variables_initializer())
        sess.run(
            [
                v.assign(kernel if "kernel" in v.name else bias)
                for v in tf.trainable_variables()
                if "dense" in v.name
            ]
        )
        np.testing.assert_allclose(sess.run(out), expected_ln_relu, rtol=1e-5, atol=1e-6)

    # 1b. Verify residual BN (bnr) adds pre-norm linear output to BN output before ReLU
    with tf.Graph().as_default(), tf.Session() as sess:
        bn_cfg = {"dims": [2], "acts": ["relu"], "norms": ["bn"], "dropouts": [0.0], "regs": []}
        bnr_cfg = {"dims": [2], "acts": ["relu"], "norms": ["bnr"], "dropouts": [0.0], "regs": []}
        with tf.variable_scope("bn_only", reuse=tf.AUTO_REUSE):
            out_bn = dnn_layer(bn_cfg, tf.constant(x_np), tf.estimator.ModeKeys.EVAL, "bn")
        with tf.variable_scope("bn_res", reuse=tf.AUTO_REUSE):
            out_bnr = dnn_layer(bnr_cfg, tf.constant(x_np), tf.estimator.ModeKeys.EVAL, "bnr")
        sess.run(tf.global_variables_initializer())
        sess.run(
            [
                v.assign(kernel if "kernel" in v.name else bias)
                for v in tf.trainable_variables()
                if "dense" in v.name
            ]
        )
        val_bn, val_bnr = sess.run([out_bn, out_bnr])
        # Default BN eval moving_mean=0, moving_variance=1, gamma=1, beta=0 -> bn(pre) ≈ pre / sqrt(1+1e-3)
        bn_expected = pre / np.sqrt(1.0 + 1e-3)
        np.testing.assert_allclose(val_bn, np.maximum(bn_expected, 0.0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            val_bnr, np.maximum(pre + bn_expected, 0.0), rtol=1e-5, atol=1e-6
        )

    # 2. Verify Linear + L2 matches unit norm exactly and Dropout is train-only
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(7)
        l2_cfg = {"dims": [2], "acts": [""], "norms": ["l2"], "dropouts": [0.0], "regs": []}
        drop_cfg = {"dims": [2], "acts": ["relu"], "norms": [""], "dropouts": [0.5], "regs": []}
        x_ph = tf.placeholder(tf.float32, [None, 2])
        with tf.variable_scope("l2_scope", reuse=tf.AUTO_REUSE):
            l2_out = dnn_layer(l2_cfg, x_ph, tf.estimator.ModeKeys.EVAL, "l2")
        with tf.variable_scope("drop_scope", reuse=tf.AUTO_REUSE):
            drop_train = dnn_layer(drop_cfg, x_ph, tf.estimator.ModeKeys.TRAIN, "drop")
            drop_eval = dnn_layer(drop_cfg, x_ph, tf.estimator.ModeKeys.EVAL, "drop")
        sess.run(tf.global_variables_initializer())
        l2_val, dt1, de1 = sess.run(
            [l2_out, drop_train, drop_eval],
            {x_ph: np.ones((64, 2), dtype=np.float32)},
        )
        dt2, de2 = sess.run(
            [drop_train, drop_eval],
            {x_ph: np.ones((64, 2), dtype=np.float32)},
        )
        np.testing.assert_allclose(np.linalg.norm(l2_val, axis=-1), np.ones(64), rtol=1e-6)
        np.testing.assert_array_equal(de1, de2)
        assert not np.array_equal(dt1, dt2)
        assert np.any(dt1 == 0.0) and np.all(de1 == de1[0])

    # 3. Verify BN UPDATE_OPS are executed by cangen train_op
    cfg = recall_model_config()
    params_no_vocab = parameters(cfg)
    raw = tensor_batch(
        [organize(r, {}, params_no_vocab.input_features, {}) for r in examples()],
        params_no_vocab,
        runtime_config()["dtypes"],
    )
    vocabs = {
        "drama": {"dtype": "int64", "keys": [0, 1, 2]},
        **{name: {"dtype": "int64", "keys": [0, 1]} for name in ("tag", "profile", "context")},
        LOGQ_STATE_KEY: {
            "key": "id",
            "dtype": "int64",
            "total_rows": 9,
            "keys": [0, 1, 2],
            "counts": [3, 3, 3],
        },
    }
    params = parameters(cfg, vocabs)
    adapter = make_batch_adapter(
        params, runtime_config()["dtypes"], 42, 0, tf.estimator.ModeKeys.EVAL
    )
    raw_with_cand = adapter(raw)
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(42)
        inputs = tf.nest.map_structure(tf.constant, raw_with_cand)
        with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
            out = model_fn(inputs, None, tf.estimator.ModeKeys.TRAIN, params)
        bn_means = [v for v in tf.global_variables() if "moving_mean" in v.name]
        assert bn_means
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        before = sess.run(bn_means[0])
        step_val = sess.run(out["train_op"])
        after = sess.run(bn_means[0])
        assert int(step_val) == 1
        assert not np.allclose(before, after)


@pytest.mark.parametrize(
    "loss_type", ["softmax_multiclass", "logloss_multiclass", "wlogloss_multiclass"]
)
@pytest.mark.parametrize("loss_by_weight", [False, True])
def test_sparse_bpos_multiclass_loss_exact_equivalence_to_full_bx_c(loss_type, loss_by_weight):
    tf.disable_eager_execution()
    u_np = np.array(
        [[0.4, -0.2, 0.8], [0.1, 0.9, -0.3], [-0.5, 0.3, 0.6], [0.7, 0.2, -0.4]],
        dtype=np.float32,
    )
    v_np = np.array(
        [[0.2, 0.5, -0.1], [-0.3, 0.4, 0.7], [0.6, -0.2, 0.3]],
        dtype=np.float32,
    )
    labels_np = np.array([1.0, 0.0, 2.5, 0.0], dtype=np.float32)
    indices_np = np.array([0, 1, 2, 0], dtype=np.int64)
    logq_np = np.array([-1.2, -2.5, -0.5], dtype=np.float32)
    tao = 0.25
    logq_scale = 0.8
    head = {
        "loss_type": loss_type,
        "predict_fn": "sigmoid",
        "loss_weight": "1.0",
        "loss_by_weight": loss_by_weight,
        "logits_tao": tao,
        "logq_scale": logq_scale,
    }
    params = parameters(recall_model_config())

    with tf.Graph().as_default(), tf.Session() as sess:
        u = tf.constant(u_np)
        v = tf.constant(v_np)
        labels = tf.constant(labels_np)
        idx = tf.constant(indices_np)
        logq = tf.constant(logq_np)
        row_logits = tf.reduce_sum(u * tf.gather(v, idx), axis=-1) / tao

        sparse_loss, _ = get_multiclass_loss(
            head,
            u,
            v,
            row_logits,
            labels,
            idx,
            {"item": {}},
            params,
            tf.estimator.ModeKeys.TRAIN,
            candidate_logq=logq,
        )
        g_sparse_u, g_sparse_v = tf.gradients(sparse_loss, [u, v])

        # Brute-force full B x C reference matching Finder cangen_utils.py
        full_logits = (
            tf.linalg.matmul(u, v, transpose_b=True) / tao - logq[tf.newaxis, :] * logq_scale
        )
        if loss_type == "softmax_multiclass":
            per_row = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=idx, logits=full_logits)
        elif loss_type == "logloss_multiclass":
            per_row = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.one_hot(idx, depth=3, dtype=tf.float32), logits=full_logits
                ),
                axis=-1,
            )
        else:
            pos = (
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.ones_like(full_logits), logits=full_logits
                )
                * tf.one_hot(idx, depth=3, dtype=tf.float32)
                * labels[:, tf.newaxis]
            )
            neg = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.zeros_like(full_logits), logits=full_logits
            )
            per_row = tf.reduce_mean(pos + neg, axis=-1)
        if loss_by_weight:
            ref_loss = tf.reduce_sum(labels * per_row) / (
                tf.math.count_nonzero(labels, dtype=tf.float32) + 1e-10
            )
        else:
            ref_loss = tf.reduce_mean(labels * per_row)
        g_ref_u, g_ref_v = tf.gradients(ref_loss, [u, v])

        s_l, s_gu, s_gv, r_l, r_gu, r_gv = sess.run(
            [sparse_loss, g_sparse_u, g_sparse_v, ref_loss, g_ref_u, g_ref_v]
        )
        np.testing.assert_allclose(s_l, r_l, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s_gu, r_gu, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s_gv, r_gv, rtol=1e-6, atol=1e-7)

    # All-zero positive batch returns finite 0.0 and zero gradients
    with tf.Graph().as_default(), tf.Session() as sess:
        u = tf.constant(u_np)
        v = tf.constant(v_np)
        zero_labels = tf.zeros([4], dtype=tf.float32)
        idx = tf.constant(indices_np)
        row_logits = tf.reduce_sum(u * tf.gather(v, idx), axis=-1) / tao
        zero_loss, _ = get_multiclass_loss(
            head,
            u,
            v,
            row_logits,
            zero_labels,
            idx,
            {"item": {}},
            params,
            tf.estimator.ModeKeys.TRAIN,
            candidate_logq=tf.constant(logq_np),
        )
        gz_u, gz_v = tf.gradients(zero_loss, [u, v])
        zl, gu, gv = sess.run([zero_loss, gz_u, gz_v])
        assert zl == 0.0
        np.testing.assert_array_equal(gu, np.zeros_like(u_np))
        np.testing.assert_array_equal(gv, np.zeros_like(v_np))


def test_candidate_queue_fifo_source_subsampling_and_epoch_reset():
    cfg = recall_model_config()
    cfg["candidate_item_sampling"] = {"candidate_batch_count": 5, "random_candidate_cnt": 3}
    params = parameters(cfg)
    dtypes = runtime_config()["dtypes"]

    def make_batch(ids, tag_width):
        n = len(ids)
        return {
            "item": {
                "id": np.asarray(ids, dtype=np.int64),
                "stable": np.arange(n, dtype=np.float32),
            },
            "tags": {
                "tags": np.ones((n, tag_width), dtype=np.int64),
                "length": np.full(n, tag_width, dtype=np.int64),
            },
        }

    a1 = make_batch_adapter(params, dtypes, seed=11, epoch=0, mode=tf.estimator.ModeKeys.TRAIN)
    a2 = make_batch_adapter(params, dtypes, seed=11, epoch=0, mode=tf.estimator.ModeKeys.TRAIN)
    seq_key = candidate_seq_group_name("tags")

    # Step 0: empty queue cold start
    s0 = a1(make_batch([10, 11, 12], tag_width=1))
    assert s0[CANDIDATE_ITEM_GROUP]["id"].shape == (0,)
    assert s0[seq_key]["tags"].shape == (0, 0)

    # Step 1: 3 items buffered (all drawn since random_candidate_cnt=3)
    s1 = a1(make_batch([20, 21, 22], tag_width=3))
    np.testing.assert_array_equal(s1[CANDIDATE_ITEM_GROUP]["id"], [10, 11, 12])

    # Step 2: FIFO trimmed to 5 ([11, 12, 20, 21, 22]), subsampled to 3 deterministically
    s2 = a1(make_batch([30, 31], tag_width=2))
    assert len(s2[CANDIDATE_ITEM_GROUP]["id"]) == 3
    assert set(s2[CANDIDATE_ITEM_GROUP]["id"].tolist()).issubset({11, 12, 20, 21, 22})
    assert s2[seq_key]["tags"].shape[1] == 3

    # Identical fresh epoch adapter reproduces exact same draws
    a2(make_batch([10, 11, 12], tag_width=1))
    a2(make_batch([20, 21, 22], tag_width=3))
    s2_repeat = a2(make_batch([30, 31], tag_width=2))
    np.testing.assert_array_equal(
        s2[CANDIDATE_ITEM_GROUP]["id"], s2_repeat[CANDIDATE_ITEM_GROUP]["id"]
    )

    # Ratio subsampling mode
    cfg_ratio = recall_model_config()
    cfg_ratio["candidate_item_sampling"] = {
        "candidate_batch_count": 6,
        "candidate_sample_ratio": 0.5,
    }
    ar = make_batch_adapter(
        parameters(cfg_ratio), dtypes, seed=11, epoch=0, mode=tf.estimator.ModeKeys.TRAIN
    )
    ar(make_batch([1, 2, 3, 4], tag_width=1))
    sr = ar(make_batch([5, 6], tag_width=2))
    assert len(sr[CANDIDATE_ITEM_GROUP]["id"]) == 2


def test_process_candidate_item_and_secondary_subsampling():
    tf.disable_eager_execution()
    params = parameters(recall_model_config())
    seq_key = candidate_seq_group_name("tags")
    with tf.Graph().as_default(), tf.Session() as sess:
        features = {
            "item": {
                "id": tf.constant([2, 3, 2], dtype=tf.int64),
                "stable": tf.constant([20.0, 30.0, 99.0], dtype=tf.float32),
            },
            "tags": {
                "tags": tf.constant([[1, 2], [3, 0], [4, 5]], dtype=tf.int64),
                "length": tf.constant([2, 1, 2], dtype=tf.int64),
            },
            CANDIDATE_ITEM_GROUP: {
                "id": tf.constant([1, 2], dtype=tf.int64),
                "stable": tf.constant([10.0, 200.0], dtype=tf.float32),
            },
            seq_key: {
                "tags": tf.constant([[9], [8]], dtype=tf.int64),
                "length": tf.constant([1, 1], dtype=tf.int64),
            },
        }
        cand, batch_idx, keys = process_candidate_item(features, params)
        rand_idx = sample_candidate_indices(batch_idx, tf.shape(keys)[0], 2, method="random")
        rot_idx = sample_candidate_indices(batch_idx, tf.shape(keys)[0], 2, method="rotate")
        k_val, idx_val, st_val, tags_val, r_val, rot_val = sess.run(
            [keys, batch_idx, cand["item"]["stable"], cand["tags"]["tags"], rand_idx, rot_idx]
        )
        # First appearance order across [queued: 1, 2] + [batch: 2, 3, 2] -> unique [1, 2, 3]
        np.testing.assert_array_equal(k_val, [1, 2, 3])
        np.testing.assert_array_equal(idx_val, [1, 2, 1])
        np.testing.assert_array_equal(st_val, [10.0, 200.0, 30.0])
        np.testing.assert_array_equal(tags_val, [[9, 0], [8, 0], [3, 0]])
        # Column 0 is always positive label index
        np.testing.assert_array_equal(r_val[:, 0], idx_val)
        np.testing.assert_array_equal(rot_val, [[1, 2], [2, 0], [1, 2]])


def test_offline_static_logq_lookup_oov_and_train_only():
    tf.disable_eager_execution()
    cfg = recall_model_config()
    vocabs = {
        "drama": {"dtype": "int64", "keys": [0, 1, 2]},
        **{name: {"dtype": "int64", "keys": [0, 1]} for name in ("tag", "profile", "context")},
        LOGQ_STATE_KEY: {
            "key": "id",
            "dtype": "int64",
            "total_rows": 100,
            "keys": [0, 1, 2],
            "counts": [50, 10, 1],
        },
    }
    params = parameters(cfg, vocabs)
    with tf.Graph().as_default(), tf.Session() as sess:
        looked = lookup_logq(tf.constant([0, 1, 2, 99], dtype=tf.int64), params)
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        vals = sess.run(looked)
        expected = np.array([np.log(0.5), np.log(0.1), np.log(0.01), -10.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-6)


def test_shared_vs_independent_item_towers():
    tf.disable_eager_execution()
    u_np = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float32)
    v_np = np.array([[0.2, 0.8], [0.9, -0.1]], dtype=np.float32)

    for share in (True, False):
        cfg = recall_model_config()
        cfg["item_share_bottom"] = share
        cfg["tasks"].pop("watch_seconds")
        params = parameters(cfg)
        params.user_tower_inputs, params.item_tower_inputs = ["u"], ["v"]
        params.user_tower_layer = {
            "dims": [4],
            "acts": [""],
            "norms": [""],
            "dropouts": [0.0],
            "regs": [],
        }
        params.item_tower_layer = {
            "dims": [4],
            "acts": [""],
            "norms": ["l2"],
            "dropouts": [0.0],
            "regs": [],
        }
        for h in params.tasks.values():
            h["user_projection"] = {
                "dims": [4],
                "acts": [""],
                "norms": ["l2"],
                "dropouts": [0.0],
                "regs": [],
            }
            h["item_projection"] = None
        with tf.Graph().as_default(), tf.Session() as sess:
            seed_graph(123)
            out = core_model(
                params,
                tf.estimator.ModeKeys.EVAL,
                {"u": tf.constant(u_np), "v": tf.constant(v_np)},
            )
            sess.run(tf.global_variables_initializer())
            res = sess.run(out)
            item_vars = [
                var.name for var in tf.trainable_variables() if "core_item_model" in var.name
            ]
            if share:
                assert all("core_item_model/" in n for n in item_vars)
                np.testing.assert_array_equal(
                    res["completion"]["item_embeddings"],
                    res["immersive_click"]["item_embeddings"],
                )
            else:
                assert any("core_item_model_completion/" in n for n in item_vars)
                assert any("core_item_model_immersive_click/" in n for n in item_vars)
                assert not np.array_equal(
                    res["completion"]["item_embeddings"],
                    res["immersive_click"]["item_embeddings"],
                )


def test_recall_eval_hand_calculated_and_pessimistic_ties():
    # Corpus of 4 items
    corpus = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # 3 queries:
    # q0 = [1, 0], target = 0 -> scores [1.0, 0.8, 0.0, -1.0] -> rank 1
    # q1 = [1, 0], target = 1 -> scores [1.0, 0.8, 0.0, -1.0] -> rank 2
    # q2 = [0, 1], target = 0 -> scores [0.0, 0.6, 1.0, 0.0] -> tie with item 3 -> pessimistic rank 4!
    queries = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    targets = np.array([0, 1, 0], dtype=np.int64)
    ks = [1, 2, 4]
    acc = {"rows": 0, "mrr": 0.0, "hits": {k: 0.0 for k in ks}, "ndcg": {k: 0.0 for k in ks}}
    _score_chunk(queries, targets, corpus, ks, acc)
    assert acc["rows"] == 3
    np.testing.assert_allclose(acc["hits"][1] / 3, 1 / 3)
    np.testing.assert_allclose(acc["hits"][2] / 3, 2 / 3)
    np.testing.assert_allclose(acc["hits"][4] / 3, 1.0)
    np.testing.assert_allclose(acc["mrr"] / 3, (1.0 + 0.5 + 0.25) / 3)
    expected_ndcg2 = (1.0 / np.log2(2) + 1.0 / np.log2(3) + 0.0) / 3
    np.testing.assert_allclose(acc["ndcg"][2] / 3, expected_ndcg2, rtol=1e-6)

    # Constant all-zero vectors: every query gets worst rank |C| = 4 -> HitRate@1 == 0!
    zero_acc = {"rows": 0, "mrr": 0.0, "hits": {1: 0.0, 4: 0.0}, "ndcg": {1: 0.0, 4: 0.0}}
    _score_chunk(np.zeros_like(queries), targets, np.zeros_like(corpus), [1, 4], zero_acc)
    assert zero_acc["hits"][1] == 0.0
    assert zero_acc["hits"][4] == 3.0
    np.testing.assert_allclose(zero_acc["mrr"] / 3, 0.25)


def test_end_to_end_recall_train_resume_and_evaluate_checkpoint(tmp_path):
    cfg = recall_runtime_config()
    prepare_fixture(tmp_path / "prepared", cfg)
    history = run(cfg, tmp_path / "prepared", tmp_path / "training")
    assert len(history) == 2

    # Check feature-state.json contains frozen static LogQ state
    state = json.loads((tmp_path / "training" / "feature-state.json").read_text())
    assert LOGQ_STATE_KEY in state
    assert state[LOGQ_STATE_KEY]["total_rows"] == 9
    assert state[LOGQ_STATE_KEY]["keys"] == [0, 1, 2]
    assert state[LOGQ_STATE_KEY]["counts"] == [3, 3, 3]

    # Check validation recall metrics recorded each epoch (eval_only corpus has 4 unique IDs: 0,1,2,99)
    for rec in history:
        rm = rec["validation_recall_metrics"]
        assert set(rm) == {"completion", "immersive_click"}
        assert rm["completion"]["corpus_size"] == 4
        assert rm["completion"]["rows"] > 0
        for metric_name in (
            "hitrate@1",
            "hitrate@2",
            "hitrate@3",
            "ndcg@1",
            "mrr",
            "in_pool_hitrate@1",
        ):
            val = rm["completion"][metric_name]["value"]
            assert val is not None and 0.0 <= val <= 1.0

    # Epoch-boundary resume produces bit-identical epoch-0002 weights and recall metrics
    resumed = run(
        cfg, tmp_path / "prepared", tmp_path / "resumed", tmp_path / "training" / "epoch-0001"
    )
    assert resumed[0]["validation_metrics"] == history[1]["validation_metrics"]
    assert resumed[0]["validation_recall_metrics"] == history[1]["validation_recall_metrics"]
    reader_orig = tf.train.load_checkpoint(str(tmp_path / "training" / "epoch-0002" / "model"))
    reader_res = tf.train.load_checkpoint(str(tmp_path / "resumed" / "epoch-0002" / "model"))
    for name in reader_orig.get_variable_to_shape_map():
        np.testing.assert_array_equal(reader_orig.get_tensor(name), reader_res.get_tensor(name))

    # evaluate_checkpoint on test split outputs recall_metrics in metrics.json
    selected = json.loads((tmp_path / "training" / "selection.json").read_text())
    tested = evaluate_checkpoint(
        cfg, tmp_path / "prepared", selected["checkpoint"], tmp_path / "test"
    )
    assert "recall_metrics" in tested
    assert tested["recall_metrics"]["completion"]["corpus_size"] == 4
    assert tested["recall_metrics"]["completion"]["mrr"]["value"] is not None

    # Empty positive filter yields null / reason="empty" cleanly
    empty_cfg = copy.deepcopy(cfg)
    empty_cfg["model"]["recall_eval"]["tasks"]["completion"] = {"filter": "completion > 999"}
    empty_cfg["max_epochs"] = 1
    empty_hist = run(empty_cfg, tmp_path / "prepared", tmp_path / "empty_pos")
    comp_rm = empty_hist[0]["validation_recall_metrics"]["completion"]
    assert comp_rm["rows"] == 0
    assert comp_rm["hitrate@1"]["value"] is None
    assert comp_rm["hitrate@1"]["reason"] == "empty"

    # Secondary in-graph subsampling + max_queries deterministic sampling smoke
    sub_cfg = copy.deepcopy(cfg)
    sub_cfg["model"]["sample_candidate_cnt"] = 2
    sub_cfg["model"]["sample_candidate_method"] = "rotate"
    sub_cfg["model"]["recall_eval"]["max_queries"] = 2
    sub_cfg["max_epochs"] = 1
    sub_a = run(sub_cfg, tmp_path / "prepared", tmp_path / "sub_a")
    sub_b = run(sub_cfg, tmp_path / "prepared", tmp_path / "sub_b")
    assert sub_a[0]["validation_recall_metrics"] == sub_b[0]["validation_recall_metrics"]
    assert sub_a[0]["validation_recall_metrics"]["completion"]["rows"] == 2


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c["item_tower_layer"].update(norms=[]),
        lambda c: c["item_tower_layer"].update(norms=None),
        lambda c: c["user_tower_layer"].update(dropouts=[]),
        lambda c: c["user_tower_layer"].update(dropouts=None),
        lambda c: c["tasks"]["completion"].update(item_projection=None),
        lambda c: c.update(candidate_item_sampling=None),
        lambda c: c.update(logq_clip_min=True),
        lambda c: c.update(logq_clip_max="0.0"),
        lambda c: c.update(logq_clip_min=None),
        lambda c: c.update(candidate_key=None),
        lambda c: c.update(candidate_key=""),
        lambda c: c.update(candidate_item_features=["id", 123]),
        lambda c: c.update(recall_eval=[]),
        lambda c: c["recall_eval"]["tasks"]["completion"].update(filter="completion >"),
        lambda c: c["feature_transformations"].append({"expr": "id = id + 1"}),
    ],
)
def test_review_fail_closed_schema_and_candidate_key_overwrite(mutation):
    cfg = recall_model_config()
    mutation(cfg)
    with pytest.raises(ValueError):
        parameters(cfg)


def test_parameters_validates_dtypes_for_candidate_key_and_features():
    cfg = recall_model_config()
    good_dtypes = runtime_config()["dtypes"]
    assert parameters(cfg, dtypes=good_dtypes) is not None

    str_dtypes = {**good_dtypes, "id": "string"}
    assert parameters(cfg, dtypes=str_dtypes) is not None

    int32_dtypes = {**good_dtypes, "id": "int32"}
    assert parameters(cfg, dtypes=int32_dtypes) is not None

    missing_field = {k: v for k, v in good_dtypes.items() if k != "stable"}
    with pytest.raises(ValueError, match="missing from dtypes"):
        parameters(cfg, dtypes=missing_field)

    float_key = {**good_dtypes, "id": "float32"}
    with pytest.raises(ValueError, match="candidate_key must have scalar int32/int64/str dtype"):
        parameters(cfg, dtypes=float_key)

    sparse_key = {**good_dtypes, "id": {"dtype": "int64", "shape": [None]}}
    with pytest.raises(ValueError, match="candidate_key must have scalar int32/int64/str dtype"):
        parameters(cfg, dtypes=sparse_key)


def test_item_transformations_ignore_unused_and_user_history_transforms(tmp_path):
    cfg = recall_runtime_config()
    cfg["model"]["feature_roles"]["extra_unused_item"] = "item"
    cfg["dtypes"]["extra_unused_item"] = "float32"
    cfg["model"]["feature_transformations"].extend(
        [
            {"expr": "unused_derived = extra_unused_item * 2.0", "apply_to": ["item"]},
            {"expr": "hist_const = 1.0", "apply_to": ["skip"]},
            {"expr": "step_a = stable * 2.0", "apply_to": ["item"]},
            {"expr": "step_b = step_a + 1.0", "apply_to": ["item"]},
        ]
    )
    cfg["model"]["input_features"]["stable"]["features"] = ["step_b"]
    params = parameters(cfg["model"], dtypes=cfg["dtypes"])
    exprs = [t["expr"] for t in params.item_transformations]
    assert exprs == ["step_a = stable * 2.0", "step_b = step_a + 1.0"]

    for split in ("train", "validation", "test"):
        data = [{**row, "extra_unused_item": 3.0} for row in examples()]
        if split != "train":
            data[-1]["id"] = 99
        prepare(
            [data],
            tmp_path / "prepared" / split,
            {},
            params,
            {},
            "True",
            cfg["prepared_identity"],
            1000000,
        )
    cfg["max_epochs"] = 1
    history = run(cfg, tmp_path / "prepared", tmp_path / "run_out")
    assert len(history) == 1
    assert history[0]["validation_recall_metrics"]["completion"]["rows"] > 0


def test_sample_candidate_random_no_self_collision_and_full_fallback():
    tf.disable_eager_execution()
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(7)
        labels_idx = tf.constant([0, 1, 2, 3, 4], dtype=tf.int64)
        # C = 5, K = 4 -> columns 1..3 must never equal column 0
        sampled = sample_candidate_indices(labels_idx, 5, 4, method="random")
        # C = 1, K = 4 -> edge case returns only column 0
        single = sample_candidate_indices(
            tf.constant([0, 0], dtype=tf.int64), 1, 4, method="random"
        )
        out_sampled, out_single = sess.run([sampled, single])
        assert out_sampled.shape == (5, 4)
        np.testing.assert_array_equal(out_sampled[:, 0], [0, 1, 2, 3, 4])
        assert np.all(out_sampled[:, 1:] != out_sampled[:, :1])
        assert out_single.shape == (2, 1)
        np.testing.assert_array_equal(out_single[:, 0], [0, 0])

    # Verify C <= K falls back to exact full-pool matmul loss and K*2 > C vs K*2 <= C both run.
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(11)
        u = tf.constant([[1.0, 0.2], [-0.3, 0.8], [0.5, -0.5]], dtype=tf.float32)
        v = tf.constant([[0.4, 0.6], [-0.2, 0.9], [0.7, -0.1]], dtype=tf.float32)
        lbl = tf.constant([1.0, 0.0, 1.0], dtype=tf.float32)
        idx = tf.constant([0, 1, 2], dtype=tf.int64)
        row_logits = tf.reduce_sum(u * v, axis=-1)
        head = {
            "loss_type": "softmax_multiclass",
            "predict_fn": "",
            "loss_weight": "1.0",
            "loss_by_weight": False,
            "logits_tao": 0.5,
            "logq_scale": 0.0,
        }
        p_full = parameters(recall_model_config())
        p_full.sample_candidate_cnt = 0
        p_ge = parameters(recall_model_config())
        p_ge.sample_candidate_cnt = 3  # C == 3 <= K == 3 -> exact fallback
        p_ge.sample_candidate_method = "random"
        p_close = parameters(recall_model_config())
        p_close.sample_candidate_cnt = 2  # K*2 = 4 > C = 3 -> matmul_then_gather
        p_close.sample_candidate_method = "rotate"

        l_full, _ = get_multiclass_loss(
            head, u, v, row_logits, lbl, idx, {"item": {}}, p_full, tf.estimator.ModeKeys.TRAIN
        )
        l_ge, _ = get_multiclass_loss(
            head, u, v, row_logits, lbl, idx, {"item": {}}, p_ge, tf.estimator.ModeKeys.TRAIN
        )
        l_close, _ = get_multiclass_loss(
            head, u, v, row_logits, lbl, idx, {"item": {}}, p_close, tf.estimator.ModeKeys.TRAIN
        )
        val_full, val_ge, val_close = sess.run([l_full, l_ge, l_close])
        np.testing.assert_allclose(val_ge, val_full, rtol=1e-6, atol=1e-6)
        assert np.isfinite(val_close) and val_close > 0.0


def test_user_share_bottom_false_creates_per_task_user_towers():
    tf.disable_eager_execution()
    u_np = np.array([[0.2, 0.4, -0.3, 0.1], [-0.5, 0.6, 0.2, -0.1]], dtype=np.float32)
    v_np = np.array([[0.3, -0.2, 0.5, 0.4], [0.1, 0.7, -0.4, 0.2]], dtype=np.float32)
    cfg = recall_model_config()
    cfg["user_share_bottom"] = False
    cfg["tasks"] = {k: cfg["tasks"][k] for k in ("completion", "immersive_click")}
    params = parameters(cfg)
    params.user_tower_inputs, params.item_tower_inputs = ["u"], ["v"]
    params.user_tower_layer = {
        "dims": [4],
        "acts": [""],
        "norms": [""],
        "dropouts": [0.0],
        "regs": [],
    }
    params.item_tower_layer = {
        "dims": [4],
        "acts": [""],
        "norms": ["l2"],
        "dropouts": [0.0],
        "regs": [],
    }
    for h in params.tasks.values():
        h["user_projection"] = {
            "dims": [4],
            "acts": [""],
            "norms": ["l2"],
            "dropouts": [0.0],
            "regs": [],
        }
        h["item_projection"] = None
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(99)
        out = core_model(
            params,
            tf.estimator.ModeKeys.EVAL,
            {"u": tf.constant(u_np), "v": tf.constant(v_np)},
        )
        sess.run(tf.global_variables_initializer())
        res = sess.run(out)
        user_vars = [v.name for v in tf.trainable_variables() if "core_user_model" in v.name]
        assert any("core_user_model_completion/" in n for n in user_vars)
        assert any("core_user_model_immersive_click/" in n for n in user_vars)
        assert not np.array_equal(
            res["completion"]["user_embeddings"],
            res["immersive_click"]["user_embeddings"],
        )


def test_recall_eval_scalar_true_filter_and_non_bool_fail_closed(tmp_path):
    tf.disable_eager_execution()
    cfg = recall_runtime_config()
    cfg["max_epochs"] = 1
    cfg["model"]["recall_eval"]["tasks"]["completion"] = {"filter": "True"}
    prepare_fixture(tmp_path / "prepared", cfg)
    history = run(cfg, tmp_path / "prepared", tmp_path / "scalar_true")
    # All 9 validation rows must be selected by scalar True filter
    assert history[0]["validation_recall_metrics"]["completion"]["rows"] == 9

    bad_cfg = recall_model_config()
    bad_cfg["recall_eval"]["tasks"]["completion"] = {"filter": "completion"}
    params = parameters(bad_cfg)
    data = [organize(row, {}, params.input_features, {}) for row in examples()]
    raw = tensor_batch(data, params, runtime_config()["dtypes"])
    vocabs = {
        "drama": {"dtype": "int64", "keys": [0, 1, 2]},
        **{name: {"dtype": "int64", "keys": [0, 1]} for name in ("tag", "profile", "context")},
    }
    params = parameters(bad_cfg, vocabs)
    with tf.Graph().as_default():
        inputs = tf.nest.map_structure(tf.constant, raw)
        with pytest.raises(ValueError, match="must evaluate to a boolean"):
            model_fn(inputs, None, tf.estimator.ModeKeys.EVAL, params)


def test_string_candidate_key_and_sparse_candidate_feature_end_to_end(tmp_path):
    cfg = recall_runtime_config()
    cfg["max_epochs"] = 2
    cfg["dtypes"]["id"] = "str"
    cfg["dtypes"]["sp_scores"] = {"dtype": "float32", "shape": [None]}
    cfg["model"]["feature_roles"]["sp_scores"] = "item"
    cfg["model"]["candidate_item_features"].append("sp_scores")
    cfg["model"]["feature_transformations"].append(
        {"expr": "sp_sum = reduce_sum(to_dense(sp_scores, 3), 1)", "apply_to": ["item"]}
    )
    cfg["model"]["input_features"]["stable"]["features"] = ["stable", "sp_sum"]
    cfg["model"]["input_features"]["skip"]["from"] = "skip"
    # Keep user history drama table separate from string item id table
    cfg["model"]["embed_name"]["id"] = "drama_str"
    params = parameters(cfg["model"], dtypes=cfg["dtypes"])

    for split in ("train", "validation", "test"):
        data = []
        for i, row in enumerate(examples()):
            rec = dict(row)
            rec["id"] = f"item_{rec['id']}"
            rec["sp_scores"] = [float(j + 1) for j in range(i % 3)]
            data.append(rec)
        if split != "train":
            data[-1]["id"] = "item_oov"
        prepare(
            [data],
            tmp_path / "prepared" / split,
            {},
            params,
            {},
            "True",
            cfg["prepared_identity"],
            1000000,
        )

    history = run(cfg, tmp_path / "prepared", tmp_path / "str_sparse")
    state = json.loads((tmp_path / "str_sparse" / "feature-state.json").read_text())
    assert state[LOGQ_STATE_KEY]["dtype"] == "string"
    assert state[LOGQ_STATE_KEY]["keys"] == ["item_0", "item_1", "item_2"]
    assert state[LOGQ_STATE_KEY]["counts"] == [3, 3, 3]
    assert history[-1]["validation_recall_metrics"]["completion"]["corpus_size"] == 4
    assert history[-1]["validation_recall_metrics"]["completion"]["mrr"]["value"] is not None
    selected = json.loads((tmp_path / "str_sparse" / "selection.json").read_text())
    tested = evaluate_checkpoint(
        cfg, tmp_path / "prepared", selected["checkpoint"], tmp_path / "str_sparse_test"
    )
    assert tested["recall_metrics"]["completion"]["corpus_size"] == 4


def test_input_pipeline_columns_prefetch_and_query_sample_ratio_and_timing(tmp_path):
    cfg = recall_runtime_config()
    cfg["max_epochs"] = 1
    cfg["input"] = {"batch_encoding": "columns", "prefetch_batches": 2}
    cfg["model"]["recall_eval"]["query_sample_ratio"] = 0.5
    prepare_fixture(tmp_path / "prepared", cfg)

    timing_root = tmp_path / "timing_root"
    with timing.session({"profiling": {"enabled": True}}, timing_root, "train"):
        hist_a = run(cfg, tmp_path / "prepared", tmp_path / "run_pipe")
    hist_b = run(cfg, tmp_path / "prepared", tmp_path / "run_pipe_b")
    assert hist_a[0]["validation_recall_metrics"] == hist_b[0]["validation_recall_metrics"]
    rm = hist_a[0]["validation_recall_metrics"]["completion"]
    # in_pool_hitrate@1 must count ALL positive rows (4), independent of query_sample_ratio
    assert rm["in_pool_hitrate@1"]["rows"] == 4
    assert rm["rows"] <= 4
    # Timing summary should record cangen-specific stage breakdowns
    summaries = list((timing_root / "timing").glob("*-summary.json"))
    assert summaries
    stages = json.loads(summaries[0].read_text())["stages"]
    for expected_suffix in (
        "vocabulary/logq_collect",
        "vocabulary/logq_finalize",
        "train_epoch/candidate_queue",
        "train_epoch/candidate_queue/sample",
        "train_epoch/candidate_queue/update",
        "validation_epoch/recall_eval/corpus_pass",
        "validation_epoch/recall_eval/corpus_pass/dedup_slice",
        "validation_epoch/recall_eval/corpus_pass/encode/compute",
        "validation_epoch/recall_eval/query_pass",
        "validation_epoch/recall_eval/query_pass/compute",
        "validation_epoch/recall_eval/query_pass/in_pool_score",
        "validation_epoch/recall_eval/query_pass/reservoir_sample",
        "validation_epoch/recall_eval/query_pass/full_corpus_score",
    ):
        assert any(k.endswith(expected_suffix) for k in stages), (
            f"Missing timing stage {expected_suffix} in {sorted(stages)}"
        )
    # Permanent stage_seconds also breaks out candidate_queue and recall_eval
    stage_sec = hist_a[0]["stage_seconds"]
    assert stage_sec["candidate_queue"] >= 0.0
    assert stage_sec["recall_eval"] >= 0.0
    # Profiling on vs off must preserve logical training/eval/recall metrics bit-for-bit
    logical_a = {k: v for k, v in hist_a[0].items() if k != "stage_seconds"}
    logical_b = {k: v for k, v in hist_b[0].items() if k != "stage_seconds"}
    assert logical_a == logical_b


def test_recall_eval_non_finite_fails_closed():
    corpus = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[np.nan, 0.0]], dtype=np.float32)
    targets = np.array([0], dtype=np.int64)
    acc = {"rows": 0, "mrr": 0.0, "hits": {1: 0.0}, "ndcg": {1: 0.0}}
    with pytest.raises(ValueError, match="Non-finite"):
        _score_chunk(queries, targets, corpus, [1], acc)


def test_spec029_pointwise_omits_logq_and_recall_metrics(tmp_path):
    cfg = runtime_config()
    cfg["max_epochs"] = 1
    cfg.pop("early_stop", None)
    prepare_fixture(tmp_path / "prepared", cfg)
    history = run(cfg, tmp_path / "prepared", tmp_path / "pointwise")
    state = json.loads((tmp_path / "pointwise" / "feature-state.json").read_text())
    assert LOGQ_STATE_KEY not in state
    assert "validation_recall_metrics" not in history[0]
    selected = json.loads((tmp_path / "pointwise" / "selection.json").read_text())
    tested = evaluate_checkpoint(
        cfg, tmp_path / "prepared", selected["checkpoint"], tmp_path / "pointwise_test"
    )
    assert "recall_metrics" not in tested


def test_tower_bottom_relu_allowed_with_projections_and_rejected_without_item_projection():
    tf.disable_eager_execution()
    cfg = recall_model_config()
    cfg["user_share_bottom"] = True
    cfg["item_share_bottom"] = True
    cfg["user_tower_layer"] = {
        "dims": [16, 8],
        "acts": ["relu", "relu"],
        "norms": ["ln", "ln"],
        "dropouts": [0.1, 0.1],
        "regs": [],
    }
    cfg["item_tower_layer"] = {
        "dims": [16],
        "acts": ["relu"],
        "norms": ["bn"],
        "dropouts": [0.0],
        "regs": [],
    }
    for head in cfg["tasks"].values():
        head["user_projection"] = {"dims": [8], "acts": [""], "norms": ["l2"]}
        head["item_projection"] = {"dims": [8], "acts": [""], "norms": ["l2"]}

    params = parameters(cfg)
    assert params.user_tower_layer["acts"] == ["relu", "relu"]
    assert params.item_tower_layer["acts"] == ["relu"]

    # Forward check: shared bottoms with per-task linear+L2 outputs are distinct & unit-norm
    params.user_tower_inputs = ["u"]
    params.item_tower_inputs = ["v"]
    rng = np.random.RandomState(7)
    u_np = rng.randn(4, 6).astype(np.float32)
    v_np = rng.randn(4, 5).astype(np.float32)
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(11)
        out = core_model(
            params,
            tf.estimator.ModeKeys.EVAL,
            {"u": tf.constant(u_np), "v": tf.constant(v_np)},
        )
        sess.run(tf.global_variables_initializer())
        res = sess.run(out)
        user_bottoms = [v.name for v in tf.trainable_variables() if "core_user_model" in v.name]
        item_bottoms = [v.name for v in tf.trainable_variables() if "core_item_model" in v.name]
        assert user_bottoms and all(n.startswith("core_user_model/") for n in user_bottoms)
        assert item_bottoms and all(n.startswith("core_item_model/") for n in item_bottoms)
        for task in params.tasks:
            np.testing.assert_allclose(
                np.linalg.norm(res[task]["user_embeddings"], axis=-1), 1.0, atol=1e-5
            )
            np.testing.assert_allclose(
                np.linalg.norm(res[task]["item_embeddings"], axis=-1), 1.0, atol=1e-5
            )
        assert not np.array_equal(
            res["completion"]["user_embeddings"], res["immersive_click"]["user_embeddings"]
        )
        assert not np.array_equal(
            res["completion"]["item_embeddings"], res["immersive_click"]["item_embeddings"]
        )

    # Omitting item_projection on any task while item_tower_layer ends in relu must fail closed
    bad_omit = copy.deepcopy(cfg)
    bad_omit["tasks"]["immersive_click"].pop("item_projection")
    bad_omit["tasks"]["immersive_click"]["user_projection"]["dims"] = [16]
    with pytest.raises(ValueError, match="item_tower_layer requires a linear output"):
        parameters(bad_omit)

    # Projections themselves must still be single linear layers
    bad_proj_act = copy.deepcopy(cfg)
    bad_proj_act["tasks"]["completion"]["user_projection"]["acts"] = ["relu"]
    with pytest.raises(ValueError, match="one linear task projection"):
        parameters(bad_proj_act)

    bad_proj_depth = copy.deepcopy(cfg)
    bad_proj_depth["tasks"]["completion"]["item_projection"] = {
        "dims": [16, 8],
        "acts": ["relu", ""],
    }
    with pytest.raises(ValueError, match="one linear task projection"):
        parameters(bad_proj_depth)


def test_run_cli_profile_and_print_timing_for_cangen(tmp_path, monkeypatch, capsys):
    import sys

    import yaml

    from recommend_tf.train.run import main as run_main

    cfg = recall_runtime_config()
    cfg["max_epochs"] = 1
    cfg["model"]["recall_eval"]["max_queries"] = 4
    prepare_fixture(tmp_path / "prepared", cfg)
    cfg_path = tmp_path / "cangen.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out_dir = tmp_path / "cli_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_cangen",
            "--config",
            str(cfg_path),
            "--prepared",
            str(tmp_path / "prepared"),
            "--output",
            str(out_dir),
            "--profile",
            "--print-timing",
        ],
    )
    run_main(expected_model_type="cangen")
    captured = capsys.readouterr().out
    assert "DOKU_TIMING " in captured
    assert '"event": "epoch_summary"' in captured
    timing_dir = tmp_path / "cli_out.timing" / "timing"
    summaries = list(timing_dir.glob("train-*-summary.json"))
    assert len(summaries) == 1
    stages = json.loads(summaries[0].read_text())["stages"]
    assert "training/train_epoch/candidate_queue/sample" in stages
    assert "training/validation_epoch/recall_eval/query_pass/full_corpus_score" in stages
    assert "training/validation_epoch/recall_eval/query_pass/reservoir_sample" in stages
    assert not (out_dir / "timing").exists()


def test_daily_train_model_supports_cangen_and_tensorboard_recall_scalars(tmp_path):
    from recommend_tf.train.comm.datasvr.published_dataset import PublishedDataset
    from recommend_tf.train.comm.epoch_metrics import save_epoch
    from recommend_tf.train.daily_train_model import execute as daily_execute

    # Verify save_epoch writes validation_recall scalars without error
    ep_out = tmp_path / "ep_out"
    ep_out.mkdir()
    save_epoch(
        ep_out,
        {
            "epoch": 1,
            "train_loss": {"completion": 0.5},
            "validation_loss": {"completion": 0.4},
            "validation_metrics": {"completion": {"auc": {"value": 0.7, "rows": 10}}},
            "validation_recall_metrics": {
                "completion": {
                    "corpus_size": 5,
                    "rows": 4,
                    "hitrate@10": {"value": 0.5, "reason": None, "rows": 4},
                    "mrr": {"value": 0.4, "reason": None, "rows": 4},
                }
            },
            "stage_seconds": {
                "graph_restore": 0.1,
                "train_with_input": 0.2,
                "validation_with_input": 0.1,
                "candidate_queue": 0.01,
                "recall_eval": 0.05,
            },
        },
    )
    assert list((ep_out / "tensorboard").glob("events.out.tfevents.*"))

    # Verify daily_train_model resolves cangen model_parameters instead of hardcoding rerank
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from recommend_tf.train.comm.datasvr.daily_contracts import digest

    ds_dir = tmp_path / "ds"
    (ds_dir / "contracts").mkdir(parents=True)
    parts = []
    for day, ts_base in (
        ("2026-12-15", "2026-12-15T12:00:00Z"),
        ("2026-12-16", "2026-12-16T12:00:00Z"),
    ):
        rows_data = []
        for row in examples():
            rec = dict(row)
            rec["impression_time"] = ts_base
            rows_data.append(rec)
        p_path = ds_dir / f"part-{day}.parquet"
        pq.write_table(pa.Table.from_pylist(rows_data), p_path)
        sha = hashlib.sha256(p_path.read_bytes()).hexdigest()
        parts.append(
            {
                "event_time_from": f"{day}T00:00:00Z",
                "event_time_to": f"{day}T23:59:59Z",
                "rows": len(rows_data),
                "sha256": sha,
                "uri": p_path.as_uri(),
            }
        )
    cfg = recall_runtime_config()
    cfg.pop("prepared_identity", None)
    cfg["model_name"] = "cangen_daily_smoke"
    cfg["max_epochs"] = 1
    cfg["histories"] = {}
    cfg["item_filter"] = "True"
    cfg["online_config"] = {"training_date": 1, "validation_date": 1}
    feat_contract = {
        "feature_spec_version": "v1",
        "features": [{"name": k, "dtype": "int64"} for k in cfg["dtypes"]],
    }
    label_contract = {
        "label_definition_versions": ["v1"],
        "labels": ["completion", "immersive_click", "watch_seconds"],
    }
    f_bytes = json.dumps(feat_contract, sort_keys=True).encode()
    l_bytes = json.dumps(label_contract, sort_keys=True).encode()
    (ds_dir / "contracts/features.json").write_bytes(f_bytes)
    (ds_dir / "contracts/labels.json").write_bytes(l_bytes)
    manifest = {
        "manifest_version": "doku-train-dataset-manifest/v1",
        "dataset_id": "cangen-daily-smoke",
        "dataset_version": "v1",
        "feature_schema_version": "v1",
        "label_definition_version": "v1",
        "label_config_version": "v1",
        "projection_sha256": digest(feat_contract),
        "as_of_ms": 1765929600000,
        "row_count": sum(p["rows"] for p in parts),
        "partitions": parts,
        "contract_sha256": {
            "features": hashlib.sha256(f_bytes).hexdigest(),
            "labels": hashlib.sha256(l_bytes).hexdigest(),
        },
    }
    manifest["content_sha256"] = digest(
        {k: v for k, v in manifest.items() if k != "content_sha256"}
    )
    m_path = ds_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, sort_keys=True))
    cfg["dataset_config"] = {
        "batch_size": cfg["batch_size"],
        "dataset": {"manifest_uri": m_path.as_uri()},
        "execution": {
            "arrow_threads": 1,
            "cache_dir": str(tmp_path / "cache"),
            "cache_limit_bytes": 100_000_000,
            "inter_op_threads": 1,
            "intra_op_threads": 1,
            "memory_limit_bytes": 1_000_000_000,
            "prefetch_batches": 1,
            "reader_workers": 0,
            "s3_transfer_threads": 1,
            "strategy": "single_process_cpu",
        },
        "features": list(cfg["dtypes"]),
        "feature_default_values": {},
        "split": {"timezone": "UTC"},
    }
    frozen_dir = tmp_path / "frozen_input"
    PublishedDataset(cfg["dataset_config"]).freeze(frozen_dir)
    status = daily_execute(
        cfg, tmp_path / "daily_run", cutoff="2026-12-16", frozen_input=frozen_dir
    )
    assert status["status"] == "completed"
    assert status["monitoring"] == "ready"
    ep_metrics = json.loads((tmp_path / "daily_run/training/metrics.json").read_text())
    assert "validation_recall_metrics" in ep_metrics["epochs"][0]
    assert ep_metrics["epochs"][0]["stage_seconds"]["recall_eval"] >= 0.0
