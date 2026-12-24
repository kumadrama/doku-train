import copy
import json

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.datasvr.prepared import organize, tensor_batch
from recommend_tf.train.comm.eval.metrics import Metrics
from recommend_tf.train.comm.training_pipeline import evaluate_checkpoint, run, seed_graph
from recommend_tf.train.models.cangen.cangen_model import calc_logits, core_model, model_fn
from recommend_tf.train.models.cangen.cangen_utils import get_loss
from recommend_tf.train.models.cangen.model_params import parameters
from recommend_tf.train.tests.cangen_fixture import (
    examples,
    model_config,
    prepare_fixture,
    runtime_config,
)


def graph_inputs(model=None, data=None):
    cfg = runtime_config()
    model = model or cfg["model"]
    params = parameters(model)
    data = [organize(row, {}, params.input_features, {}) for row in (data or examples())]
    raw = tensor_batch(data, params, cfg["dtypes"])
    inputs = tf.nest.map_structure(tf.constant, raw)
    vocabs = {
        "drama": {"dtype": "int64", "keys": [0, 1, 2]},
        **{name: {"dtype": "int64", "keys": [0, 1]} for name in ("tag", "profile", "context")},
    }
    return inputs, parameters(model, vocabs)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c.update(sample_candidate_cnt=1),
        lambda c: c["input_features"]["skip"].update(history_pooling="attention"),
        lambda c: c["tasks"]["completion"].update(logits_tao=0.0),
        lambda c: c["tasks"]["completion"]["item_projection"].update(dims=[8]),
        lambda c: c["item_tower_layer"].update(norms=["", "", "invalid_norm"]),
        lambda c: c["item_tower_layer"].update(layer_dropout=0.9),
        lambda c: c["user_tower_inputs"].append("drama"),
        lambda c: c["input_features"]["stable"].update(features=["stats"]),
        lambda c: c["feature_transformations"].append({"expr": "stats = id * 1.0"}),
        lambda c: c["feature_transformations"].extend(
            [{"expr": "hidden = item.id * 1.0"}, {"expr": "stats = hidden"}]
        ),
        lambda c: c["feature_transformations"].append({"expr": 'stats = item["completion"] * 1.0'}),
        lambda c: c["tasks"]["watch_seconds"]["metrics"].update(auc={"func": "auc"}),
    ],
)
def test_reject_unsupported_or_cross_tower_config(mutation):
    cfg = model_config()
    mutation(cfg)
    with pytest.raises(ValueError):
        parameters(cfg)


def test_pointwise_logloss_and_regression_formula():
    tf.disable_eager_execution()
    with tf.Graph().as_default(), tf.Session() as sess:
        logits = tf.constant([-2.0, 0.0, 2.0])
        head = parameters(model_config()).tasks["watch_seconds"]
        labels = tf.math.log1p(tf.clip_by_value(tf.constant([-1.0, 0.0, 301.0]), 0.0, 300.0))
        loss, _ = get_loss(head, logits, labels, {"item": {}})
        gradient = tf.gradients(loss, logits)[0]
        raw, grad = sess.run([loss, gradient])
        expected = np.logaddexp(0.0, [-2.0, 0.0, 2.0]) - np.log1p([0.0, 0.0, 300.0])
        np.testing.assert_allclose(raw, np.mean(expected**2), rtol=1e-6)
        np.testing.assert_allclose(
            grad, 2 * expected / (1 + np.exp([2.0, 0.0, -2.0])) / 3, rtol=1e-6
        )
        classification = {
            **parameters(model_config()).tasks["completion"],
            "loss_weight": "float(scene != 47)",
        }
        a, _ = get_loss(
            classification,
            tf.zeros([2]),
            tf.constant([1.0, 0.0]),
            {"item": {"scene": tf.constant([47, 1])}},
        )
        b, _ = get_loss(
            {**classification, "loss_by_weight": True},
            tf.zeros([2]),
            tf.constant([1.0, 0.0]),
            {"item": {"scene": tf.constant([47, 1])}},
        )
        np.testing.assert_allclose(sess.run([a, b]), [np.log(2) / 2, np.log(2)], rtol=1e-6)


def test_two_towers_and_rows_are_independent_and_table_shared():
    with tf.Graph().as_default(), tf.Session() as sess:
        seed_graph(42)
        inputs, params = graph_inputs()
        with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
            baseline = model_fn(inputs, None, "eval", params)
            item_changed = dict(
                inputs,
                item={**inputs["item"], "id": tf.ones([9], tf.int64), "stable": tf.ones([9]) * 10},
            )
            a = model_fn(item_changed, None, "eval", params)
            user_changed = dict(inputs, item={**inputs["item"], "stats": tf.ones([9]) * 100})
            b = model_fn(user_changed, None, "eval", params)
            changed_rows = tf.nest.map_structure(
                lambda x: tf.concat([x[:1], tf.reverse(x[1:], [0])], 0), inputs
            )
            c = model_fn(changed_rows, None, "eval", params)
        variables = [
            v for v in tf.trainable_variables() if "local_embeddings/drama/weights" in v.name
        ]
        assert len(variables) == 1
        sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
        before, after_item, after_user, after_rows = sess.run(
            [baseline["embeddings"], a["embeddings"], b["embeddings"], c["embeddings"]]
        )
        for task in params.tasks:
            np.testing.assert_array_equal(
                before[task]["user_embeddings"], after_item[task]["user_embeddings"]
            )
            np.testing.assert_array_equal(
                before[task]["item_embeddings"], after_user[task]["item_embeddings"]
            )
            np.testing.assert_array_equal(
                before[task]["logits"][:1], after_rows[task]["logits"][:1]
            )
        # Shared lookup receives gradients from both tower paths, including repeats.
        u = tf.reduce_sum(baseline["embeddings"]["completion"]["user_embeddings"])
        v = tf.reduce_sum(baseline["embeddings"]["completion"]["item_embeddings"])
        grads = [
            tf.convert_to_tensor(tf.gradients(value, variables[0])[0]) for value in (u, v, u + v)
        ]
        gu, gv, total = sess.run(grads)
        assert np.any(gu) and np.any(gv)
        np.testing.assert_allclose(total, gu + gv, rtol=1e-5, atol=1e-7)


def test_dense_and_projection_against_independent_numpy():
    cfg = model_config()
    cfg["user_tower_inputs"] = ["u"]
    cfg["item_tower_inputs"] = ["v"]
    # core_model uses only layer/task options; deliberately isolate from embedding.
    params = parameters(model_config())
    params.user_tower_inputs, params.item_tower_inputs = ["u"], ["v"]
    params.user_tower_layer = params.item_tower_layer = {
        "dims": [2, 2],
        "acts": ["relu", ""],
        "regs": [],
    }
    for head in params.tasks.values():
        head["user_projection"] = head["item_projection"] = {"dims": [2], "acts": [""], "regs": []}
    u, v = (
        np.array([[1.0, -2.0], [2.0, 1.0]], np.float32),
        np.array([[2.0, 1.0], [-1.0, 2.0]], np.float32),
    )
    kernel, bias = (
        np.array([[0.5, -0.2], [0.3, 0.4]], np.float32),
        np.array([0.1, -0.1], np.float32),
    )

    def tower(x):
        return (np.maximum(x @ kernel + bias, 0) @ kernel + bias) @ kernel + bias

    with tf.Graph().as_default(), tf.Session() as sess:
        outputs = core_model(params, "eval", {"u": tf.constant(u), "v": tf.constant(v)})
        sess.run(tf.global_variables_initializer())
        sess.run(
            [
                var.assign(kernel if "kernel" in var.name else bias)
                for var in tf.trainable_variables()
            ]
        )
        actual = sess.run(outputs)
        for task in actual.values():
            np.testing.assert_allclose(
                task["logits"], np.sum(tower(u) * tower(v), axis=-1), atol=1e-7
            )
        assert (
            len(tf.trainable_variables()) == 24
        )  # 2 backbones x 2 layers + 8 projections, kernel+bias


def test_metric_scales_and_tail_batch(tmp_path):
    task = parameters(model_config()).tasks["watch_seconds"]
    m = Metrics(tmp_path / "metrics.sqlite", {"duration": task})
    try:
        for seconds, truth in [([0.0, 3.0], [1.0, 4.0]), ([8.0], [2.0])]:
            log_p, log_y = np.log1p(seconds), np.log1p(truth)
            m.add(
                "duration",
                log_p,
                {"log_mse": log_y, "mae": truth, "rmse": truth},
                {"mae": seconds, "rmse": seconds},
            )
        result = m.finish()["duration"]
        assert result["mae"]["value"] == pytest.approx(8 / 3)
        assert result["rmse"]["value"] == pytest.approx(np.sqrt(38 / 3))
        assert result["log_mse"]["value"] == pytest.approx(
            np.mean((np.log1p([0, 3, 8]) - np.log1p([1, 4, 2])) ** 2)
        )
    finally:
        m.close()


def checkpoint_arrays(folder):
    reader = tf.train.load_checkpoint(str(folder / "model"))
    return {k: reader.get_tensor(k) for k in reader.get_variable_to_shape_map()}


def test_four_task_train_early_stop_restore_and_test(tmp_path):
    cfg = prepare_fixture(tmp_path / "prepared")
    history = run(cfg, tmp_path / "prepared", tmp_path / "training")
    assert len(history) == 2  # min_delta=1 cannot be exceeded by AUC
    resumed = run(
        cfg, tmp_path / "prepared", tmp_path / "resumed", tmp_path / "training/epoch-0001"
    )
    assert resumed[0]["validation_metrics"] == history[1]["validation_metrics"]
    for key, arr in checkpoint_arrays(tmp_path / "training/epoch-0002").items():
        np.testing.assert_array_equal(arr, checkpoint_arrays(tmp_path / "resumed/epoch-0002")[key])
    selected = json.loads((tmp_path / "training/selection.json").read_text())
    measured = evaluate_checkpoint(
        cfg, tmp_path / "prepared", selected["checkpoint"], tmp_path / "test"
    )
    assert set(measured["metrics"]) == set(cfg["model"]["tasks"])
    assert (
        len(json.loads((tmp_path / "training/feature-state.json").read_text())["drama"]["keys"])
        == 3
    )
    assert not list(tmp_path.rglob("*.npy"))
    for record in history:
        objective = record["train_objective_batch_mean"]
        np.testing.assert_allclose(
            objective["data_loss"],
            sum(objective[t + "_weighted_loss"] for t in cfg["model"]["tasks"]),
            rtol=1e-6,
        )
    changed = copy.deepcopy(cfg)
    changed["model"]["tasks"]["watch_seconds"]["task_weight"] = 0.5
    with pytest.raises(ValueError, match="identity mismatch"):
        run(changed, tmp_path / "prepared", tmp_path / "mismatch", tmp_path / "training/epoch-0001")


def test_selected_finder_functions_outputs_gradients_and_update():
    """Execute frozen source functions in an isolated namespace, without private services."""
    import dataclasses
    import hashlib
    from functools import partial
    from pathlib import Path
    from types import SimpleNamespace

    from recommend_tf.train.models.cangen.dense_utils import dnn_layer

    reference = json.loads(Path(__file__).with_name("finder_cangen_reference.json").read_text())

    # Unselected branches may resolve names, but must never execute.
    def unsupported(*args, **kwargs):
        raise AssertionError("Reference entered an out-of-scope branch")

    namespace = {
        "tf": tf,
        "partial": partial,
        "dataclasses": dataclasses,
        "TRAIN": "train",
        "nn_utils": SimpleNamespace(dice=unsupported, parametric_relu=unsupported),
        "debug_utils": SimpleNamespace(add_debug_tensor=lambda *args: None),
    }
    for entry in reference["functions"]:
        assert hashlib.sha256(entry["source"].encode()).hexdigest() == entry["function_sha256"]
        exec(compile(entry["source"], entry["file"], "exec"), namespace)

    def measured(reference):
        with tf.Graph().as_default(), tf.Session() as sess:
            seed_graph(37)
            x = tf.constant([[1.0, -0.5], [-0.3, 2.0], [0.7, 0.4]])
            layer = {"dims": [3, 2], "acts": ["relu", ""], "norms": ["", ""], "regs": []}
            dense = namespace["dnn_layer"] if reference else dnn_layer
            out = dense(layer, x, "train", "fixture")
            logits_fn = namespace["calc_logits"] if reference else calc_logits
            logits = logits_fn(out, tf.constant([[0.3, -0.2], [0.1, 0.5], [-0.2, 0.4]]), "logloss")
            head = dict(
                loss_type="logloss", predict_fn="sigmoid", loss_weight=1.0, loss_by_weight=False
            )
            y = tf.constant([1.0, 0.0, 1.0])
            loss = (
                namespace["get_loss"](head, logits, None, y, None, {}, None)[0]
                if reference
                else get_loss(head, logits, y, {"item": {}})[0]
            )
            variables = tf.trainable_variables()
            gradients = tf.gradients(loss, variables)
            update = tf.train.AdamOptimizer(0.01).minimize(loss)
            sess.run(tf.global_variables_initializer())
            before = sess.run([out, logits, loss, *gradients])
            sess.run(update)
            return before, sess.run(variables)

    expected, actual = measured(True), measured(False)
    for left, right in zip(expected, actual):
        for a, b in zip(left, right):
            np.testing.assert_array_equal(a, b)


def test_manifest_experiment_and_label_defaults(tmp_path):
    from urllib.parse import unquote, urlsplit

    import pyarrow.parquet as pq

    from recommend_tf.train.experiment import execute
    from recommend_tf.train.tests.experiment_fixture import make_experiment

    source = make_experiment(tmp_path / "fixture", rows_per_day=5)
    model = model_config()
    # This smaller input fixture exercises the Manifest adapter. The prepared-input
    # fixture above covers all four histories and shared drama table paths.
    model["input_features"] = {
        "item": {"features": ["i_drama_id"]},
        "tags": {"features": ["i_genre_v2_ids"], "from": "tags", "history_pooling": "mean"},
        "user": {"features": ["u_onboarding_genre_ids"], "from": "user", "history_pooling": "mean"},
        "history": {
            "features": ["u_skipped__drama_id"],
            "from": "history",
            "history_pooling": "mean",
        },
    }
    model.update(
        user_tower_inputs=["user", "history"],
        item_tower_inputs=["item", "tags"],
        embed_name={
            "i_drama_id": "drama",
            "u_skipped__drama_id": "drama",
            "i_genre_v2_ids": "genre",
            "u_onboarding_genre_ids": "genre",
        },
        feature_roles={
            "i_drama_id": "item",
            "i_genre_v2_ids": "item",
            "u_skipped__drama_id": "user",
            "u_onboarding_genre_ids": "user",
            "watch_duration_ms": "label",
        },
        feature_transformations=[{"expr": "seconds = watch_duration_ms / 1000"}],
    )
    manifest = json.loads((tmp_path / "fixture/dataset/manifest.json").read_text())
    schema = pq.read_schema(unquote(urlsplit(manifest["partitions"][0]["uri"]).path))
    # Read only declared inputs and labels; unused source columns aren't model inputs.
    names = {
        "i_drama_id",
        "i_genre_v2_ids",
        "u_skipped__drama_id",
        "u_onboarding_genre_ids",
        "completion",
        "non_fast_swipe",
        "immersive_click",
        "watch_duration_ms",
    }
    dtypes = {
        f.name: "int64" if "int64" in str(f.type) else "float32" for f in schema if f.name in names
    }
    source["feature_default_values"]["watch_duration_ms"] = 0
    config = {
        **runtime_config(),
        "model": model,
        "dataset_config": source,
        "histories": {},
        "item_filter": "True",
        "dtypes": dtypes,
        "max_epochs": 1,
    }
    config.pop("prepared_identity")
    result = execute(config, tmp_path / "run")
    assert result["status"] == "completed"
    assert (tmp_path / "run/COMMITTED.json").exists()
    frozen = json.loads((tmp_path / "run/resolved-config.json").read_text())
    assert frozen["model_type"] == "cangen"
    assert (
        result["checkpoint"]
        == json.loads((tmp_path / "run/test/metrics.json").read_text())["checkpoint"]
    )


def test_nonfinite_loss_fails_without_success(tmp_path):
    cfg = prepare_fixture(tmp_path / "input")
    cfg["model"]["tasks"]["completion"]["loss_weight"] = "float(1e300)"
    with pytest.raises(tf.errors.InvalidArgumentError, match="Non-finite"):
        run(cfg, tmp_path / "input", tmp_path / "failed")
    assert not (tmp_path / "failed/metrics.json").exists()
    assert not (tmp_path / "failed/lineage.json").exists()


def test_reproducible_in_independent_processes(tmp_path):
    import os
    import subprocess
    import sys

    reports = []
    for name, seed in [("first", 42), ("second", 42), ("other_seed", 43)]:
        target = tmp_path / name
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "recommend_tf.train.tests.cangen_repro_worker",
                str(target),
                str(seed),
            ],
            env={**os.environ, "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        reports.append(json.loads((target / "result.json").read_text()))
    assert reports[0] == reports[1]
    assert reports[0]["checkpoint"] != reports[2]["checkpoint"]


def test_metric_prediction_overrides_preserve_per_metric_filters(tmp_path):
    task = parameters(model_config()).tasks["watch_seconds"]
    metrics = Metrics(tmp_path / "filtered.sqlite", {"duration": task})
    try:
        metrics.add(
            "duration",
            np.log1p([0.0, 3.0, 8.0]),
            {
                "log_mse": {"label": np.log1p([1.0, 4.0, 2.0]), "filter": [True, True, False]},
                "mae": {"label": [1.0, 4.0, 2.0], "filter": [False, True, True]},
                "rmse": {"label": [1.0, 4.0, 2.0], "filter": [True, False, True]},
            },
            {"mae": [0.0, 3.0, 8.0], "rmse": [0.0, 3.0, 8.0]},
        )
        result = metrics.finish()["duration"]
        assert result["log_mse"]["value"] == pytest.approx(
            np.mean((np.log1p([0, 3]) - np.log1p([1, 4])) ** 2)
        )
        assert result["mae"]["value"] == pytest.approx(3.5)
        assert result["rmse"]["value"] == pytest.approx(np.sqrt(37 / 2))
        assert all(value["rows"] == 2 for value in result.values())
        with pytest.raises(ValueError, match="prediction shape"):
            metrics.add("duration", [0, 1, 2], {}, {"log_mse": [0, 1]})
    finally:
        metrics.close()
