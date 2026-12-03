"""Explicit JSON storage decoding feeds the existing struct pipeline exactly once."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm import input_types
from recommend_tf.train.comm.datasvr.daily_contracts import digest
from recommend_tf.train.comm.datasvr.prepared import prepare, rows
from recommend_tf.train.comm.input_pipeline import InputPipeline
from recommend_tf.train.comm.input_types import decode_json_struct, flat_dtypes, preparation_types
from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.experiment import execute
from recommend_tf.train.tests.test_daily_publication import fixture
from recommend_tf.train.tests.test_struct_input import (
    DEFAULT,
    DTYPES,
    add_struct_to_manifest,
    assert_values_equal,
    examples,
)


def encoded_types():
    result = copy.deepcopy(DTYPES)
    result["profile"]["encoding"] = "json"
    return result


def assert_rows_equal(left, right):
    assert len(left) == len(right)
    for actual, expected in zip(left, right):
        assert actual.keys() == expected.keys()
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize("columnar", [False, True])
def test_decode_before_defaults_then_reuse_sparse_cache(tmp_path, monkeypatch, columnar):
    native = examples() + [{"id": 3, "profile": None}, {"id": 4, "profile": DEFAULT}]
    encoded = copy.deepcopy(native)
    for row in encoded[:2]:
        row["profile"] = json.dumps(row["profile"])
    encoded[3]["profile"] = "null"
    defaults = {"profile": copy.deepcopy(DEFAULT)}
    before = copy.deepcopy((encoded, defaults))
    params = SimpleNamespace(input_features={})
    calls = []
    original = json.loads

    def counted(value, **kwargs):
        calls.append(value)
        return original(value, **kwargs)

    # Count JSON parsing only during prepare, not unrelated manifest loading.
    monkeypatch.setattr(input_types.json, "loads", counted)
    for label, data, dtypes in [("native", native, DTYPES), ("json", encoded, encoded_types())]:
        blocks = [{k: [r[k] for r in data] for k in data[0]}] if columnar else [data]
        prepare(
            blocks,
            tmp_path / label,
            defaults,
            params,
            {},
            "id >= 0",
            "test",
            1000000,
            dtypes=dtypes,
        )
    assert len(calls) == 3  # Two objects and JSON null; Mapping defaults are already decoded.
    monkeypatch.setattr(input_types.json, "loads", original)
    assert (encoded, defaults) == before
    expected = list(rows(tmp_path / "native", "test"))
    actual = list(rows(tmp_path / "json", "test"))
    assert_rows_equal(actual, expected)
    assert actual[0]["id"] == 2**60 + 1
    assert "profile" not in actual[0]
    opts = {
        "input_pipeline": {
            "batch_encoding": "columns",
            "encoded_cache_bytes": 1000000,
            "prefetch_batches": 0,
        }
    }
    left = InputPipeline(opts, params, DTYPES)
    right = InputPipeline(opts, params, encoded_types())
    with monkeypatch.context() as patch:
        patch.setattr(input_types.json, "loads", lambda *_a, **_k: pytest.fail("batch parsed JSON"))
        for indices in [[4, 0, 2, 0], [3, 1], [0, 1, 2, 3, 4]]:
            assert_values_equal(
                left.encode([expected[i] for i in indices]),
                right.encode([actual[i] for i in indices]),
            )
    assert left.hits > 0 and right.hits > 0


@pytest.mark.parametrize(
    "value",
    [
        "",
        "{bad-private-data}",
        "[]",
        '"private"',
        "1",
        "true",
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"x":1,"x":2}',
        4,
        b"{}",
    ],
)
def test_invalid_json_fails_before_filter_without_success_marker(tmp_path, value):
    with pytest.raises(ValueError, match="JSON.*profile") as error:
        prepare(
            [[{"id": 0, "profile": value}]],
            tmp_path / "bad",
            {"profile": DEFAULT},
            SimpleNamespace(input_features={}),
            {},
            "False",
            "test",
            100000,
            dtypes=encoded_types(),
        )
    assert "private" not in str(error.value)
    assert not (tmp_path / "bad/complete.json").exists()


@pytest.mark.parametrize(
    "value",
    [
        "{}",
        '{"source_id":"a","weights":[],"known":null,"unknown":0}',
        '{"source_id":"a","weights":"[]","known":0,"unknown":0}',
    ],
)
def test_nonnull_json_does_not_hide_missing_or_bad_fields(tmp_path, value):
    with pytest.raises(ValueError):
        prepare(
            [[{"id": 0, "profile": value}]],
            tmp_path / "bad",
            {"profile": DEFAULT},
            SimpleNamespace(input_features={}),
            {},
            "True",
            "test",
            100000,
            dtypes=encoded_types(),
        )
    assert not (tmp_path / "bad/complete.json").exists()


def test_declared_encoding_identity_and_native_strictness(tmp_path):
    encoded = encoded_types()
    assert flat_dtypes(encoded) == flat_dtypes(DTYPES)
    assert preparation_types(encoded) != preparation_types(DTYPES)
    assert preparation_types({"id": "int64"}) == {}
    for spec in [
        dict(encoded["profile"], encoding="auto"),
        {"dtype": "struct", "fields": {"inner": encoded["profile"]}},
        {"dtype": "float32", "shape": [None], "encoding": "json"},
    ]:
        with pytest.raises(ValueError):
            flat_dtypes({"profile": spec})
    with pytest.raises(ValueError, match="struct field"):
        prepare(
            [[{"id": 0, "profile": json.dumps(DEFAULT)}]],
            tmp_path / "native",
            {},
            SimpleNamespace(input_features={}),
            {},
            "True",
            "test",
            100000,
            dtypes=DTYPES,
        )
    assert decode_json_struct('{"nested":{"values":[1,2]}}', "profile") == {
        "nested": {"values": [1, 2]}
    }


def convert_manifest_to_json(cfg):
    path = Path(urlparse(cfg["dataset_config"]["dataset"]["manifest_uri"]).path)
    manifest = json.loads(path.read_text())
    for part in manifest["partitions"]:
        shard = Path(urlparse(part["uri"]).path)
        table = pq.read_table(shard)
        values = table.column("profile").to_pylist()
        encoded = [json.dumps(v) if v is not None else None for v in values]
        table = table.set_column(
            table.schema.get_field_index("profile"), "profile", pa.array(encoded, type=pa.string())
        )
        pq.write_table(table, shard)
        part["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    fp = path.parent / "contracts/features.json"
    contract = json.loads(fp.read_text())
    feature = next(f for f in contract["features"] if f["name"] == "profile")
    feature.clear()
    feature.update(name="profile", dtype="string")
    fp.write_text(json.dumps(contract))
    if "contract_sha256" in manifest:
        manifest["contract_sha256"]["features"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    if "projection_sha256" in manifest:
        manifest["projection_sha256"] = digest(contract)
    manifest["content_sha256"] = digest(
        {k: v for k, v in manifest.items() if k != "content_sha256"}
    )
    path.write_text(json.dumps(manifest))
    cfg["dtypes"]["profile"] = dict(cfg["dtypes"]["profile"], encoding="json")


def test_manifest_json_train_eval_restore_matches_native(tmp_path):
    cfg, _ = fixture(tmp_path / "input")
    cfg = add_struct_to_manifest(cfg)
    cfg["max_epochs"] = 2
    cfg["input_pipeline"] = {
        "batch_encoding": "columns",
        "encoded_cache_bytes": 1000000,
        "prefetch_batches": 1,
    }
    native = tmp_path / "native"
    assert execute(copy.deepcopy(cfg), native)["status"] == "completed"
    convert_manifest_to_json(cfg)
    encoded = tmp_path / "json"
    assert execute(cfg, encoded)["status"] == "completed"
    for split in ["train", "validation", "test"]:
        a = json.loads((native / "prepared" / split / "complete.json").read_text())
        b = json.loads((encoded / "prepared" / split / "complete.json").read_text())
        assert a["identity"] != b["identity"]
        assert_rows_equal(
            list(rows(native / "prepared" / split, a["identity"])),
            list(rows(encoded / "prepared" / split, b["identity"])),
        )
    a = json.loads((native / "training/metrics.json").read_text())["epochs"]
    b = json.loads((encoded / "training/metrics.json").read_text())["epochs"]
    for left, right in zip(a, b):
        for key in ["train_loss", "validation_loss", "validation_metrics"]:
            assert left[key] == right[key]
    runtime = json.loads((encoded / "resolved-config.json").read_text())
    assert runtime["dtypes"]["profile"]["encoding"] == "json"
    resumed = tmp_path / "resumed"
    run(runtime, encoded / "prepared", resumed, resume=encoded / "training/epoch-0001")
    original = tf.train.load_checkpoint(str(encoded / "training/epoch-0002/model"))
    restored = tf.train.load_checkpoint(str(resumed / "epoch-0002/model"))
    assert original.get_variable_to_shape_map() == restored.get_variable_to_shape_map()
    for name in original.get_variable_to_shape_map():
        np.testing.assert_array_equal(original.get_tensor(name), restored.get_tensor(name))


def test_reduce_sum_expression_masks_labels_and_preserves_gradients():
    from recommend_tf.train.comm.common_utils import eval_expr

    with tf.Graph().as_default(), tf.Session() as session:
        weights = tf.placeholder(tf.float32, [None, None])
        labels = tf.placeholder(tf.string, [None, None])
        result = eval_expr(
            "reduce_sum(where(labels == '55+_female', weights, 0.0), axis=1)",
            {"labels": labels, "weights": weights},
        )
        gradient = tf.gradients(tf.reduce_sum(result), weights)[0]
        actual, grad = session.run(
            [result, gradient],
            {
                labels: [["55+_female", "18-24_male", "55+_female"], ["", "", ""]],
                weights: [[0.3, 0.5, 0.2], [0.0, 0.0, 0.0]],
            },
        )
        np.testing.assert_allclose(actual, [0.5, 0.0])
        np.testing.assert_array_equal(grad, [[1, 0, 1], [0, 0, 0]])
        empty = session.run(
            result,
            {labels: np.empty((2, 0), dtype=str), weights: np.empty((2, 0), np.float32)},
        )
        np.testing.assert_array_equal(empty, [0, 0])
        kept = eval_expr("reduce_sum(x, axis=1, keepdims=True)", {"x": weights})
        assert session.run(kept, {weights: [[1, 2], [3, 4]]}).tolist() == [[3], [7]]
