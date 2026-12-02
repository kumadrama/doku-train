"""Structured raw inputs through prepared storage, sparse feeds and CPU training."""

import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.common_utils import eval_expr, to_dense, wrap_for_sparse2
from recommend_tf.train.comm.datasvr.daily_contracts import digest
from recommend_tf.train.comm.datasvr.prepared import (
    input_columns,
    organize_columns,
    prepare,
    rows,
    tensor_batch,
)
from recommend_tf.train.comm.input_domains import domain_plan
from recommend_tf.train.comm.input_pipeline import InputPipeline
from recommend_tf.train.comm.input_types import flat_dtypes, project_columns
from recommend_tf.train.comm.tensor_values import (
    encode_column,
    feed,
    is_sparse,
    placeholders,
    value_bytes,
)
from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.experiment import execute
from recommend_tf.train.export_model import execute as export
from recommend_tf.train.models.rerank.rerank_model import scalar_features, transform_features
from recommend_tf.train.tests.test_daily_publication import fixture

tf.disable_eager_execution()

PROFILE = {
    "dtype": "struct",
    "fields": {
        "source_id": "str",
        "weights": {"dtype": "float32", "shape": [None]},
        "known": "int64",
        "unknown": "int64",
    },
}
DEFAULT = {"source_id": "", "weights": [], "known": 0, "unknown": 0}
DTYPES = {"profile": PROFILE, "id": "int64"}


def examples():
    return [
        {
            "id": 2**60 + 1,
            "profile": {
                "source_id": "META",
                "weights": [n / 91 for n in range(14)],
                "known": 91,
                "unknown": 9,
                "unused": "discard",
            },
        },
        {
            "id": 2**60 + 2,
            "profile": {"source_id": "TIKTOK", "weights": [1 / 12] * 12, "known": 12, "unknown": 0},
        },
        {"id": 0, "profile": None},
    ]


def profile_model():
    expressions = [
        "w = to_dense(weights, width=14, default_value=0.0)",
        "meta = source_id == 'META'",
        *[f"p{i} = w[:, {i}]" for i in range(10)],
        "p10 = where(meta, w[:, 10] + w[:, 12], w[:, 10])",
        "p11 = where(meta, w[:, 11] + w[:, 13], w[:, 11])",
        "log_known = log1p(cast(known, 'float32'))",
        "unknown_ratio = divide_no_nan(cast(unknown, 'float32'), cast(known, 'float32') + cast(unknown, 'float32'))",
    ]
    return {
        "feature_transformations": [
            {"expr": e, "apply_to": ["profile"], "apply_to_features": []} for e in expressions
        ],
        "input_features": {
            "profile": {
                "from": "profile",
                "features": [*[f"p{i}" for i in range(12)], "log_known", "unknown_ratio"],
                "input_type": "scalar",
                "combiner": "concat",
            }
        },
    }


def assert_values_equal(left, right):
    assert left.keys() == right.keys()
    for group in left:
        assert left[group].keys() == right[group].keys()
        for name, a in left[group].items():
            b = right[group][name]
            assert is_sparse(a) == is_sparse(b)
            if is_sparse(a):
                for component, expected in zip(a, b):
                    np.testing.assert_array_equal(component, expected)
            else:
                np.testing.assert_array_equal(a, b)
                assert a.dtype == b.dtype


@pytest.mark.parametrize(
    "encoding,cache", [("rows", 0), ("columns", 0), ("columns", 1), ("columns", 100000)]
)
def test_flat_prepared_sparse_cache_feed_and_joint_distribution(tmp_path, encoding, cache):
    params = SimpleNamespace(input_features={})
    source = examples()
    defaults = {"profile": copy.deepcopy(DEFAULT)}
    original = copy.deepcopy(defaults)
    # Separate shards, including a shard containing only a null profile.
    prepare(
        [source[:2], source[2:]],
        tmp_path / "prepared",
        defaults,
        params,
        {},
        "profile.known >= 0",
        "test",
        1000000,
        dtypes=DTYPES,
    )
    assert defaults == original and source[2]["profile"] is None
    schema = pq.read_schema(tmp_path / "prepared/000001.parquet")
    assert "profile" not in schema.names and "profile.unused" not in schema.names
    assert schema.field("profile.weights").type == pa.list_(pa.float32())
    ordered = list(rows(tmp_path / "prepared", "test", input_columns(params, DTYPES)))
    pipe = InputPipeline(
        {
            "input_pipeline": {
                "batch_encoding": encoding,
                "encoded_cache_bytes": cache,
                "prefetch_batches": 1,
            }
        },
        params,
        DTYPES,
    )
    selected_batches = [
        ordered,
        ordered[::-1],
        [ordered[2]],
        [ordered[1]],
        [ordered[0]],
        [ordered[2], ordered[0], ordered[0]],
    ]
    options = profile_model()
    transform_params = SimpleNamespace(
        **options,
        input_domain_plan=domain_plan(
            DTYPES, options["input_features"], options["feature_transformations"]
        ),
        debug_tensor_histogram=[],
        debug_sample_age=[],
        embed_combiner="concat",
    )
    with tf.Graph().as_default(), tf.Session() as session:
        ph = placeholders(pipe.encode([ordered[2]]))  # Build on an all-empty batch.
        transformed = transform_features(ph, transform_params)
        tensor = scalar_features(transformed, tf.estimator.ModeKeys.TRAIN, transform_params)[
            "profile"
        ]
        assert tensor.shape.as_list() == [None, 14]
        with pipe.batches(iter(selected_batches)) as stream:
            for chosen, actual in zip(selected_batches, stream):
                assert_values_equal(actual, tensor_batch(chosen, params, DTYPES))
                observed = session.run(tensor, feed(ph, actual))
                expected = []
                for row in chosen:
                    p = list(row["profile.weights"])
                    if row["profile.source_id"] == "META":
                        p = p[:10] + [p[10] + p[12], p[11] + p[13]]
                    known, unknown = row["profile.known"], row["profile.unknown"]
                    expected.append(
                        (p or [0.0] * 12)
                        + [np.log1p(known), unknown / (known + unknown) if known + unknown else 0]
                    )
                np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-7)
        assert pipe.cache_bytes <= cache
    if cache == 100000:
        assert pipe.hits > 0
        assert pipe.cache_bytes == sum(
            value_bytes(v)
            for encoded, _ in pipe.cache.values()
            for fields in encoded.values()
            for v in fields.values()
        )
    # Explicit zero occupies index [0,0]; neither zero nor large integer IDs may be lost.
    packed = pipe.encode(ordered)["item"]
    assert packed["profile.weights"].indices.shape == (26, 2)
    np.testing.assert_array_equal(packed["id"], [2**60 + 1, 2**60 + 2, 0])


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"source_id": "META", "weights": [], "known": None, "unknown": 0},
        {**DEFAULT, "known": 1.5},
        {**DEFAULT, "known": 2**63},
        {**DEFAULT, "weights": [float("nan")]},
        {**DEFAULT, "weights": [None]},
        {**DEFAULT, "weights": [[0.1]]},
    ],
)
def test_invalid_nonnull_struct_fails_before_filter_and_no_complete(tmp_path, bad):
    with pytest.raises(ValueError):
        prepare(
            [[{"profile": bad, "id": 1}]],
            tmp_path / "bad",
            {"profile": DEFAULT},
            SimpleNamespace(input_features={}),
            {},
            "False",
            "test",
            1000000,
            dtypes=DTYPES,
        )
    assert not (tmp_path / "bad/complete.json").exists()


def test_recursive_fields_defaults_and_schema_constraints():
    declaration = {
        "outer": {"dtype": "struct", "fields": {"inner": PROFILE}},
        "tags": {"dtype": "str", "shape": [None]},
    }
    columns = organize_columns(
        {"outer": [None, None], "tags": [[], ["a", "long"]]}, {"outer": {"inner": DEFAULT}}, {}, {}
    )
    assert columns["outer"][0] is not columns["outer"][1]
    projected = project_columns(columns, declaration)
    assert set(projected) == set(flat_dtypes(declaration))
    with tf.Graph().as_default(), tf.Session() as session:
        value = eval_expr(
            "outer.inner.known + item.outer.inner.unknown",
            {
                "outer.inner.known": tf.constant([0, 1]),
                "item": {"outer.inner.unknown": tf.constant([2, 3])},
            },
        )
        np.testing.assert_array_equal(session.run(value), [2, 4])
    for bad in [
        "struct",
        {"dtype": "struct", "fields": {}},
        {"dtype": "float32", "shape": [14]},
        {"dtype": "struct", "fields": {"x.y": "int64"}},
        {"dtype": "float32", "shape": [None], "typo": True},
    ]:
        with pytest.raises(ValueError):
            flat_dtypes({"profile": bad})
    with pytest.raises(ValueError, match="collides"):
        project_columns({"profile": [DEFAULT], "profile.known": [0]}, {"profile": PROFILE})


def test_sparse_shape_bounds_and_coordinate_alignment():
    with tf.Graph().as_default(), tf.Session() as session:
        values = {"item": {"w": encode_column([[], []], {"dtype": "float32", "shape": [None]})}}
        ph = placeholders(values)
        widened = to_dense(ph["item"]["w"], width=14)
        assert session.run(widened, feed(ph, values)).shape == (2, 14)
        too_wide = {
            "item": {"w": encode_column([[0.0] * 15], {"dtype": "float32", "shape": [None]})}
        }
        with pytest.raises(tf.errors.InvalidArgumentError):
            session.run(widened, feed(ph, too_wide))
        left = tf.SparseTensor([[0, 0]], [1.0], [1, 2])
        # Equal nnz is insufficient: coordinates must match.
        right = tf.SparseTensor([[0, 1]], [2.0], [1, 2])
        with pytest.raises((tf.errors.InvalidArgumentError, ValueError)):
            added = wrap_for_sparse2(tf.add)(left, right)
            session.run(added)


def test_declared_scalar_dtype_keeps_existing_prepare_filter_semantics(tmp_path):
    # Existing item_filter uses TF constant inference before final batch dtype casting.
    # New structured decoding must not silently move legacy float64 casts before filtering.
    source = [{"id": 1, "value": 1.00000002}, {"id": 2, "value": 2.0}]
    params = SimpleNamespace(input_features={})
    for name, dtypes in [("old", None), ("typed", {"id": "int64", "value": "float64"})]:
        prepare(
            [source],
            tmp_path / name,
            {},
            params,
            {},
            "value > 1.00000001",
            "test",
            1000000,
            dtypes=dtypes,
        )
    assert [row["id"] for row in rows(tmp_path / "old", "test")] == [2]
    assert [row["id"] for row in rows(tmp_path / "typed", "test")] == [2]


def add_struct_to_manifest(config):
    from pathlib import Path
    from urllib.parse import urlparse

    manifest_path = Path(urlparse(config["dataset_config"]["dataset"]["manifest_uri"]).path)
    manifest = json.loads(manifest_path.read_text())
    for day, part in enumerate(manifest["partitions"]):
        path = Path(urlparse(part["uri"]).path)
        table = pq.read_table(path)
        profile = [examples()[i % 3]["profile"] for i in range(table.num_rows)]
        arrow_struct = pa.struct(
            [
                ("source_id", pa.string()),
                ("weights", pa.list_(pa.float64())),
                ("known", pa.int64()),
                ("unknown", pa.int64()),
            ]
        )
        table = table.append_column("profile", pa.array(profile, type=arrow_struct))
        table = table.append_column(
            "paid", pa.array([2**60 + day] * table.num_rows, type=pa.int64())
        )
        pq.write_table(table, path)
        part["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    feature_path = manifest_path.parent / "contracts/features.json"
    contract = json.loads(feature_path.read_text())
    contract["features"].extend(
        [
            {"name": "profile", "dtype": "struct", "fields": PROFILE["fields"]},
            {"name": "paid", "dtype": "int64"},
        ]
    )
    feature_path.write_text(json.dumps(contract))
    if "contract_sha256" in manifest:
        manifest["contract_sha256"]["features"] = hashlib.sha256(
            feature_path.read_bytes()
        ).hexdigest()
    if "projection_sha256" in manifest:
        manifest["projection_sha256"] = digest(contract)
    manifest["content_sha256"] = digest(
        {k: v for k, v in manifest.items() if k != "content_sha256"}
    )
    manifest_path.write_text(json.dumps(manifest))
    config["dtypes"].update(profile=PROFILE, paid="int64")
    config["dataset_config"]["features"].extend(["profile", "paid"])
    config["dataset_config"]["feature_default_values"].update(profile=DEFAULT, paid=0)
    extra = profile_model()
    config["model"]["feature_transformations"].extend(extra["feature_transformations"])
    config["model"]["input_features"].update(extra["input_features"])
    config["model"]["input_features"]["paid"] = {
        "from": "item",
        "input_type": "embed",
        "features": ["paid"],
        "combiner": "concat",
    }
    config["model"]["embed_name"]["paid"] = "drama"
    config["model"]["dnn_inputs"].extend(["profile", "paid"])
    config["model"].update(
        lhuc_inputs=["profile"], lhuc_share_embed=True, target_layer_use_lhuc=True
    )
    return config


def test_manifest_struct_training_evaluation_resume_and_export_boundary(tmp_path):
    cfg, _ = fixture(tmp_path)
    cfg = add_struct_to_manifest(cfg)
    cfg["max_epochs"] = 2
    cfg["input_pipeline"] = {
        "batch_encoding": "columns",
        "encoded_cache_bytes": 1000000,
        "prefetch_batches": 1,
    }
    root = tmp_path / "run"
    status = execute(cfg, root)
    assert status["status"] == "completed" and (root / "COMMITTED.json").exists()
    runtime = json.loads((root / "resolved-config.json").read_text())
    assert runtime["dtypes"]["profile"] == PROFILE
    state = json.loads((root / "training/feature-state.json").read_text())
    assert 2**60 in state["drama"]["keys"]
    assert 2**60 + 7 not in state["drama"]["keys"]  # Test-only paid ID must remain OOV.
    resumed = tmp_path / "resumed"
    run(runtime, root / "prepared", resumed, resume=root / "training/epoch-0001")
    a = tf.train.load_checkpoint(str(root / "training/epoch-0002/model"))
    b = tf.train.load_checkpoint(str(resumed / "epoch-0002/model"))
    assert a.get_variable_to_shape_map() == b.get_variable_to_shape_map()
    for name in a.get_variable_to_shape_map():
        np.testing.assert_array_equal(a.get_tensor(name), b.get_tensor(name))
    with pytest.raises(ValueError, match="inference input contract"):
        export(root, tmp_path / "unsupported-package")
    assert not (tmp_path / "unsupported-package").exists()
