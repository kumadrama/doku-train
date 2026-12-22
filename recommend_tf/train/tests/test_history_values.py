"""Synthetic round trip for aligned attributes and candidate-only ID attention."""

import copy
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tensorflow.compat.v1 as tf
import yaml

from recommend_tf.history_values import organize_history
from recommend_tf.inference.artifact_loader import load
from recommend_tf.inference.request_adapter import prepare
from recommend_tf.train.comm.config_contract import load_config, validate_envelope
from recommend_tf.train.comm.datasvr.prepared import ColumnRow, organize, tensor_batch
from recommend_tf.train.comm.datasvr.published_dataset import digest
from recommend_tf.train.comm.input_pipeline import InputPipeline
from recommend_tf.train.comm.training_pipeline import run as run_prepared
from recommend_tf.train.experiment import execute
from recommend_tf.train.export_model import execute as export
from recommend_tf.train.models.rerank.model_params import parameters
from recommend_tf.train.tests.test_daily_publication import fixture
from recommend_tf.train.tests.test_inference_contract import TASKS

HIST = "hist_drama_skip"
INTEREST = "hist_drama_interest"


def history_fixture(root, *, timed=True):
    config, _ = fixture(root)
    dataset = root / "fixture/dataset"
    model = config["model"]
    data = config["dataset_config"]
    for k in ("test_from", "test_to"):
        del data["split"][k]
    config["input_pipeline"] = {"batch_encoding": "columns", "prefetch_batches": 1}
    config["histories"][HIST]["max_hist_size"] = 2
    model.setdefault("feature_transformations", []).extend(
        {"apply_to": [HIST], "expr": expr}
        for expr in (
            "topic_ids = pad_ids(topics, 4)",
            'packed = encode_bitmap(tags, ["search", "feed"])',
            "labels = multi_hot(packed, 3)",
            "flags = multi_hot(bits, 12)",
            "units = float(nonnegative(amount)) / 1000.0",
            "intensity = log1p(units)",
            "is_set = float(marker)",
            "category = masked_id(code, marker)",
        )
    )
    model["embed_name"].update(category="aux_code", topic_ids="genre", type_code="drama_type")
    fields = [
        "ratio",
        "topic_ids",
        "flags",
        "category",
        "type_code",
        "intensity",
        "is_set",
        "labels",
    ]
    model["feature_transformations"].append(
        {"apply_to": [INTEREST], "expr": "attr_ids = pad_ids(attributes, 2)"}
    )
    if timed:
        model["embed_dim"].update(age=4, rank=4)
        model["embed_name"].update(age_code="age", position_code="rank")
        model["feature_transformations"].extend(
            {"apply_to": [HIST], "expr": expr}
            for expr in (
                "elapsed = age_bucket(item.request_time_ms, stamp, length, [0,60,300])",
                'newest = reverse_position(stamp, u_skipped__drama_id, length, "id_descending")',
                'observed = cast(elapsed > 0, "float32")',
                "age_code = masked_id(elapsed, observed)",
                "position_code = masked_id(newest, observed)",
            )
        )
        fields.extend(["age_code", "position_code"])
    model["input_features"][HIST].update(
        history_pooling="attention",
        hist_attn_query="item_id",
        value_features=fields,
    )
    model["input_features"][INTEREST].update(
        value_features=["types", "attr_ids"],
    )
    model["embed_name"].update(attr_ids="genre", types="drama_type")
    contract_path = dataset / "contracts/features.json"
    contract = json.loads(contract_path.read_text())

    def add(name, dtype, physical):
        if name not in data["features"]:
            data["features"].append(name)
            contract["features"].append(dict(name=name, dtype=physical))
        config["dtypes"][name] = dtype

    add("request_time_ms", "int64", "int64")
    extra = dict(
        topics=[[5, 8], []],
        type_code=[1, 2],
        tags=[["search", "unknown"], []],
        bits=[1, 2048],
        amount=[2000, 1375],
        marker=[True, False],
        code=[1, 3],
        ratio=[0.125, 0.625],
        attributes=[[5, 8], []],
        types=[1, 2],
    )
    if timed:
        extra["stamp"] = [1000, 0]
    for field, seq in extra.items():
        dtype = {
            "marker": "bool",
            "tags": "str",
            "type_code": "int32",
            "types": "int32",
            "ratio": "float32",
        }.get(field, "int64")
        add(field, dtype, str(pa.array([seq]).type))
        data["feature_default_values"][field] = []
    contract_path.write_text(json.dumps(contract))
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for i, part in enumerate(manifest["partitions"]):
        path = dataset / f"day-{i}.parquet"
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row.update(extra)
            row["u_skipped__drama_id"] = [2, 4]
            row["u_drama_interests__id"] = [3, 4]
        pq.write_table(pa.Table.from_pylist(rows), path)
        part["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    del manifest["content_sha256"]
    manifest["content_sha256"] = digest(manifest)
    manifest_path.write_text(json.dumps(manifest))
    return config, rows[1]


@pytest.mark.parametrize("timed", [True, False])
def test_values_roundtrip(tmp_path, timed):
    c, source = history_fixture(tmp_path, timed=timed)
    c.update(max_epochs=2, intra_op_threads=1)
    file = tmp_path / "run.yaml"
    file.write_text(yaml.safe_dump(c))
    assert load_config(file) == c
    run = tmp_path / "run"
    assert execute(c, run)["test"] == "not_requested"
    resolved = load_config(run / "resolved-config.json", prepared=True)
    resumed = tmp_path / "resumed"
    run_prepared(resolved, run / "prepared", resumed, run / "training/epoch-0001")
    direct = tf.train.load_checkpoint(str(run / "training/epoch-0002/model"))
    restored = tf.train.load_checkpoint(str(resumed / "epoch-0002/model"))
    assert direct.get_variable_to_shape_map() == restored.get_variable_to_shape_map()
    for key in direct.get_variable_to_shape_map():
        np.testing.assert_array_equal(direct.get_tensor(key), restored.get_tensor(key))

    export(run, tmp_path / "package", outputs=TASKS)
    artifact = load(tmp_path / "package")
    config = artifact["config"]
    assert ("stamp" in config["dtypes"]) == timed
    assert config["input_features"][INTEREST]["value_features"] == ["types", "attr_ids"]
    assert "ratio" in config["dtypes"]
    assert not {
        "topic_ids",
        "attr_ids",
        "packed",
        "age_code",
        "position_code",
        "elapsed",
        "newest",
        "observed",
        "labels",
        "flags",
        "units",
        "intensity",
        "category",
        "is_set",
    }.intersection(config["dtypes"])
    # Only valid code 1 and the reserved OOV row are fitted. Code 3 is always masked.
    assert direct.get_variable_to_shape_map()["model/local_embeddings/aux_code/weights"][0] == 2
    assert "model/local_embeddings/ratio/weights" not in direct.get_variable_to_shape_map()
    if timed:
        assert direct.get_variable_to_shape_map()["model/history_time/rank"] == [2, 4]
        assert direct.get_variable_to_shape_map()["model/history_time/age"] == [4, 4]
    good = {k: source[k] for k in config["dtypes"]}
    empty = copy.deepcopy(good)
    large = copy.deepcopy(good)
    for k, value in good.items():
        if isinstance(value, list):
            empty[k] = []
            large[k] = value * 3
    large["tags"][-1] = ["novel"]
    request = {"schema_version": "doku-tf-request/v1", "instances": [empty, good, large]}
    out, size = prepare(request, artifact, max_batch=3, max_history=10)
    assert size == 3
    params = parameters(c["model"], dtypes=c["dtypes"])
    organized = [
        organize(
            {**source, **row},
            c["dataset_config"]["feature_default_values"],
            params.input_features,
            c["histories"],
        )
        for row in request["instances"]
    ]
    expected = tensor_batch(organized, params, c["dtypes"])
    # Shuffle across two immutable blocks with different maximum lengths.
    left = {k: [organized[0][k]] for k in organized[0]}
    right = {k: [organized[2][k], organized[1][k]] for k in organized[0]}
    batch = [ColumnRow(left, 0, "a"), ColumnRow(right, 1, "b"), ColumnRow(right, 0, "b")]
    cached = InputPipeline(
        {"input_pipeline": {"batch_encoding": "columns", "encoded_cache_bytes": 1 << 20}},
        params,
        c["dtypes"],
    )
    for _ in range(2):
        encoded = cached.encode(batch)
        for group, fields in expected.items():
            for key, value in fields.items():
                np.testing.assert_array_equal(encoded[group][key], value)
    assert cached.hits == 2 and cached.misses == 2
    np.testing.assert_array_equal(expected[HIST]["tags"], [[0, 0], [5, 0], [5, 4]])
    np.testing.assert_allclose(expected[INTEREST]["u_drama_interests__weight"][-1], [2.4, 0.6])
    with tf.Graph().as_default(), tf.Session() as session:
        meta = tf.saved_model.loader.load(session, ["serve"], str(tmp_path / "package/saved_model"))
        sig = meta.signature_def["serving_default"]
        online, offline = {}, {}
        for key, spec in artifact["signature"]["inputs"].items():
            tensor = session.graph.get_tensor_by_name(sig.inputs[key].name)
            online[tensor] = out["inputs"][key]
            offline[tensor] = expected[spec["source_group"]][spec["source_field"]]
            if tensor.dtype.is_floating:
                np.testing.assert_allclose(online[tensor], offline[tensor])
            else:
                np.testing.assert_array_equal(online[tensor], offline[tensor])
        outputs = [session.graph.get_tensor_by_name(s.name) for s in sig.outputs.values()]
        for a, b in zip(session.run(outputs, online), session.run(outputs, offline), strict=True):
            assert np.all(np.isfinite(a))
            np.testing.assert_allclose(a, b, atol=1e-6)
    bad = copy.deepcopy(request)
    bad["instances"][1]["tags"] = []
    with pytest.raises(ValueError, match="Unaligned"):
        prepare(bad, artifact, max_batch=3, max_history=10)


def test_reject_bad_declarations_and_duplicate_side_values(tmp_path):
    c, row = history_fixture(tmp_path)
    with pytest.raises(ValueError):
        validate_envelope({**c, "private_loader": True})
    group = c["model"]["input_features"][HIST]
    group["side_info_fusion"] = {}
    with pytest.raises(ValueError):
        parameters(c["model"], dtypes=c["dtypes"])
    del group["side_info_fusion"]
    with pytest.raises(ValueError):
        validate_envelope({**c, "histories": {HIST: {**c["histories"][HIST], "side_info": []}}})
    row["u_drama_interests__id"] = [1, 1]
    params = parameters(c["model"], dtypes=c["dtypes"])
    with pytest.raises(ValueError, match="Conflicting"):
        organize_history(row, params.input_features[INTEREST], c["histories"][INTEREST])


def test_value_list_validation_and_reordering(tmp_path):
    c, _ = history_fixture(tmp_path)
    model = c["model"]
    group = model["input_features"][HIST]
    fields = group["value_features"]
    group["value_features"] = fields[::-1]
    compiled = parameters(model, dtypes=c["dtypes"], histories=c["histories"])
    assert compiled.input_features[HIST]["value_features"] == fields[::-1]
    assert "amount" in compiled.input_features[HIST]["raw_value_fields"]
    assert "units" not in compiled.input_features[HIST]["raw_value_fields"]
    for invalid in (
        [],
        fields + ["ratio"],
        {"ratio": "ratio"},
        ["types", *fields],
        ["unknown", *fields],
        [*fields, 1],
        [*fields, "u_skipped__drama_id"],
    ):
        group["value_features"] = invalid
        with pytest.raises(ValueError):
            parameters(model, dtypes=c["dtypes"], histories=c["histories"])
    group["value_features"] = fields
    model["embed_name"]["ratio"] = "wrong"
    with pytest.raises(ValueError, match="integer"):
        parameters(model, dtypes=c["dtypes"])
    del model["embed_name"]["ratio"]
    trans = next(t for t in model["feature_transformations"] if "encode_bitmap(" in t["expr"])
    trans["expr"] = trans["expr"].replace('"feed"', '"feed", "third"')
    with pytest.raises(ValueError, match="OOV"):
        parameters(model, dtypes=c["dtypes"])


def test_bitsets_and_checked_log_transform():
    from recommend_tf.train.comm.common_utils import multi_hot, nonnegative

    with tf.Graph().as_default(), tf.Session() as session:
        src = tf.placeholder(tf.int64, [None, None])
        bits = multi_hot(src, 3)
        np.testing.assert_array_equal(session.run(bits, {src: [[0, 5]]}), [[[0, 0, 0], [1, 0, 1]]])
        for bad in (-1, 8):
            with pytest.raises(tf.errors.InvalidArgumentError):
                session.run(bits, {src: [[bad]]})
        with pytest.raises(tf.errors.InvalidArgumentError):
            session.run(nonnegative(src), {src: [[-1]]})


def test_attention_weights_ignore_attributes_and_fm_uses_id_only():
    from types import SimpleNamespace

    from recommend_tf.train.models.rerank.modules.utils import fm_layer
    from recommend_tf.train.models.rerank.rerank_model import attention_layer

    group = {
        "from": HIST,
        "features": ["ids"],
        "history_pooling": "attention",
        "hist_attn_query": "item_id",
        "value_features": ["genre", "kind"],
    }
    params = SimpleNamespace(
        input_features={HIST: group},
        attn_scale=1.0,
        indexed_sizes={},
        embed_name={"genre": "genre", "kind": "kind"},
        vocabs={k: {"dtype": "int64", "keys": [1, 2]} for k in ("genre", "kind")},
        embed_dim={"*": 1},
        embed_initializer_args={"minval": -0.01, "maxval": 0.01},
    )
    with tf.Graph().as_default(), tf.Session() as session:
        inputs = {
            "item_id": tf.constant([[1.0, 0.0]] * 3),
            HIST: tf.constant([[[1.0, 0.0], [0.0, 1.0], [10.0, 10.0]]] * 3),
        }
        raw = {
            "ids": tf.constant([[1, 2, 0]] * 3, tf.int64),
            "genre": tf.constant(
                [
                    [[1, 2, 0], [2, 0, 0], [0, 0, 0]],
                    [[2, 0, 0], [1, 2, 0], [0, 0, 0]],
                    [[0, 0, 0]] * 3,
                ],
                tf.int64,
            ),
            "kind": tf.constant([[1, 2, 0], [2, 1, 0], [0, 0, 0]], tf.int32),
        }
        scores = attention_layer(
            params, None, inputs, {HIST: tf.constant([2, 2, 0])}, None, {HIST: raw}
        )
        fm = fm_layer(params, [inputs["item_id"], inputs[HIST]])
        session.run(tf.tables_initializer())
        assert len(tf.trainable_variables()) == 2
        for var in tf.trainable_variables():
            session.run(
                var.assign(
                    [[0.0], [2.0], [6.0]] if "/genre/" in var.name else [[0.0], [10.0], [20.0]]
                )
            )
        a, v, x = session.run([scores[HIST], inputs[HIST], fm])
        u = 1.0 / (1.0 + np.exp(-1.0))
        w = 1.0 - u
        np.testing.assert_allclose(a, [[u, w, 0], [u, w, 0], [0, 0, 0]], rtol=1e-6)
        np.testing.assert_allclose(
            v,
            [
                [u, w, 4 * u + 6 * w, 10 * u + 20 * w],
                [u, w, 6 * u + 4 * w, 20 * u + 10 * w],
                [0, 0, 0, 0],
            ],
            rtol=1e-6,
        )
        np.testing.assert_allclose(x, [[u, 0], [u, 0], [0, 0]], rtol=1e-6)


@pytest.mark.parametrize("order,first", [("id_ascending", 1), ("id_descending", 0)])
def test_time_buckets_order_missing_and_future(order, first):
    from types import SimpleNamespace

    from recommend_tf.train.models.rerank.rerank_model import transform_features

    with tf.Graph().as_default(), tf.Session() as session:
        ts = tf.placeholder(tf.int64, [None, None])
        params = SimpleNamespace(
            feature_transformations=[
                dict(expr=expr, apply_to=[HIST], apply_to_features=[])
                for expr in (
                    "age_bucket = age_bucket(item.clock, seconds, length, [0,60,300])",
                    f'rev_pos = reverse_position(seconds, ids, length, "{order}")',
                    'time_known = cast(age_bucket > 0, "float32")',
                )
            ],
            debug_tensor_histogram=[],
            debug_sample_age=[],
        )
        raw = {
            "item": {"clock": tf.constant([1000000, 1000001], tf.int64)},
            HIST: {
                "seconds": ts,
                "ids": tf.constant([[9, 3, 5, 4, 1], [1, 2, 3, 4, 5]], tf.int64),
                "length": tf.constant([4, 1], tf.int64),
            },
        }
        out = transform_features(raw, params)[HIST]
        feed = [[940, 940, 0, 700, 1002], [1000, 0, 0, 0, 0]]
        age, rank, known = session.run(
            [out[k] for k in ("age_bucket", "rev_pos", "time_known")], {ts: feed}
        )
        np.testing.assert_array_equal(age, [[2, 2, 0, 3, 0], [1, 0, 0, 0, 0]])
        np.testing.assert_array_equal(rank, [[first, 1 - first, 0, 2, 0], [0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(known, [[1, 1, 0, 1, 0], [1, 0, 0, 0, 0]])
        for bad in (1000, 1001, -1):
            feed[0][0] = bad
            with pytest.raises(tf.errors.InvalidArgumentError):
                session.run(out["age_bucket"], {ts: feed})


def test_time_bindings_and_position_capacity(tmp_path):
    c, _ = history_fixture(tmp_path)
    model = c["model"]

    def bind():
        return parameters(model, dtypes=c["dtypes"], histories=c["histories"])

    original = copy.deepcopy(model)
    assert bind().position_count == 2
    assert model == original
    c["histories"][HIST]["max_hist_size"] = 17
    assert bind().position_count == 17
    for i, old, replacement in [
        (-5, "0,60,300", "0,0,300"),
        (-5, "item.request_time_ms", "item.unknown"),
        (-4, "id_descending", "arbitrary"),
        (-4, "u_skipped__drama_id", "other"),
        (-3, "elapsed > 0", "elapsed >= 0"),
    ]:
        trans = model["feature_transformations"][i]
        before = trans["expr"]
        trans["expr"] = before.replace(old, replacement)
        with pytest.raises(ValueError):
            bind()
        trans["expr"] = before
    model["feature_transformations"].pop()
    with pytest.raises(ValueError, match="Unknown value_features input: position_code"):
        bind()


@pytest.mark.parametrize("embedded", [False, True])
def test_embed_name_alone_selects_lookup_and_list_controls_order(embedded):
    from types import SimpleNamespace

    from recommend_tf.train.models.rerank.history_values import pool_values

    field = "unseen_metric"
    group = {"from": "events", "features": ["ids"], "value_features": [field, "score"]}
    params = SimpleNamespace(
        embed_name={field: "custom_table"} if embedded else {},
        indexed_sizes={},
        embed_initializer_args={"minval": -0.01, "maxval": 0.01},
        embed_dim={"*": 2},
        vocabs={"custom_table": {"dtype": "int64", "keys": [3, 7]}},
    )
    with tf.Graph().as_default(), tf.Session() as session:
        src = {
            "ids": tf.constant([[1, 2, 0]]),
            field: tf.constant([[3, 7, 0]]),
            "score": tf.constant([[2.0, 6.0, 999.0]]),
        }

        def pool():
            return pool_values(
                params,
                group,
                {"events": src},
                tf.constant([[[1.0], [5.0], [0.0]]]),
                tf.constant([[0.25, 0.75, 0.0]]),
                tf.constant([[1, 1, 0]]),
            )

        first = pool()
        group["value_features"].reverse()
        second = pool()
        assert len(tf.trainable_variables()) == int(embedded)
        if embedded:
            session.run(tf.tables_initializer())
            session.run(tf.trainable_variables()[0].assign([[0.0, 0.0], [2.0, 5.0], [10.0, 9.0]]))
        value = [8.0, 8.0] if embedded else [6.0]
        a, b = session.run([first, second])
        np.testing.assert_allclose(a, [[4.0, *value, 5.0]])
        np.testing.assert_allclose(b, [[4.0, 5.0, *value]])


def test_masked_index_zero_and_invalid_index_are_distinct():
    from types import SimpleNamespace

    from recommend_tf.train.comm.common_utils import masked_id
    from recommend_tf.train.models.rerank.history_values import pool_values

    group = {"from": "events", "features": ["ids"], "value_features": ["slot"]}
    params = SimpleNamespace(
        embed_name={"slot": "rank"},
        indexed_sizes={"rank": 2},
        embed_dim={"rank": 2},
        embed_initializer_args={"minval": -0.01, "maxval": 0.01},
    )
    with tf.Graph().as_default(), tf.Session() as session:
        valid = tf.placeholder(tf.float32, [3, 1])
        slot = masked_id(tf.constant([[0], [0], [999]]), valid)
        out = pool_values(
            params,
            group,
            {"events": {"ids": tf.ones([3, 1], tf.int64), "slot": slot}},
            tf.ones([3, 1, 1]),
            tf.ones([3, 1]),
            tf.ones([3, 1]),
        )
        table = tf.trainable_variables()[0]
        session.run(table.assign([[4.0, 7.0], [9.0, 11.0]]))
        grad = tf.convert_to_tensor(tf.gradients(tf.reduce_sum(out), table)[0])
        actual, dx = session.run([out, grad], {valid: [[1], [0], [0]]})
        np.testing.assert_array_equal(actual, [[1, 4, 7], [1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(dx, [[1, 1], [0, 0]])
        np.testing.assert_array_equal(session.run(out, {valid: [[0], [0], [0]]}), [[1, 0, 0]] * 3)
        with pytest.raises(tf.errors.InvalidArgumentError):
            session.run(out, {valid: [[0.5], [0], [0]]})


def test_input_operations_validate_literals_and_bind_only_raw_fields(tmp_path):
    c, _ = history_fixture(tmp_path)
    model = c["model"]

    def bind():
        return parameters(model, dtypes=c["dtypes"], histories=c["histories"])

    group = bind().input_features[HIST]
    assert group["input_ops"] == {
        "topics": {"pad_ids": 4},
        "tags": {"encode_bitmap": ["search", "feed"]},
    }
    assert {"topics", "tags", "stamp"} <= set(group["raw_value_fields"])
    for start, replacement in (
        ("topic_ids =", "topic_ids = pad_ids(topics, 0)"),
        ("topic_ids =", "topic_ids = pad_ids(topics, True)"),
        ("topic_ids =", "topic_ids = pad_ids(topics, ratio)"),
        ("topic_ids =", "topic_ids = pad_ids(flags, 2)"),
        ("topic_ids =", "topic_ids = pad_ids(ratio, 2)"),
        ("packed =", 'packed = encode_bitmap(tags, ["a", "a"])'),
        ("packed =", "packed = encode_bitmap(tags, [])"),
        ("packed =", 'packed = encode_bitmap(tags, [1, "b"])'),
        ("packed =", 'packed = encode_bitmap(tags, ["a", ""])'),
        ("packed =", 'packed = multi_hot(encode_bitmap(tags, ["a","b"]), 3)'),
        ("age_code =", "age_code = masked_id(elapsed, marker)"),
        ("position_code =", "position_code = masked_id(newest, observed, 0)"),
    ):
        trans = next(t for t in model["feature_transformations"] if t["expr"].startswith(start))
        original = trans["expr"]
        trans["expr"] = replacement
        with pytest.raises(ValueError):
            bind()
        trans["expr"] = original
    for section, key in ((model, "embed_mask"), (model["input_features"][HIST], "nested_fields")):
        section[key] = {}
        with pytest.raises(ValueError):
            bind()
        del section[key]
    del model["embed_name"]["position_code"]
    with pytest.raises(ValueError, match="embedded value"):
        bind()
