"""Checkpoint parity and strict dense-wire boundaries for structured exports."""

import json

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.inference.artifact_loader import load
from recommend_tf.inference.official import package
from recommend_tf.train.comm.tensor_values import encode_column
from recommend_tf.train.experiment import execute
from recommend_tf.train.export_model import execute as export
from recommend_tf.train.models.rerank.export_adapter import wire_values
from recommend_tf.train.tests.test_daily_publication import fixture
from recommend_tf.train.tests.test_inference_contract import TASKS
from recommend_tf.train.tests.test_struct_input import add_struct_to_manifest


def test_wire_arrays_preserve_zero_empty_and_lengths():
    values = {
        "item": {
            "p.counts": encode_column([[0, 7], [], [0]], {"dtype": "int64"}),
            "p.labels": encode_column([["", "female"], [], ["male"]], {"dtype": "str"}),
        }
    }
    wire = wire_values(values, {"p.counts": 3, "p.labels": 3})["item"]
    np.testing.assert_array_equal(wire["p.counts"], [[0, 7, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(wire["p.counts__length"], [2, 0, 1])
    assert wire["p.labels"].tolist() == [["", "female", ""], ["", "", ""], ["male", "", ""]]
    with pytest.raises(ValueError, match="width exceeded"):
        wire_values(values, {"p.counts": 1, "p.labels": 3})


def test_struct_checkpoint_export_reload_and_tensorflow_package(tmp_path):
    cfg, _ = fixture(tmp_path)
    cfg = add_struct_to_manifest(cfg)
    cfg["max_epochs"] = 1
    execute(cfg, tmp_path / "run")
    layout = {"version": "padded-struct/v1", "array_widths": {"profile.weights": 14}}
    export(
        tmp_path / "run",
        tmp_path / "package",
        input_layout=layout,
        outputs=TASKS,
        include_discovery_serving_version=True,
    )
    artifact = load(tmp_path / "package")
    assert artifact["signature"]["version"] == "doku-tf-signature/v2"
    assert "profile" in artifact["config"]["required_raw_fields"]
    probes = json.loads((tmp_path / "package/synthetic-probes.json").read_text())
    with tf.Graph().as_default(), tf.Session() as session:
        meta = tf.saved_model.loader.load(session, ["serve"], str(tmp_path / "package/saved_model"))
        sig = meta.signature_def["serving_with_model_version"]
        request = probes[0]["inputs"]
        fd = {session.graph.get_tensor_by_name(sig.inputs[k].name): v for k, v in request.items()}
        out = session.run(
            {k: session.graph.get_tensor_by_name(v.name) for k, v in sig.outputs.items()}, fd
        )
        assert out["__doku_model_version"].tolist() == [artifact["version"].encode()]
        length_key = next(
            k for k, v in artifact["signature"]["inputs"].items() if v.get("component") == "lengths"
        )
        fd[session.graph.get_tensor_by_name(sig.inputs[length_key].name)] = [15]
        with pytest.raises(tf.errors.InvalidArgumentError):
            session.run(session.graph.get_tensor_by_name(sig.outputs["completion"].name), fd)
    evidence = package(tmp_path / "package", tmp_path / "model.tar.gz")
    assert evidence["model_version"] == artifact["version"]
