"""Narrow model-owned checkpoint export adapter; no training orchestration."""

import hashlib
import random

import numpy as np
import tensorflow.compat.v1 as tf

from ...comm.export_tasks import MODEL_VERSION_OUTPUT
from ...comm.tensor_values import is_sparse, placeholders
from .model_params import parameters
from .rerank_model import PRETRAINED_VECTOR_COLLECTION, model_fn


def synthetic_pretrained_tables(pretrained_vector_dims):
    """Deterministic small unit-norm tables (row 0 = zeros) for export parity verification."""
    tables = {}
    for name, dim in sorted(pretrained_vector_dims.items()):
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        mat = np.zeros((3, int(dim)), dtype=np.float32)
        raw = rng.standard_normal((2, int(dim))).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        mat[1:] = raw
        tables[name] = mat
    return tables


def expand_pretrained_batches(batches, model_config, tables):
    """Expand EVAL content_index batches into PREDICT direct-vector batches."""
    expanded = []
    pretrained_map = model_config.get("pretrained_embed_name") or {}
    groups = [
        group
        for group in model_config.get("input_features", {}).values()
        if group.get("input_type") == "pretrained_vector"
    ]
    for batch in batches:
        out = {g: dict(fields) for g, fields in batch.items()}
        for group in groups:
            source = out[group["from"]]
            cidx = np.asarray(source["content_index"], dtype=np.int32)
            dict_names = group.get("pretrained_dictionaries")
            if dict_names is None:
                dict_names = []
                for feat in group["features"]:
                    mapped = pretrained_map.get(feat)
                    if isinstance(mapped, str):
                        dict_names.append(mapped)
                    elif isinstance(mapped, list):
                        dict_names.extend(mapped)
                    else:
                        dict_names.append(feat)
            for dict_name in dict_names:
                source[dict_name] = tables[dict_name][cidx]
            source["content_present"] = (cidx > 0).astype(np.float32)
        expanded.append(out)
    return expanded


def wire_values(values, widths):
    """Preserve explicit zero/empty entries with separate per-row lengths."""
    result = {group: dict(fields) for group, fields in values.items()}
    for group, fields in values.items():
        for name, value in fields.items():
            if not is_sparse(value):
                continue
            width = widths[name]
            if value.dense_shape[1] > width:
                raise ValueError("serving array width exceeded: " + name)
            count = int(value.dense_shape[0])
            lengths = np.bincount(value.indices[:, 0], minlength=count).astype(np.int64)
            expected = np.concatenate([np.arange(n) for n in lengths])
            if not np.array_equal(value.indices[:, 1], expected):
                raise ValueError("serving arrays must have contiguous row coordinates")
            dense = np.full(
                (count, width),
                "" if value.values.dtype.kind in "USO" else 0,
                dtype=value.values.dtype,
            )
            dense[tuple(value.indices.T)] = value.values
            result[group][name] = dense
            result[group][name + "__length"] = lengths
    return result


def build(
    config,
    vocabs,
    values,
    mode,
    *,
    dtypes=None,
    widths=None,
    pretrained_vector_shapes=None,
    histories=None,
):
    # Initializer nodes remain in SavedModel even though checkpoint values are restored.
    random.seed(0)
    np.random.seed(0)
    tf.set_random_seed(0)
    inputs = placeholders(values if widths is None else wire_values(values, widths))
    graph_inputs = {group: dict(fields) for group, fields in inputs.items()}
    if widths is not None:
        for group, fields in values.items():
            for name, value in fields.items():
                if not is_sparse(value):
                    continue
                dense = inputs[group][name]
                dense.set_shape([None, widths[name]])
                lengths = inputs[group][name + "__length"]
                checks = [
                    tf.assert_greater_equal(lengths, tf.zeros_like(lengths)),
                    tf.assert_less_equal(lengths, tf.cast(widths[name], tf.int64)),
                    tf.assert_equal(tf.shape(dense)[0], tf.shape(lengths)[0]),
                ]
                with tf.control_dependencies(checks):
                    indices = tf.where(tf.sequence_mask(lengths, widths[name]))
                    graph_inputs[group][name] = tf.SparseTensor(
                        indices,
                        tf.gather_nd(dense, indices),
                        tf.stack([tf.shape(dense, out_type=tf.int64)[0], tf.reduce_max(lengths)]),
                    )
                graph_inputs[group].pop(name + "__length")
    params = parameters(config, vocabs, dtypes=dtypes, histories=histories)
    if pretrained_vector_shapes:
        params.pretrained_vector_shapes = dict(pretrained_vector_shapes)
    with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
        result = model_fn(graph_inputs, None, mode, params)
    return inputs, result["predictions"]


def feed(inputs, values):
    return {
        tensor: values[group][name]
        for group, fields in inputs.items()
        for name, tensor in fields.items()
    }


def reachable_inputs(outputs, inputs):
    pending = [tensor.op for tensor in outputs.values()]
    seen = set()
    while pending:
        op = pending.pop()
        if op in seen:
            continue
        seen.add(op)
        pending.extend(t.op for t in op.inputs)
        pending.extend(op.control_inputs)
    return {
        f"{group}__{name}": tensor
        for group, fields in inputs.items()
        for name, tensor in fields.items()
        if tensor.op in seen
    }


def export(
    config,
    vocabs,
    checkpoint,
    output,
    batches,
    tasks,
    forbidden,
    namespace,
    *,
    serving_version_signature=None,
    input_layout=None,
    pretrained_vector_dims=None,
):
    tf.disable_eager_execution()
    options = tf.ConfigProto(
        device_count={"GPU": 0},
        intra_op_parallelism_threads=config["intra_op_threads"],
        inter_op_parallelism_threads=config["inter_op_threads"],
    )
    pv_tables = (
        synthetic_pretrained_tables(pretrained_vector_dims) if pretrained_vector_dims else {}
    )
    pv_shapes = {name: list(mat.shape) for name, mat in pv_tables.items()} if pv_tables else None
    predict_batches = (
        expand_pretrained_batches(batches, config["model"], pv_tables) if pv_tables else batches
    )
    references = []
    with tf.Graph().as_default():
        inputs, predictions = build(
            config["model"],
            vocabs,
            batches[0],
            tf.estimator.ModeKeys.EVAL,
            dtypes=config.get("dtypes"),
            pretrained_vector_shapes=pv_shapes,
            histories=config.get("histories", {}),
        )
        saver = tf.train.Saver()
        with tf.Session(config=options) as session:
            session.run([tf.global_variables_initializer(), tf.tables_initializer()])
            saver.restore(session, str(checkpoint / "model"))
            for var in tf.get_collection(PRETRAINED_VECTOR_COLLECTION):
                dict_name = var.name.split("/")[-1].split(":")[0]
                session.run(tf.assign(var, pv_tables[dict_name]))
            for values in batches:
                references.append(
                    session.run({k: predictions[k] for k in tasks}, feed(inputs, values))
                )
    with tf.Graph().as_default():
        inputs, predictions = build(
            config["model"],
            vocabs,
            predict_batches[0],
            tf.estimator.ModeKeys.PREDICT,
            dtypes=config.get("dtypes"),
            widths=input_layout["array_widths"] if input_layout is not None else None,
            pretrained_vector_shapes=pv_shapes,
            histories=config.get("histories", {}),
        )
        outputs = {k: predictions[k] for k in tasks}
        signature_inputs = reachable_inputs(outputs, inputs)
        if any(
            tensor is inputs["item"].get(name)
            for tensor in signature_inputs.values()
            for name in forbidden
        ):
            raise ValueError("prediction depends on a label/audit-only input")
        if any(
            op.type in {"PyFunc", "PyFuncStateless", "EagerPyFunc"}
            for op in tf.get_default_graph().get_operations()
        ):
            raise ValueError("Python callbacks cannot be exported")
        saver = tf.train.Saver()
        with tf.Session(config=options) as session:
            session.run([tf.global_variables_initializer(), tf.tables_initializer()])
            saver.restore(session, str(checkpoint / "model"))
            builder = tf.saved_model.builder.SavedModelBuilder(str(output))
            predict_signature = tf.saved_model.signature_def_utils.predict_signature_def
            signatures = {"serving_default": predict_signature(signature_inputs, outputs)}
            if serving_version_signature:
                serving_outputs = {
                    **outputs,
                    MODEL_VERSION_OUTPUT: tf.constant([namespace], dtype=tf.string),
                }
                signatures[serving_version_signature] = predict_signature(
                    signature_inputs, serving_outputs
                )
            builder.add_meta_graph_and_variables(
                session,
                [tf.saved_model.tag_constants.SERVING],
                signature_def_map=signatures,
                main_op=tf.tables_initializer(),
            )
            builder.save()
            schema = {
                "inputs": {
                    k: {"dtype": v.dtype.name, "shape": v.shape.as_list(), "tensor": v.name}
                    for k, v in signature_inputs.items()
                },
                "outputs": {
                    k: {"dtype": v.dtype.name, "shape": v.shape.as_list(), "tensor": v.name}
                    for k, v in outputs.items()
                },
            }
        keys = {
            key: next(
                (g, n) for g, fields in inputs.items() for n, t in fields.items() if t is tensor
            )
            for key, tensor in signature_inputs.items()
        }
    for key, (group, field) in keys.items():
        schema["inputs"][key].update(source_group=group, source_field=field)
        if input_layout is not None:
            lengths = field.endswith("__length")
            raw = field.removesuffix("__length") if lengths else field
            if raw in input_layout["array_widths"]:
                schema["inputs"][key].update(
                    source_field=raw,
                    component="lengths" if lengths else "values",
                    width=input_layout["array_widths"][raw],
                )
    # StaticHashTable generates UUID shared names. Canonicalize only the exported
    # graph, scoped by immutable model version, then verify the rewritten artifact.
    from tensorflow.core.protobuf.saved_model_pb2 import SavedModel

    protobuf = SavedModel()
    protobuf.ParseFromString((output / "saved_model.pb").read_bytes())
    for meta_graph in protobuf.meta_graphs:
        groups = {}
        for node in meta_graph.graph_def.node:
            if node.op in {"HashTableV2", "HashTable"}:
                groups.setdefault(node.attr["shared_name"].s, []).append(node)
        for nodes in groups.values():
            resource = (
                hashlib.sha256((namespace + min(n.name for n in nodes)).encode())
                .hexdigest()
                .encode()
            )
            for node in nodes:
                node.attr["shared_name"].s = resource
    (output / "saved_model.pb").write_bytes(protobuf.SerializeToString(deterministic=True))
    with tf.Graph().as_default(), tf.Session(config=options) as session:
        meta = tf.saved_model.loader.load(
            session, [tf.saved_model.tag_constants.SERVING], str(output)
        )
        signature = meta.signature_def[serving_version_signature or "serving_default"]
        graph = tf.get_default_graph()
        for values, expected in zip(predict_batches, references):
            if input_layout is not None:
                values = wire_values(values, input_layout["array_widths"])
            actual = session.run(
                {k: graph.get_tensor_by_name(v.name) for k, v in signature.outputs.items()},
                {
                    graph.get_tensor_by_name(signature.inputs[k].name): values[g][n]
                    for k, (g, n) in keys.items()
                },
            )
            for name in tasks:
                if not np.isfinite(actual[name]).all():
                    raise ValueError("nonfinite exported predictions")
                np.testing.assert_allclose(actual[name], expected[name], rtol=1e-6, atol=1e-7)
            if serving_version_signature and actual[MODEL_VERSION_OUTPUT].tolist() != [
                namespace.encode()
            ]:
                raise ValueError("exported serving model version differs")
    return schema
