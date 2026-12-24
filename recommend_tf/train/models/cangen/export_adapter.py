"""Cangen dual-tower checkpoint export adapter (User SavedModel + full-catalog Item NPZ).

Exports from a single sealed checkpoint:
  1. Pure User-tower TensorFlow SavedModel (zero item/label reachable inputs).
  2. Full-catalog ``item_embeddings.npz`` inferred with the exact same checkpoint
     and frozen ``feature-state``.
  3. Six fail-closed engineering integrity gates (G1-G6) before sealing.
"""

import hashlib
import random

import numpy as np
import tensorflow.compat.v1 as tf

from ...comm.datasvr.prepared import organize, tensor_batch
from ...comm.export_tasks import MODEL_VERSION_OUTPUT
from ...comm.tensor_values import placeholders
from . import dense_utils
from .cangen_model import _build_group_inputs, _subset_params, model_fn, transform_features
from .model_params import parameters

PREDICT = tf.estimator.ModeKeys.PREDICT
EVAL = tf.estimator.ModeKeys.EVAL

L2_NORM_TOL = 1e-4
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-5


def _filter_batch_for_params(batch, sub_params, raw_fields_allowed):
    """Keep only groups and fields needed by a single tower's sub_params."""
    active_groups = {"item", *(g["from"] for g in sub_params.input_features.values())}
    filtered = {}
    for group, fields in batch.items():
        if group not in active_groups:
            continue
        if group == "item":
            sub = {k: v for k, v in fields.items() if k in raw_fields_allowed}
            if sub:
                filtered[group] = sub
        else:
            filtered[group] = dict(fields)
    return filtered


def _tower_raw_fields(config, tower_inputs, role_allowed):
    """Collect all raw fields belonging to the requested tower role."""
    roles = config["feature_roles"]
    fields = {name for name, role in roles.items() if role == role_allowed}
    for gname in tower_inputs:
        group = config["input_features"][gname]
        for fname in group["features"]:
            if roles.get(fname) == role_allowed:
                fields.add(fname)
        if "weight_feature" in group:
            fields.add(group["weight_feature"])
    return fields


def _feed(inputs, values):
    return {
        tensor: values[group][name]
        for group, fields in inputs.items()
        for name, tensor in fields.items()
    }


def _reachable_inputs(outputs, inputs):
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


def _build_user_tower_graph(config, vocabs, sample_values, tasks, *, dtypes=None):
    random.seed(0)
    np.random.seed(0)
    tf.set_random_seed(0)
    params = parameters(config, vocabs, dtypes=dtypes)
    user_trans = getattr(params, "user_transformations", [])
    user_params = _subset_params(params, params.user_tower_inputs, user_trans)
    user_fields = _tower_raw_fields(config, params.user_tower_inputs, "user")
    user_sample = _filter_batch_for_params(sample_values, user_params, user_fields)
    inputs = placeholders(user_sample)
    with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
        transformed = transform_features(inputs, user_params)
        user_inputs, _ = _build_group_inputs(transformed, EVAL, user_params)
        user_share = getattr(params, "user_share_bottom", True)
        xu_shared = None
        if user_share:
            with tf.variable_scope("core_user_model", reuse=tf.AUTO_REUSE):
                xu_shared = dense_utils.user_tower(PREDICT, params, user_inputs)
        outputs = {}
        for task in tasks:
            head = params.tasks[task]
            if user_share:
                xu = xu_shared
            else:
                with tf.variable_scope(f"core_user_model_{task}", reuse=tf.AUTO_REUSE):
                    xu = dense_utils.user_tower(PREDICT, params, user_inputs)
            with tf.variable_scope(f"target_layer_{task}", reuse=tf.AUTO_REUSE):
                with tf.variable_scope("user", reuse=tf.AUTO_REUSE):
                    outputs[task] = dense_utils.dnn_layer(
                        head["user_projection"], xu, PREDICT, task + "_user"
                    )
    return inputs, outputs, params


def _build_item_tower_graph(config, vocabs, sample_values, tasks, *, dtypes=None):
    random.seed(0)
    np.random.seed(0)
    tf.set_random_seed(0)
    params = parameters(config, vocabs, dtypes=dtypes)
    item_trans = getattr(params, "item_transformations", [])
    item_params = _subset_params(params, params.item_tower_inputs, item_trans)
    item_fields = _tower_raw_fields(config, params.item_tower_inputs, "item")
    item_sample = _filter_batch_for_params(sample_values, item_params, item_fields)
    inputs = placeholders(item_sample)
    with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
        transformed = transform_features(inputs, item_params)
        item_inputs, _ = _build_group_inputs(transformed, EVAL, item_params)
        item_share = getattr(params, "item_share_bottom", True)
        xi_shared = None
        if item_share:
            with tf.variable_scope("core_item_model", reuse=tf.AUTO_REUSE):
                xi_shared = dense_utils.item_tower(PREDICT, params, item_inputs)
        outputs = {}
        for task in tasks:
            head = params.tasks[task]
            if item_share:
                xi = xi_shared
            else:
                with tf.variable_scope(f"core_item_model_{task}", reuse=tf.AUTO_REUSE):
                    xi = dense_utils.item_tower(PREDICT, params, item_inputs)
            with tf.variable_scope(f"target_layer_{task}", reuse=tf.AUTO_REUSE):
                if head.get("item_projection") is not None:
                    with tf.variable_scope("item", reuse=tf.AUTO_REUSE):
                        outputs[task] = dense_utils.dnn_layer(
                            head["item_projection"], xi, PREDICT, task + "_item"
                        )
                else:
                    outputs[task] = xi
    return inputs, outputs, item_params


def _expects_l2(layer_spec):
    if not isinstance(layer_spec, dict):
        return False
    norms = layer_spec.get("norms") or []
    return bool(norms) and norms[-1] == "l2"


def _check_l2_norms(arr, label):
    norms = np.linalg.norm(arr, axis=-1)
    max_err = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
    if not np.isfinite(max_err) or max_err > L2_NORM_TOL:
        raise ValueError(
            f"L2 norm gate failed for {label}: max|norm-1|={max_err:.6g} > {L2_NORM_TOL}"
        )
    return max_err


def _deterministic_top_k(scores_row, drama_ids, k):
    """Exact O(N + k log k) Top-K with deterministic ascending drama_id tie-breaking.

    Assumes ``drama_ids`` is strictly ascending (enforced by G3).
    """
    n = len(drama_ids)
    k = min(k, n)
    if k <= 0:
        return []
    if k == n:
        order = sorted(range(n), key=lambda i: (-float(scores_row[i]), int(drama_ids[i])))
        return [(int(drama_ids[i]), float(scores_row[i])) for i in order]
    thr = np.partition(scores_row, n - k)[n - k]
    above = np.flatnonzero(scores_row > thr)
    order = sorted(above.tolist(), key=lambda i: (-float(scores_row[i]), int(drama_ids[i])))
    rem = k - len(order)
    if rem > 0:
        tied = np.flatnonzero(scores_row == thr)[:rem]
        order.extend(tied.tolist())
    return [(int(drama_ids[i]), float(scores_row[i])) for i in order[:k]]


def _organize_catalog_batches(catalog_rows, config, item_params, item_raw_fields, batch_size):
    defaults = config["dataset_config"]["feature_default_values"]
    histories = config.get("histories", {})
    item_dtypes = {k: v for k, v in config["dtypes"].items() if k in item_raw_fields}
    batches = []
    for start in range(0, len(catalog_rows), batch_size):
        chunk = catalog_rows[start : start + batch_size]
        organized = [
            organize(dict(row), defaults, item_params.input_features, histories) for row in chunk
        ]
        batches.append(tensor_batch(organized, item_params, item_dtypes))
    return batches


def export_cangen(
    runtime_config,
    full_config,
    vocabs,
    checkpoint,
    saved_model_dir,
    npz_path,
    synthetic_batches,
    catalog_rows,
    tasks,
    forbidden,
    namespace,
    *,
    serving_version_signature=None,
    min_item_count=1,
    max_drop_ratio=0.2,
    previous_item_count=None,
    item_batch_size=2048,
):
    """Export pure User SavedModel + full-catalog Item NPZ and run G1-G6 integrity gates."""
    tf.disable_eager_execution()
    task_names = list(tasks)
    if not task_names:
        raise ValueError("cangen export requires at least one task")
    if not catalog_rows:
        raise ValueError("cangen export requires non-empty catalog_rows")

    options = tf.ConfigProto(
        device_count={"GPU": 0},
        intra_op_parallelism_threads=runtime_config["intra_op_threads"],
        inter_op_parallelism_threads=runtime_config["inter_op_threads"],
    )

    # Step 0: Reference EVAL embeddings from full cangen model_fn on synthetic batches.
    eval_user_refs = []
    eval_item_refs = []
    with tf.Graph().as_default():
        random.seed(0)
        np.random.seed(0)
        tf.set_random_seed(0)
        full_inputs = placeholders(synthetic_batches[0])
        full_params = parameters(
            runtime_config["model"], vocabs, dtypes=runtime_config.get("dtypes")
        )
        with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
            # Use PREDICT mode so candidate queue is bypassed and row item/user towers evaluate cleanly.
            full_res = model_fn(full_inputs, None, PREDICT, full_params)
        saver = tf.train.Saver()
        with tf.Session(config=options) as sess:
            sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
            saver.restore(sess, str(checkpoint / "model"))
            user_fetches = {t: full_res["embeddings"][t]["user_embeddings"] for t in task_names}
            item_fetches = {t: full_res["embeddings"][t]["item_embeddings"] for t in task_names}
            for values in synthetic_batches:
                fd = _feed(full_inputs, values)
                eval_user_refs.append(sess.run(user_fetches, fd))
                eval_item_refs.append(sess.run(item_fetches, fd))

    # Step 1: Build & export pure User-tower SavedModel (Graph 1).
    item_role_fields = {
        name for name, role in runtime_config["model"]["feature_roles"].items() if role != "user"
    }
    disallowed_user_fields = set(forbidden) | item_role_fields

    with tf.Graph().as_default():
        user_inputs, user_outputs, params = _build_user_tower_graph(
            runtime_config["model"],
            vocabs,
            synthetic_batches[0],
            task_names,
            dtypes=runtime_config.get("dtypes"),
        )
        signature_inputs = _reachable_inputs(user_outputs, user_inputs)
        if not signature_inputs:
            raise ValueError("user tower has no reachable inputs")
        for key, tensor in signature_inputs.items():
            for name in disallowed_user_fields:
                if tensor is user_inputs.get("item", {}).get(name):
                    raise ValueError(f"user tower depends on non-user/forbidden input: {name}")
        if any(
            op.type in {"PyFunc", "PyFuncStateless", "EagerPyFunc"}
            for op in tf.get_default_graph().get_operations()
        ):
            raise ValueError("Python callbacks cannot be exported")

        saver = tf.train.Saver()
        with tf.Session(config=options) as sess:
            sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
            saver.restore(sess, str(checkpoint / "model"))
            builder = tf.saved_model.builder.SavedModelBuilder(str(saved_model_dir))
            predict_sig = tf.saved_model.signature_def_utils.predict_signature_def
            signatures = {"serving_default": predict_sig(signature_inputs, user_outputs)}
            if serving_version_signature:
                serving_outputs = {
                    **user_outputs,
                    MODEL_VERSION_OUTPUT: tf.constant([namespace], dtype=tf.string),
                }
                signatures[serving_version_signature] = predict_sig(
                    signature_inputs, serving_outputs
                )
            builder.add_meta_graph_and_variables(
                sess,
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
                    for k, v in user_outputs.items()
                },
            }
        input_keys = {
            key: next(
                (g, n)
                for g, fields in user_inputs.items()
                for n, t in fields.items()
                if t is tensor
            )
            for key, tensor in signature_inputs.items()
        }

    for key, (group, field) in input_keys.items():
        schema["inputs"][key].update(source_group=group, source_field=field)

    # Canonicalize StaticHashTable UUID shared names for deterministic saved_model.pb bytes.
    from tensorflow.core.protobuf.saved_model_pb2 import SavedModel

    protobuf = SavedModel()
    protobuf.ParseFromString((saved_model_dir / "saved_model.pb").read_bytes())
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
    (saved_model_dir / "saved_model.pb").write_bytes(protobuf.SerializeToString(deterministic=True))

    # G5 (User SavedModel Parity) + G1/G2 on synthetic user embeddings.
    saved_user_outputs = []
    max_user_parity_err = 0.0
    user_l2_errors = {}
    with tf.Graph().as_default(), tf.Session(config=options) as sess:
        meta = tf.saved_model.loader.load(
            sess, [tf.saved_model.tag_constants.SERVING], str(saved_model_dir)
        )
        sig = meta.signature_def[serving_version_signature or "serving_default"]
        graph = tf.get_default_graph()
        for values, expected in zip(synthetic_batches, eval_user_refs):
            actual = sess.run(
                {k: graph.get_tensor_by_name(v.name) for k, v in sig.outputs.items()},
                {
                    graph.get_tensor_by_name(sig.inputs[k].name): values[g][n]
                    for k, (g, n) in input_keys.items()
                },
            )
            for t in task_names:
                arr = np.asarray(actual[t], dtype=np.float32)
                if not np.isfinite(arr).all():
                    raise ValueError(f"G1 FINITE_VALUES failed: non-finite user embedding for {t}")
                diff = float(np.max(np.abs(arr - np.asarray(expected[t], dtype=np.float32))))
                max_user_parity_err = max(max_user_parity_err, diff)
                np.testing.assert_allclose(arr, expected[t], rtol=PARITY_RTOL, atol=PARITY_ATOL)
                if _expects_l2(params.tasks[t].get("user_projection")):
                    err = _check_l2_norms(arr, f"user/{t}")
                    user_l2_errors[t] = max(user_l2_errors.get(t, 0.0), err)
            if serving_version_signature and actual[MODEL_VERSION_OUTPUT].tolist() != [
                namespace.encode()
            ]:
                raise ValueError("exported serving model version differs")
            saved_user_outputs.append(
                {t: np.asarray(actual[t], dtype=np.float32) for t in task_names}
            )

    # Step 2: Build pure Item-tower graph (Graph 2), verify parity, and infer full catalog.
    candidate_key = params.candidate_key
    expected_drama_ids = [int(row[candidate_key]) for row in catalog_rows]
    if any(did <= 0 for did in expected_drama_ids):
        raise ValueError("G3 FULL_CATALOG_COVERAGE failed: non-positive drama_id")
    if len(set(expected_drama_ids)) != len(expected_drama_ids):
        raise ValueError("G3 FULL_CATALOG_COVERAGE failed: duplicate drama_id")
    if expected_drama_ids != sorted(expected_drama_ids):
        raise ValueError("G3 FULL_CATALOG_COVERAGE failed: catalog_rows must be sorted ascending")

    item_count = len(expected_drama_ids)
    if item_count < min_item_count:
        raise ValueError(
            f"G4 ITEM_COUNT_FLOOR_AND_DROP failed: {item_count} < min_item_count {min_item_count}"
        )
    if previous_item_count is not None and item_count < previous_item_count * (
        1.0 - max_drop_ratio
    ):
        raise ValueError(
            f"G4 ITEM_COUNT_FLOOR_AND_DROP failed: {item_count} dropped below previous {previous_item_count}"
        )

    item_l2_errors = {}
    max_item_parity_err = 0.0
    catalog_embs = {t: [] for t in task_names}

    with tf.Graph().as_default():
        item_inputs, item_outputs, item_params = _build_item_tower_graph(
            runtime_config["model"],
            vocabs,
            synthetic_batches[0],
            task_names,
            dtypes=runtime_config.get("dtypes"),
        )
        item_fields = _tower_raw_fields(
            runtime_config["model"], item_params.item_tower_inputs, "item"
        )
        item_batches = _organize_catalog_batches(
            catalog_rows, full_config, item_params, item_fields, item_batch_size
        )
        saver = tf.train.Saver()
        with tf.Session(config=options) as sess:
            sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
            saver.restore(sess, str(checkpoint / "model"))

            # Verify item-tower graph parity on synthetic batches.
            for values, expected in zip(synthetic_batches, eval_item_refs):
                actual = sess.run(item_outputs, _feed(item_inputs, values))
                for t in task_names:
                    arr = np.asarray(actual[t], dtype=np.float32)
                    diff = float(np.max(np.abs(arr - np.asarray(expected[t], dtype=np.float32))))
                    max_item_parity_err = max(max_item_parity_err, diff)
                    np.testing.assert_allclose(arr, expected[t], rtol=PARITY_RTOL, atol=PARITY_ATOL)

            # Infer full catalog embeddings.
            for batch in item_batches:
                actual = sess.run(item_outputs, _feed(item_inputs, batch))
                for t in task_names:
                    catalog_embs[t].append(np.asarray(actual[t], dtype=np.float32))

    drama_ids_arr = np.asarray(expected_drama_ids, dtype=np.int64)
    final_embs = {}
    emb_dims = set()
    for t in task_names:
        mat = np.ascontiguousarray(np.concatenate(catalog_embs[t], axis=0), dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != item_count:
            raise ValueError(
                f"G3 FULL_CATALOG_COVERAGE failed: shape mismatch for {t}: {mat.shape}"
            )
        if not np.isfinite(mat).all():
            raise ValueError(f"G1 FINITE_VALUES failed: non-finite item embedding for {t}")
        head = params.tasks[t]
        item_layer = head.get("item_projection") or runtime_config["model"]["item_tower_layer"]
        if _expects_l2(item_layer):
            item_l2_errors[t] = _check_l2_norms(mat, f"item/{t}")
        final_embs[t] = mat
        emb_dims.add(int(mat.shape[1]))

    if len(emb_dims) != 1:
        raise ValueError(f"all exported cangen tasks must share one embedding_dim, got {emb_dims}")
    embedding_dim = emb_dims.pop()

    # Save deterministic uncompressed NPZ (drama_ids + emb_<task>).
    npz_payload = {"drama_ids": drama_ids_arr}
    for t in task_names:
        npz_payload[f"emb_{t}"] = final_embs[t]
    np.savez(str(npz_path), **npz_payload)

    # G6: End-to-end retrieval probe parity (re-loaded NPZ + SavedModel user emb vs EVAL user emb).
    probe_k = min(10, item_count)
    max_probe_score_err = 0.0
    with np.load(str(npz_path), allow_pickle=False) as loaded:
        reloaded_ids = loaded["drama_ids"]
        if not np.array_equal(reloaded_ids, drama_ids_arr):
            raise ValueError("G3 FULL_CATALOG_COVERAGE failed: reloaded drama_ids differ")
        for u_saved_batch, u_eval_batch in zip(saved_user_outputs, eval_user_refs):
            for t in task_names:
                mat = loaded[f"emb_{t}"]
                s_saved = np.matmul(u_saved_batch[t], mat.T)
                s_eval = np.matmul(np.asarray(u_eval_batch[t], dtype=np.float32), final_embs[t].T)
                if not np.isfinite(s_saved).all():
                    raise ValueError(
                        f"G6 END_TO_END_RETRIEVAL_PROBE failed: non-finite scores for {t}"
                    )
                err = float(np.max(np.abs(s_saved - s_eval)))
                max_probe_score_err = max(max_probe_score_err, err)
                if err > PARITY_ATOL:
                    raise ValueError(
                        f"G6 END_TO_END_RETRIEVAL_PROBE failed for {t}: max_err={err:.6g}"
                    )
                for row_idx in range(s_saved.shape[0]):
                    top_saved = _deterministic_top_k(s_saved[row_idx], reloaded_ids, probe_k)
                    top_eval = _deterministic_top_k(s_eval[row_idx], drama_ids_arr, probe_k)
                    if [d for d, _ in top_saved] != [d for d, _ in top_eval]:
                        # Allow tie-break swap only if scores are within PARITY_ATOL.
                        saved_scores = [sc for _, sc in top_saved]
                        eval_scores = [sc for _, sc in top_eval]
                        np.testing.assert_allclose(
                            saved_scores, eval_scores, rtol=PARITY_RTOL, atol=PARITY_ATOL
                        )

    schema.update(
        model_type="cangen",
        tasks=task_names,
        embedding_dim=embedding_dim,
    )
    gates_report = {
        "FINITE_VALUES": {"passed": True},
        "L2_NORM_BOUND": {
            "passed": True,
            "tolerance": L2_NORM_TOL,
            "user_max_abs_err": user_l2_errors,
            "item_max_abs_err": item_l2_errors,
        },
        "FULL_CATALOG_COVERAGE": {
            "passed": True,
            "item_count": item_count,
        },
        "ITEM_COUNT_FLOOR_AND_DROP": {
            "passed": True,
            "item_count": item_count,
            "min_item_count": min_item_count,
            "previous_item_count": previous_item_count,
            "max_drop_ratio": max_drop_ratio,
        },
        "SAVED_MODEL_PARITY": {
            "passed": True,
            "tolerance": PARITY_ATOL,
            "user_max_abs_err": max_user_parity_err,
            "item_max_abs_err": max_item_parity_err,
        },
        "END_TO_END_RETRIEVAL_PROBE": {
            "passed": True,
            "probe_k": probe_k,
            "max_score_abs_err": max_probe_score_err,
        },
    }
    return schema, gates_report
