"""Finite CPU graph runtime; consumes frozen prepared input, not raw online data."""

import hashlib
import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

from ..models import resolve_model
from ..models.rerank.rerank_model import PRETRAINED_VECTOR_COLLECTION
from . import timing
from .common_utils import MaskedID
from .datasvr.content_delivery import (
    CONTENT_VERSION_COLUMN,
    content_lookup_plan,
    load_daily_content_lookup,
    load_materialized_dictionaries,
    required_dictionaries,
)
from .datasvr.prepared import (
    batches,
    column_batches,
    digest,
    input_columns,
    rows,
    tensor_columns,
)
from .early_stop import EarlyStop, validate_early_stop
from .eval.metrics import Metrics
from .feature_utils import transform_features
from .input_pipeline import InputPipeline
from .input_pipeline import options as input_options
from .learning_rate import learning_rate_for_epoch, validate_schedules
from .selection import (
    build_selection_record,
    evaluate_selection,
    is_better,
    validate_selection,
)
from .sparse_pooling import validated_pair
from .tensor_values import feed as tensor_feed
from .tensor_values import placeholders


def timed_batches(*args, **kwargs):
    return timing.current().iterate("input", batches(*args, **kwargs))


@timing.measured("compute")
def timed_run(session, *args, **kwargs):
    return session.run(*args, **kwargs)


def seed_graph(seed):
    """Seed Python-backed Keras initializers as well as NumPy and graph RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.set_random_seed(seed)


def source_identity():
    root = Path(__file__).resolve().parents[2]
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            root / "history_values.py",
            *(root / "train").rglob("*.py"),
            *(root / "train").rglob("*.schema.*"),
        ]
        if "tests" not in p.parts
    }
    lock = root / "uv.lock"
    return {
        "source_digest": digest(sources),
        "lock_digest": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
    }


@timing.measured("feed")
def feed(place, values):
    return tensor_feed(place, values)


def _pretrained_assign_ops(vectors):
    if not vectors:
        return []
    ops = []
    seen = set()
    for var in tf.get_collection(PRETRAINED_VECTOR_COLLECTION):
        dict_name = var.op.name.rsplit("/", 1)[-1]
        if dict_name not in vectors:
            raise ValueError(f"Unexpected pretrained vector variable: {var.op.name}")
        ph = tf.placeholder(tf.float32, shape=vectors[dict_name].shape, name=f"init_{dict_name}")
        ops.append((tf.assign(var, ph), ph, vectors[dict_name]))
        seen.add(dict_name)
    missing = set(vectors) - seen
    if missing:
        raise ValueError(f"Pretrained vector variables not found in graph: {sorted(missing)}")
    return ops


def _init_pretrained_vectors(sess, ops):
    for assign_op, ph, array in ops:
        sess.run(assign_op, {ph: array})


@timing.measured("vocabulary")
def fit_vocabulary(
    prepared,
    identity,
    params,
    dtypes,
    batch_size,
    transform=transform_features,
    extra_state=None,
    *,
    content_lookup=None,
):
    keys = {}
    types = {}
    collector = extra_state(params) if extra_state is not None else None
    content_plan = content_lookup_plan(params) if content_lookup is not None else None
    source = column_batches(prepared, identity, input_columns(params, dtypes), batch_size)
    first = next(source)
    values = tensor_columns(first, params, dtypes)
    if content_lookup is not None:
        content_lookup.enrich_batch(values, params, plan=content_plan)
    with tf.Graph().as_default():
        ph = placeholders(values)
        transformed = transform(ph, params)
        fetch = {}
        for name, group in params.input_features.items():
            if group["input_type"] != "embed":
                continue
            value_ids = [
                field
                for field in group.get("value_features", [])
                if field in params.embed_name
                and params.embed_name[field] not in params.indexed_sizes
            ]
            for field in group["features"] + value_ids:
                table = params.embed_name[field]
                value = transformed[group["from"]][field]
                if group.get("pooling") == "weighted_sum":
                    value, _ = validated_pair(
                        value, transformed[group["from"]][group["weight_feature"]]
                    )
                    value = value.values
                elif group.get("history_pooling"):
                    length = transformed[group["from"]]["length"]
                    if isinstance(value, MaskedID):
                        valid = tf.sequence_mask(length, tf.shape(value.ids)[1]) & value.valid
                        value = tf.boolean_mask(value.ids, valid)
                    else:
                        value = tf.boolean_mask(value, tf.sequence_mask(length, tf.shape(value)[1]))
                if field in value_ids:
                    if not value.dtype.is_integer:
                        raise ValueError("History vocabulary requires integer IDs: " + field)
                    if value.shape.ndims == 2:
                        value = tf.boolean_mask(value, value > 0)
                    value = tf.cast(value, tf.int64)
                fetch[name + "/" + field] = value
                dtype = value.dtype.name
                if table in types and types[table] != dtype:
                    raise ValueError("Shared vocabulary dtype conflict")
                types[table] = dtype
                keys.setdefault(table, set())
        extra_fetch = collector.register(transformed) if collector is not None else None
        run_fetch = {"vocab": fetch, "extra": extra_fetch} if extra_fetch else fetch
        with tf.Session() as sess:
            import itertools

            for batch in itertools.chain([first], source):
                values = tensor_columns(batch, params, dtypes)
                if content_lookup is not None:
                    content_lookup.enrich_batch(values, params, plan=content_plan)
                out = sess.run(run_fetch, feed(ph, values))
                vocab_out = out["vocab"] if extra_fetch else out
                for path, arr in vocab_out.items():
                    name, field = path.split("/", 1)
                    keys[params.embed_name[field]].update(np.asarray(arr).reshape(-1).tolist())
                if extra_fetch:
                    collector.update(out["extra"])

    def normalize(x):
        return x.decode() if isinstance(x, bytes) else x

    result = {
        name: {"dtype": types[name], "keys": sorted(normalize(x) for x in values)}
        for name, values in keys.items()
    }
    if collector is not None:
        result.update(collector.finalize())
    return result


@timing.measured("training")
def run(config, prepared_root, output, resume=None, on_epoch=None, *, validate=True):
    input_options(config)
    early_options = validate_early_stop(config)
    early = EarlyStop(early_options) if early_options is not None else None
    selection_spec = validate_selection(config) if early is None else None
    if not validate and (early is not None or config.get("selection")):
        raise ValueError("validation split required for early_stop or selection")
    validate_schedules(config["model"], config["max_epochs"])
    tf.disable_eager_execution()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prepared_root = Path(prepared_root)
    ident = config["prepared_identity"]
    model = resolve_model(config.get("model_type", "rerank"))
    params = model.parameters(
        config["model"], dtypes=config["dtypes"], histories=config.get("histories", {})
    )
    dtypes = config["dtypes"]
    size = config["batch_size"]
    content_lookup = (
        load_daily_content_lookup(prepared_root / "content_vectors")
        if CONTENT_VERSION_COLUMN in dtypes
        else None
    )
    start = time.monotonic()
    print(json.dumps({"event": "fit_vocabulary_start"}), flush=True)
    vocabs = fit_vocabulary(
        prepared_root / "train",
        ident,
        params,
        dtypes,
        size,
        model.transform_features,
        extra_state=model.fit_extra_state,
        content_lookup=content_lookup,
    )
    vocabulary_seconds = time.monotonic() - start
    print(
        json.dumps({"event": "fit_vocabulary_complete", "seconds": vocabulary_seconds}), flush=True
    )
    params = model.parameters(
        config["model"], vocabs, dtypes=config["dtypes"], histories=config.get("histories", {})
    )
    dict_names = required_dictionaries(params)
    pretrained_vectors = (
        load_materialized_dictionaries(prepared_root / "content_vectors", dict_names)
        if dict_names
        else {}
    )
    params.pretrained_vector_shapes = {
        name: tuple(arr.shape) for name, arr in pretrained_vectors.items()
    }
    pipeline = InputPipeline(config, params, config["dtypes"], content_lookup=content_lookup)
    logical = digest({"config": config, "vocabs": vocabs, "source": source_identity()})
    (output / "feature-state.json").write_text(json.dumps(vocabs, sort_keys=True))
    first = next(
        batches(rows(prepared_root / "train", ident, columns=input_columns(params, dtypes)), size)
    )
    metrics = []
    start_epoch = 0
    best = None
    previous = Path(resume) if resume else None
    if previous:
        record = json.loads((previous / "checkpoint.json").read_text())
        if record["identity"] != logical:
            raise ValueError("Checkpoint identity mismatch")
        start_epoch = record["epoch"]
        best = record.get("best")
        if early is not None:
            if "early_stop" not in record:
                raise ValueError("Checkpoint is missing early-stop state")
            early = EarlyStop(early_options, record["early_stop"])
            best = early.best
        elif selection_spec is not None and best is not None:
            if selection_spec["kind"] == "recall_metrics":
                if any(
                    best.get(k) != selection_spec[k]
                    for k in ("metric", "mode", "aggregation", "tasks")
                ):
                    raise ValueError("Checkpoint recall selection metadata mismatch")
            elif "metric" in best:
                raise ValueError("Checkpoint selection kind mismatch")
    if early is not None:
        (output / "selection.json").write_text(
            json.dumps(
                best
                if best is not None
                else {"status": "unavailable", "reason": "missing_early_stop_metric"}
            )
        )
    elif selection_spec is not None:
        if best is not None:
            (output / "selection.json").write_text(json.dumps(best))
        elif previous is not None:
            reason = (
                "missing_recall_metric"
                if selection_spec["kind"] == "recall_metrics"
                else "missing_task_loss"
            )
            (output / "selection.json").write_text(
                json.dumps({"status": "unavailable", "reason": reason})
            )
    completed_epoch = start_epoch
    for epoch in range(start_epoch, config["max_epochs"]):
        if early is not None and early.stopped:
            break
        params.learning_rate = learning_rate_for_epoch(config["model"], epoch + 1)
        params.sparse_learning_rate = learning_rate_for_epoch(config["model"], epoch + 1, "sparse_")
        epoch_start = time.monotonic()
        # Rebuild each epoch so Finder stateful dropout has reproducible epoch-local RNG.
        # Trainable weights and optimizer slots are restored from the preceding checkpoint.
        with tf.Graph().as_default():
            seed_graph(config["seed"] + epoch)
            sample_values = pipeline.encode(first)
            train_adapter = (
                model.batch_adapter(
                    params, dtypes, config["seed"], epoch, tf.estimator.ModeKeys.TRAIN
                )
                if model.batch_adapter is not None
                else None
            )
            eval_adapter = (
                model.batch_adapter(
                    params, dtypes, config["seed"], epoch, tf.estimator.ModeKeys.EVAL
                )
                if model.batch_adapter is not None
                else None
            )
            ph = placeholders(
                eval_adapter(sample_values) if eval_adapter is not None else sample_values
            )
            with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
                train = model.model_fn(ph, None, tf.estimator.ModeKeys.TRAIN, params)
            with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
                evaluation = model.model_fn(ph, None, tf.estimator.ModeKeys.EVAL, params)
            pretrained_ops = _pretrained_assign_ops(pretrained_vectors)
            saver = tf.train.Saver()
            session = tf.ConfigProto(
                device_count={"GPU": 0},
                intra_op_parallelism_threads=config["intra_op_threads"],
                inter_op_parallelism_threads=config["inter_op_threads"],
            )
            with tf.Session(config=session) as sess:
                sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
                if previous:
                    saver.restore(sess, str(previous / "model"))
                _init_pretrained_vectors(sess, pretrained_ops)
                train_start = time.monotonic()
                graph_seconds = train_start - epoch_start
                sums = {name: 0.0 for name in params.tasks}
                denominators = {name: 0.0 for name in params.tasks}
                objective_sums = {}
                objective_batches = 0
                candidate_queue_seconds = 0.0
                with timing.current().span("train_epoch"):
                    with pipeline.batches(
                        timed_batches(
                            rows(
                                prepared_root / "train",
                                ident,
                                columns=input_columns(params, dtypes),
                                seed=config["seed"] + epoch,
                            ),
                            size,
                            config["seed"] + epoch,
                            config["shuffle_buffer_size"],
                            replacement=bool(config.get("data_sources")),
                        )
                    ) as encoded:
                        for values in encoded:
                            if train_adapter is not None:
                                queue_start = time.monotonic()
                                values = train_adapter(values)
                                candidate_queue_seconds += time.monotonic() - queue_start
                            result = timed_run(
                                sess,
                                {
                                    "losses": train["losses"],
                                    "step": train["train_op"],
                                    "objective": train["objective_losses"],
                                    "denominators": train["loss_denominators"],
                                },
                                feed(ph, values),
                            )
                            objective_batches += 1
                            for name, value in result["objective"].items():
                                objective_sums[name] = objective_sums.get(name, 0.0) + float(value)
                            if int(result["step"]) % 100 == 0:
                                print(
                                    json.dumps(
                                        {
                                            "event": "train_step",
                                            "epoch": epoch + 1,
                                            "step": int(result["step"]),
                                        }
                                    ),
                                    flush=True,
                                )
                            for name, value in result["losses"].items():
                                sums[name] += float(value) * result["denominators"][name]
                                denominators[name] += float(result["denominators"][name])

                validation_start = time.monotonic()
                train_seconds = validation_start - train_start
                valid = {name: 0.0 for name in params.tasks}
                valid_denominators = {name: 0.0 for name in params.tasks}
                if validate:
                    metric_path = output / f"metrics-{epoch + 1:04d}.sqlite"
                    accumulator = Metrics(metric_path, params.eval_tasks)
                    with timing.current().span("validation_epoch"):
                        with pipeline.batches(
                            timed_batches(
                                rows(
                                    prepared_root / "validation",
                                    ident,
                                    columns=input_columns(params, dtypes),
                                ),
                                size,
                            )
                        ) as encoded:
                            for values in encoded:
                                if eval_adapter is not None:
                                    values = eval_adapter(values)
                                result = timed_run(
                                    sess,
                                    {
                                        "losses": evaluation["losses"],
                                        "denominators": evaluation["loss_denominators"],
                                        "predictions": evaluation["predictions"],
                                        "metric_values": evaluation["metric_values"],
                                        "metric_predictions": evaluation.get(
                                            "metric_predictions", {}
                                        ),
                                    },
                                    feed(ph, values),
                                )
                                for name, value in result["losses"].items():
                                    valid[name] += float(value) * result["denominators"][name]
                                    valid_denominators[name] += float(result["denominators"][name])
                                    accumulator.add(
                                        name,
                                        result["predictions"][name],
                                        result["metric_values"][name],
                                        result.get("metric_predictions", {}).get(name),
                                    )
                        calculated = accumulator.finish()
                        accumulator.close()
                        metric_path.unlink()
                        recall_start = time.monotonic()
                        recall_metrics = (
                            model.recall_evaluator(
                                sess,
                                evaluation,
                                ph,
                                prepared_root / "validation",
                                pipeline,
                                params,
                                dtypes,
                                config,
                                "validation",
                                timed_batches_fn=timed_batches,
                            )
                            if model.recall_evaluator is not None
                            else None
                        )
                        recall_eval_seconds = (
                            time.monotonic() - recall_start if recall_metrics is not None else None
                        )
                    validation_seconds = time.monotonic() - validation_start
                else:
                    calculated = {}
                    recall_metrics = None
                    recall_eval_seconds = None
                    validation_seconds = 0.0
                stage_seconds = {
                    "graph_restore": graph_seconds,
                    "train_with_input": train_seconds,
                    "validation_with_input": validation_seconds,
                }
                if train_adapter is not None:
                    stage_seconds["candidate_queue"] = candidate_queue_seconds
                if recall_eval_seconds is not None:
                    stage_seconds["recall_eval"] = recall_eval_seconds
                record = {
                    "epoch": epoch + 1,
                    "train_objective_batch_mean": {
                        k: v / objective_batches for k, v in objective_sums.items()
                    },
                    "train_loss": {
                        k: v / denominators[k] if denominators[k] else None for k, v in sums.items()
                    },
                    "validation_loss": {
                        k: v / valid_denominators[k] if valid_denominators[k] else None
                        for k, v in valid.items()
                    },
                    "validation_metrics": calculated,
                    **(
                        {"validation_recall_metrics": recall_metrics}
                        if recall_metrics is not None
                        else {}
                    ),
                    "stage_seconds": stage_seconds,
                }
                record["learning_rate"] = params.learning_rate
                if params.sparse_optimizer:
                    record["sparse_learning_rate"] = params.sparse_learning_rate
                metrics.append(record)
                target = output / f"epoch-{epoch + 1:04d}"
                target.mkdir()
                with timing.current().span("checkpoint"):
                    saver.save(sess, str(target / "model"))
                empty_validation = (
                    validate
                    and bool(config.get("data_sources"))
                    and not any(
                        metric["rows"] for task in calculated.values() for metric in task.values()
                    )
                )
                if not validate:
                    best = {
                        "epoch": epoch + 1,
                        "checkpoint": str(target.resolve()),
                        "mode": "final_epoch",
                        "reason": "no_validation",
                    }
                    (output / "selection.json").write_text(json.dumps(best))
                elif empty_validation:
                    (output / "selection.json").write_text(
                        json.dumps(
                            {
                                "status": "unavailable",
                                "reason": "empty_validation",
                                "final_checkpoint": str(target.resolve()),
                                "epoch": epoch + 1,
                            }
                        )
                    )
                elif early is not None:
                    record["early_stop"] = early.observe(calculated, epoch + 1, target.resolve())
                    best = early.best
                    (output / "selection.json").write_text(
                        json.dumps(
                            best
                            if best is not None
                            else {"status": "unavailable", "reason": "missing_early_stop_metric"}
                        )
                    )
                elif selection_spec is not None:
                    score, missing_reason = evaluate_selection(selection_spec, record)
                    if score is not None:
                        if is_better(selection_spec, score, best):
                            best = build_selection_record(selection_spec, epoch + 1, score, target)
                            (output / "selection.json").write_text(json.dumps(best))
                    elif best is None:
                        (output / "selection.json").write_text(
                            json.dumps({"status": "unavailable", "reason": missing_reason})
                        )
                checkpoint_record = {
                    "identity": logical,
                    "epoch": epoch + 1,
                    "prefix": "model",
                    "best": best,
                }
                if early is not None:
                    checkpoint_record["early_stop"] = early.state
                (target / "checkpoint.json").write_text(json.dumps(checkpoint_record))
                from .epoch_metrics import save_epoch

                save_epoch(output, record)
                print(
                    json.dumps({"event": "epoch_complete", **record}, allow_nan=False), flush=True
                )
                if on_epoch:
                    on_epoch(record)
                previous = target
                completed_epoch = epoch + 1
                timing.current().epoch(epoch + 1)
    if early is not None:
        (output / "early-stop.json").write_text(
            json.dumps(
                {
                    "enabled": True,
                    "stopped_early": early.stopped,
                    "reason": "patient_exhausted" if early.stopped else "max_epochs_reached",
                    "completed_epochs": completed_epoch,
                    "max_epochs": config["max_epochs"],
                    "best_epoch": early.best["epoch"] if early.best else None,
                    "options": early_options,
                    "state": early.state,
                },
                allow_nan=False,
                indent=2,
            )
        )
    # Success follows completed epochs or an explicitly configured early stop.
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "epochs": metrics,
                "seconds": time.monotonic() - start,
                "vocabulary_seconds": vocabulary_seconds,
                "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            },
            allow_nan=False,
        )
    )
    (output / "lineage.json").write_text(
        json.dumps(
            {
                "identity": logical,
                "prepared_identity": ident,
                **source_identity(),
                "seed": config["seed"],
            }
        )
    )
    if "input_pipeline" in config:
        (output / "input-pipeline.json").write_text(
            json.dumps(
                {
                    "options": pipeline.options,
                    "cache_hits": pipeline.hits,
                    "cache_misses": pipeline.misses,
                    "cache_bytes": pipeline.cache_bytes,
                }
            )
        )
    return metrics


@timing.measured("test")
def evaluate_checkpoint(config, prepared_root, checkpoint, output, split="test"):
    """Read-only checkpoint evaluation; never updates the training run."""
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    tf.disable_eager_execution()
    checkpoint = Path(checkpoint)
    output = Path(output)
    record = json.loads((checkpoint / "checkpoint.json").read_text())
    vocabs = json.loads((checkpoint.parent / "feature-state.json").read_text())
    logical = digest({"config": config, "vocabs": vocabs, "source": source_identity()})
    if record["identity"] != logical:
        raise ValueError("Checkpoint identity mismatch")
    model = resolve_model(config.get("model_type", "rerank"))
    params = model.parameters(
        config["model"], vocabs, dtypes=config["dtypes"], histories=config.get("histories", {})
    )
    dict_names = required_dictionaries(params)
    pretrained_vectors = {}
    vec_dir = Path(prepared_root) / "content_vectors"
    if dict_names:
        test_vec_dir = Path(prepared_root) / "content_vectors_test"
        vec_dir = (
            test_vec_dir
            if split == "test" and (test_vec_dir / "metadata.json").exists()
            else Path(prepared_root) / "content_vectors"
        )
        pretrained_vectors = load_materialized_dictionaries(vec_dir, dict_names)
    params.pretrained_vector_shapes = {
        name: tuple(arr.shape) for name, arr in pretrained_vectors.items()
    }
    content_lookup = (
        load_daily_content_lookup(vec_dir) if CONTENT_VERSION_COLUMN in config["dtypes"] else None
    )
    pipeline = InputPipeline(config, params, config["dtypes"], content_lookup=content_lookup)
    ident = config["prepared_identity"]
    dtypes = config["dtypes"]
    size = config["batch_size"]
    prepared = Path(prepared_root) / split
    first = next(batches(rows(prepared, ident, columns=input_columns(params, dtypes)), size), None)
    output.mkdir(parents=True, exist_ok=False)
    sums = {name: 0.0 for name in params.tasks}
    denoms = {name: 0.0 for name in params.tasks}
    path = output / "metrics.sqlite"
    accumulator = Metrics(path, params.eval_tasks)
    try:
        if first is None:
            metrics = {
                "loss": {name: None for name in params.tasks},
                "metrics": accumulator.finish(),
                "checkpoint": str(checkpoint),
                "identity": logical,
                "split": split,
                "status": "skipped",
                "reason": "empty",
            }
            (output / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
            return metrics
        recall_metrics = None
        with tf.Graph().as_default():
            seed_graph(config["seed"])
            eval_adapter = (
                model.batch_adapter(params, dtypes, config["seed"], 0, tf.estimator.ModeKeys.EVAL)
                if model.batch_adapter is not None
                else None
            )
            sample_values = pipeline.encode(first)
            ph = placeholders(
                eval_adapter(sample_values) if eval_adapter is not None else sample_values
            )
            with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
                graph = model.model_fn(ph, None, tf.estimator.ModeKeys.EVAL, params)
            pretrained_ops = _pretrained_assign_ops(pretrained_vectors)
            saver = tf.train.Saver()
            options = tf.ConfigProto(
                device_count={"GPU": 0},
                intra_op_parallelism_threads=config["intra_op_threads"],
                inter_op_parallelism_threads=config["inter_op_threads"],
            )
            with tf.Session(config=options) as sess:
                sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
                saver.restore(sess, str(checkpoint / "model"))
                _init_pretrained_vectors(sess, pretrained_ops)
                with pipeline.batches(
                    timed_batches(
                        rows(prepared, ident, columns=input_columns(params, dtypes)), size
                    )
                ) as encoded:
                    for values in encoded:
                        if eval_adapter is not None:
                            values = eval_adapter(values)
                        values = timed_run(
                            sess,
                            {
                                k: graph[k]
                                for k in (
                                    "losses",
                                    "loss_denominators",
                                    "predictions",
                                    "metric_values",
                                    "metric_predictions",
                                )
                                if k in graph
                            },
                            feed(ph, values),
                        )
                        for name, value in values["losses"].items():
                            count = values["loss_denominators"][name]
                            sums[name] += float(value) * count
                            denoms[name] += float(count)
                            accumulator.add(
                                name,
                                values["predictions"][name],
                                values["metric_values"][name],
                                values.get("metric_predictions", {}).get(name),
                            )
                if model.recall_evaluator is not None:
                    recall_metrics = model.recall_evaluator(
                        sess,
                        graph,
                        ph,
                        prepared,
                        pipeline,
                        params,
                        dtypes,
                        config,
                        split,
                        timed_batches_fn=timed_batches,
                    )
        metrics = {
            "loss": {
                name: value / denoms[name] if denoms[name] else None for name, value in sums.items()
            },
            "metrics": accumulator.finish(),
            **({"recall_metrics": recall_metrics} if recall_metrics is not None else {}),
            "checkpoint": str(checkpoint),
            "identity": logical,
            "split": split,
        }
        (output / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
        return metrics
    finally:
        accumulator.close()
        path.unlink(missing_ok=True)
