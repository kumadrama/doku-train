"""Offline eval_only full-corpus exact Top-K recall evaluation & optional in-pool in_top_k."""

import numpy as np
import tensorflow.compat.v1 as tf

from ...comm import timing
from ...comm.datasvr.prepared import input_columns, rows
from ...comm.tensor_values import concatenate_rows, feed, take_rows
from .candidate_queue import make_batch_adapter


@timing.measured("compute")
def _timed_run(session, *args, **kwargs):
    return session.run(*args, **kwargs)


@timing.measured("feed")
def _timed_feed(place, values):
    return feed(place, values)


def _normalize_key(val):
    return val.decode() if isinstance(val, bytes) else val


def _slice_batch(values, indices):
    return {
        group: {field: take_rows(val, indices) for field, val in fields.items()}
        for group, fields in values.items()
    }


def _concat_batches(batch_list):
    if len(batch_list) == 1:
        return batch_list[0]
    groups = list(batch_list[0].keys())
    merged = {}
    for group in groups:
        fields = list(batch_list[0][group].keys())
        merged[group] = {}
        for field in fields:
            items = [b[group][field] for b in batch_list]
            if isinstance(items[0], tf.SparseTensorValue):
                merged[group][field] = concatenate_rows(items)
            elif items[0].ndim == 2:
                max_w = max(int(a.shape[1]) for a in items)
                padded = []
                for a in items:
                    pad_w = max_w - int(a.shape[1])
                    if pad_w > 0:
                        fill = b"" if a.dtype.kind == "S" else ("" if a.dtype.kind == "U" else 0)
                        padded.append(np.pad(a, ((0, 0), (0, pad_w)), constant_values=fill))
                    else:
                        padded.append(a)
                merged[group][field] = np.concatenate(padded, axis=0)
            else:
                merged[group][field] = np.concatenate(items, axis=0)
    return merged


def _score_chunk(u_chunk, target_indices, corpus_emb, ks, acc):
    """Exact O(|C|) pessimistic-rank scoring without full argsort."""
    scores = np.matmul(u_chunk, corpus_emb.T)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite recall evaluation similarity score")
    row_idx = np.arange(len(target_indices), dtype=np.int64)
    target_scores = scores[row_idx, target_indices]
    # Pessimistic rank: ties count against the target so constant embeddings cannot inflate metrics.
    ranks = np.sum(scores >= target_scores[:, None], axis=1).astype(np.int64)
    acc["rows"] += int(len(ranks))
    acc["mrr"] += float(np.sum(1.0 / ranks.astype(np.float64)))
    inv_log = 1.0 / np.log2(ranks.astype(np.float64) + 1.0)
    for k in ks:
        hit = ranks <= k
        acc["hits"][k] += float(np.sum(hit))
        acc["ndcg"][k] += float(np.sum(inv_log[hit]))


def _score_in_pool(u_pos, pos_keys, batch_keys, batch_item_emb, in_pool_ks, acc):
    seen = {}
    uniq_rows = []
    for idx, raw_k in enumerate(batch_keys):
        k = _normalize_key(raw_k)
        if k not in seen:
            seen[k] = len(uniq_rows)
            uniq_rows.append(idx)
    pool_emb = batch_item_emb[np.asarray(uniq_rows, dtype=np.int64)]
    target_idx = np.asarray([seen[_normalize_key(k)] for k in pos_keys], dtype=np.int64)
    scores = np.matmul(u_pos, pool_emb.T)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite in-pool recall similarity score")
    target_scores = scores[np.arange(len(target_idx)), target_idx]
    ranks = np.sum(scores >= target_scores[:, None], axis=1)
    acc["in_pool_rows"] += int(len(ranks))
    for k in in_pool_ks:
        acc["in_pool_hits"][k] += float(np.sum(ranks <= k))


def evaluate_recall(
    sess, graph, ph, prepared_split, pipeline, params, dtypes, config, split, *, timed_batches_fn
):
    """Run eval_only full-corpus exact Top-K recall evaluation and optional in-pool in_top_k."""
    recall_cfg = getattr(params, "recall_eval", None)
    if not recall_cfg or not recall_cfg.get("enabled"):
        return None
    with timing.current().span("recall_eval"):
        return _evaluate_recall_impl(
            sess,
            graph,
            ph,
            prepared_split,
            pipeline,
            params,
            dtypes,
            config,
            split,
            recall_cfg,
            timed_batches_fn=timed_batches_fn,
        )


def _evaluate_recall_impl(
    sess,
    graph,
    ph,
    prepared_split,
    pipeline,
    params,
    dtypes,
    config,
    split,
    recall_cfg,
    *,
    timed_batches_fn,
):
    ks = recall_cfg["ks"]
    chunk_size = recall_cfg["chunk_size"]
    max_queries = recall_cfg["max_queries"]
    query_sample_ratio = recall_cfg["query_sample_ratio"]
    in_pool_ks = recall_cfg["in_pool_top_k"]
    eval_tasks = list(recall_cfg["tasks"])
    ident = config["prepared_identity"]
    batch_size = config["batch_size"]
    cols = input_columns(params, dtypes)
    eval_adapter = make_batch_adapter(params, dtypes, config["seed"], 0, tf.estimator.ModeKeys.EVAL)

    def _adapt(values):
        return eval_adapter(values) if eval_adapter is not None else values

    # Deduplicate shared item embedding fetches when item_share_bottom=True and no item_projection.
    shared_item_key = None
    if params.item_share_bottom and all(
        params.tasks[t].get("item_projection") is None for t in eval_tasks
    ):
        shared_item_key = eval_tasks[0]
        item_fetches = {shared_item_key: graph["embeddings"][shared_item_key]["item_embeddings"]}
    else:
        item_fetches = {t: graph["embeddings"][t]["item_embeddings"] for t in eval_tasks}

    # Pass 1: Collect unique eval_only corpus items (first occurrence) and encode item embeddings.
    timer = timing.current()
    key_to_idx = {}
    pending_chunks = []
    pending_rows = 0
    corpus_parts = {t: [] for t in item_fetches}

    def _flush_corpus():
        nonlocal pending_chunks, pending_rows
        if not pending_chunks:
            return
        with timer.span("encode"):
            with timer.span("concat"):
                combined = _concat_batches(pending_chunks)
            merged = _adapt(combined)
            fetched = _timed_run(sess, item_fetches, _timed_feed(ph, merged))
            for t, arr in fetched.items():
                arr = np.asarray(arr, dtype=np.float32)
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite recall corpus item embedding for task {t}")
                corpus_parts[t].append(arr)
        pending_chunks = []
        pending_rows = 0

    with timer.span("corpus_pass"):
        with pipeline.batches(
            timed_batches_fn(rows(prepared_split, ident, columns=cols), batch_size)
        ) as encoded:
            for values in encoded:
                with timer.span("dedup_slice"):
                    raw_keys = np.asarray(values["item"][params.candidate_key]).reshape(-1)
                    new_rows = []
                    for i, raw_k in enumerate(raw_keys.tolist()):
                        k = _normalize_key(raw_k)
                        if k not in key_to_idx:
                            key_to_idx[k] = len(key_to_idx)
                            new_rows.append(i)
                    if new_rows:
                        pending_chunks.append(
                            _slice_batch(values, np.asarray(new_rows, dtype=np.int64))
                        )
                        pending_rows += len(new_rows)
                if pending_rows >= chunk_size:
                    _flush_corpus()
        _flush_corpus()

    corpus_size = len(key_to_idx)
    if corpus_size == 0:
        return {
            t: {
                "corpus_size": 0,
                "rows": 0,
                **{f"hitrate@{k}": {"value": None, "reason": "empty", "rows": 0} for k in ks},
                **{f"ndcg@{k}": {"value": None, "reason": "empty", "rows": 0} for k in ks},
                "mrr": {"value": None, "reason": "empty", "rows": 0},
                **{
                    f"in_pool_hitrate@{k}": {"value": None, "reason": "empty", "rows": 0}
                    for k in in_pool_ks
                },
            }
            for t in eval_tasks
        }

    corpus_embs = {}
    if shared_item_key is not None:
        shared_matrix = np.concatenate(corpus_parts[shared_item_key], axis=0)
        for t in eval_tasks:
            corpus_embs[t] = shared_matrix
    else:
        for t in eval_tasks:
            corpus_embs[t] = np.concatenate(corpus_parts[t], axis=0)

    # Pass 2: Stream positive user queries and compute exact full-corpus ranks & optional in_top_k.
    query_fetches = {
        "keys": graph["candidate_key_tensor"],
        "masks": {t: graph["recall_eval_masks"][t] for t in eval_tasks},
        "user_embs": {t: graph["embeddings"][t]["user_embeddings"] for t in eval_tasks},
    }
    if in_pool_ks:
        query_fetches["item_embs"] = item_fetches

    acc = {
        t: {
            "rows": 0,
            "mrr": 0.0,
            "hits": {k: 0.0 for k in ks},
            "ndcg": {k: 0.0 for k in ks},
            "in_pool_rows": 0,
            "in_pool_hits": {k: 0.0 for k in in_pool_ks},
        }
        for t in eval_tasks
    }
    rngs = {
        t: np.random.default_rng(int(config["seed"]) + (idx + 1) * 9973)
        for idx, t in enumerate(eval_tasks)
    }
    chunk_u = {t: [] for t in eval_tasks}
    chunk_tgt = {t: [] for t in eval_tasks}
    chunk_len = {t: 0 for t in eval_tasks}
    reservoir_u = (
        {
            t: np.empty((max_queries, int(corpus_embs[t].shape[1])), dtype=np.float32)
            for t in eval_tasks
        }
        if max_queries is not None
        else None
    )
    reservoir_tgt = (
        {t: np.empty(max_queries, dtype=np.int64) for t in eval_tasks}
        if max_queries is not None
        else None
    )
    reservoir_fill = {t: 0 for t in eval_tasks}
    seen_pos = {t: 0 for t in eval_tasks}

    def _flush_queries(task):
        if not chunk_u[task]:
            return
        with timer.span("full_corpus_score"):
            u_mat = np.concatenate(chunk_u[task], axis=0)
            tgt_arr = np.concatenate(chunk_tgt[task], axis=0)
            _score_chunk(u_mat, tgt_arr, corpus_embs[task], ks, acc[task])
        chunk_u[task] = []
        chunk_tgt[task] = []
        chunk_len[task] = 0

    with timer.span("query_pass"):
        with pipeline.batches(
            timed_batches_fn(rows(prepared_split, ident, columns=cols), batch_size)
        ) as encoded:
            for values in encoded:
                out = _timed_run(sess, query_fetches, _timed_feed(ph, _adapt(values)))
                batch_keys = np.asarray(out["keys"]).reshape(-1).tolist()
                for t in eval_tasks:
                    mask = np.asarray(out["masks"][t], dtype=np.bool_).reshape(-1)
                    if not np.any(mask):
                        continue
                    u_all = np.asarray(out["user_embs"][t], dtype=np.float32)
                    if not np.isfinite(u_all[mask]).all():
                        raise ValueError(f"Non-finite recall user embedding for task {t}")
                    pos_idx = np.flatnonzero(mask)
                    u_pos_all = u_all[pos_idx]
                    pos_keys_all = [batch_keys[i] for i in pos_idx.tolist()]

                    if in_pool_ks:
                        with timer.span("in_pool_score"):
                            item_key = shared_item_key if shared_item_key is not None else t
                            batch_item_emb = np.asarray(
                                out["item_embs"][item_key], dtype=np.float32
                            )
                            _score_in_pool(
                                u_pos_all,
                                pos_keys_all,
                                batch_keys,
                                batch_item_emb,
                                in_pool_ks,
                                acc[t],
                            )

                    if query_sample_ratio is not None:
                        with timer.span("reservoir_sample"):
                            keep = rngs[t].random(len(pos_idx)) < query_sample_ratio
                            if not np.any(keep):
                                continue
                            u_pos = u_pos_all[keep]
                            pos_keys = [k for k, flag in zip(pos_keys_all, keep.tolist()) if flag]
                    else:
                        u_pos = u_pos_all
                        pos_keys = pos_keys_all
                    tgt_pos = np.asarray(
                        [key_to_idx[_normalize_key(k)] for k in pos_keys], np.int64
                    )

                    if max_queries is not None:
                        with timer.span("reservoir_sample"):
                            for row_u, row_t in zip(u_pos, tgt_pos.tolist()):
                                seen_pos[t] += 1
                                fill = reservoir_fill[t]
                                if fill < max_queries:
                                    reservoir_u[t][fill] = row_u
                                    reservoir_tgt[t][fill] = row_t
                                    reservoir_fill[t] = fill + 1
                                else:
                                    slot = int(rngs[t].integers(0, seen_pos[t]))
                                    if slot < max_queries:
                                        reservoir_u[t][slot] = row_u
                                        reservoir_tgt[t][slot] = row_t
                    else:
                        chunk_u[t].append(u_pos)
                        chunk_tgt[t].append(tgt_pos)
                        chunk_len[t] += len(tgt_pos)
                        if chunk_len[t] >= chunk_size:
                            _flush_queries(t)

        for t in eval_tasks:
            if max_queries is not None:
                fill = reservoir_fill[t]
                if fill > 0:
                    u_all_res = reservoir_u[t][:fill]
                    tgt_all_res = reservoir_tgt[t][:fill]
                    with timer.span("full_corpus_score"):
                        for start in range(0, fill, chunk_size):
                            _score_chunk(
                                u_all_res[start : start + chunk_size],
                                tgt_all_res[start : start + chunk_size],
                                corpus_embs[t],
                                ks,
                                acc[t],
                            )
            else:
                _flush_queries(t)

    results = {}
    for t in eval_tasks:
        count = acc[t]["rows"]
        entry = {
            "corpus_size": corpus_size,
            "rows": count,
            **{
                f"hitrate@{k}": {
                    "value": (acc[t]["hits"][k] / count) if count else None,
                    "reason": None if count else "empty",
                    "rows": count,
                }
                for k in ks
            },
            **{
                f"ndcg@{k}": {
                    "value": (acc[t]["ndcg"][k] / count) if count else None,
                    "reason": None if count else "empty",
                    "rows": count,
                }
                for k in ks
            },
            "mrr": {
                "value": (acc[t]["mrr"] / count) if count else None,
                "reason": None if count else "empty",
                "rows": count,
            },
        }
        if in_pool_ks:
            ip_count = acc[t]["in_pool_rows"]
            for k in in_pool_ks:
                entry[f"in_pool_hitrate@{k}"] = {
                    "value": (acc[t]["in_pool_hits"][k] / ip_count) if ip_count else None,
                    "reason": None if ip_count else "empty",
                    "rows": ip_count,
                }
        results[t] = entry
    return results
