"""Finder candidate item concatenation, tf.unique deduplication, and subsampling."""

import tensorflow.compat.v1 as tf

from .candidate_queue import CANDIDATE_ITEM_GROUP, candidate_seq_group_name


def _concat_tensor(queued, current):
    if isinstance(current, tf.SparseTensor):
        return tf.sparse.concat(axis=0, sp_inputs=[queued, current], expand_nonconcat_dim=True)
    if current.shape.ndims == 2:
        max_w = tf.maximum(tf.shape(queued)[1], tf.shape(current)[1])
        pad_val = b"" if current.dtype == tf.string else tf.cast(0, current.dtype)
        q_pad = tf.pad(queued, [[0, 0], [0, max_w - tf.shape(queued)[1]]], constant_values=pad_val)
        c_pad = tf.pad(
            current, [[0, 0], [0, max_w - tf.shape(current)[1]]], constant_values=pad_val
        )
        return tf.concat([q_pad, c_pad], axis=0)
    return tf.concat([queued, current], axis=0)


def _mask_sparse_rows(sp, bool_mask):
    row_ids = sp.indices[:, 0]
    keep_entries = tf.gather(bool_mask, row_ids)
    new_row_map = tf.cumsum(tf.cast(bool_mask, tf.int64), exclusive=True)
    kept_indices = tf.boolean_mask(sp.indices, keep_entries)
    kept_values = tf.boolean_mask(sp.values, keep_entries)
    remapped_rows = tf.gather(new_row_map, kept_indices[:, 0])
    new_indices = tf.stack([remapped_rows, kept_indices[:, 1]], axis=1)
    num_kept = tf.reduce_sum(tf.cast(bool_mask, tf.int64))
    return tf.SparseTensor(new_indices, kept_values, [num_kept, sp.dense_shape[1]])


def _dedup_tensor(tensor, inverted_indices):
    if isinstance(tensor, tf.SparseTensor):
        bool_mask = tf.cast(
            tf.math.unsorted_segment_sum(
                data=tf.ones_like(inverted_indices, dtype=tf.int64),
                segment_ids=inverted_indices,
                num_segments=tensor.dense_shape[0],
            ),
            dtype=tf.bool,
        )
        return _mask_sparse_rows(tensor, bool_mask)
    return tf.gather(tensor, inverted_indices)


def process_candidate_item(features, params):
    """Concatenate cross-batch candidates with current batch items and dedup by candidate_key."""
    has_queue = CANDIDATE_ITEM_GROUP in features
    cand_item = {}
    for field in params.candidate_item_record_fields:
        current = features["item"][field]
        cand_item[field] = (
            _concat_tensor(features[CANDIDATE_ITEM_GROUP][field], current) if has_queue else current
        )
    cand_seq = {}
    for source in params.candidate_item_seq_groups:
        q_name = candidate_seq_group_name(source)
        cand_seq[source] = {
            field: (
                _concat_tensor(features[q_name][field], val)
                if has_queue and q_name in features
                else val
            )
            for field, val in features[source].items()
        }

    key_feat = cand_item[params.candidate_key]
    keys, indices = tf.unique(key_feat, out_idx=tf.int64)
    inverted_indices = tf.math.unsorted_segment_min(
        tf.range(tf.shape(indices)[0]), indices, tf.shape(keys)[0]
    )

    dedup_item = {k: _dedup_tensor(v, inverted_indices) for k, v in cand_item.items()}
    dedup_seq = {
        source: {k: _dedup_tensor(v, inverted_indices) for k, v in fields.items()}
        for source, fields in cand_seq.items()
    }
    label_cnt = tf.shape(features["item"][params.candidate_key])[0]
    batch_indices = indices[tf.shape(indices)[0] - label_cnt :]
    cand_features = {"item": dedup_item, **dedup_seq}
    return cand_features, batch_indices, keys


def sample_candidate_indices(label_indices, candidate_size, sample_cnt, method="random"):
    """Finder secondary in-graph candidate subsampling; column 0 is always the positive index."""
    bs = tf.shape(label_indices)[0]
    cand_i64 = tf.cast(candidate_size, tf.int64)
    eff_k = tf.minimum(tf.cast(sample_cnt, tf.int32), tf.cast(candidate_size, tf.int32))
    if method == "random":

        def _sample_others():
            offsets = tf.random.uniform(
                shape=[bs, eff_k - 1],
                minval=1,
                maxval=cand_i64,
                dtype=tf.int64,
            )
            return tf.math.floormod(label_indices[:, tf.newaxis] + offsets, cand_i64)

        random_indices = tf.cond(
            tf.logical_and(tf.greater(eff_k, 1), tf.greater(cand_i64, 1)),
            _sample_others,
            lambda: tf.zeros([bs, 0], dtype=tf.int64),
        )
        return tf.concat([label_indices[:, tf.newaxis], random_indices], axis=1)
    if method == "rotate":
        offsets = tf.range(tf.cast(eff_k, tf.int64), dtype=tf.int64)[tf.newaxis, :]
        return tf.math.floormod(label_indices[:, tf.newaxis] + offsets, cand_i64)
    raise ValueError(f"Unknown sample_candidate_method {method}")
