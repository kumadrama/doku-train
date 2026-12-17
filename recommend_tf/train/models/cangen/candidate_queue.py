"""CPU input-side Raw Feature FIFO queue for cross-batch cangen negatives."""

import math

import numpy as np
import tensorflow.compat.v1 as tf

from ...comm import timing
from ...comm.tensor_values import concatenate_rows, is_sparse, take_rows

CANDIDATE_ITEM_GROUP = "candidate_items"


def candidate_seq_group_name(source):
    return f"candidate_seq__{source}"


def _empty_like(value):
    if is_sparse(value):
        return tf.SparseTensorValue(
            np.empty((0, 2), dtype=np.int64),
            value.values[:0],
            np.array([0, 0], dtype=np.int64),
        )
    if value.ndim == 2:
        return np.empty((0, 0), dtype=value.dtype)
    return np.empty((0, *value.shape[1:]), dtype=value.dtype)


def _concat_values(values):
    if is_sparse(values[0]):
        return concatenate_rows(values)
    if values[0].ndim == 1:
        return np.concatenate(values, axis=0)
    if values[0].ndim == 2:
        max_w = max(int(v.shape[1]) for v in values)
        padded = []
        for v in values:
            pad_w = max_w - int(v.shape[1])
            if pad_w > 0:
                fill = b"" if v.dtype.kind == "S" else ("" if v.dtype.kind == "U" else 0)
                padded.append(np.pad(v, ((0, 0), (0, pad_w)), constant_values=fill))
            else:
                padded.append(v)
        return np.concatenate(padded, axis=0)
    return np.concatenate(values, axis=0)


def _row_count(value):
    return int(value.dense_shape[0]) if is_sparse(value) else int(value.shape[0])


def _tail_rows(value, limit):
    count = _row_count(value)
    if count <= limit:
        return value
    if is_sparse(value):
        return take_rows(value, np.arange(count - limit, count, dtype=np.int64))
    return value[-limit:]


def _empty_candidate_payload(values, params):
    payload = {
        CANDIDATE_ITEM_GROUP: {
            field: _empty_like(values["item"][field])
            for field in params.candidate_item_record_fields
        }
    }
    for source in params.candidate_item_seq_groups:
        payload[candidate_seq_group_name(source)] = {
            field: _empty_like(val) for field, val in values[source].items()
        }
    return payload


def _extract_item_payload(values, params):
    payload = {
        CANDIDATE_ITEM_GROUP: {
            field: values["item"][field] for field in params.candidate_item_record_fields
        }
    }
    for source in params.candidate_item_seq_groups:
        payload[candidate_seq_group_name(source)] = dict(values[source])
    return payload


def _select_payload_rows(payload, indices):
    return {
        group: {field: take_rows(val, indices) for field, val in fields.items()}
        for group, fields in payload.items()
    }


def _append_and_trim(buffer, incoming, max_size):
    if buffer is None:
        return {
            group: {field: _tail_rows(val, max_size) for field, val in fields.items()}
            for group, fields in incoming.items()
        }
    return {
        group: {
            field: _tail_rows(_concat_values([buffer[group][field], val]), max_size)
            for field, val in fields.items()
        }
        for group, fields in incoming.items()
    }


def make_batch_adapter(params, dtypes, seed, epoch, mode):
    """Return a stateful per-epoch adapter when cross-batch queue is enabled, else None."""
    sampling = getattr(params, "candidate_item_sampling", None) or {}
    max_size = sampling.get("candidate_batch_count", 0)
    if max_size <= 0:
        return None
    if mode != tf.estimator.ModeKeys.TRAIN:

        def adapt_eval(values):
            with timing.current().span("candidate_queue"):
                return {**values, **_empty_candidate_payload(values, params)}

        return adapt_eval

    random_cnt = sampling.get("random_candidate_cnt", 0)
    sample_ratio = sampling.get("candidate_sample_ratio")
    state = {"buffer": None, "step": 0}

    def adapt(values):
        timer = timing.current()
        with timer.span("candidate_queue"):
            step = state["step"]
            state["step"] = step + 1
            buf = state["buffer"]
            with timer.span("sample"):
                if buf is None:
                    queued = _empty_candidate_payload(values, params)
                else:
                    count = _row_count(buf[CANDIDATE_ITEM_GROUP][params.candidate_key])
                    if random_cnt > 0:
                        draw = min(count, random_cnt)
                    elif sample_ratio is not None:
                        draw = min(count, max(1, int(math.floor(count * sample_ratio))))
                    else:
                        draw = count
                    if draw < count:
                        rng = np.random.default_rng(int(seed) + int(epoch) * 1_000_003 + step)
                        indices = np.sort(
                            rng.choice(count, size=draw, replace=False).astype(np.int64)
                        )
                        queued = _select_payload_rows(buf, indices)
                    else:
                        queued = buf
            with timer.span("update"):
                state["buffer"] = _append_and_trim(
                    buf, _extract_item_payload(values, params), max_size
                )
            return {**values, **queued}

    return adapt
