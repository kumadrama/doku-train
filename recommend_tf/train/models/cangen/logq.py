"""Offline static item frequency LogQ debiasing for CPU cangen training."""

import numpy as np
import tensorflow.compat.v1 as tf

from ...comm import timing
from .model_params import LOGQ_STATE_KEY


class _LogQStateCollector:
    """Single-pass collector plugged into fit_vocabulary to avoid extra disk scans."""

    def __init__(self, key):
        self.key = key
        self.dtype = None
        self.total_rows = 0
        self.counts = {}

    def register(self, transformed):
        tensor = transformed["item"][self.key]
        self.dtype = tensor.dtype.name
        return {"__cangen_logq_key__": tensor}

    def update(self, fetched):
        with timing.current().span("logq_collect"):
            arr = np.asarray(fetched["__cangen_logq_key__"]).reshape(-1)
            self.total_rows += int(arr.size)
            if arr.size == 0:
                return
            uniq, cnts = np.unique(arr, return_counts=True)
            for k, c in zip(uniq.tolist(), cnts.tolist()):
                norm_k = k.decode() if isinstance(k, bytes) else k
                self.counts[norm_k] = self.counts.get(norm_k, 0) + int(c)

    def finalize(self):
        with timing.current().span("logq_finalize"):
            ordered = sorted(self.counts.items(), key=lambda item: item[0])
            return {
                LOGQ_STATE_KEY: {
                    "key": self.key,
                    "dtype": self.dtype,
                    "total_rows": self.total_rows,
                    "keys": [k for k, _ in ordered],
                    "counts": [c for _, c in ordered],
                }
            }


def make_extra_state_collector(params):
    """Return a single-pass LogQ frequency collector when any task enables logq_scale > 0."""
    if not getattr(params, "has_logq", False):
        return None
    return _LogQStateCollector(params.candidate_key)


def lookup_logq(candidate_keys, params):
    """Lookup clipped static log(q_j) for deduplicated candidate keys; OOV falls back to clip_min."""
    state = getattr(params, "logq_state", None)
    if state is None:
        raise ValueError("logq_scale > 0 requires fitted LogQ state in feature-state.json")
    total = int(state["total_rows"])
    if total <= 0:
        raise ValueError("LogQ state total_rows must be positive")
    clip_min = float(params.logq_clip_min)
    clip_max = float(params.logq_clip_max)
    keys = state["keys"]
    counts = state["counts"]
    dtype = tf.as_dtype(state["dtype"])
    if not keys:
        return tf.fill([tf.shape(candidate_keys)[0]], tf.constant(clip_min, dtype=tf.float32))
    probs = np.asarray(counts, dtype=np.float64) / float(total)
    clipped = np.clip(np.log(probs), clip_min, clip_max).astype(np.float32)
    keys_tensor = tf.constant(keys, dtype=dtype)
    vals_tensor = tf.constant(clipped, dtype=tf.float32)
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(keys_tensor, vals_tensor),
        default_value=tf.constant(clip_min, dtype=tf.float32),
    )
    looked_up = table.lookup(tf.cast(candidate_keys, dtype))
    return tf.stop_gradient(tf.check_numerics(looked_up, "Non-finite static LogQ lookup"))
