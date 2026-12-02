"""CPU dense/sparse batch values, row operations and TensorFlow feed boundary."""

from collections.abc import Mapping

import numpy as np
import tensorflow.compat.v1 as tf


def is_sparse(value):
    return isinstance(value, tf.SparseTensorValue)


def encode_column(values, spec):
    if not isinstance(spec, Mapping):
        return np.asarray(values, dtype=spec)
    arrays = [np.asarray(row, dtype=spec["dtype"]) for row in values]
    lengths = np.asarray([len(row) for row in arrays], dtype=np.int64)
    indices = np.empty((int(lengths.sum()), 2), dtype=np.int64)
    indices[:, 0] = np.repeat(np.arange(len(arrays), dtype=np.int64), lengths)
    indices[:, 1] = (
        np.concatenate([np.arange(n, dtype=np.int64) for n in lengths]) if len(lengths) else []
    )
    data = np.concatenate(arrays) if arrays else np.asarray([], dtype=spec["dtype"])
    return tf.SparseTensorValue(
        indices, data, np.array([len(arrays), max(lengths, default=0)], np.int64)
    )


def take_rows(value, rows):
    rows = np.asarray(rows, dtype=np.int64)
    if not is_sparse(value):
        return value[rows]
    count = int(value.dense_shape[0])
    if np.any(rows < 0) or np.any(rows >= count):
        raise ValueError("Sparse batch row index out of bounds")
    # Encoders and concatenation keep row-major coordinates, including explicit zero values.
    offsets = np.concatenate([[0], np.cumsum(np.bincount(value.indices[:, 0], minlength=count))])
    pieces, coordinates = [], []
    for target, source in enumerate(rows):
        start, end = offsets[source : source + 2]
        pieces.append(value.values[start:end])
        selected = value.indices[start:end].copy()
        selected[:, 0] = target
        coordinates.append(selected)
    indices = np.concatenate(coordinates) if coordinates else np.empty((0, 2), np.int64)
    data = np.concatenate(pieces) if pieces else value.values[:0]
    if data.dtype.kind == "U":
        data = np.asarray(data.tolist(), dtype="str")
    width = int(indices[:, 1].max()) + 1 if len(indices) else 0
    return tf.SparseTensorValue(indices, data, np.array([len(rows), width], np.int64))


def concatenate_rows(values):
    if not is_sparse(values[0]):
        return np.concatenate(values)
    offset, width, coordinates = 0, 0, []
    for value in values:
        indices = value.indices.copy()
        indices[:, 0] += offset
        coordinates.append(indices)
        offset += int(value.dense_shape[0])
        width = max(width, int(value.dense_shape[1]))
    return tf.SparseTensorValue(
        np.concatenate(coordinates),
        np.concatenate([v.values for v in values]),
        np.array([offset, width], np.int64),
    )


def value_bytes(value):
    return sum(v.nbytes for v in value) if is_sparse(value) else value.nbytes


def placeholders(values):
    def create(value, name):
        if is_sparse(value):
            return tf.sparse_placeholder(tf.as_dtype(value.values.dtype), [None, None], name=name)
        return tf.placeholder(tf.as_dtype(value.dtype), [None] * value.ndim, name=name)

    return {
        group: {name: create(value, group + "/" + name) for name, value in fields.items()}
        for group, fields in values.items()
    }


def feed(place, values):
    return {
        tensor: values[group][name]
        for group, fields in place.items()
        for name, tensor in fields.items()
    }
