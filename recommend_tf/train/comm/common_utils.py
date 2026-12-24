"""Finder graph expression evaluator, current-path operator subset."""

import ast
from collections.abc import Mapping
from functools import reduce, wraps
from typing import NamedTuple

import tensorflow.compat.v1 as tf

from .history_time import age_bucket, reverse_position
from .model_params import EXPR_FUNC_NAMES


def wrap_for_sparse(fn):

    @wraps(fn)
    def new_fn(x, *args, **kwargs):
        if isinstance(x, tf.SparseTensor):
            return tf.SparseTensor(x.indices, fn(x.values, *args, **kwargs), x.dense_shape)
        return fn(x, *args, **kwargs)

    return new_fn


def wrap_for_sparse2(fn):

    @wraps(fn)
    def new_fn(x, y, *args, **kwargs):
        if isinstance(x, tf.SparseTensor) and isinstance(y, tf.SparseTensor):
            # Finder's values-only operation requires matching sparse coordinates.
            # Make that precondition explicit instead of combining unrelated positions.
            with tf.control_dependencies(
                [
                    tf.assert_equal(x.dense_shape, y.dense_shape),
                    tf.assert_equal(tf.shape(x.indices), tf.shape(y.indices)),
                    tf.assert_equal(x.indices, y.indices),
                ]
            ):
                return tf.SparseTensor(
                    x.indices, fn(x.values, y.values, *args, **kwargs), x.dense_shape
                )
        elif isinstance(x, tf.SparseTensor):
            return tf.SparseTensor(x.indices, fn(x.values, y, *args, **kwargs), x.dense_shape)
        elif isinstance(y, tf.SparseTensor):
            return tf.SparseTensor(y.indices, fn(x, y.values, *args, **kwargs), y.dense_shape)
        else:
            return fn(x, y, *args, **kwargs)

    return new_fn


def multiply(x, y):
    """Numeric weights may multiply boolean masks without implicit TF bool conversion."""
    if tf.is_tensor(x) and x.dtype == tf.bool:
        other = tf.convert_to_tensor(y)
        if other.dtype != tf.bool:
            return tf.cast(x, other.dtype) * other
    if tf.is_tensor(y) and y.dtype == tf.bool:
        other = tf.convert_to_tensor(x)
        if other.dtype != tf.bool:
            return other * tf.cast(y, other.dtype)
    return x * y


def eval_expr(expr, variables):

    def eval_inner(expr):
        if isinstance(expr, ast.Name):
            return variables[expr.id]
        elif isinstance(expr, ast.NameConstant):
            return expr.value
        elif isinstance(expr, ast.Attribute):
            # Prepared struct leaves are flat; retain the source path in YAML expressions.
            parts, node = [], expr
            while isinstance(node, ast.Attribute):
                parts.insert(0, node.attr)
                node = node.value
            if isinstance(node, ast.Name):
                path = ".".join([node.id, *parts])
                if path in variables:
                    return variables[path]
                root = variables.get(node.id)
                if isinstance(root, Mapping) and ".".join(parts) in root:
                    return root[".".join(parts)]
            value = eval_inner(expr.value)
            if isinstance(value, Mapping):
                return value[expr.attr]
            else:
                return getattr(value, expr.attr)
        elif isinstance(expr, ast.Num):
            return expr.n
        elif isinstance(expr, ast.Str):
            return expr.s
        elif isinstance(expr, ast.List):
            return list(map(eval_inner, expr.elts))
        elif isinstance(expr, ast.Tuple):
            return tuple(map(eval_inner, expr.elts))
        elif isinstance(expr, ast.Dict):
            return dict(zip(map(eval_inner, expr.keys), map(eval_inner, expr.values)))
        elif isinstance(expr, ast.BinOp):
            binops = {
                ast.Add: lambda x, y: x + y,
                ast.Sub: lambda x, y: x - y,
                ast.Mult: multiply,
                ast.Div: lambda x, y: x / y,
                ast.FloorDiv: lambda x, y: x // y,
                ast.Mod: lambda x, y: x % y,
                ast.Pow: lambda x, y: x**y,
                ast.BitAnd: lambda x, y: x & y,
                ast.BitOr: lambda x, y: x | y,
                ast.BitXor: lambda x, y: x ^ y,
                ast.LShift: bitwise_left_shift,
                ast.RShift: bitwise_right_shift,
            }
            assert type(expr.op) in binops, f"unsupported op: {type(expr.op)}"
            opfn = wrap_for_sparse2(binops[type(expr.op)])
            return opfn(eval_inner(expr.left), eval_inner(expr.right))
        elif isinstance(expr, ast.BoolOp):
            boolops = {
                ast.And: tf.logical_and,
                ast.Or: tf.logical_or,
            }
            assert type(expr.op) in boolops, f"unsupported op: {type(expr.op)}"
            opfn = wrap_for_sparse2(boolops[type(expr.op)])
            return reduce(opfn, map(eval_inner, expr.values))
        elif isinstance(expr, ast.Compare):
            cmpops = {
                ast.Lt: tf.less,
                ast.Gt: tf.greater,
                ast.LtE: tf.less_equal,
                ast.GtE: tf.greater_equal,
                ast.Eq: tf.equal,
                ast.NotEq: tf.not_equal,
            }
            xs = list(map(eval_inner, [expr.left] + expr.comparators))
            res = []
            for op, x, y in zip(expr.ops, xs[:-1], xs[1:]):
                assert type(op) in cmpops, f"unsupported op: {type(op)}"
                opfn = wrap_for_sparse2(cmpops[type(op)])
                res.append(opfn(x, y))
            return reduce(wrap_for_sparse2(tf.logical_and), res)
        elif isinstance(expr, ast.UnaryOp):
            unaryops = {
                ast.USub: lambda x: -x,
                ast.UAdd: lambda x: +x,
                ast.Invert: lambda x: ~x,
                ast.Not: tf.logical_not,
            }
            assert type(expr.op) in unaryops, f"unsupported op: {type(expr.op)}"
            opfn = wrap_for_sparse(unaryops[type(expr.op)])
            return opfn(eval_inner(expr.operand))
        elif isinstance(expr, ast.Call):
            assert isinstance(expr.func, ast.Name), f"unsupported func type: {type(expr.func)}"
            assert expr.func.id in expr_funcs, f"unsupported func: {expr.func.id}"
            args = []
            for arg in expr.args:
                if isinstance(arg, ast.Starred):
                    args += eval_inner(arg.value)
                else:
                    args.append(eval_inner(arg))
            kwargs = {}
            for kw in expr.keywords:
                if kw.arg is None:
                    kwargs.update(eval_inner(kw.value))
                else:
                    kwargs[kw.arg] = eval_inner(kw.value)
            return expr_funcs[expr.func.id](*args, **kwargs)
        elif isinstance(expr, ast.IfExp):
            return tf.cond(
                eval_inner(expr.test),
                lambda: eval_inner(expr.body),
                lambda: eval_inner(expr.orelse),
            )
        elif isinstance(expr, ast.Subscript):
            value = eval_inner(expr.value)
            slice_spec = eval_inner(expr.slice)
            if isinstance(value, tf.SparseTensor):
                return sparse_slice_helper(value, slice_spec)
            return value.__getitem__(slice_spec)
        elif isinstance(expr, ast.Ellipsis):
            return Ellipsis
        elif isinstance(expr, ast.Slice):
            return slice(
                expr.lower and eval_inner(expr.lower),
                expr.upper and eval_inner(expr.upper),
                expr.step and eval_inner(expr.step),
            )
        elif isinstance(expr, ast.ExtSlice):
            return tuple(map(eval_inner, expr.dims))
        elif isinstance(expr, ast.Index):
            return eval_inner(expr.value)
        else:
            assert False, f"unsupported expr type: {type(expr)}"

    if isinstance(expr, str):
        ast_tree = ast.parse(expr)
        assert len(ast_tree.body) == 1
        expr = ast_tree.body[0]
        assert isinstance(expr, ast.Expr)
        expr = expr.value
    return eval_inner(expr)


def sparse_slice_helper(*args):
    raise ValueError("Sparse expression slicing is outside the migrated experiment path")


def to_dense(value, width=None, default_value=0.0):
    """Finder conversion with an optional explicit, non-truncating rank-2 width."""
    if not isinstance(value, tf.SparseTensor):
        raise ValueError("to_dense requires a SparseTensor")
    if width is not None:
        if type(width) is not int or width < 1:
            raise ValueError("to_dense width must be a positive integer")
        if value.shape.ndims != 2:
            raise ValueError("to_dense width requires rank-2 input")
        with tf.control_dependencies(
            [tf.assert_less_equal(value.dense_shape[1], tf.cast(width, tf.int64))]
        ):
            value = tf.SparseTensor(
                value.indices,
                value.values,
                tf.stack([value.dense_shape[0], tf.cast(width, tf.int64)]),
            )
    result = tf.sparse.to_dense(value, default_value=tf.cast(default_value, value.dtype))
    if width is not None:
        result.set_shape([None, width])
    return result


@wrap_for_sparse
def replace_values(value, mapping):
    """Simultaneous element replacements, preserving the original dtype and shape."""
    if not isinstance(mapping, Mapping):
        raise ValueError("replace_values requires a mapping")
    value = tf.convert_to_tensor(value)
    result = value
    for source, target in mapping.items():
        source = tf.convert_to_tensor(source, dtype=value.dtype)
        target = tf.convert_to_tensor(target, dtype=value.dtype)
        if source.shape.ndims != 0 or target.shape.ndims != 0:
            raise ValueError("replace_values mapping entries must be scalars")
        result = tf.where(tf.equal(value, source), tf.fill(tf.shape(value), target), result)
    result.set_shape(value.shape)
    return result


bitwise_left_shift = tf.bitwise.left_shift
bitwise_right_shift = tf.bitwise.right_shift


@wrap_for_sparse
def stable_hash(value):
    """Versioned sampling hash: exact decimal integers or UTF-8 strings, fixed key.

    Keep the key and bucket count stable across runs, batches and epochs. This
    is a sampling primitive, not an anonymization or cryptographic API.
    """
    value = tf.convert_to_tensor(value)
    if value.dtype.is_integer:
        value = tf.strings.as_string(value)
    elif value.dtype != tf.string:
        raise ValueError("stable_hash requires integer or string input")
    return tf.strings.to_hash_bucket_strong(
        value, num_buckets=2147483647, key=[0x44554B55, 0x53414D504C45]
    )


def to_sparse(value, mask):
    """Select rank-2 dense coordinates with an explicit shared boolean mask.

    Unlike value-based sparsification, retain legitimate zero weights whenever
    their label is present. Labels and weights must use the same mask.
    """
    value = tf.convert_to_tensor(value)
    mask = tf.convert_to_tensor(mask)
    if value.shape.ndims != 2 or mask.shape.ndims != 2:
        raise ValueError("to_sparse requires rank-2 value and mask")
    if mask.dtype != tf.bool:
        raise ValueError("to_sparse mask must be boolean")
    with tf.control_dependencies([tf.assert_equal(tf.shape(value), tf.shape(mask))]):
        indices = tf.where(mask)
        result = tf.SparseTensor(
            indices, tf.gather_nd(value, indices), tf.shape(value, out_type=tf.int64)
        )
    result.set_shape(value.shape)
    return result


class MaskedID(NamedTuple):
    ids: tf.Tensor
    valid: tf.Tensor


def masked_id(ids, valid):
    """Keep validity separate: zero is a real index in a zero-based table."""
    if not ids.dtype.is_integer or ids.shape.ndims != 2 or valid.shape.ndims != 2:
        raise ValueError("masked_id requires integer IDs and a mask of shape [B, L]")
    binary = tf.logical_or(
        tf.equal(valid, tf.zeros_like(valid)), tf.equal(valid, tf.ones_like(valid))
    )
    with tf.control_dependencies(
        [
            tf.assert_equal(tf.shape(ids), tf.shape(valid)),
            tf.assert_equal(tf.reduce_all(binary), True),
        ]
    ):
        return MaskedID(tf.identity(ids), tf.cast(valid, tf.bool))


def packed_ids(value, width):
    """Adapters already packed each raw list. Preserve the physical signature."""
    if value.dtype != tf.int64 or type(width) is not int or width < 1:
        raise ValueError("Expected positive padding width and int64 IDs")
    with tf.control_dependencies([tf.assert_non_negative(value)]):
        return tf.ensure_shape(value, [None, None, width])


def packed_bitmap(value, labels):
    """Check the adapter's integer bitset, including the single unknown bit."""
    if value.dtype != tf.int64 or value.shape.ndims != 2:
        raise ValueError("Expected packed int64 bitmap [B, L]")
    limit = tf.constant((1 << (len(labels) + 1)) - 1, tf.int64)
    with tf.control_dependencies(
        [tf.assert_non_negative(value), tf.assert_less_equal(value, limit)]
    ):
        return tf.identity(value)


def nonnegative(value):
    with tf.control_dependencies([tf.assert_non_negative(value)]):
        return tf.identity(value)


def multi_hot(bitmap, width):
    """Expand a nonnegative integer bitset without dropping high bits."""
    if type(width) is not int or not 1 <= width <= 63 or not bitmap.dtype.is_integer:
        raise ValueError("Expected integer bitsets and a width in [1, 63]")
    bitmap = tf.cast(bitmap, tf.int64)
    with tf.control_dependencies(
        [
            tf.assert_non_negative(bitmap),
            tf.assert_less_equal(bitmap, tf.constant((1 << width) - 1, tf.int64)),
        ]
    ):
        flags = tf.constant([1 << i for i in range(width)], tf.int64)
        bits = tf.bitwise.bitwise_and(bitmap[..., None], flags)
        return tf.cast(tf.not_equal(bits, 0), tf.float32)


expr_funcs = {
    "pad_ids": packed_ids,
    "encode_bitmap": packed_bitmap,
    "masked_id": masked_id,
    "nonnegative": nonnegative,
    "multi_hot": multi_hot,
    "age_bucket": age_bucket,
    "reverse_position": reverse_position,
    "stack": tf.stack,
    "to_sparse": to_sparse,
    "reduce_sum": tf.reduce_sum,
    "replace_values": replace_values,
    "to_dense": to_dense,
    "log1p": wrap_for_sparse(tf.math.log1p),
    "divide_no_nan": wrap_for_sparse2(tf.math.divide_no_nan),
    "stable_hash": stable_hash,
    "float": lambda x: tf.cast(x, tf.float32),
    "int": lambda x: tf.cast(x, tf.int64),
    "cast": lambda x, dtype: tf.cast(x, tf.as_dtype(dtype)),
    "where": wrap_for_sparse2(tf.where_v2),
    "maximum": tf.maximum,
    "minimum": tf.minimum,
    "round": tf.round,
    "clip": tf.clip_by_value,
    "log2": lambda x: tf.math.log(tf.cast(x, tf.float32)) / tf.math.log(2.0),
}
assert frozenset(expr_funcs) == EXPR_FUNC_NAMES
