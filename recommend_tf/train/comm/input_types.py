"""Declared raw input structures and their flat prepared representation."""

import json
import re
from collections.abc import Mapping
from numbers import Integral, Real

SCALAR_DTYPES = {
    "str",
    "string",
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
}


def scalar_dtype(value):
    if not isinstance(value, str) or value not in SCALAR_DTYPES:
        raise ValueError("Unsupported input dtype")
    return "str" if value == "string" else value


def input_leaves(dtypes):
    """Return (source path, scalar/array descriptor), with no data-dependent schema."""
    if not isinstance(dtypes, Mapping) or not dtypes:
        raise ValueError("dtypes must be a nonempty mapping")
    leaves = []

    def visit(path, spec):
        if isinstance(spec, str):
            leaves.append((path, scalar_dtype(spec)))
        elif isinstance(spec, Mapping) and spec.get("dtype") == "struct":
            fields = spec.get("fields")
            allowed = {"dtype", "fields", "encoding"} if len(path) == 1 else {"dtype", "fields"}
            if (
                set(spec) - allowed
                or not isinstance(fields, Mapping)
                or not fields
                or ("encoding" in spec and spec["encoding"] != "json")
            ):
                raise ValueError("struct requires nonempty fields: " + ".".join(path))
            for name, child in fields.items():
                if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    raise ValueError("struct field must be an identifier")
                visit((*path, name), child)
        elif isinstance(spec, Mapping) and set(spec) == {"dtype", "shape"}:
            if spec["shape"] != [None]:
                raise ValueError("Variable input arrays require shape: [null]")
            leaves.append((path, {"dtype": scalar_dtype(spec["dtype"]), "shape": [None]}))
        else:
            raise ValueError("Invalid input dtype: " + ".".join(path))

    for name, spec in dtypes.items():
        if not isinstance(name, str) or not name or "." in name:
            raise ValueError("Raw input names must be nonempty and cannot contain dots")
        visit((name,), spec)
    return leaves


def flat_dtypes(dtypes):
    return {".".join(path): spec for path, spec in input_leaves(dtypes)}


def preparation_types(dtypes):
    """Include new structural decoding in provenance; retain legacy identity semantics."""
    input_leaves(dtypes)
    return {"input_dtypes": dtypes} if any(isinstance(v, Mapping) for v in dtypes.values()) else {}


def validate_scalar(value, dtype, path):
    import numpy as np

    kind = np.dtype(dtype).kind
    if kind == "U":
        valid = isinstance(value, str)
    elif kind == "b":
        valid = isinstance(value, (bool, np.bool_))
    else:
        number_type = Integral if kind in "iu" else Real
        valid = isinstance(value, number_type) and not isinstance(value, (bool, np.bool_))
    if not valid:
        raise ValueError("Invalid scalar type at " + path)
    if kind in "iu":
        limit = np.iinfo(dtype)
        if not limit.min <= value <= limit.max:
            raise ValueError("Integer out of range at " + path)
    if kind == "f" and (not np.isfinite(value) or abs(value) > np.finfo(dtype).max):
        raise ValueError("Nonfinite/out-of-range float at " + path)


def project_columns(columns, dtypes):
    """Project defaulted structs; leave legacy scalar/history values unchanged."""
    import numpy as np

    result = {k: v for k, v in columns.items() if k not in dtypes}
    for path, spec in input_leaves(dtypes):
        name = ".".join(path)
        if name in result:
            raise ValueError("Expanded input path collides with a source column: " + name)
        source = columns[path[0]]
        if len(path) == 1 and isinstance(spec, str):
            result[name] = source
            continue
        values = []
        for value in source:
            for field in path[1:]:
                if not isinstance(value, Mapping) or field not in value:
                    raise ValueError("Missing/invalid struct field at " + name)
                value = value[field]
            if isinstance(spec, Mapping):
                if not isinstance(value, (list, tuple, np.ndarray)) or (
                    isinstance(value, np.ndarray) and value.ndim != 1
                ):
                    raise ValueError("Expected variable array at " + name)
                for element in value:
                    validate_scalar(element, spec["dtype"], name)
            else:
                validate_scalar(value, spec, name)
            values.append(value)
        result[name] = values
    return result


def decode_json_struct(value, name):
    """Decode declared JSON input; reader-supplied structured defaults are already decoded."""
    if value is None or isinstance(value, Mapping):
        return value
    if not isinstance(value, str):
        raise ValueError("Expected JSON object text at " + name)

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result

    def constant(_):
        raise ValueError("Nonstandard JSON constant")

    try:
        parsed = json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError):
        # Never put raw feature contents or JSON parser context into logs.
        raise ValueError("Invalid JSON object at " + name) from None
    if parsed is not None and not isinstance(parsed, Mapping):
        raise ValueError("Expected JSON object at " + name)
    return parsed
