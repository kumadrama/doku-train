"""Bind recency operators by expression, independently of the names of their outputs."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class TimeFields:
    clock: str
    timestamp: str
    bounds: tuple
    bucket: str
    position: str


def _arguments(expr):
    if len(expr.args) != 4 or expr.keywords:
        raise ValueError("Expected four positional arguments for " + expr.func.id)
    return expr.args


def time_fields(group, expressions, dtypes, masked):
    ops = {}
    for key, node in expressions.items():
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        op = node.func.id
        if op in ("age_bucket", "reverse_position"):
            if op in ops:
                raise ValueError("Ambiguous history time operator: " + op)
            ops[op] = key
    if not ops:
        return None
    if len(ops) != 2:
        raise ValueError("Missing time transformation for aligned history")
    age, rank = ops["age_bucket"], ops["reverse_position"]
    request, ts, size, edges = _arguments(expressions[age])
    other_ts, ids, other_size, order = _arguments(expressions[rank])
    if not (
        isinstance(request, ast.Attribute)
        and isinstance(request.value, ast.Name)
        and request.value.id == "item"
        and isinstance(ts, ast.Name)
        and ts.id not in expressions
        and all(
            isinstance(node, ast.Name) and node.id == expected
            for node, expected in [
                (size, "length"),
                (other_size, "length"),
                (other_ts, ts.id),
                (ids, group["features"][0]),
            ]
        )
        and isinstance(order, ast.Constant)
        and order.value in ("id_ascending", "id_descending")
    ):
        raise ValueError("Time operators must share the timestamp, IDs and length")
    if dtypes is not None and any(dtypes.get(k) != "int64" for k in (request.attr, ts.id)):
        raise ValueError("Expected int64 clock and timestamp")
    if (
        not isinstance(edges, ast.List)
        or not edges.elts
        or any(
            not isinstance(x, ast.Constant) or type(x.value) is not int or not 0 <= x.value < 2**63
            for x in edges.elts
        )
    ):
        raise ValueError("Expected integer age boundaries in seconds")
    bounds = tuple(x.value for x in edges.elts)
    if bounds[0] != 0 or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("Age boundaries must strictly increase from zero")
    expected = ast.parse(f'cast({age} > 0, "float32")', mode="eval").body
    # Table capacities belong to the outputs of masked_id, not their source columns.
    aliases = {}
    for target, (source, gate_name) in masked.items():
        if source in (age, rank):
            gate = expressions.get(gate_name)
            if gate is None or ast.dump(gate) != ast.dump(expected):
                raise ValueError("Time embeddings require a mask of the nonzero bucket")
            if source in aliases:
                raise ValueError("Ambiguous masked time output")
            aliases[source] = target
    if set(aliases) != {age, rank} or {age, rank}.intersection(group["value_features"]):
        raise ValueError("Time values require masked_id for both recency outputs")
    return TimeFields(request.attr, ts.id, bounds, aliases[age], aliases[rank])


def indexed_tables(cfg, times, histories):
    """Direct indices have bounded domains. Never fit them to observed training IDs."""
    if not times:
        return {}, None
    if len({(t.clock, t.bounds) for t in times.values()}) != 1:
        raise ValueError("Shared time embeddings require the same request clock and age boundaries")
    capacity = None
    if histories is not None:
        caps = [histories.get(name, {}).get("max_hist_size") for name in times]
        if any(type(cap) is not int or cap < 1 for cap in caps):
            raise ValueError("Missing max_hist_size for a timed history")
        capacity = max(caps)
    sizes, kinds = {}, {}
    for name, group in cfg["input_features"].items():
        t = times.get(name)
        for field in group["features"] + group.get("value_features", []):
            table = cfg["embed_name"].get(field)
            if not table:
                continue
            kind = "vocabulary"
            if t and field in (t.bucket, t.position):
                if table not in cfg["embed_dim"]:
                    raise ValueError("Time embeddings require embed_dim")
                kind = "bucket" if field == t.bucket else "position"
                sizes[table] = len(t.bounds) + 1 if kind == "bucket" else capacity
            if kinds.setdefault(table, kind) != kind:
                raise ValueError("Incompatible embedding domains: " + table)
    return sizes, capacity
