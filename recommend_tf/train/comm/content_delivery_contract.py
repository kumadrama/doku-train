"""Pure-Python config contract helpers for content embedding deliveries.

Kept free of TensorFlow, PyArrow, and NumPy so both training runtimes and the
model-management controller Lambda can validate content_delivery recipes.
"""

from __future__ import annotations

import ast
import re
from datetime import date
from typing import Any

CONTENT_DERIVED_COLUMNS = {
    "content_index": "int32",
    "content_present": "float32",
    "has_episode_outlines": "float32",
}
CONTENT_VERSION_COLUMN = "content_version_id"
CONTENT_VERSION_DTYPE = "int16"


def validate_content_delivery_config(config: dict[str, Any]) -> dict[str, Any] | None:
    value = config.get("content_delivery")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("content_delivery must be a mapping")
    if "daily_root_uri" in value:
        allowed_daily = {"daily_root_uri", "daily_sha256", "use_sample_version"}
        if set(value) - allowed_daily:
            raise ValueError(
                "Unsupported daily content_delivery keys: " + str(set(value) - allowed_daily)
            )
        root_uri = value.get("daily_root_uri")
        if not isinstance(root_uri, str) or not root_uri:
            raise ValueError("content_delivery.daily_root_uri must be a nonempty string")
        daily_sha = value.get("daily_sha256")
        if daily_sha is not None:
            if not isinstance(daily_sha, dict):
                raise ValueError("content_delivery.daily_sha256 must be a mapping")
            for dt, digest in daily_sha.items():
                if not isinstance(dt, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", dt):
                    raise ValueError(f"Invalid date key in content_delivery.daily_sha256: {dt!r}")
                try:
                    date.fromisoformat(dt)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid date key in content_delivery.daily_sha256: {dt!r}"
                    ) from exc
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(
                        f"content_delivery.daily_sha256[{dt!r}] must be a 64-char hex digest"
                    )
        if "use_sample_version" in value and not isinstance(value["use_sample_version"], bool):
            raise ValueError("content_delivery.use_sample_version must be a boolean")
        return dict(value)
    allowed = {"uri", "sha256", "test_uri", "test_sha256"}
    if set(value) - allowed:
        raise ValueError("Unsupported content_delivery keys: " + str(set(value) - allowed))
    for key in ("uri", "sha256"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"content_delivery.{key} is required")
    if not re.fullmatch(r"[0-9a-f]{64}", value["sha256"]):
        raise ValueError("content_delivery.sha256 must be a 64-char hex digest")
    has_test_uri = "test_uri" in value and value["test_uri"] is not None
    has_test_sha = "test_sha256" in value and value["test_sha256"] is not None
    if has_test_uri != has_test_sha:
        raise ValueError("content_delivery.test_uri and test_sha256 must be paired")
    if has_test_uri:
        if not isinstance(value["test_uri"], str) or not value["test_uri"]:
            raise ValueError("content_delivery.test_uri must be a nonempty string")
        if not isinstance(value["test_sha256"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", value["test_sha256"]
        ):
            raise ValueError("content_delivery.test_sha256 must be a 64-char hex digest")
    return dict(value)


def required_dictionaries(params: Any) -> list[str]:
    names: list[str] = []
    for group in params.input_features.values():
        if group.get("input_type") == "pretrained_vector":
            for name in group.get("pretrained_dictionaries", group["features"]):
                if name not in names:
                    names.append(name)
    return names


def has_history_pretrained_vectors(params: Any) -> bool:
    return any(
        group.get("input_type") == "pretrained_vector" and group.get("history_pooling")
        for group in params.input_features.values()
    )


def has_target_pretrained_vectors(params: Any) -> bool:
    return any(
        group.get("input_type") == "pretrained_vector" and not group.get("history_pooling")
        for group in params.input_features.values()
    )


def target_content_source_field(params: Any) -> str | None:
    fields: list[str] = []
    for group in params.input_features.values():
        if group.get("input_type") == "pretrained_vector" and not group.get("history_pooling"):
            field = group.get("pretrained_source_field", "i_drama_id")
            if field not in fields:
                fields.append(field)
    if not fields:
        return None
    if len(fields) > 1:
        raise ValueError(
            f"Multiple target pretrained_vector source fields are unsupported: {fields}"
        )
    return fields[0]


def history_content_sources(params: Any) -> dict[str, list[str]]:
    """Return {history_domain: [distinct raw_source_fields]} for history pretrained_vector groups."""
    result: dict[str, list[str]] = {}
    for group in params.input_features.values():
        if group.get("input_type") == "pretrained_vector" and group.get("history_pooling"):
            source_field = group["pretrained_source_field"]
            fields = result.setdefault(group["from"], [])
            if source_field not in fields:
                fields.append(source_field)
    return result


def content_flag_references(model_config: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    input_features = model_config.get("input_features", {})
    for col in CONTENT_DERIVED_COLUMNS:
        if any(
            col in group.get("features", ())
            for group in input_features.values()
            if group.get("input_type") != "pretrained_vector"
        ):
            refs.add(col)
    for trans in model_config.get("feature_transformations", ()) or ():
        expr = trans.get("expr", "")
        if not isinstance(expr, str) or not expr:
            continue
        for feat in trans.get("apply_to_features") or [""]:
            try:
                tree = ast.parse(expr.replace("[*]", feat))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in CONTENT_DERIVED_COLUMNS:
                    refs.add(node.id)
    return refs


def validate_content_delivery_model_compat(
    content_cfg: dict[str, Any] | None,
    params: Any,
    *,
    item_filter: str | None = None,
) -> None:
    if content_cfg is None:
        return
    is_daily = "daily_root_uri" in content_cfg
    if has_history_pretrained_vectors(params) and not is_daily:
        raise ValueError("History pretrained_vector features require daily content_delivery")
    if is_daily and item_filter:
        names = {node.id for node in ast.walk(ast.parse(item_filter)) if isinstance(node, ast.Name)}
        forbidden = sorted(names & set(CONTENT_DERIVED_COLUMNS))
        if forbidden:
            raise ValueError(f"daily content_delivery does not support {forbidden} in item_filter")


def content_lookup_plan(
    params: Any,
) -> tuple[str | None, set[str], dict[str, list[str]]]:
    """Precompute (target_source_field, derived_flags, history_sources) for hot-path lookup."""
    target_src = target_content_source_field(params)
    flags = content_flag_references(
        {
            "input_features": params.input_features,
            "feature_transformations": getattr(params, "feature_transformations", []),
        }
    )
    history_sources = history_content_sources(params)
    return target_src, flags, history_sources


def inject_content_dtypes(
    dtypes: dict[str, Any],
    model_config: dict[str, Any],
    *,
    has_pretrained_vectors: bool,
    is_daily: bool = False,
) -> dict[str, Any]:
    """Return a copy of dtypes enriched with content-derived prepared columns."""
    out = dict(dtypes)
    if is_daily:
        if has_pretrained_vectors:
            if (
                CONTENT_VERSION_COLUMN in out
                and out[CONTENT_VERSION_COLUMN] != CONTENT_VERSION_DTYPE
            ):
                raise ValueError(
                    f"Column {CONTENT_VERSION_COLUMN!r} conflicts with daily content delivery "
                    f"(expected {CONTENT_VERSION_DTYPE}, got {out[CONTENT_VERSION_COLUMN]!r})"
                )
            out[CONTENT_VERSION_COLUMN] = CONTENT_VERSION_DTYPE
        return out
    if has_pretrained_vectors:
        out.setdefault("content_index", CONTENT_DERIVED_COLUMNS["content_index"])
    for col in content_flag_references(model_config):
        out.setdefault(col, CONTENT_DERIVED_COLUMNS[col])
    return out
