"""Pure-Python config contract helpers for content embedding deliveries.

Kept free of TensorFlow, PyArrow, and NumPy so both training runtimes and the
model-management controller Lambda can validate content_delivery recipes.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

CONTENT_DERIVED_COLUMNS = {
    "content_index": "int32",
    "content_present": "float32",
    "has_episode_outlines": "float32",
}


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
            for name in group["features"]:
                if name not in names:
                    names.append(name)
    return names


def inject_content_dtypes(
    dtypes: dict[str, Any],
    model_config: dict[str, Any],
    *,
    has_pretrained_vectors: bool,
) -> dict[str, Any]:
    """Return a copy of dtypes enriched with content-derived scalar columns."""
    out = dict(dtypes)
    if has_pretrained_vectors:
        out.setdefault("content_index", CONTENT_DERIVED_COLUMNS["content_index"])
    input_features = model_config.get("input_features", {})
    for col, dtype in CONTENT_DERIVED_COLUMNS.items():
        if any(
            col in group.get("features", ())
            for group in input_features.values()
            if group.get("input_type") != "pretrained_vector"
        ):
            out.setdefault(col, dtype)
    return out
