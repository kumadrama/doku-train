"""Validate the public TF envelope before opening any dataset or run artifact."""

import json
from functools import lru_cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from recommend_tf.history_values import policy_kind


@lru_cache(maxsize=1)
def envelope():
    return Draft202012Validator(
        json.loads(Path(__file__).with_name("config.schema.json").read_text())
    )


def validate_schema(schema, value):
    error = next(schema.iter_errors(value), None)
    if error:
        # Never print a whole feature or training recipe in logs.
        path = ".".join(map(str, error.absolute_path)) or "<root>"
        extra = f"expected {error.validator_value}" if error.validator == "type" else ""
        if error.validator == "enum":
            extra = f"allowed values {error.validator_value}"
        if error.validator == "additionalProperties" and isinstance(error.instance, dict):
            extra = str(sorted(set(error.instance) - set(error.schema.get("properties", {}))))
        raise ValueError(f"Invalid TF configuration at {path} ({error.validator}) {extra}")


def validate_envelope(config):
    validate_schema(envelope(), config)
    groups = config.get("model", {}).get("input_features", {})
    if not isinstance(groups, dict) or any(not isinstance(g, dict) for g in groups.values()):
        raise ValueError("Invalid input_features")
    for name, opt in config.get("histories", {}).items():
        g = groups.get(name, {})
        if not g.get("history_pooling"):
            raise ValueError("Unknown history group: " + name)
        if policy_kind(opt) == "top_weight" and not g.get("weight_feature"):
            raise ValueError("Weighted history requires weight_feature")
    for name, g in groups.items():
        if "value_features" not in g:
            continue
        if name not in config.get("histories", {}):
            raise ValueError("Missing aligned history policy: " + name)
        values = g["value_features"]
        if not isinstance(values, list) or not values:
            raise ValueError("Invalid value_features")
        if any(not isinstance(field, str) or not field for field in values) or len(
            set(values)
        ) != len(values):
            raise ValueError("value_features must contain distinct field names")


def load_config(path, *, prepared=False):
    path = Path(path)
    data = path.read_text()
    config = yaml.safe_load(data) if path.suffix.lower() in {".yaml", ".yml"} else json.loads(data)
    if prepared:
        public = dict(config)
        if not public.pop("prepared_identity", None):
            raise ValueError("Expected a resolved prepared configuration")
        validate_schema(envelope(), public)
    else:
        validate_envelope(config)
    return config
