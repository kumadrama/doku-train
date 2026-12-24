"""Validate the immutable inference artifact before exposing its model."""

import hashlib
import json
from pathlib import Path


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(root):
    root = Path(root).resolve()
    actual = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("model symlinks forbidden")
        if path.is_file() and path != root / "manifest.json":
            actual[path.relative_to(root).as_posix()] = checksum(path)
    manifest = json.loads((root / "manifest.json").read_text())
    version = manifest.get("version")
    if (
        version
        not in {"doku-tf-inference/v1", "doku-tf-inference/v2", "doku-tf-cangen-inference/v1"}
        or manifest["files"] != actual
    ):
        raise ValueError("invalid artifact inventory")
    signature = json.loads((root / "signature.json").read_text())
    if version == "doku-tf-cangen-inference/v1":
        import numpy as np

        tasks = signature.get("tasks")
        embedding_dim = signature.get("embedding_dim")
        item_count = manifest.get("item_count")
        if (
            signature.get("version") != "doku-tf-cangen-signature/v1"
            or signature.get("model_type") != "cangen"
            or signature.get("model_version") != manifest["model_version"]
            or signature.get("input_stage") != "organized_padded_features"
            or signature.get("response_order") != "request_order"
            or "item_count" in signature
            or not isinstance(tasks, list)
            or not tasks
            or len(set(tasks)) != len(tasks)
            or any(not isinstance(name, str) or not name for name in tasks)
            or not isinstance(signature.get("outputs"), dict)
            or set(signature["outputs"]) != set(tasks)
            or type(embedding_dim) is not int
            or embedding_dim <= 0
            or type(item_count) is not int
            or item_count <= 0
            or not signature.get("inputs")
            or not (root / "saved_model/saved_model.pb").is_file()
            or not (root / "item_embeddings.npz").is_file()
        ):
            raise ValueError("unsupported cangen model signature")
        config = json.loads((root / "feature-config.json").read_text())
        with np.load(str(root / "item_embeddings.npz"), allow_pickle=False) as npz:
            if "drama_ids" not in npz:
                raise ValueError("item_embeddings.npz missing drama_ids")
            drama_ids = np.ascontiguousarray(npz["drama_ids"], dtype=np.int64)
            if (
                drama_ids.ndim != 1
                or drama_ids.shape[0] != item_count
                or not (drama_ids > 0).all()
                or (item_count > 1 and not (np.diff(drama_ids) > 0).all())
            ):
                raise ValueError("invalid drama_ids in item_embeddings.npz")
            item_embeddings = {}
            for name in tasks:
                key = f"emb_{name}"
                if key not in npz:
                    raise ValueError(f"item_embeddings.npz missing {key}")
                mat = np.ascontiguousarray(npz[key], dtype=np.float32)
                if mat.shape != (item_count, embedding_dim) or not np.isfinite(mat).all():
                    raise ValueError(f"invalid embedding matrix for {name}")
                item_embeddings[name] = mat
        return {
            "root": root,
            "contract": version,
            "version": manifest["model_version"],
            "signature": signature,
            "config": config,
            "drama_ids": drama_ids,
            "item_embeddings": item_embeddings,
        }
    if (
        signature.get("version")
        != ("doku-tf-signature/v2" if version.endswith("/v2") else "doku-tf-signature/v1")
        or signature.get("model_version") != manifest["model_version"]
        or signature.get("input_stage")
        != ("organized_struct_features" if version.endswith("/v2") else "organized_padded_features")
        or signature.get("response_order") != "request_order"
        or not isinstance(signature.get("outputs"), dict)
        or not signature["outputs"]
        or any(not name for name in signature["outputs"])
        or set(signature.get("output_units", signature["outputs"])) != set(signature["outputs"])
        or not signature["inputs"]
        or not (root / "saved_model/saved_model.pb").is_file()
    ):
        raise ValueError("unsupported model signature")
    config = json.loads((root / "feature-config.json").read_text())
    if version.endswith("/v2"):
        from .input_layout import validate

        widths = validate(config.get("input_layout"))
        for spec in signature["inputs"].values():
            field = spec.get("source_field")
            component = spec.get("component")
            if component is not None:
                if field not in widths or spec.get("width") != widths[field]:
                    raise ValueError("invalid array input metadata")
                if component == "values":
                    valid = spec.get("shape") == [None, widths[field]]
                elif component == "lengths":
                    valid = spec.get("shape") == [None] and spec.get("dtype") == "int64"
                else:
                    valid = False
                if not valid:
                    raise ValueError("invalid array component signature")
    return {
        "root": root,
        "contract": version,
        "version": manifest["model_version"],
        "signature": signature,
        "config": config,
    }
