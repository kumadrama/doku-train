"""Verified reader for immutable Drama FYP content-backfill deliveries (v2/v3)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .published_dataset import PublishedDataset

SUPPORTED_VERSIONS = {
    "drama-fyp-content-delivery/v2",
    "drama-fyp-content-delivery/v3",
}
CONTENT_DERIVED_COLUMNS = {
    "content_index": "int32",
    "content_present": "float32",
    "has_episode_outlines": "float32",
}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _checked_bytes(raw: bytes, expected_sha256: str, label: str) -> bytes:
    if _sha256_bytes(raw) != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    return raw


def _verify_receipt(raw: bytes, expected_sha256: str, label: str) -> dict[str, Any]:
    body = json.loads(_checked_bytes(raw, expected_sha256, label))
    signature = body.get("content_sha256")
    if not isinstance(signature, str):
        raise ValueError(f"{label} missing content_sha256")
    unsigned = {k: v for k, v in body.items() if k != "content_sha256"}
    if _sha256_bytes(_canonical_json(unsigned)) != signature:
        raise ValueError(f"{label} content_sha256 signature mismatch")
    return body


def validate_content_delivery_config(config: dict[str, Any]) -> dict[str, str] | None:
    value = config.get("content_delivery")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("content_delivery must be a mapping")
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


def _dictionaries_from_delivery(delivery: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if delivery["version"] == "drama-fyp-content-delivery/v3":
        dicts = delivery.get("dictionaries")
        if not isinstance(dicts, dict) or not dicts:
            raise ValueError("v3 delivery missing dictionaries")
        return dicts
    return {
        "cu4plus9": {
            "uri": delivery["vectors_uri"],
            "sha256": delivery["vectors_sha256"],
        }
    }


def _read_delivery(
    dataset: PublishedDataset, uri: str, expected_sha256: str
) -> tuple[dict[str, Any], str]:
    raw = _checked_bytes(dataset._read(uri), expected_sha256, "content delivery")
    body = json.loads(raw)
    if body.get("version") not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported content delivery version: {body.get('version')}")
    if body.get("dataset_id") != "drama-fyp-rank":
        raise ValueError("Unexpected content delivery dataset_id")
    if not isinstance(body.get("dimension"), int) or body["dimension"] <= 0:
        raise ValueError("Invalid content delivery vector dimension")
    if body.get("missing_index") != 0:
        raise ValueError("Expected missing_index == 0")
    root_prefix = uri.rsplit("/", 1)[0] + "/"
    return body, root_prefix


def _load_dictionary_table(
    dataset: PublishedDataset,
    entry: dict[str, Any],
    dimension: int,
    *,
    expect_outline_flag: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    raw = _checked_bytes(dataset._read(entry["uri"]), entry["sha256"], "vector dictionary")
    table = pq.ParquetFile(pa.BufferReader(raw)).read()
    ids = table["i_drama_id"].combine_chunks()
    vec_col = table["content_vector"]
    if (
        ids.type != pa.int64()
        or ids.null_count
        or len(ids) < 1
        or ids[0].as_py() != 0
        or vec_col.type != pa.list_(pa.float32(), dimension)
        or vec_col.null_count
    ):
        raise ValueError("Invalid content vector dictionary schema or zero row")
    flat = vec_col.combine_chunks().values.to_numpy(zero_copy_only=False)
    matrix = np.asarray(flat, dtype=np.float32).reshape(len(ids), dimension)
    if not np.all(matrix[0] == 0.0):
        raise ValueError("Content vector dictionary row 0 must be all zeros")
    outlines = None
    outline_col = entry.get("outline_flag")
    if outline_col or expect_outline_flag:
        col_name = outline_col or "has_episode_outlines"
        if col_name not in table.schema.names:
            raise ValueError(f"Missing outline flag column {col_name}")
        flag_arr = table[col_name].combine_chunks()
        if flag_arr.type != pa.bool_() or flag_arr.null_count or flag_arr[0].as_py():
            raise ValueError("Invalid outline flag column in vector dictionary")
        outlines = np.asarray(flag_arr.to_numpy(zero_copy_only=False), dtype=np.bool_)
    return matrix, outlines


def materialize_dictionaries(
    dataset: PublishedDataset,
    delivery: dict[str, Any],
    delivery_uri: str,
    delivery_sha256: str,
    dict_names: list[str],
    target_dir: Path,
    *,
    need_outlines: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    available = _dictionaries_from_delivery(delivery)
    missing = [name for name in dict_names if name not in available]
    if missing:
        raise ValueError(f"Requested dictionaries not in delivery: {missing}")
    dimension = delivery["dimension"]
    outlines: np.ndarray | None = None
    loaded: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    for name in dict_names:
        entry = available[name]
        matrix, flag = _load_dictionary_table(dataset, entry, dimension)
        loaded[name] = (matrix, entry)
        if flag is not None:
            outlines = flag
    if need_outlines and outlines is None:
        for entry in available.values():
            if entry.get("outline_flag"):
                _, outlines = _load_dictionary_table(
                    dataset, entry, dimension, expect_outline_flag=True
                )
                break
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=False)
    records: dict[str, dict[str, Any]] = {}
    for name, (matrix, entry) in loaded.items():
        path = target_dir / f"{name}.npy"
        np.save(path, matrix, allow_pickle=False)
        records[name] = {
            "file": path.name,
            "sha256": _sha256_bytes(path.read_bytes()),
            "source_uri": entry["uri"],
            "source_sha256": entry["sha256"],
            "shape": list(matrix.shape),
            "dtype": "float32",
        }
    metadata = {
        "delivery_uri": delivery_uri,
        "delivery_sha256": delivery_sha256,
        "version": delivery["version"],
        "dimension": dimension,
        "dictionaries": records,
    }
    (target_dir / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))
    return metadata, outlines


def load_materialized_dictionaries(
    target_dir: Path, dict_names: list[str]
) -> dict[str, np.ndarray]:
    target_dir = Path(target_dir)
    metadata = json.loads((target_dir / "metadata.json").read_text())
    records = metadata["dictionaries"]
    result: dict[str, np.ndarray] = {}
    for name in dict_names:
        if name not in records:
            raise ValueError(f"Materialized dictionary missing: {name}")
        rec = records[name]
        path = (target_dir / rec["file"]).resolve()
        if not path.is_relative_to(target_dir.resolve()):
            raise ValueError("Materialized dictionary escapes target directory")
        _checked_bytes(path.read_bytes(), rec["sha256"], f"materialized dictionary {name}")
        arr = np.load(path, allow_pickle=False)
        if arr.dtype != np.float32 or list(arr.shape) != rec["shape"]:
            raise ValueError(f"Materialized dictionary shape/dtype mismatch for {name}")
        result[name] = arr
    return result


class ContentDelivery:
    """Aligns PublishedDataset shards with a verified content-backfill delivery."""

    def __init__(
        self,
        dataset: PublishedDataset,
        cfg: dict[str, str],
        dict_names: list[str],
        prepared_root: Path,
        *,
        need_outlines: bool = False,
    ) -> None:
        self.dataset = dataset
        self.cfg = cfg
        self.dict_names = list(dict_names)
        self.primary, self.primary_root = _read_delivery(dataset, cfg["uri"], cfg["sha256"])
        self.primary_meta, self.primary_outlines = materialize_dictionaries(
            dataset,
            self.primary,
            cfg["uri"],
            cfg["sha256"],
            self.dict_names,
            prepared_root / "content_vectors",
            need_outlines=need_outlines,
        )
        self.test_delivery: dict[str, Any] | None = None
        self.test_root: str | None = None
        self.test_meta: dict[str, Any] | None = None
        self.test_outlines: np.ndarray | None = None
        if cfg.get("test_uri"):
            self.test_delivery, self.test_root = _read_delivery(
                dataset, cfg["test_uri"], cfg["test_sha256"]
            )
            self.test_meta, self.test_outlines = materialize_dictionaries(
                dataset,
                self.test_delivery,
                cfg["test_uri"],
                cfg["test_sha256"],
                self.dict_names,
                prepared_root / "content_vectors_test",
                need_outlines=need_outlines,
            )

    def identity_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"primary": self.primary_meta}
        if self.test_meta is not None:
            payload["test"] = self.test_meta
        return payload

    def _split_source(
        self, split: str
    ) -> tuple[dict[str, Any], str, dict[str, Any], np.ndarray | None] | None:
        if split in ("train", "validation"):
            if split not in self.primary:
                raise ValueError(f"Primary content delivery missing split {split}")
            return self.primary, self.primary_root, self.primary[split], self.primary_outlines
        if split == "test":
            if self.test_delivery is not None and self.test_root is not None:
                entry = self.test_delivery.get("forward_validation") or self.test_delivery.get(
                    "validation"
                )
                if entry is None:
                    raise ValueError("test_uri content delivery missing forward_validation")
                return self.test_delivery, self.test_root, entry, self.test_outlines
            if "test" in self.primary:
                return self.primary, self.primary_root, self.primary["test"], self.primary_outlines
            return None
        raise ValueError(f"Unsupported split: {split}")

    def iter_batches(self, split: str, columns: set[str]) -> Iterator[dict[str, list[Any]]]:
        resolved = self._split_source(split)
        if resolved is None:
            if self.dataset.partitions(split):
                raise ValueError(
                    "test split has partitions but content_delivery.test_uri is not configured"
                )
            return
        _, delivery_root, split_ptr, outlines = resolved
        split_manifest = _verify_receipt(
            self.dataset._read(split_ptr["manifest_uri"]),
            split_ptr["manifest_sha256"],
            f"content split {split}",
        )
        parts = self.dataset.partitions(split)
        dataset_dates = {part["event_time_from"][:10] for part in parts}
        selected_days = [
            day_entry for day_entry in split_manifest["days"] if day_entry["date"] in dataset_dates
        ]
        if not selected_days:
            raise ValueError(
                f"Content delivery split {split} has no overlap with dataset split dates "
                f"{sorted(dataset_dates)}"
            )
        part_by_uri = {part["uri"]: part for part in parts}
        derived = columns & set(CONTENT_DERIVED_COLUMNS)
        raw_columns = (columns - derived) | {"i_drama_id"}

        for day_entry in selected_days:
            day_manifest = _verify_receipt(
                self.dataset._read(day_entry["manifest_uri"]),
                day_entry["manifest_sha256"],
                f"content day {day_entry['date']}",
            )
            idx_uri = delivery_root + day_manifest["path"]
            idx_raw = _checked_bytes(
                self.dataset._read(idx_uri),
                day_manifest["sha256"],
                f"content indices {day_entry['date']}",
            )
            idx_table = pq.ParquetFile(pa.BufferReader(idx_raw)).read()
            if len(idx_table) != day_manifest["totals"]["rows"]:
                raise ValueError(f"Content indices row count mismatch on {day_entry['date']}")
            idx_ids = idx_table["i_drama_id"].combine_chunks().to_numpy(zero_copy_only=False)
            idx_vals = idx_table["content_index"].combine_chunks().to_numpy(zero_copy_only=False)
            for s in day_manifest["slices"]:
                uri = s["uri"]
                if uri not in part_by_uri:
                    raise ValueError(f"Content slice URI not found in dataset split {split}: {uri}")
                part = part_by_uri[uri]
                if part["sha256"] != s["sha256"] or part["rows"] != s["rows"]:
                    raise ValueError(f"Content slice metadata mismatch for {uri}")
                path = self.dataset._shard(part)
                start = s["start"]
                expected_rows = s["rows"]
                slice_ids = idx_ids[start : start + expected_rows]
                slice_vals = idx_vals[start : start + expected_rows]
                offset = 0
                for batch in self.dataset._columns_in_shard(part, path, raw_columns):
                    drama_ids = batch["i_drama_id"]
                    n = len(drama_ids)
                    expected_ids = slice_ids[offset : offset + n]
                    if len(expected_ids) != n or not np.array_equal(
                        np.asarray(drama_ids, dtype=np.int64), expected_ids
                    ):
                        raise ValueError(f"Content delivery i_drama_id alignment mismatch in {uri}")
                    cidx = slice_vals[offset : offset + n].astype(np.int32, copy=False)
                    offset += n
                    out = {name: batch[name] for name in columns if name not in derived}
                    if "content_index" in derived:
                        out["content_index"] = cidx.tolist()
                    if "content_present" in derived:
                        out["content_present"] = (cidx > 0).astype(np.float32).tolist()
                    if "has_episode_outlines" in derived:
                        if outlines is not None:
                            out["has_episode_outlines"] = outlines[cidx].astype(np.float32).tolist()
                        else:
                            out["has_episode_outlines"] = [0.0] * n
                    yield out
                if offset != expected_rows:
                    raise ValueError(f"Content slice row count mismatch in {uri}")
