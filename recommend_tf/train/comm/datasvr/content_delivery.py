"""Verified reader for immutable Drama FYP content-backfill deliveries (v2/v3)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..content_delivery_contract import (
    CONTENT_DERIVED_COLUMNS,
    CONTENT_VERSION_COLUMN,
    CONTENT_VERSION_DTYPE,
    content_flag_references,
    content_lookup_plan,
    has_history_pretrained_vectors,
    history_content_sources,
    inject_content_dtypes,
    required_dictionaries,
    target_content_source_field,
    validate_content_delivery_config,
    validate_content_delivery_model_compat,
)
from .published_dataset import PublishedDataset

SUPPORTED_VERSIONS = {
    "drama-fyp-content-delivery/v2",
    "drama-fyp-content-delivery/v3",
}
DAILY_V1_VERSION = "drama-content-embedding-daily/v1"
SAMPLE_VERSION_COLUMN = "i_cu_emb_version"
_SAMPLE_VERSION_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}):([0-9a-f]{12})$")

__all__ = [
    "CONTENT_DERIVED_COLUMNS",
    "CONTENT_VERSION_COLUMN",
    "CONTENT_VERSION_DTYPE",
    "DAILY_V1_VERSION",
    "SAMPLE_VERSION_COLUMN",
    "SUPPORTED_VERSIONS",
    "ContentDelivery",
    "DailyContentLookup",
    "content_flag_references",
    "content_lookup_plan",
    "has_history_pretrained_vectors",
    "history_content_sources",
    "inject_content_dtypes",
    "load_daily_content_lookup",
    "load_materialized_dictionaries",
    "materialize_daily_dictionaries",
    "materialize_dictionaries",
    "required_dictionaries",
    "target_content_source_field",
    "validate_content_delivery_config",
    "validate_content_delivery_model_compat",
]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _save_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a standard .npz archive with fixed ZIP timestamps for bit-identical digests."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(info, buf.getvalue())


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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
    ids_np = np.asarray(ids.to_numpy(zero_copy_only=False), dtype=np.int64)
    flat = vec_col.combine_chunks().values.to_numpy(zero_copy_only=False)
    matrix = np.asarray(flat, dtype=np.float32).reshape(len(ids_np), dimension)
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
    return ids_np, matrix, outlines


def _read_daily_manifest(
    dataset: PublishedDataset,
    daily_root_uri: str,
    dt: str,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    uri = f"{daily_root_uri.rstrip('/')}/dt={dt}/manifest.json"
    raw = dataset._read(uri)
    actual_sha256 = _sha256_bytes(raw)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"daily content manifest {dt} SHA-256 mismatch")
    body = _verify_receipt(raw, actual_sha256, f"daily content manifest {dt}")
    if body.get("version") != DAILY_V1_VERSION:
        raise ValueError(f"Unsupported daily content manifest version: {body.get('version')}")
    if body.get("dataset_id") != "drama-fyp-rank":
        raise ValueError("Unexpected daily content manifest dataset_id")
    if body.get("dt") != dt:
        raise ValueError(f"Daily content manifest dt mismatch: expected {dt}, got {body.get('dt')}")
    if not isinstance(body.get("dimension"), int) or body["dimension"] <= 0:
        raise ValueError("Invalid daily content manifest vector dimension")
    if body.get("missing_index") != 0:
        raise ValueError("Expected missing_index == 0")
    return body, uri, actual_sha256


def _shard_has_version_column(dataset: PublishedDataset, part: dict[str, Any]) -> bool:
    if dataset.daily_fields:
        return SAMPLE_VERSION_COLUMN in dataset.daily_fields[part["uri"]]
    return SAMPLE_VERSION_COLUMN in dataset.dtypes


def _parse_sample_version(value: Any) -> tuple[str, str]:
    if not isinstance(value, str):
        raise ValueError(f"Invalid {SAMPLE_VERSION_COLUMN} value: {value!r}")
    match = _SAMPLE_VERSION_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"Invalid {SAMPLE_VERSION_COLUMN} format: {value!r}")
    return match.group(1), match.group(2)


def _scan_daily_sample_versions(
    dataset: PublishedDataset,
    splits: tuple[str, ...],
    *,
    use_sample_version: bool,
) -> tuple[list[str], set[tuple[str, str]]]:
    fallback_dates: set[str] = set()
    referenced_versions: set[tuple[str, str]] = set()
    partition_dates: set[str] = set()
    batch_size = int(dataset.config["batch_size"])
    use_threads = dataset.config["execution"]["arrow_threads"] > 1
    for split in splits:
        for part in dataset.partitions(split):
            part_dt = part["event_time_from"][:10]
            partition_dates.add(part_dt)
            if not use_sample_version or not _shard_has_version_column(dataset, part):
                fallback_dates.add(part_dt)
                continue
            path = dataset._shard(part)
            pf = pq.ParquetFile(path)
            if SAMPLE_VERSION_COLUMN not in pf.schema_arrow.names:
                raise ValueError(f"missing required columns: {{{SAMPLE_VERSION_COLUMN!r}}}")
            for batch in pf.iter_batches(
                batch_size=batch_size,
                columns=[SAMPLE_VERSION_COLUMN],
                use_threads=use_threads,
            ):
                col = batch.column(0)
                if col.null_count:
                    fallback_dates.add(part_dt)
                for val in pc.unique(col).to_pylist():
                    if val is None or val == "":
                        continue
                    referenced_versions.add(_parse_sample_version(val))
    required_dates = sorted(fallback_dates | {ver_dt for ver_dt, _ in referenced_versions})
    if not required_dates:
        required_dates = sorted(partition_dates)
    return required_dates, referenced_versions


def materialize_daily_dictionaries(
    dataset: PublishedDataset,
    daily_root_uri: str,
    dates: list[str],
    dict_names: list[str],
    target_dir: Path,
    *,
    daily_sha256: dict[str, str] | None = None,
    need_outlines: bool = False,
    referenced_versions: set[tuple[str, str]] | None = None,
    use_sample_version: bool = True,
) -> tuple[dict[str, Any], np.ndarray | None, DailyContentLookup]:
    if not dates:
        raise ValueError("Daily content delivery requires at least one dataset date")
    if not dict_names:
        raise ValueError(
            "Daily content delivery requires at least one pretrained_vector dictionary"
        )
    expected_digests = daily_sha256 or {}
    if daily_sha256 is not None:
        missing_sha = [dt for dt in dates if dt not in expected_digests]
        if missing_sha:
            raise ValueError(f"content_delivery.daily_sha256 missing dates: {missing_sha}")
    dimension: int | None = None
    has_any_outlines = False
    day_records: dict[str, dict[str, Any]] = {}
    day_lookup: dict[str, dict[int, int]] = {}
    key_to_row: dict[tuple[int, bytes], int] = {}
    merged_rows: dict[str, list[np.ndarray]] = {name: [] for name in dict_names}
    merged_outlines: list[bool] = [False]

    for dt in dates:
        manifest, manifest_uri, manifest_sha = _read_daily_manifest(
            dataset, daily_root_uri, dt, expected_digests.get(dt)
        )
        dim = manifest["dimension"]
        if dimension is None:
            dimension = dim
            for name in dict_names:
                merged_rows[name].append(np.zeros((dim,), dtype=np.float32))
        elif dim != dimension:
            raise ValueError(f"Daily content dimension mismatch on {dt}: {dim} vs {dimension}")
        available = manifest.get("dictionaries")
        if not isinstance(available, dict) or not available:
            raise ValueError(f"Daily content manifest missing dictionaries on {dt}")
        missing = [name for name in dict_names if name not in available]
        if missing:
            raise ValueError(f"Requested dictionaries not in daily manifest {dt}: {missing}")

        ref_ids: np.ndarray | None = None
        day_matrices: dict[str, np.ndarray] = {}
        day_outlines: np.ndarray | None = None
        for name in dict_names:
            entry = available[name]
            ids_np, matrix, flag = _load_dictionary_table(dataset, entry, dim)
            if ref_ids is None:
                ref_ids = ids_np
            elif not np.array_equal(ref_ids, ids_np):
                raise ValueError(f"Dictionary i_drama_id mismatch on {dt} for {name}")
            day_matrices[name] = matrix
            if flag is not None:
                day_outlines = flag
                has_any_outlines = True
        if need_outlines and day_outlines is None:
            for entry in available.values():
                if entry.get("outline_flag"):
                    ids_np, _, flag = _load_dictionary_table(
                        dataset, entry, dim, expect_outline_flag=True
                    )
                    if ref_ids is not None and not np.array_equal(ref_ids, ids_np):
                        raise ValueError(f"Outline dictionary i_drama_id mismatch on {dt}")
                    day_outlines = flag
                    has_any_outlines = True
                    break
        assert ref_ids is not None
        lookup: dict[int, int] = {}
        for row_idx in range(1, len(ref_ids)):
            drama_id = int(ref_ids[row_idx])
            if drama_id <= 0 or drama_id in lookup:
                raise ValueError(f"Invalid or duplicate i_drama_id {drama_id} on {dt}")
            outline_val = bool(day_outlines[row_idx]) if day_outlines is not None else False
            h = hashlib.sha256()
            for name in dict_names:
                h.update(day_matrices[name][row_idx].tobytes())
            h.update(b"\x01" if outline_val else b"\x00")
            key = (drama_id, h.digest())
            global_idx = key_to_row.get(key)
            if global_idx is None:
                global_idx = len(merged_outlines)
                key_to_row[key] = global_idx
                for name in dict_names:
                    merged_rows[name].append(day_matrices[name][row_idx])
                merged_outlines.append(outline_val)
            lookup[drama_id] = global_idx
        day_lookup[dt] = lookup
        day_records[dt] = {
            "manifest_uri": manifest_uri,
            "manifest_sha256": manifest_sha,
            "content_sha256": manifest["content_sha256"],
            "dictionaries": {
                name: {"uri": available[name]["uri"], "sha256": available[name]["sha256"]}
                for name in dict_names
            },
        }

    for ver_dt, sha12 in sorted(referenced_versions or ()):
        actual_sha = day_records.get(ver_dt, {}).get("content_sha256", "")
        if actual_sha[:12] != sha12:
            raise ValueError(
                f"Daily content dictionary version mismatch for {ver_dt}:{sha12}: "
                f"manifest dt={ver_dt} has content_sha256 prefix {actual_sha[:12]!r}"
            )

    assert dimension is not None
    if len(dates) >= 32767:
        raise ValueError(f"Too many daily content dates for int16 version IDs: {len(dates)}")
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=False)
    records: dict[str, dict[str, Any]] = {}
    for name in dict_names:
        matrix = np.stack(merged_rows[name], axis=0).astype(np.float32, copy=False)
        path = target_dir / f"{name}.npy"
        np.save(path, matrix, allow_pickle=False)
        records[name] = {
            "file": path.name,
            "sha256": _sha256_bytes(path.read_bytes()),
            "shape": list(matrix.shape),
            "dtype": "float32",
        }
    dt_to_id = {dt: vid for vid, dt in enumerate(dates, start=1)}
    version_to_id = {f"{dt}:{day_records[dt]['content_sha256'][:12]}": dt_to_id[dt] for dt in dates}
    lookup_arrays: dict[str, np.ndarray] = {}
    tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for dt in dates:
        vid = dt_to_id[dt]
        items = sorted(day_lookup.pop(dt).items())
        sorted_ids = np.asarray([k for k, _ in items], dtype=np.int64)
        row_indices = np.asarray([v for _, v in items], dtype=np.int32)
        lookup_arrays[f"drama_ids_{vid}"] = sorted_ids
        lookup_arrays[f"row_indices_{vid}"] = row_indices
        tables[vid] = (sorted_ids, row_indices)
    lookup_path = target_dir / "lookup_index.npz"
    _save_deterministic_npz(lookup_path, lookup_arrays)
    lookup_record = {
        "file": lookup_path.name,
        "sha256": _sha256_bytes(lookup_path.read_bytes()),
        "dt_to_id": dt_to_id,
        "version_to_id": version_to_id,
    }
    outlines_arr = np.asarray(merged_outlines, dtype=np.bool_) if has_any_outlines else None
    outlines_record: dict[str, Any] | None = None
    if outlines_arr is not None:
        outlines_path = target_dir / "outlines.npy"
        np.save(outlines_path, outlines_arr, allow_pickle=False)
        outlines_record = {
            "file": outlines_path.name,
            "sha256": _sha256_bytes(outlines_path.read_bytes()),
            "shape": list(outlines_arr.shape),
            "dtype": "bool",
        }
    metadata: dict[str, Any] = {
        "daily_root_uri": daily_root_uri,
        "version": DAILY_V1_VERSION,
        "dimension": dimension,
        "use_sample_version": bool(use_sample_version),
        "days": day_records,
        "dictionaries": records,
        "lookup_index": lookup_record,
    }
    if outlines_record is not None:
        metadata["outlines"] = outlines_record
    (target_dir / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))
    daily_lookup = DailyContentLookup(
        tables,
        outlines=outlines_arr,
        dt_to_id=dt_to_id,
        version_to_id=version_to_id,
    )
    return metadata, outlines_arr, daily_lookup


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
        _, matrix, flag = _load_dictionary_table(dataset, entry, dimension)
        loaded[name] = (matrix, entry)
        if flag is not None:
            outlines = flag
    if need_outlines and outlines is None:
        for entry in available.values():
            if entry.get("outline_flag"):
                _, _, outlines = _load_dictionary_table(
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


class DailyContentLookup:
    """Vectorized (content_version_id, drama_id) -> int32 row-index lookup for InputPipeline."""

    def __init__(
        self,
        tables: dict[int, tuple[np.ndarray, np.ndarray]],
        *,
        outlines: np.ndarray | None = None,
        dt_to_id: dict[str, int] | None = None,
        version_to_id: dict[str, int] | None = None,
    ) -> None:
        self.tables = tables
        self.outlines = outlines
        self.dt_to_id = dict(dt_to_id or {})
        self.version_to_id = dict(version_to_id or {})

    def lookup_array(self, version_ids: np.ndarray, keys: np.ndarray) -> np.ndarray:
        vids = np.asarray(version_ids, dtype=np.int16)
        keys_arr = np.asarray(keys, dtype=np.int64)
        if vids.ndim != 1 or keys_arr.shape[0] != vids.shape[0]:
            raise ValueError(
                f"Unaligned content_version_id ({vids.shape}) and keys ({keys_arr.shape})"
            )
        out = np.zeros(keys_arr.shape, dtype=np.int32)
        for vid in np.unique(vids):
            vid_int = int(vid)
            if vid_int == 0:
                continue
            table = self.tables.get(vid_int)
            if table is None:
                raise ValueError(f"Unknown content_version_id: {vid_int}")
            sorted_ids, row_indices = table
            if not len(sorted_ids):
                continue
            rows = np.flatnonzero(vids == vid_int)
            sub_keys = keys_arr[rows]
            pos = np.searchsorted(sorted_ids, sub_keys)
            valid = (sub_keys > 0) & (pos < len(sorted_ids))
            safe_pos = np.where(valid, pos, 0)
            matched = valid & (sorted_ids[safe_pos] == sub_keys)
            out[rows] = np.where(matched, row_indices[safe_pos], 0).astype(np.int32)
        return out

    def enrich_batch(
        self,
        encoded: dict[str, dict[str, Any]],
        params: Any,
        *,
        plan: tuple[str | None, set[str], dict[str, list[str]]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        item = encoded["item"]
        if CONTENT_VERSION_COLUMN not in item:
            return encoded
        version_ids = np.asarray(item.pop(CONTENT_VERSION_COLUMN), dtype=np.int16)
        target_src, flags, history_sources = content_lookup_plan(params) if plan is None else plan
        if target_src is not None or flags:
            src_col = target_src or "i_drama_id"
            if src_col not in item:
                raise ValueError(f"Missing target content source column in batch: {src_col}")
            cidx = self.lookup_array(version_ids, item[src_col])
            if target_src is not None or "content_index" in flags:
                item["content_index"] = cidx
            if "content_present" in flags:
                item["content_present"] = (cidx > 0).astype(np.float32)
            if "has_episode_outlines" in flags:
                if self.outlines is not None:
                    item["has_episode_outlines"] = self.outlines[cidx].astype(np.float32)
                else:
                    item["has_episode_outlines"] = np.zeros(len(version_ids), dtype=np.float32)
        for domain, src_fields in history_sources.items():
            dom_tensors = encoded[domain]
            for src_field in src_fields:
                if src_field not in dom_tensors:
                    raise ValueError(
                        f"Missing history content source column in batch: {domain}/{src_field}"
                    )
                dom_tensors[f"{src_field}__content_index"] = self.lookup_array(
                    version_ids, dom_tensors[src_field]
                )
        return encoded


def load_daily_content_lookup(target_dir: Path) -> DailyContentLookup:
    target_dir = Path(target_dir)
    metadata = json.loads((target_dir / "metadata.json").read_text())
    rec = metadata.get("lookup_index")
    if not isinstance(rec, dict):
        raise ValueError("Materialized daily content delivery missing lookup_index metadata")
    path = (target_dir / rec["file"]).resolve()
    if not path.is_relative_to(target_dir.resolve()):
        raise ValueError("Materialized lookup_index escapes target directory")
    _checked_bytes(path.read_bytes(), rec["sha256"], "materialized lookup_index")
    dt_to_id = {str(dt): int(vid) for dt, vid in rec["dt_to_id"].items()}
    version_to_id = {str(ver): int(vid) for ver, vid in rec["version_to_id"].items()}
    tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with np.load(path, allow_pickle=False) as data:
        for vid in sorted(set(dt_to_id.values())):
            id_key = f"drama_ids_{vid}"
            idx_key = f"row_indices_{vid}"
            if id_key not in data.files or idx_key not in data.files:
                raise ValueError(f"lookup_index missing tables for version_id {vid}")
            sorted_ids = np.asarray(data[id_key], dtype=np.int64)
            row_indices = np.asarray(data[idx_key], dtype=np.int32)
            if sorted_ids.ndim != 1 or row_indices.shape != sorted_ids.shape:
                raise ValueError(f"lookup_index shape mismatch for version_id {vid}")
            if len(sorted_ids) > 1 and not np.all(sorted_ids[:-1] < sorted_ids[1:]):
                raise ValueError(f"lookup_index drama_ids not strictly sorted for version_id {vid}")
            tables[vid] = (sorted_ids, row_indices)
    outlines: np.ndarray | None = None
    outlines_rec = metadata.get("outlines")
    if outlines_rec is not None:
        out_path = (target_dir / outlines_rec["file"]).resolve()
        if not out_path.is_relative_to(target_dir.resolve()):
            raise ValueError("Materialized outlines escapes target directory")
        _checked_bytes(out_path.read_bytes(), outlines_rec["sha256"], "materialized outlines")
        arr = np.load(out_path, allow_pickle=False)
        if arr.dtype != np.bool_ or list(arr.shape) != outlines_rec["shape"]:
            raise ValueError("Materialized outlines shape/dtype mismatch")
        outlines = arr
    return DailyContentLookup(
        tables,
        outlines=outlines,
        dt_to_id=dt_to_id,
        version_to_id=version_to_id,
    )


class ContentDelivery:
    """Aligns PublishedDataset shards with a verified content-backfill or daily v1 delivery."""

    def __init__(
        self,
        dataset: PublishedDataset,
        cfg: dict[str, Any],
        dict_names: list[str],
        prepared_root: Path,
        *,
        need_outlines: bool = False,
        splits: tuple[str, ...] = ("train", "validation", "test"),
    ) -> None:
        self.dataset = dataset
        self.cfg = cfg
        self.dict_names = list(dict_names)
        self.is_daily = "daily_root_uri" in cfg
        self.use_sample_version = bool(cfg.get("use_sample_version", True))
        self.dt_to_id: dict[str, int] | None = None
        self.version_to_id: dict[str, int] | None = None
        self.daily_lookup: DailyContentLookup | None = None
        self.primary: dict[str, Any] | None = None
        self.primary_root: str | None = None
        self.test_delivery: dict[str, Any] | None = None
        self.test_root: str | None = None
        self.test_meta: dict[str, Any] | None = None
        self.test_outlines: np.ndarray | None = None

        if self.is_daily:
            all_dates, referenced_versions = _scan_daily_sample_versions(
                dataset, splits, use_sample_version=self.use_sample_version
            )
            self.primary_meta, self.primary_outlines, self.daily_lookup = (
                materialize_daily_dictionaries(
                    dataset,
                    cfg["daily_root_uri"],
                    all_dates,
                    self.dict_names,
                    prepared_root / "content_vectors",
                    daily_sha256=cfg.get("daily_sha256"),
                    need_outlines=need_outlines,
                    referenced_versions=referenced_versions,
                    use_sample_version=self.use_sample_version,
                )
            )
            self.dt_to_id = dict(self.daily_lookup.dt_to_id)
            self.version_to_id = dict(self.daily_lookup.version_to_id)
        else:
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
        assert self.primary is not None and self.primary_root is not None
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

    def _iter_daily_batches(self, split: str, columns: set[str]) -> Iterator[dict[str, list[Any]]]:
        assert self.dt_to_id is not None
        assert self.version_to_id is not None
        parts = self.dataset.partitions(split)
        if not parts:
            return
        want_version_id = CONTENT_VERSION_COLUMN in columns
        derived_legacy = columns & set(CONTENT_DERIVED_COLUMNS)
        if derived_legacy:
            raise ValueError(
                f"daily content_delivery no longer materializes {sorted(derived_legacy)} during "
                f"prepare; request {CONTENT_VERSION_COLUMN} and resolve via DailyContentLookup"
            )
        raw_columns = columns - {CONTENT_VERSION_COLUMN}
        for part in parts:
            dt = part["event_time_from"][:10]
            has_ver = self.use_sample_version and _shard_has_version_column(self.dataset, part)
            fallback_vid = self.dt_to_id.get(dt)
            if not has_ver and fallback_vid is None:
                raise ValueError(f"Daily content dictionary missing for date {dt}")
            shard_raw_columns = set(raw_columns)
            if want_version_id:
                if has_ver:
                    shard_raw_columns.add(SAMPLE_VERSION_COLUMN)
                elif not shard_raw_columns:
                    # Keep one validated column so batch row count is preserved when only
                    # content_version_id is requested from a shard without i_cu_emb_version.
                    shard_raw_columns.add("impression_time")
            path = self.dataset._shard(part)
            for batch in self.dataset._columns_in_shard(part, path, shard_raw_columns):
                out = {name: batch[name] for name in raw_columns}
                if want_version_id:
                    if has_ver:
                        versions = batch[SAMPLE_VERSION_COLUMN]
                        vids: list[int] = []
                        for ver in versions:
                            if ver == "":
                                vids.append(0)
                            elif ver is None:
                                if fallback_vid is None:
                                    raise ValueError(
                                        f"Daily content dictionary missing for date {dt}"
                                    )
                                vids.append(fallback_vid)
                            else:
                                vid = self.version_to_id.get(ver)
                                if vid is None:
                                    raise ValueError(
                                        f"Unverified {SAMPLE_VERSION_COLUMN} {ver!r} "
                                        f"in shard {part['uri']}"
                                    )
                                vids.append(vid)
                        out[CONTENT_VERSION_COLUMN] = vids
                    else:
                        assert fallback_vid is not None
                        if not batch:
                            raise ValueError(
                                f"Cannot determine batch row count for {CONTENT_VERSION_COLUMN} "
                                f"in shard {part['uri']}"
                            )
                        n = len(next(iter(batch.values())))
                        out[CONTENT_VERSION_COLUMN] = [fallback_vid] * n
                yield out

    def iter_batches(self, split: str, columns: set[str]) -> Iterator[dict[str, list[Any]]]:
        if self.is_daily:
            yield from self._iter_daily_batches(split, columns)
            return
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
