"""Read-only S3 dual-source drama profile catalog loader for Cangen export.

Primary source:
  DynamoDB PITR export of ``doku-ddb-feature.drama_features`` (``status == 1``)
  supplying ``i_drama_id``, ``i_genre_v2_ids``, ``i_ep_cnt``, ``i_typ``, ``i_author_id``.

Secondary left-join source:
  ``doku-mono/reco-offline`` prepared base-feature bundle
  (``prepared-base-feature-manifest/v1``, ``drama_base/part-00000.parquet``)
  supplying ``i_quality_score`` when ``quality.status == "READY"``.
"""

import base64
import gzip
import hashlib
import io
import json
import math
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

SCHEMA_VERSION = "doku-cangen-item-catalog/v1"
PREPARED_MANIFEST_VERSION = "prepared-base-feature-manifest/v1"
DRAMA_BASE_DATASET = "DRAMA_BASE"
DEFAULT_MAX_DOWNLOAD_BYTES = 268435456  # 256 MiB
DEFAULT_MAX_DECOMPRESSED_BYTES = 536870912  # 512 MiB


def _validate_safe_prefix(prefix, label):
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(f"{label} required")
    if prefix.startswith("/") or ".." in prefix.split("/"):
        raise ValueError(f"invalid path traversal in {label}: {prefix}")


def _validate_contained_key(key, allowed_prefix, label):
    if not isinstance(key, str) or not key or key.startswith("/"):
        raise ValueError(f"invalid S3 key for {label}: {key}")
    parts = key.split("/")
    if ".." in parts:
        raise ValueError(f"path traversal forbidden in {label}: {key}")
    if not key.startswith(allowed_prefix):
        raise ValueError(f"{label} escapes allowed prefix {allowed_prefix}: {key}")


def validate_item_catalog_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("item_catalog must be a mapping")
    if spec.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported item_catalog schema_version: {spec.get('schema_version')}")

    for key in ("ddb_drama_features", "reco_offline_base_feature"):
        section = spec.get(key)
        if not isinstance(section, dict):
            raise ValueError(f"item_catalog.{key} must be a mapping")
        bucket = section.get("bucket")
        prefix = section.get("prefix")
        if not isinstance(bucket, str) or not bucket.strip():
            raise ValueError(f"item_catalog.{key}.bucket required")
        _validate_safe_prefix(prefix, f"item_catalog.{key}.prefix")
        lookback = section.get("lookback_days", 3)
        if type(lookback) is not int or lookback < 0 or lookback > 30:
            raise ValueError(f"item_catalog.{key}.lookback_days must be int in [0, 30]")

    status_val = spec["ddb_drama_features"].get("status_published_value", 1)
    if type(status_val) is not int or status_val <= 0:
        raise ValueError("status_published_value must be a positive int")

    min_items = spec.get("min_item_count", 1)
    if type(min_items) is not int or min_items < 1:
        raise ValueError("min_item_count must be a positive int")

    max_drop = spec.get("max_drop_ratio", 0.2)
    if isinstance(max_drop, bool) or not isinstance(max_drop, (int, float)):
        raise ValueError("max_drop_ratio must be numeric")
    if not math.isfinite(max_drop) or not 0.0 <= float(max_drop) <= 1.0:
        raise ValueError("max_drop_ratio must be in [0.0, 1.0]")

    prev = spec.get("previous_item_count")
    if prev is not None and (type(prev) is not int or prev < 1):
        raise ValueError("previous_item_count must be None or a positive int")

    budget = spec.get("max_download_bytes", DEFAULT_MAX_DOWNLOAD_BYTES)
    if type(budget) is not int or budget <= 0:
        raise ValueError("max_download_bytes must be a positive int")

    decomp_budget = spec.get("max_decompressed_bytes", DEFAULT_MAX_DECOMPRESSED_BYTES)
    if type(decomp_budget) is not int or decomp_budget <= 0:
        raise ValueError("max_decompressed_bytes must be a positive int")

    return spec


def _parse_s3_uri(uri):
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid s3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


class _BudgetedReader:
    def __init__(self, s3, max_bytes):
        self.s3 = s3
        self.max_bytes = max_bytes
        self.used = 0

    def get_bytes(self, bucket, key):
        resp = self.s3.get_object(Bucket=bucket, Key=key)
        body = resp["Body"]
        chunks = []
        while True:
            chunk = body.read(1024 * 1024)
            if not chunk:
                break
            self.used += len(chunk)
            if self.used > self.max_bytes:
                raise ValueError("item catalog download exceeds max_download_bytes budget")
            chunks.append(chunk)
        return b"".join(chunks)

    def get_optional_bytes(self, bucket, key):
        try:
            return self.get_bytes(bucket, key)
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"} or isinstance(error, FileNotFoundError):
                return None
            raise


def _list_objects(s3, bucket, prefix):
    if hasattr(s3, "get_paginator"):
        paginator = s3.get_paginator("list_objects_v2")
        items = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            items.extend(page.get("Contents", []))
        return items
    items = []
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3.list_objects_v2(**kwargs)
        items.extend(page.get("Contents", []))
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    return items


def _candidate_dates(as_of_date, lookback_days):
    anchor = date.fromisoformat(as_of_date)
    return [(anchor - timedelta(days=offset)).isoformat() for offset in range(lookback_days + 1)]


def _parse_ddb_int(attr, field_name):
    if not isinstance(attr, dict) or "N" not in attr:
        raise ValueError(f"invalid DDB numeric field: {field_name}")
    raw = attr["N"]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"empty DDB numeric field: {field_name}")
    return int(raw)


def _parse_ddb_str(attr, field_name):
    if not isinstance(attr, dict) or "S" not in attr or not isinstance(attr["S"], str):
        raise ValueError(f"invalid DDB string field: {field_name}")
    return attr["S"]


def _parse_ddb_int_list(attr, field_name):
    if not isinstance(attr, dict) or "L" not in attr or not isinstance(attr["L"], list):
        raise ValueError(f"invalid DDB list field: {field_name}")
    out = []
    for elem in attr["L"]:
        out.append(_parse_ddb_int(elem, field_name))
    return out


def _is_ddb_null(attr):
    return attr is None or (isinstance(attr, dict) and attr == {"NULL": True})


def _iter_gzip_lines(shard_bytes, state, max_decompressed_bytes):
    """Stream gzip-compressed UTF-8 lines under a strict cumulative decompressed byte cap."""
    buf = bytearray()
    with gzip.GzipFile(fileobj=io.BytesIO(shard_bytes), mode="rb") as gz:
        while True:
            chunk = gz.read(1024 * 1024)
            if not chunk:
                break
            state["decompressed_bytes"] += len(chunk)
            if state["decompressed_bytes"] > max_decompressed_bytes:
                raise ValueError(
                    "item catalog decompressed data exceeds max_decompressed_bytes budget"
                )
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl == -1:
                    break
                line = bytes(buf[:nl])
                del buf[: nl + 1]
                yield line.decode("utf-8")
    if buf:
        yield bytes(buf).decode("utf-8")


def _load_ddb_drama_features(reader, section, as_of_date, defaults, *, max_decompressed_bytes):
    bucket = section["bucket"]
    prefix = section["prefix"].rstrip("/") + "/"
    lookback = section.get("lookback_days", 3)
    published_status = section.get("status_published_value", 1)

    chosen_dt = None
    success_key = None
    success_bytes = None
    for dt_str in _candidate_dates(as_of_date, lookback):
        key = f"{prefix}dt={dt_str}/_SUCCESS"
        body = reader.get_optional_bytes(bucket, key)
        if body is not None:
            chosen_dt = dt_str
            success_key = key
            success_bytes = body
            break
    if success_bytes is None:
        raise ValueError(
            f"no completed DDB drama_features _SUCCESS found in {lookback + 1} days ending {as_of_date}"
        )

    marker = json.loads(success_bytes.decode("utf-8"))
    if marker.get("date") != chosen_dt:
        raise ValueError("DDB _SUCCESS date mismatches partition date")
    data_root = marker.get("data_root")
    if not isinstance(data_root, str) or not data_root:
        raise ValueError("DDB _SUCCESS missing data_root")
    root_bucket, root_prefix = _parse_s3_uri(data_root)
    if root_bucket != bucket:
        raise ValueError("DDB _SUCCESS data_root points outside bound bucket")
    root_prefix = root_prefix.rstrip("/") + "/"
    _validate_contained_key(root_prefix, f"{prefix}dt={chosen_dt}/", "DDB data_root")

    summary_bytes = reader.get_bytes(bucket, root_prefix + "manifest-summary.json")
    summary = json.loads(summary_bytes.decode("utf-8"))
    expected_total = summary.get("itemCount")
    if type(expected_total) is not int or expected_total < 0:
        raise ValueError("DDB manifest-summary.json missing valid itemCount")

    files_bytes = reader.get_bytes(bucket, root_prefix + "manifest-files.json")
    manifest_entries = [
        json.loads(line) for line in files_bytes.decode("utf-8").splitlines() if line.strip()
    ]
    if expected_total > 0 and not manifest_entries:
        raise ValueError("DDB manifest-files.json has no data shards")

    default_genres = list(defaults.get("i_genre_v2_ids", []))
    default_ep_cnt = int(defaults.get("i_ep_cnt", 0))
    default_typ = str(defaults.get("i_typ", ""))
    default_author = int(defaults.get("i_author_id", 0))

    seen_ids = set()
    published_rows = {}
    total_rows = 0
    decomp_state = {"decompressed_bytes": 0}

    for entry in manifest_entries:
        data_key = entry.get("dataFileS3Key")
        if not isinstance(data_key, str) or not data_key.endswith(".json.gz"):
            raise ValueError(f"invalid DDB shard key: {data_key}")
        _validate_contained_key(data_key, root_prefix, "DDB shard key")
        expected_md5 = entry.get("md5Checksum")
        if not isinstance(expected_md5, str) or not expected_md5.strip():
            raise ValueError(f"DDB shard missing required md5Checksum: {data_key}")
        shard_bytes = reader.get_bytes(bucket, data_key)
        actual_md5 = base64.b64encode(hashlib.md5(shard_bytes).digest()).decode("ascii")
        if actual_md5 != expected_md5:
            raise ValueError(f"DDB shard MD5 mismatch: {data_key}")
        shard_rows = 0
        for line in _iter_gzip_lines(shard_bytes, decomp_state, max_decompressed_bytes):
            if not line.strip():
                continue
            record = json.loads(line)
            item = record.get("Item")
            if not isinstance(item, dict):
                raise ValueError("DDB export row missing Item object")
            shard_rows += 1
            total_rows += 1
            drama_id = _parse_ddb_int(item.get("drama_id"), "drama_id")
            if drama_id <= 0:
                raise ValueError(f"non-positive drama_id in DDB export: {drama_id}")
            if drama_id in seen_ids:
                raise ValueError(f"duplicate drama_id in DDB export: {drama_id}")
            seen_ids.add(drama_id)

            status_attr = item.get("status")
            if _is_ddb_null(status_attr):
                continue
            status_val = _parse_ddb_int(status_attr, "status")
            if status_val != published_status:
                continue

            genres_attr = item.get("genre_v2_ids")
            genres = (
                list(default_genres)
                if _is_ddb_null(genres_attr)
                else _parse_ddb_int_list(genres_attr, "genre_v2_ids")
            )
            ep_cnt_attr = item.get("ep_cnt")
            ep_cnt = (
                default_ep_cnt
                if _is_ddb_null(ep_cnt_attr)
                else _parse_ddb_int(ep_cnt_attr, "ep_cnt")
            )
            typ_attr = item.get("typ")
            typ = default_typ if _is_ddb_null(typ_attr) else _parse_ddb_str(typ_attr, "typ")
            author_attr = item.get("author_id")
            author_id = (
                default_author
                if _is_ddb_null(author_attr)
                else _parse_ddb_int(author_attr, "author_id")
            )
            published_rows[drama_id] = {
                "i_drama_id": drama_id,
                "i_genre_v2_ids": genres,
                "i_ep_cnt": ep_cnt,
                "i_typ": typ,
                "i_author_id": author_id,
            }
        expected_shard_rows = entry.get("itemCount")
        if expected_shard_rows is not None and shard_rows != expected_shard_rows:
            raise ValueError(f"DDB shard row count mismatch for {data_key}")

    if total_rows != expected_total:
        raise ValueError(
            f"DDB total row count {total_rows} differs from manifest-summary {expected_total}"
        )

    lineage = {
        "dt": chosen_dt,
        "success_uri": f"s3://{bucket}/{success_key}",
        "export_time": summary.get("exportTime"),
        "finished_at": marker.get("finished_at"),
        "total_rows": total_rows,
        "published_rows": len(published_rows),
        "manifest_sha256": hashlib.sha256(files_bytes).hexdigest(),
    }
    return published_rows, lineage


def _sort_key_manifest(obj):
    last_mod = obj.get("LastModified")
    if isinstance(last_mod, datetime):
        ts = last_mod.astimezone(timezone.utc).timestamp()
    else:
        ts = float(last_mod or 0.0)
    return (ts, obj["Key"])


def _load_drama_base_quality(reader, section, as_of_date):
    bucket = section["bucket"]
    prefix = section["prefix"].rstrip("/") + "/"
    lookback = section.get("lookback_days", 3)

    chosen_dt = None
    manifest_obj = None
    for dt_str in _candidate_dates(as_of_date, lookback):
        dt_prefix = f"{prefix}dt={dt_str}/"
        objs = _list_objects(reader.s3, bucket, dt_prefix)
        manifests = [o for o in objs if o["Key"].endswith("/manifest.json")]
        if manifests:
            chosen_dt = dt_str
            manifest_obj = max(manifests, key=_sort_key_manifest)
            break
    if manifest_obj is None:
        raise ValueError(
            f"no reco-offline base-feature manifest.json found in {lookback + 1} days ending {as_of_date}"
        )

    manifest_key = manifest_obj["Key"]
    manifest_bytes = reader.get_bytes(bucket, manifest_key)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema_version") != PREPARED_MANIFEST_VERSION:
        raise ValueError(
            f"unsupported base-feature manifest schema_version: {manifest.get('schema_version')}"
        )
    if manifest.get("business_date") != chosen_dt:
        raise ValueError("base-feature manifest business_date mismatches partition date")

    drama_desc = None
    for desc in manifest.get("datasets", []):
        if desc.get("dataset") == DRAMA_BASE_DATASET:
            drama_desc = desc
            break
    if drama_desc is None:
        raise ValueError(f"base-feature manifest missing {DRAMA_BASE_DATASET} dataset")

    bundle_prefix = manifest_key.rsplit("/", 1)[0] + "/"
    parquet_key = drama_desc.get("key")
    _validate_contained_key(parquet_key, bundle_prefix, "drama_base parquet key")
    expected_sha = drama_desc["object_checksum"]
    parquet_bytes = reader.get_bytes(bucket, parquet_key)
    actual_sha = hashlib.sha256(parquet_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"drama_base parquet checksum mismatch: {parquet_key}")

    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(parquet_bytes), columns=["metadata", "quality"])
    expected_records = drama_desc.get("record_count")
    if expected_records is not None and table.num_rows != expected_records:
        raise ValueError("drama_base parquet record_count mismatches manifest")

    quality_map = {}
    seen_ids = set()
    for meta, qual in zip(table["metadata"].to_pylist(), table["quality"].to_pylist()):
        raw_id = meta.get("entity_id")
        if raw_id is None or not str(raw_id).isdigit():
            raise ValueError(f"invalid drama_base entity_id: {raw_id}")
        drama_id = int(raw_id)
        if drama_id <= 0 or drama_id in seen_ids:
            raise ValueError(f"invalid or duplicate drama_base entity_id: {drama_id}")
        seen_ids.add(drama_id)
        if isinstance(qual, dict) and qual.get("status") == "READY":
            score = qual.get("score")
            if score is None or isinstance(score, bool) or not math.isfinite(float(score)):
                raise ValueError(f"READY drama_base quality missing finite score for {drama_id}")
            quality_map[drama_id] = float(score)

    lineage = {
        "dt": chosen_dt,
        "manifest_uri": f"s3://{bucket}/{manifest_key}",
        "bundle_id": manifest.get("bundle_id"),
        "drama_base_key": parquet_key,
        "drama_base_sha256": actual_sha,
        "total_rows": table.num_rows,
        "ready_quality_total_rows": len(quality_map),
    }
    return quality_map, lineage


def load_full_drama_catalog(s3, spec, *, as_of_date, defaults=None):
    """Load and join the full published drama profile table from immutable S3 snapshots.

    Returns ``(rows, lineage)`` where ``rows`` is sorted ascending by ``i_drama_id``
    and contains the 6 drama-level features required by Cangen.
    """
    validate_item_catalog_spec(spec)
    defaults = defaults or {}
    reader = _BudgetedReader(s3, spec.get("max_download_bytes", DEFAULT_MAX_DOWNLOAD_BYTES))

    published_rows, ddb_lineage = _load_ddb_drama_features(
        reader,
        spec["ddb_drama_features"],
        as_of_date,
        defaults,
        max_decompressed_bytes=spec.get("max_decompressed_bytes", DEFAULT_MAX_DECOMPRESSED_BYTES),
    )
    quality_map, bf_lineage = _load_drama_base_quality(
        reader, spec["reco_offline_base_feature"], as_of_date
    )

    default_quality = float(defaults.get("i_quality_score", 0.0))
    rows = []
    ready_matched = 0
    for drama_id in sorted(published_rows):
        row = dict(published_rows[drama_id])
        if drama_id in quality_map:
            row["i_quality_score"] = quality_map[drama_id]
            ready_matched += 1
        else:
            row["i_quality_score"] = default_quality
        rows.append(row)

    count = len(rows)
    min_count = spec.get("min_item_count", 1)
    if count < min_count:
        raise ValueError(f"published drama count {count} below min_item_count {min_count}")

    prev = spec.get("previous_item_count")
    max_drop = float(spec.get("max_drop_ratio", 0.2))
    if prev is not None and count < prev * (1.0 - max_drop):
        raise ValueError(
            f"published drama count {count} dropped too far below previous {prev} (max_drop_ratio={max_drop})"
        )

    bf_lineage["ready_quality_matched_rows"] = ready_matched
    bf_lineage["ready_quality_match_rate"] = (ready_matched / count) if count else 0.0

    lineage = {
        "schema_version": SCHEMA_VERSION,
        "as_of_date": as_of_date,
        "published_item_count": count,
        "ddb_source": ddb_lineage,
        "base_feature_source": bf_lineage,
    }
    return rows, lineage
