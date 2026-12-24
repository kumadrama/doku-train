"""Spec 046 M2 tests: dual-source immutable S3 drama catalog loader."""

import base64
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recommend_tf.train.models.cangen.item_catalog import (
    DRAMA_BASE_DATASET,
    PREPARED_MANIFEST_VERSION,
    SCHEMA_VERSION,
    load_full_drama_catalog,
    validate_item_catalog_spec,
)


class FakeS3:
    def __init__(self):
        self.objects = {}  # (bucket, key) -> (bytes, datetime)

    def put(self, bucket, key, body, last_modified=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        ts = last_modified or datetime(2026, 12, 23, 8, 30, tzinfo=timezone.utc)
        self.objects[(bucket, key)] = (bytes(body), ts)

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(f"missing s3://{Bucket}/{Key}")
        body, _ = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(body)}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        del ContinuationToken
        contents = [
            {"Key": key, "LastModified": ts, "Size": len(body)}
            for (b, key), (body, ts) in sorted(self.objects.items())
            if b == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": contents, "IsTruncated": False}


def _ddb_item(drama_id, *, status=1, genres=(3, 7), ep_cnt=20, typ="pgc", author_id=501):
    item = {
        "drama_id": {"N": str(drama_id)},
        "status": {"N": str(status)},
    }
    if genres is not None:
        item["genre_v2_ids"] = {"L": [{"N": str(g)} for g in genres]}
    if ep_cnt is not None:
        item["ep_cnt"] = {"N": str(ep_cnt)}
    if typ is not None:
        item["typ"] = {"S": typ}
    if author_id is not None:
        item["author_id"] = {"N": str(author_id)}
    return {"Item": item}


def _plant_ddb_export(s3, bucket, prefix, dt_str, items, *, include_md5=True):
    root_key = f"{prefix}dt={dt_str}/export/AWSDynamoDB/job-1"
    shard_key = f"{root_key}/data/part0.json.gz"
    payload = "\n".join(json.dumps(row) for row in items).encode("utf-8")
    compressed = gzip.compress(payload, mtime=0)
    s3.put(bucket, shard_key, compressed)
    entry = {"itemCount": len(items), "dataFileS3Key": shard_key}
    if include_md5:
        entry["md5Checksum"] = base64.b64encode(hashlib.md5(compressed).digest()).decode("ascii")
    s3.put(bucket, f"{root_key}/manifest-files.json", json.dumps(entry) + "\n")
    s3.put(
        bucket,
        f"{root_key}/manifest-summary.json",
        json.dumps(
            {
                "itemCount": len(items),
                "exportTime": f"{dt_str}T07:00:00.000Z",
                "exportStatus": "COMPLETED",
            }
        ),
    )
    s3.put(
        bucket,
        f"{prefix}dt={dt_str}/_SUCCESS",
        json.dumps(
            {
                "date": dt_str,
                "finished_at": f"{dt_str}T08:32:22Z",
                "data_root": f"s3://{bucket}/{root_key}",
            }
        ),
    )
    return root_key, shard_key


def _plant_base_feature(
    s3,
    bucket,
    prefix,
    dt_str,
    bundle_id,
    rows,
    *,
    last_modified=None,
    dataset_name=DRAMA_BASE_DATASET,
    parquet_key_override=None,
):
    root = f"{prefix}dt={dt_str}/bundle_id={bundle_id}/"
    parquet_key = parquet_key_override or f"{root}datasets/drama_base/part-00000.parquet"
    meta_type = pa.struct([("entity_id", pa.string())])
    qual_type = pa.struct([("score", pa.float64()), ("status", pa.string())])
    table = pa.table(
        {
            "metadata": pa.array([{"entity_id": str(r[0])} for r in rows], type=meta_type),
            "quality": pa.array([{"score": r[1], "status": r[2]} for r in rows], type=qual_type),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    body = buf.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    s3.put(bucket, parquet_key, body, last_modified=last_modified)
    manifest = {
        "schema_version": PREPARED_MANIFEST_VERSION,
        "bundle_id": bundle_id,
        "business_date": dt_str,
        "datasets": [
            {
                "dataset": dataset_name,
                "key": parquet_key,
                "object_checksum": sha,
                "record_count": len(rows),
            }
        ],
    }
    s3.put(bucket, f"{root}manifest.json", json.dumps(manifest), last_modified=last_modified)
    return parquet_key, sha


def _spec(**overrides):
    base = {
        "schema_version": SCHEMA_VERSION,
        "ddb_drama_features": {
            "bucket": "lake",
            "prefix": "oltp/ddb/doku-ddb-feature/drama_features/",
            "lookback_days": 3,
            "status_published_value": 1,
        },
        "reco_offline_base_feature": {
            "bucket": "lake",
            "prefix": "prepared/reco-offline/prod/base-feature/",
            "lookback_days": 3,
        },
        "min_item_count": 2,
        "max_drop_ratio": 0.25,
        "previous_item_count": None,
        "max_download_bytes": 10 * 1024 * 1024,
    }
    base.update(overrides)
    return base


def test_dual_source_left_join_sorting_defaults_and_lineage():
    s3 = FakeS3()
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [
            _ddb_item(30, status=1, genres=(1, 2), ep_cnt=12, typ="ugc", author_id=None),
            _ddb_item(10, status=1, genres=(5,), ep_cnt=30, typ="pgc", author_id=77),
            _ddb_item(20, status=2, genres=(9,), ep_cnt=10, typ="pgc", author_id=88),  # offline
            _ddb_item(40, status=1, genres=None, ep_cnt=None, typ=None, author_id=99),
        ],
    )
    # Two bundles on same day -> picks newer LastModified.
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "prepared-older",
        [(10, 0.11, "READY")],
        last_modified=datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc),
    )
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "prepared-newer",
        [
            (10, 0.85, "READY"),
            (30, None, "INSUFFICIENT_SAMPLE"),
            (20, 0.99, "READY"),  # offline drama excluded by DDB left table
        ],
        last_modified=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
    )

    rows, lineage = load_full_drama_catalog(
        s3, _spec(), as_of_date="2026-12-23", defaults={"i_quality_score": 0.0}
    )
    assert [r["i_drama_id"] for r in rows] == [10, 30, 40]
    assert rows[0] == {
        "i_drama_id": 10,
        "i_genre_v2_ids": [5],
        "i_ep_cnt": 30,
        "i_typ": "pgc",
        "i_author_id": 77,
        "i_quality_score": pytest.approx(0.85),
    }
    assert rows[1]["i_author_id"] == 0
    assert rows[1]["i_quality_score"] == 0.0  # INSUFFICIENT_SAMPLE -> default 0.0
    assert rows[2]["i_genre_v2_ids"] == []
    assert rows[2]["i_typ"] == ""
    assert rows[2]["i_quality_score"] == 0.0  # absent from drama_base -> default 0.0

    assert lineage["published_item_count"] == 3
    assert lineage["ddb_source"]["total_rows"] == 4
    assert lineage["ddb_source"]["published_rows"] == 3
    assert lineage["base_feature_source"]["bundle_id"] == "prepared-newer"
    assert lineage["base_feature_source"]["ready_quality_matched_rows"] == 1
    assert lineage["base_feature_source"]["ready_quality_match_rate"] == pytest.approx(1 / 3)


def test_lookback_selects_previous_day_when_today_not_ready():
    s3 = FakeS3()
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-22",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-22",
        "prepared-prev",
        [(1, 0.6, "READY"), (2, 0.7, "READY")],
    )
    rows, lineage = load_full_drama_catalog(s3, _spec(), as_of_date="2026-12-23")
    assert len(rows) == 2
    assert lineage["ddb_source"]["dt"] == "2026-12-22"
    assert lineage["base_feature_source"]["dt"] == "2026-12-22"


def test_fail_closed_on_checksum_duplicate_floor_drop_and_budget():
    s3 = FakeS3()
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    pq_key, _ = _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "prepared-b1",
        [(1, 0.5, "READY")],
    )

    # 1. Floor guard.
    with pytest.raises(ValueError, match="min_item_count"):
        load_full_drama_catalog(s3, _spec(min_item_count=5), as_of_date="2026-12-23")

    # 2. Drop guard.
    with pytest.raises(ValueError, match="dropped too far"):
        load_full_drama_catalog(
            s3, _spec(previous_item_count=10, max_drop_ratio=0.2), as_of_date="2026-12-23"
        )

    # 3. Byte budget guard.
    with pytest.raises(ValueError, match="max_download_bytes"):
        load_full_drama_catalog(s3, _spec(max_download_bytes=50), as_of_date="2026-12-23")

    # 4. Tampered drama_base parquet checksum.
    body, ts = s3.objects[("lake", pq_key)]
    s3.objects[("lake", pq_key)] = (body + b"x", ts)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_full_drama_catalog(s3, _spec(), as_of_date="2026-12-23")

    # 5. Duplicate drama_id in DDB.
    s3_dup = FakeS3()
    _plant_ddb_export(
        s3_dup,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(1, status=1)],
    )
    _plant_base_feature(
        s3_dup,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "prepared-b2",
        [(1, 0.5, "READY")],
    )
    with pytest.raises(ValueError, match="duplicate drama_id"):
        load_full_drama_catalog(s3_dup, _spec(), as_of_date="2026-12-23")

    # 6. Spec validation.
    with pytest.raises(ValueError, match="schema_version"):
        validate_item_catalog_spec({"schema_version": "bad"})


def test_ddb_md5_null_attrs_decompression_budget_and_prefix_containment():
    # 1. Missing md5Checksum fails closed (H1).
    s3 = FakeS3()
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
        include_md5=False,
    )
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "b1",
        [(1, 0.5, "READY")],
    )
    with pytest.raises(ValueError, match="missing required md5Checksum"):
        load_full_drama_catalog(s3, _spec(), as_of_date="2026-12-23")

    # 2. Tampered DDB shard fails Base64 md5Checksum (H1).
    s3_bad_md5 = FakeS3()
    _, shard_key = _plant_ddb_export(
        s3_bad_md5,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    body, ts = s3_bad_md5.objects[("lake", shard_key)]
    s3_bad_md5.objects[("lake", shard_key)] = (body + b"z", ts)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        load_full_drama_catalog(s3_bad_md5, _spec(), as_of_date="2026-12-23")

    # 3. Lowercase "drama_base" dataset name fails closed (C1 requires "DRAMA_BASE").
    s3_lower = FakeS3()
    _plant_ddb_export(
        s3_lower,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    _plant_base_feature(
        s3_lower,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "b-lower",
        [(1, 0.5, "READY")],
        dataset_name="drama_base",
    )
    with pytest.raises(ValueError, match="DRAMA_BASE"):
        load_full_drama_catalog(s3_lower, _spec(), as_of_date="2026-12-23")

    # 4. DynamoDB {"NULL": True} on optional fields falls back to defaults; on status skips row (M3).
    s3_null = FakeS3()
    _plant_ddb_export(
        s3_null,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [
            {
                "Item": {
                    "drama_id": {"N": "10"},
                    "status": {"N": "1"},
                    "genre_v2_ids": {"NULL": True},
                    "ep_cnt": {"NULL": True},
                    "typ": {"NULL": True},
                    "author_id": {"NULL": True},
                }
            },
            {"Item": {"drama_id": {"N": "20"}, "status": {"NULL": True}}},
            _ddb_item(30, status=1, genres=(2,), ep_cnt=10, typ="pgc", author_id=5),
        ],
    )
    _plant_base_feature(
        s3_null,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "b-null",
        [(10, 0.7, "READY")],
    )
    rows, _ = load_full_drama_catalog(
        s3_null,
        _spec(min_item_count=2),
        as_of_date="2026-12-23",
        defaults={"i_ep_cnt": 1, "i_typ": "unk", "i_author_id": -1},
    )
    assert [r["i_drama_id"] for r in rows] == [10, 30]
    assert rows[0] == {
        "i_drama_id": 10,
        "i_genre_v2_ids": [],
        "i_ep_cnt": 1,
        "i_typ": "unk",
        "i_author_id": -1,
        "i_quality_score": pytest.approx(0.7),
    }

    # 5. Decompressed byte budget fails closed (M3).
    with pytest.raises(ValueError, match="max_decompressed_bytes"):
        load_full_drama_catalog(
            s3_null, _spec(min_item_count=1, max_decompressed_bytes=10), as_of_date="2026-12-23"
        )

    # 6. Prefix containment / path traversal rejected (H3).
    bad_spec = _spec()
    bad_spec["ddb_drama_features"]["prefix"] = "oltp/../escape/"
    with pytest.raises(ValueError, match="path traversal"):
        validate_item_catalog_spec(bad_spec)

    s3_esc = FakeS3()
    _plant_ddb_export(
        s3_esc,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    _plant_base_feature(
        s3_esc,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-23",
        "b-esc",
        [(1, 0.5, "READY")],
        parquet_key_override="prepared/reco-offline/prod/other/part-00000.parquet",
    )
    with pytest.raises(ValueError, match="escapes allowed prefix"):
        load_full_drama_catalog(s3_esc, _spec(), as_of_date="2026-12-23")

    s3_root_esc = FakeS3()
    _plant_ddb_export(
        s3_root_esc,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-23",
        [_ddb_item(1, status=1), _ddb_item(2, status=1)],
    )
    s3_root_esc.put(
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/dt=2026-12-23/_SUCCESS",
        json.dumps(
            {
                "date": "2026-12-23",
                "finished_at": "2026-12-23T08:32:22Z",
                "data_root": "s3://lake/oltp/ddb/doku-ddb-feature/drama_features/dt=2026-12-22/export",
            }
        ),
    )
    with pytest.raises(ValueError, match="escapes allowed prefix"):
        load_full_drama_catalog(s3_root_esc, _spec(), as_of_date="2026-12-23")
