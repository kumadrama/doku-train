import pytest

from recommend_tf.train.comm.datasvr.daily_contracts import (
    merge_contracts,
    merged_dataset_identity,
)


def test_identity_boundaries():
    def source(identity, schema="fyp-rank-features/v5", label="v1"):
        return dict(dataset_id=identity, feature_schema_version=schema, label_config_version=label)

    v5 = source("fyp-rank-train/fyp-rank-features-v5")
    v6 = source("fyp-rank-train/fyp-rank-features-v6", "fyp-rank-features/v6")
    assert merged_dataset_identity([v5, v6]) == "fyp-rank-train"
    assert merged_dataset_identity([v5, v5]) == v5["dataset_id"]
    assert merged_dataset_identity([source("other"), source("other")]) == "other"
    for bad in [
        source("unrelated"),
        source("fyp-rank-train"),
        source(v6["dataset_id"]),
        source(v5["dataset_id"], label="v2"),
    ]:
        with pytest.raises(ValueError):
            merged_dataset_identity([v5, bad])


def test_tf_versioned_family_freeze_restore(tmp_path):
    import hashlib
    import json
    from pathlib import Path

    from recommend_tf.train.comm.datasvr.daily_contracts import digest
    from recommend_tf.train.comm.datasvr.daily_dataset import freeze
    from recommend_tf.train.comm.datasvr.published_dataset import PublishedDataset
    from recommend_tf.train.tests.test_daily_publication import fixture

    config, ready = fixture(tmp_path)
    for i, source in enumerate(ready["sources"]):
        version = 6 if i == 6 else 5
        path = Path(source["manifest_uri"].removeprefix("file://"))
        feature_path = path.parent / "contracts/features.json"
        features = json.loads(feature_path.read_text())
        features["feature_spec_version"] = f"fyp-rank-features/v{version}"
        if version == 6:
            features["features"].append({"name": "u_deep_link_drama_id", "dtype": "int64"})
        body = json.dumps(features).encode()
        feature_path.write_bytes(body)
        manifest = json.loads(path.read_text())
        manifest.update(
            dataset_id=f"fyp-rank-train/fyp-rank-features-v{version}",
            feature_schema_version=features["feature_spec_version"],
            projection_sha256=digest(features),
        )
        manifest["contract_sha256"]["features"] = hashlib.sha256(body).hexdigest()
        manifest["content_sha256"] = digest(
            {k: v for k, v in manifest.items() if k != "content_sha256"}
        )
        raw = json.dumps(manifest).encode()
        path.write_bytes(raw)
        source.update(
            manifest_sha256=hashlib.sha256(raw).hexdigest(),
            contract_sha256=manifest["contract_sha256"],
        )
    target = tmp_path / "frozen"
    resolved = freeze(config, ready, target)
    dataset = PublishedDataset(resolved["dataset_config"], frozen_input=target / "input")
    assert dataset.manifest["dataset_id"] == "fyp-rank-train"
    rows = list(dataset.rows("train", {"i_episode_dur_s"}))
    assert rows and all(not r["defaulted_features"] for r in dataset.source_records)
    for source in ready["sources"]:
        Path(source["manifest_uri"].removeprefix("file://")).unlink()
    restored = PublishedDataset(resolved["dataset_config"], frozen_input=target / "input")
    assert list(restored.rows("train", {"i_episode_dur_s"})) == rows
    assert restored.source_records[-1]["dataset_id"].endswith("-v6")


def test_merge_contracts_unions_upstream_feature_contract_digests():
    v1 = {
        "features": {
            "feature_spec_version": "discovery-captured-features/v1",
            "upstream_feature_contract_sha256": ["sha-v1"],
            "features": [{"name": "i_drama_id", "dtype": "int64"}],
            "labels": ["click"],
            "source": "discovery-inference/v1",
        },
        "labels": {"label_definition_versions": ["discovery-card-instance-10m-1h/v1"]},
    }
    v2 = {
        "features": {
            "feature_spec_version": "discovery-captured-features/v2",
            "upstream_feature_contract_sha256": ["sha-v1", "sha-v2"],
            "features": [
                {"name": "i_drama_id", "dtype": "int64"},
                {"name": "u_paid_drama_id", "dtype": "int64"},
                {"name": "u_deeplink_profile_1", "dtype": "string"},
                {"name": "u_deeplink_profile_2", "dtype": "string"},
            ],
            "labels": ["click"],
            "source": "discovery-inference/v1",
        },
        "labels": {"label_definition_versions": ["discovery-card-instance-10m-1h/v1"]},
    }
    merged = merge_contracts([v1, v2])
    assert merged["features"]["upstream_feature_contract_sha256"] == ["sha-v1", "sha-v2"]
    assert [f["name"] for f in merged["features"]["features"]] == [
        "i_drama_id",
        "u_deeplink_profile_1",
        "u_deeplink_profile_2",
        "u_paid_drama_id",
    ]
    assert merged["features"]["feature_spec_version"].startswith("merged-")

    # Conflicting feature dtype across days still fails closed.
    bad = {
        "features": {
            **v2["features"],
            "features": [{"name": "i_drama_id", "dtype": "string"}],
        },
        "labels": v2["labels"],
    }
    with pytest.raises(ValueError, match="incompatible daily feature definition"):
        merge_contracts([v1, bad])


def test_merge_contracts_accepts_additive_labels_and_intersects_common_labels():
    pre_remix = {
        "features": {
            "feature_spec_version": "search-captured-features/v2",
            "snapshot_schema_version": "search-feature-snapshot/v1",
            "features": [{"name": "i_drama_id", "dtype": "int64"}],
            "labels": ["click", "series_watch_duration_ms"],
        },
        "labels": {
            "label_definition_versions": ["search-card-instance-10m-1h/v1"],
            "labels": ["click", "series_watch_duration_ms"],
            "click_window_ms": 600000,
        },
    }
    post_remix = {
        "features": {
            "feature_spec_version": "search-captured-features/v2",
            "snapshot_schema_version": "search-feature-snapshot/v1",
            "features": [{"name": "i_drama_id", "dtype": "int64"}],
            "labels": ["click", "series_watch_duration_ms", "remix"],
        },
        "labels": {
            "label_definition_versions": ["search-card-instance-10m-1h/v1"],
            "labels": ["click", "series_watch_duration_ms", "remix"],
            "click_window_ms": 600000,
        },
    }
    for pair in ([pre_remix, post_remix], [post_remix, pre_remix]):
        merged = merge_contracts(pair)
        assert merged["features"]["labels"] == ["click", "series_watch_duration_ms"]
        assert merged["labels"]["labels"] == ["click", "series_watch_duration_ms"]
        assert merged["features"]["feature_spec_version"].startswith("merged-")

    divergent = {
        "features": {
            **pre_remix["features"],
            "labels": ["click", "other_label"],
        },
        "labels": {
            **pre_remix["labels"],
            "labels": ["click", "other_label"],
        },
    }
    with pytest.raises(ValueError, match="incompatible daily features contract labels"):
        merge_contracts([post_remix, divergent])


def _fyp_bundle(labels, diagnostics, spec="fyp-rank-features/v9"):
    return {
        "features": {
            "feature_spec_version": spec,
            "snapshot_schema_version": "feature-snapshot/v1",
            "features": [{"name": "i_drama_id", "dtype": "int64"}],
            "labels": list(labels),
        },
        "labels": {
            "label_definition_versions": ["drama-fyp-request-drama-5m-1h/v1"],
            "labels": list(labels),
            "diagnostics": list(diagnostics),
            "window_ms": 300000,
        },
    }


def test_merge_contracts_accepts_additive_label_diagnostics():
    # Mirrors the 2026-12-24 FYP rollout: remix appended to labels and diagnostics.
    old = _fyp_bundle(["completion", "subscribe"], ["drama_id", "click_v2_valid"])
    new = _fyp_bundle(["completion", "subscribe", "remix"], ["drama_id", "click_v2_valid", "remix"])
    for window in ([old, old, new], [new, old]):
        merged = merge_contracts(window)
        assert merged["features"]["labels"] == ["completion", "subscribe"]
        assert merged["labels"]["labels"] == ["completion", "subscribe"]
        assert merged["labels"]["diagnostics"] == ["drama_id", "click_v2_valid"]
        assert merged == merge_contracts(window)
    assert merge_contracts([new]) == new

    divergent = _fyp_bundle(["completion", "subscribe"], ["drama_id", "other"])
    with pytest.raises(ValueError, match="incompatible daily labels contract diagnostics"):
        merge_contracts([old, divergent])
    missing = _fyp_bundle(["completion", "subscribe"], [])
    del missing["labels"]["diagnostics"]
    with pytest.raises(ValueError, match="incompatible daily labels contract metadata"):
        merge_contracts([old, missing])
    invalid = _fyp_bundle(["completion", "subscribe"], ["drama_id", "drama_id"])
    with pytest.raises(ValueError, match="invalid daily labels contract diagnostics"):
        merge_contracts([old, invalid])
    changed = _fyp_bundle(["completion", "subscribe"], ["drama_id", "click_v2_valid"])
    changed["labels"]["window_ms"] = 600000
    with pytest.raises(ValueError, match="incompatible daily labels contract metadata"):
        merge_contracts([old, changed])
