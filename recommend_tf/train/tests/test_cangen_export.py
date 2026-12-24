"""Spec 046 M3 tests: Cangen dual-tower export (User SavedModel + Item NPZ) and G1-G6 gates."""

import json

import numpy as np
import pytest

from recommend_tf.train.comm.artifact_integrity import checksum, seal_run
from recommend_tf.train.comm.datasvr.prepared import digest
from recommend_tf.train.comm.epoch_metrics import write_selected_metrics
from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.export_model import execute as export_execute
from recommend_tf.train.models.cangen.export_adapter import _check_l2_norms
from recommend_tf.train.tests.cangen_fixture import prepare_fixture
from recommend_tf.train.tests.test_cangen_recall import recall_runtime_config


def _sealed_cangen_run(tmp_path):
    cfg = recall_runtime_config()
    cfg["model_name"] = "fyp_cangen_recall_v1"
    cfg["model"]["recall_eval"]["ks"] = [1, 2, 50]
    cfg["model"]["user_tower_layer"]["norms"] = ["ln", "ln"]
    cfg["model"]["item_tower_layer"]["norms"] = ["ln", "ln"]
    for t in ("completion", "immersive_click", "watch_seconds"):
        cfg["model"]["tasks"][t]["user_projection"] = {"dims": [8], "acts": [""], "norms": ["l2"]}
        cfg["model"]["tasks"][t]["item_projection"] = {"dims": [8], "acts": [""], "norms": ["l2"]}
    cfg["selection"] = {
        "mode": "max",
        "aggregation": "weighted_mean",
        "recall_metrics": {
            "metric": "ndcg@50",
            "tasks": {"completion": 1.0, "immersive_click": 1.0},
        },
    }
    cfg["dataset_config"] = {
        "features": sorted(k for k, r in cfg["model"]["feature_roles"].items() if r != "label"),
        "feature_default_values": {
            "id": 0,
            "tags": [],
            "stable": 0.0,
            "profile": 0,
            "context": 0,
            "stats": 0.0,
            "skip": [],
            "finish": [],
            "enter": [],
            "interest": [],
            "interest_weight": [],
        },
        "split": {
            "timezone": "UTC",
            "train_dates": ["2026-12-21"],
            "train_from": "2026-12-21",
            "train_to": "2026-12-21",
            "validation_dates": ["2026-12-22"],
            "validation_from": "2026-12-22",
            "validation_to": "2026-12-22",
        },
    }
    cfg["histories"] = {
        name: {"max_hist_size": 4, "truncate": "tail", "duplicates": "preserve"}
        for name in ("skip", "finish", "enter")
    }
    cfg["histories"]["interest"] = {
        "max_hist_size": 4,
        "truncate": "top_weight",
        "duplicates": "sum_weights",
        "tie_break": "raw_id_ascending",
    }
    cfg["item_filter"] = "True"
    cfg["online_config"] = {"training_date": 1, "validation_date": 1}

    # Build sealed run directory matching export_model.py expectations.
    run_root = tmp_path / "run"
    (run_root / "input/contracts").mkdir(parents=True)
    manifest_obj = {
        "dataset_id": "fyp-cangen-synth",
        "dataset_version": "v1",
        "feature_schema_version": "v6",
        "label_definition_version": "v1",
        "as_of_ms": 1798000000000,
    }
    (run_root / "input/manifest.json").write_text(json.dumps(manifest_obj, sort_keys=True))
    features_contract = {
        "features": [
            {
                "name": name,
                "dtype": (
                    "list<int64>"
                    if name in ("tags", "skip", "finish", "enter", "interest")
                    else "list<float32>"
                    if name == "interest_weight"
                    else dtype
                ),
            }
            for name, dtype in cfg["dtypes"].items()
            if cfg["model"]["feature_roles"].get(name) != "label"
        ]
    }
    labels_contract = {
        "labels": [k for k, r in cfg["model"]["feature_roles"].items() if r == "label"]
    }
    (run_root / "input/contracts/features.json").write_text(
        json.dumps(features_contract, sort_keys=True)
    )
    (run_root / "input/contracts/labels.json").write_text(
        json.dumps(labels_contract, sort_keys=True)
    )
    record_obj = {
        "manifest_file_sha256": checksum(run_root / "input/manifest.json"),
        "contract_digests": {
            "features": checksum(run_root / "input/contracts/features.json"),
            "labels": checksum(run_root / "input/contracts/labels.json"),
        },
    }
    (run_root / "input/record.json").write_text(json.dumps(record_obj, sort_keys=True))

    from recommend_tf.train.comm.training_pipeline import source_identity

    prepared_identity = digest(
        {
            "manifest": manifest_obj,
            "source": source_identity(),
            "model": cfg["model"],
            "model_type": cfg["model_type"],
            "defaults": cfg["dataset_config"]["feature_default_values"],
            "histories": cfg["histories"],
            "item_filter": cfg["item_filter"],
        }
    )
    cfg["prepared_identity"] = prepared_identity
    prepared_root = tmp_path / "prepared"
    cfg = prepare_fixture(prepared_root, cfg)
    cfg.pop("prepared_identity", None)

    runtime_cfg = {
        **{
            k: v
            for k, v in cfg.items()
            if k not in ("dataset_config", "histories", "item_filter", "online_config")
        },
        "prepared_identity": prepared_identity,
    }
    (run_root / "experiment-config.json").write_text(json.dumps(cfg, sort_keys=True))
    (run_root / "resolved-config.json").write_text(json.dumps(runtime_cfg, sort_keys=True))

    run(runtime_cfg, prepared_root, run_root / "training")
    write_selected_metrics(run_root, cfg)
    selection = json.loads((run_root / "training/selection.json").read_text())
    (run_root / "daily-status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "cutoff": "2026-12-22",
                "selection": selection,
            },
            sort_keys=True,
        )
    )
    seal_run(run_root, "daily-status.json")
    return run_root, cfg


def _sample_catalog_rows():
    return [
        {"id": 1, "tags": [10, 20], "stable": 0.75},
        {"id": 2, "tags": [20], "stable": 0.40},
        {"id": 3, "tags": [], "stable": 0.0},
        {"id": 999, "tags": [999], "stable": 0.15},  # cold-start OOV drama
    ]


def test_cangen_export_produces_valid_user_savedmodel_and_item_npz(tmp_path):
    run_root, _ = _sealed_cangen_run(tmp_path)
    out_dir = tmp_path / "exported"
    catalog = _sample_catalog_rows()
    lineage = {
        "schema_version": "doku-cangen-item-catalog/v1",
        "published_item_count": len(catalog),
    }

    receipt = export_execute(
        run_root,
        out_dir,
        outputs={
            "completion": "recall_top_k",
            "immersive_click": "recall_top_k",
            "watch_seconds": "recall_top_k",
        },
        catalog_rows=catalog,
        catalog_lineage=lineage,
        catalog_gate={"min_item_count": 4, "max_drop_ratio": 0.2, "previous_item_count": 4},
    )

    assert receipt["model_version"]
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["version"] == "doku-tf-cangen-inference/v1"
    assert manifest["item_count"] == 4
    assert "item_embeddings.npz" in manifest["files"]
    assert "export-report.json" in manifest["files"]
    assert manifest["item_catalog_lineage"] == lineage
    assert manifest["recall_eval_summary"] is not None

    sig = json.loads((out_dir / "signature.json").read_text())
    assert sig["version"] == "doku-tf-cangen-signature/v1"
    assert sig["model_type"] == "cangen"
    assert "item_count" not in sig
    assert sig["embedding_dim"] == 8
    assert sig["tasks"] == ["completion", "immersive_click", "watch_seconds"]
    # Pure user-tower guarantee: zero item-side fields in SavedModel inputs.
    source_fields = {spec["source_field"] for spec in sig["inputs"].values()}
    assert not (source_fields & {"id", "tags", "stable"})

    # L1: feature-config.json exposes user-side groups/transformations only (no item/label groups).
    feat_cfg = json.loads((out_dir / "feature-config.json").read_text())
    assert not (set(feat_cfg["required_raw_fields"]) & {"id", "tags", "stable"})
    assert not any(
        "id" in g["features"] or "tags" in g["features"] or "stable" in g["features"]
        for g in feat_cfg["input_features"].values()
    )

    report = json.loads((out_dir / "export-report.json").read_text())
    assert all(g["passed"] for g in report["gates"].values())
    assert report["gates"]["FULL_CATALOG_COVERAGE"]["item_count"] == 4

    with np.load(str(out_dir / "item_embeddings.npz"), allow_pickle=False) as npz:
        assert npz["drama_ids"].tolist() == [1, 2, 3, 999]
        for task in ("completion", "immersive_click", "watch_seconds"):
            mat = npz[f"emb_{task}"]
            assert mat.shape == (4, 8)
            assert np.isfinite(mat).all()
            norms = np.linalg.norm(mat, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_cangen_export_gates_fail_closed_on_floor_drop_unsorted_and_l2(tmp_path):
    run_root, _ = _sealed_cangen_run(tmp_path)
    catalog = _sample_catalog_rows()
    outputs = {"completion": "recall_top_k", "immersive_click": "recall_top_k"}

    # G4 floor failure.
    with pytest.raises(ValueError, match="ITEM_COUNT_FLOOR_AND_DROP"):
        export_execute(
            run_root,
            tmp_path / "out_floor",
            outputs=outputs,
            catalog_rows=catalog,
            catalog_gate={"min_item_count": 10},
        )
    assert not (tmp_path / "out_floor").exists()

    # G4 drop failure.
    with pytest.raises(ValueError, match="ITEM_COUNT_FLOOR_AND_DROP"):
        export_execute(
            run_root,
            tmp_path / "out_drop",
            outputs=outputs,
            catalog_rows=catalog,
            catalog_gate={"min_item_count": 1, "previous_item_count": 10, "max_drop_ratio": 0.2},
        )

    # G3 unsorted failure.
    with pytest.raises(ValueError, match="FULL_CATALOG_COVERAGE"):
        export_execute(
            run_root,
            tmp_path / "out_unsorted",
            outputs=outputs,
            catalog_rows=list(reversed(catalog)),
        )

    # G2 L2 norm check failure.
    with pytest.raises(ValueError, match="L2 norm gate failed"):
        _check_l2_norms(np.array([[2.0, 0.0]], dtype=np.float32), "bad")

    # G1 FINITE_VALUES failure on NaN item feature in catalog.
    bad_nan_catalog = [dict(r) for r in catalog]
    bad_nan_catalog[0]["stable"] = float("nan")
    with pytest.raises(ValueError, match="FINITE_VALUES"):
        export_execute(
            run_root,
            tmp_path / "out_nan",
            outputs=outputs,
            catalog_rows=bad_nan_catalog,
        )
    assert not (tmp_path / "out_nan").exists()


def test_deterministic_top_k_breaks_boundary_ties_by_ascending_drama_id():
    from recommend_tf.train.models.cangen.export_adapter import _deterministic_top_k

    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9], dtype=np.float32)
    drama_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    assert [d for d, _ in _deterministic_top_k(scores, drama_ids, 2)] == [50, 10]
    assert [d for d, _ in _deterministic_top_k(scores, drama_ids, 3)] == [50, 10, 20]
    assert [d for d, _ in _deterministic_top_k(scores, drama_ids, 5)] == [50, 10, 20, 30, 40]


def test_user_transformations_isolated_from_item_attribute_refs():
    from recommend_tf.train.models.cangen.model_params import parameters

    cfg = recall_runtime_config()["model"]
    cfg["feature_transformations"] = [
        {
            "expr": "u_derived = clip(item.stats, 0.0, 10.0)",
            "apply_to": ["item"],
            "apply_to_features": [],
        },
        {
            "expr": "i_derived = clip(item.stable, 0.0, 1.0)",
            "apply_to": ["item"],
            "apply_to_features": [],
        },
    ]
    cfg["input_features"]["statistics"]["features"] = ["u_derived"]
    cfg["input_features"]["stable"]["features"] = ["i_derived"]
    params = parameters(cfg)
    assert [t["expr"] for t in params.user_transformations] == [
        "u_derived = clip(item.stats, 0.0, 10.0)"
    ]
    assert [t["expr"] for t in params.item_transformations] == [
        "i_derived = clip(item.stable, 0.0, 1.0)"
    ]
