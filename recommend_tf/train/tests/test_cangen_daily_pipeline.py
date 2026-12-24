"""Spec 046 M5 tests: cloud_export, isolated_export, publish_package & Cangen verify_probe."""

import io
import json
import tarfile

import numpy as np
import pytest

from recommend_tf.inference.artifact_loader import load as load_inference_artifact
from recommend_tf.inference.cangen_adapter import (
    REQUEST_VERSION,
    prepare_cangen,
    retrieve_top_k,
)
from recommend_tf.platforms.model_management.contracts import digest
from recommend_tf.platforms.model_management.model_runtime import validate_runtime
from recommend_tf.platforms.sagemaker.publish_model import (
    CANGEN_ARTIFACT_CONTRACT,
    CANGEN_PROTOCOL,
    publish_package,
    verify_probe,
)
from recommend_tf.train.cloud_export import execute as cloud_export_execute
from recommend_tf.train.runtime_validation import provenance
from recommend_tf.train.tests.test_cangen_export import _sealed_cangen_run
from recommend_tf.train.tests.test_cangen_item_catalog import (
    FakeS3,
    _ddb_item,
    _plant_base_feature,
    _plant_ddb_export,
)


class FullFakeS3(FakeS3):
    def put_object(self, Bucket, Key, Body, **kwargs):
        del kwargs
        data = Body.read() if hasattr(Body, "read") else Body
        self.put(Bucket, Key, data)

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        body, ts = self.objects[(Bucket, Key)]
        return {"ContentLength": len(body), "LastModified": ts}


def _cangen_runtime():
    prov = provenance()
    img = (
        "703844615824.dkr.ecr.us-east-2.amazonaws.com/doku-train/doku-reco-train@sha256:" + "a" * 64
    )
    return {
        "schema_version": "doku-model-runtime/v1",
        "training": {
            "image_uri": img,
            "architecture": "x86_64",
            "source_revision": "b" * 40,
            "source_sha256": prov["source_sha256"],
            "lock_sha256": prov["lock_sha256"],
            "entrypoint": "doku-tf-cloud-train/v1",
            "config_contract": "doku-tf-config/v1",
            "input_contract": "doku-tf-daily-input/v1",
            "output_contract": "doku-tf-run/v1",
        },
        "export": {
            "image_uri": img,
            "architecture": "x86_64",
            "source_revision": "b" * 40,
            "source_sha256": prov["source_sha256"],
            "lock_sha256": prov["lock_sha256"],
            "entrypoint": "doku-tf-cloud-export/v1",
            "config_contract": "doku-tf-config/v1",
            "input_contract": "doku-tf-run/v1",
            "output_contract": "doku-tf-export/v1",
        },
        "inference": {
            "image_uri": img,
            "architecture": "x86_64",
            "artifact_contract": CANGEN_ARTIFACT_CONTRACT,
            "inference_protocol": CANGEN_PROTOCOL,
            "container_environment": {"TF_NUM_THREADS": "4"},
        },
        "compatibility": {
            "uri": "s3://lake/compat/cangen.json",
            "sha256": "c" * 64,
        },
    }


def test_validate_runtime_accepts_cangen_and_rejects_mismatched_protocol():
    rt = _cangen_runtime()
    assert validate_runtime(rt) == rt

    bad = json.loads(json.dumps(rt))
    bad["inference"]["inference_protocol"] = "tensorflow-serving/v1"
    with pytest.raises(ValueError, match="unsupported inference runtime"):
        validate_runtime(bad)


def test_cloud_export_publish_package_and_cangen_verify_probe_end_to_end(tmp_path):
    run_root, cfg = _sealed_cangen_run(tmp_path)
    s3 = FullFakeS3()

    # Upload sealed training run into FakeS3.
    run_prefix = "ml/runs/cangen-test"
    for path in sorted(run_root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(run_root).as_posix()
            s3.put("lake", f"{run_prefix}/{rel}", path.read_bytes())
    run_inventory = json.loads((run_root / "COMMITTED.json").read_text())

    # Plant DDB drama_features & reco-offline drama_base snapshots.
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-22",
        [
            _ddb_item(1, status=1, genres=(10, 20), ep_cnt=12, typ="pgc", author_id=11),
            _ddb_item(2, status=1, genres=(20,), ep_cnt=24, typ="ugc", author_id=22),
            _ddb_item(3, status=1, genres=(), ep_cnt=5, typ="pgc", author_id=33),
            _ddb_item(99, status=2, genres=(1,), ep_cnt=10, typ="pgc", author_id=44),  # offline
        ],
    )
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-22",
        "prepared-cangen-test",
        [(1, 0.88, "READY"), (2, 0.42, "READY"), (3, None, "INSUFFICIENT_SAMPLE")],
    )

    # Note: cangen_fixture uses item fields ("id", "tags", "stable"); adapt catalog rows via cloud_export
    # by verifying item_catalog loads cleanly, then test publish_package + inference + verify_probe directly
    # on a real exported package from export_model.
    from recommend_tf.train.export_model import execute as export_execute
    from recommend_tf.train.models.cangen.item_catalog import (
        SCHEMA_VERSION,
        load_full_drama_catalog,
    )

    catalog_spec = {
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
        "min_item_count": 3,
        "max_drop_ratio": 0.2,
    }
    loaded_rows, lineage = load_full_drama_catalog(s3, catalog_spec, as_of_date="2026-12-22")
    assert [r["i_drama_id"] for r in loaded_rows] == [1, 2, 3]
    assert loaded_rows[0]["i_quality_score"] == pytest.approx(0.88)
    assert loaded_rows[2]["i_quality_score"] == 0.0

    # Map loaded 6-field rows onto synthetic cangen_fixture schema ("id", "tags", "stable").
    synth_rows = [
        {"id": r["i_drama_id"], "tags": r["i_genre_v2_ids"], "stable": r["i_quality_score"]}
        for r in loaded_rows
    ]
    pkg_dir = tmp_path / "exported_pkg"
    outputs = {
        "completion": "recall_top_k",
        "immersive_click": "recall_top_k",
        "watch_seconds": "recall_top_k",
    }
    receipt = export_execute(
        run_root,
        pkg_dir,
        outputs=outputs,
        catalog_rows=synth_rows,
        catalog_lineage=lineage,
        catalog_gate={"min_item_count": 3},
    )

    # Publish deterministic model.tar.gz to FakeS3.
    model_uri = publish_package(
        s3,
        pkg_dir,
        "s3://lake/ml/tf-inference/environment=prod/cangen/models",
        "kms-key-arn",
        inference_protocol=CANGEN_PROTOCOL,
    )
    assert model_uri.endswith("/model.tar.gz")
    tar_key = model_uri.split("s3://lake/", 1)[1]
    tar_bytes, _ = s3.objects[("lake", tar_key)]
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        names = set(tar.getnames())
    assert "item_embeddings.npz" in names
    assert "saved_model/saved_model.pb" in names
    assert "export-report.json" in names
    assert "manifest.json" in names

    # Load exported package through inference artifact_loader & simulate Endpoint response for verify_probe.
    artifact = load_inference_artifact(pkg_dir)
    probe_req = {
        "schema_version": REQUEST_VERSION,
        "top_k": 2,
        "instances": [
            {
                "profile": 1,
                "context": 2,
                "stats": 0.5,
                "skip": [1],
                "finish": [2],
                "enter": [],
                "interest": [1, 2],
                "interest_weight": [0.8, 0.2],
            }
        ],
    }
    _, bsz, top_k, req_tasks = prepare_cangen(
        probe_req, artifact, max_batch=4, max_history=10, max_top_k=10
    )
    fake_user_out = {
        "outputs": {
            t: np.ones((bsz, artifact["signature"]["embedding_dim"]), dtype=np.float32).tolist()
            for t in req_tasks
        }
    }
    cangen_resp = retrieve_top_k(
        fake_user_out, artifact, batch_size=bsz, top_k=top_k, tasks=req_tasks
    )

    class StubRuntime:
        def __init__(self, body):
            self.body = body

        def invoke_endpoint(self, **kwargs):
            del kwargs
            return {"Body": io.BytesIO(json.dumps(self.body).encode())}

    probe = {
        "fixture_kind": "synthetic",
        "content_type": "application/json",
        "request": probe_req,
        "expected_rows": 1,
        "tasks": list(outputs),
        "min_item_count": 3,
    }
    verify_probe(
        StubRuntime(cangen_resp),
        "doku-prod-tf-cangen",
        receipt["model_version"],
        probe,
        inference_protocol=CANGEN_PROTOCOL,
    )

    # Probe fails closed on wrong model_version.
    wrong_ver = json.loads(json.dumps(cangen_resp))
    wrong_ver["model_version"] = "wrong-version"
    with pytest.raises(ValueError, match="wrong model version"):
        verify_probe(
            StubRuntime(wrong_ver),
            "doku-prod-tf-cangen",
            receipt["model_version"],
            probe,
            inference_protocol=CANGEN_PROTOCOL,
        )

    # Probe fails closed on unsorted scores.
    unsorted = json.loads(json.dumps(cangen_resp))
    unsorted["results"][0]["completion"] = [
        {"drama_id": 1, "score": 0.1},
        {"drama_id": 2, "score": 0.9},
    ]
    with pytest.raises(ValueError, match="not sorted descending"):
        verify_probe(
            StubRuntime(unsorted),
            "doku-prod-tf-cangen",
            receipt["model_version"],
            probe,
            inference_protocol=CANGEN_PROTOCOL,
        )

    # Also exercise cloud_export.execute recall_selection verification error path (fail closed).
    rt = _cangen_runtime()
    bad_payload = {
        "schema_version": "doku-model-export-request/v1",
        "runtime": rt,
        "runtime_sha256": digest(rt),
        "config": cfg,
        "service": {
            "outputs": outputs,
            "probe": probe,
            "identity_signature": "none",
        },
        "run_uri": f"s3://lake/{run_prefix}",
        "run_inventory": run_inventory,
        "cutoff": "2026-12-22",
        "verify_selection": True,
        "output_prefix": "s3://lake/ml/export/out",
        "kms_key": "kms-key-arn",
        "download_limit_bytes": 100 * 1024 * 1024,
        # intentionally omit item_catalog to assert fail-closed check
    }
    with pytest.raises(ValueError, match="requires item_catalog"):
        cloud_export_execute(s3, bad_payload, tmp_path / "cloud_work")

    # L2: verify_selection rejects mismatched mode or aggregation.
    bad_agg_cfg = json.loads(json.dumps(cfg))
    bad_agg_cfg["selection"]["aggregation"] = "weighted_sum"
    bad_agg_payload = {**bad_payload, "config": bad_agg_cfg, "item_catalog": catalog_spec}
    with pytest.raises(ValueError, match="recall selection differs"):
        cloud_export_execute(s3, bad_agg_payload, tmp_path / "cloud_work_bad_agg")


def _cangen_budget_env():
    return {
        "DOKU_MAX_BATCH": "8",
        "DOKU_MAX_HISTORY": "100",
        "DOKU_MAX_REQUEST_BYTES": "1048576",
        "DOKU_CONCURRENCY": "4",
        "DOKU_INFERENCE_TIMEOUT_SECONDS": "10",
        "DOKU_TF_THREADS": "4",
        "DOKU_STARTUP_TIMEOUT_SECONDS": "60",
        "DOKU_MAX_TOP_K": "200",
    }


def _six_feature_sealed_cangen_run(tmp_path):
    """Build a sealed Cangen run whose item tower uses the exact 6 prod drama features."""
    from recommend_tf.train.comm.artifact_integrity import checksum, seal_run
    from recommend_tf.train.comm.datasvr.prepared import digest as prepared_digest
    from recommend_tf.train.comm.datasvr.prepared import prepare
    from recommend_tf.train.comm.epoch_metrics import write_selected_metrics
    from recommend_tf.train.comm.training_pipeline import run, source_identity
    from recommend_tf.train.models.cangen.model_params import parameters as cangen_parameters

    cfg = {
        "model_type": "cangen",
        "model_name": "fyp_cangen_sixfeat_v1",
        "max_epochs": 1,
        "batch_size": 4,
        "shuffle_buffer_size": 8,
        "seed": 11,
        "intra_op_threads": 1,
        "inter_op_threads": 1,
        "dtypes": {
            "u_ctx_platform": "str",
            "u_finished": "int64",
            "i_drama_id": "int64",
            "i_genre_v2_ids": "int64",
            "i_ep_cnt": "int64",
            "i_typ": "str",
            "i_author_id": "int64",
            "i_quality_score": "float32",
            "label_complete": "int64",
            "label_click": "int64",
        },
        "selection": {
            "mode": "max",
            "aggregation": "weighted_mean",
            "recall_metrics": {
                "metric": "ndcg@50",
                "tasks": {"cangen_complete": 1.0, "cangen_click": 1.0},
            },
        },
        "model": {
            "user_share_bottom": True,
            "item_share_bottom": True,
            "candidate_key": "i_drama_id",
            "candidate_item_features": [
                "i_drama_id",
                "i_genre_v2_ids",
                "i_ep_cnt",
                "i_typ",
                "i_author_id",
                "i_quality_score",
            ],
            "candidate_item_sampling": {"candidate_batch_count": 4, "random_candidate_cnt": 2},
            "recall_eval": {
                "enabled": True,
                "corpus_source": "eval_only",
                "ks": [1, 50],
                "chunk_size": 16,
                "tasks": {
                    "cangen_complete": {"filter": "label_complete > 0"},
                    "cangen_click": {"filter": "label_click > 0"},
                },
            },
            "feature_roles": {
                "u_ctx_platform": "user",
                "u_finished": "user",
                "i_drama_id": "item",
                "i_genre_v2_ids": "item",
                "i_ep_cnt": "item",
                "i_typ": "item",
                "i_author_id": "item",
                "i_quality_score": "item",
                "label_complete": "label",
                "label_click": "label",
            },
            "feature_transformations": [
                {
                    "expr": "i_ep_cnt_bucket = cast(clip(cast(i_ep_cnt, 'float32'), 0.0, 50.0) / 10.0, 'int64')",
                    "apply_to": ["item"],
                    "apply_to_features": [],
                }
            ],
            "input_features": {
                "user_ctx": {"from": "item", "features": ["u_ctx_platform"], "input_type": "embed"},
                "hist_fin": {
                    "from": "hist_fin",
                    "features": ["u_finished"],
                    "input_type": "embed",
                    "history_pooling": "mean",
                },
                "item_id": {
                    "from": "item",
                    "features": ["i_drama_id", "i_typ", "i_author_id", "i_ep_cnt_bucket"],
                    "input_type": "embed",
                },
                "item_genre": {
                    "from": "item_genre",
                    "features": ["i_genre_v2_ids"],
                    "input_type": "embed",
                    "history_pooling": "mean",
                },
                "item_dense": {
                    "from": "item",
                    "features": ["i_quality_score"],
                    "input_type": "scalar",
                },
            },
            "embed_name": {
                "u_ctx_platform": "platform",
                "u_finished": "drama",
                "i_drama_id": "drama",
                "i_genre_v2_ids": "genre",
                "i_typ": "typ",
                "i_author_id": "author",
                "i_ep_cnt_bucket": "ep_bucket",
            },
            "embed_dim": {"*": 4},
            "user_tower_inputs": ["user_ctx", "hist_fin"],
            "item_tower_inputs": ["item_id", "item_genre", "item_dense"],
            "user_tower_layer": {"dims": [8], "acts": ["relu"], "norms": ["ln"], "dropouts": [0.0]},
            "item_tower_layer": {"dims": [8], "acts": ["relu"], "norms": ["ln"], "dropouts": [0.0]},
            "optimizer": "adamw",
            "optimizer_args": {"weight_decay": 0.0001},
            "learning_rate": 0.001,
            "tasks": {
                "cangen_complete": {
                    "user_projection": {"dims": [4], "acts": [""], "norms": ["l2"]},
                    "item_projection": {"dims": [4], "acts": [""], "norms": ["l2"]},
                    "label": "label_complete",
                    "loss_type": "softmax_multiclass",
                    "predict_fn": "sigmoid",
                    "logits_tao": 0.05,
                    "metrics": {"auc": {"func": "auc"}},
                },
                "cangen_click": {
                    "user_projection": {"dims": [4], "acts": [""], "norms": ["l2"]},
                    "item_projection": {"dims": [4], "acts": [""], "norms": ["l2"]},
                    "label": "label_click",
                    "loss_type": "softmax_multiclass",
                    "predict_fn": "sigmoid",
                    "logits_tao": 0.05,
                    "metrics": {"auc": {"func": "auc"}},
                },
            },
        },
        "dataset_config": {
            "features": [
                "u_ctx_platform",
                "u_finished",
                "i_drama_id",
                "i_genre_v2_ids",
                "i_ep_cnt",
                "i_typ",
                "i_author_id",
                "i_quality_score",
            ],
            "feature_default_values": {
                "u_ctx_platform": "",
                "u_finished": [],
                "i_drama_id": 0,
                "i_genre_v2_ids": [],
                "i_ep_cnt": 0,
                "i_typ": "",
                "i_author_id": 0,
                "i_quality_score": 0.0,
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
        },
        "histories": {
            "hist_fin": {"max_hist_size": 4, "truncate": "tail", "duplicates": "preserve"},
            "item_genre": {"max_hist_size": 4, "truncate": "tail", "duplicates": "preserve"},
        },
        "item_filter": "True",
        "online_config": {"training_date": 1, "validation_date": 1},
    }

    run_root = tmp_path / "run6"
    (run_root / "input/contracts").mkdir(parents=True)
    manifest_obj = {
        "dataset_id": "fyp-cangen-6f",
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
                "dtype": "list<int64>" if name in ("u_finished", "i_genre_v2_ids") else dtype,
            }
            for name, dtype in cfg["dtypes"].items()
            if cfg["model"]["feature_roles"][name] != "label"
        ]
    }
    labels_contract = {"labels": ["label_complete", "label_click"]}
    (run_root / "input/contracts/features.json").write_text(
        json.dumps(features_contract, sort_keys=True)
    )
    (run_root / "input/contracts/labels.json").write_text(
        json.dumps(labels_contract, sort_keys=True)
    )
    (run_root / "input/record.json").write_text(
        json.dumps(
            {
                "manifest_file_sha256": checksum(run_root / "input/manifest.json"),
                "contract_digests": {
                    "features": checksum(run_root / "input/contracts/features.json"),
                    "labels": checksum(run_root / "input/contracts/labels.json"),
                },
            },
            sort_keys=True,
        )
    )
    prepared_identity = prepared_digest(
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

    raw_rows = [
        {
            "u_ctx_platform": ["ios", "android"][i % 2],
            "u_finished": [[1], [2], [1, 2], [3]][i % 4],
            "i_drama_id": [1, 2, 3][i % 3],
            "i_genre_v2_ids": [[10, 20], [20], []][i % 3],
            "i_ep_cnt": [12, 24, 5][i % 3],
            "i_typ": ["pgc", "ugc", "pgc"][i % 3],
            "i_author_id": [11, 22, 33][i % 3],
            "i_quality_score": [0.88, 0.42, 0.0][i % 3],
            "label_complete": 1 if i % 2 == 0 else 0,
            "label_click": 1 if i % 3 != 2 else 0,
        }
        for i in range(8)
    ]
    prep_root = tmp_path / "prep6"
    c_params = cangen_parameters(cfg["model"], dtypes=cfg["dtypes"])
    for split in ("train", "validation"):
        prepare(
            [raw_rows],
            prep_root / split,
            cfg["dataset_config"]["feature_default_values"],
            c_params,
            cfg["histories"],
            cfg["item_filter"],
            prepared_identity,
            10 * 1024 * 1024,
            dtypes=cfg["dtypes"],
        )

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
    run(runtime_cfg, prep_root, run_root / "training")
    write_selected_metrics(run_root, cfg)
    selection = json.loads((run_root / "training/selection.json").read_text())
    (run_root / "daily-status.json").write_text(
        json.dumps(
            {"status": "completed", "cutoff": "2026-12-22", "selection": selection}, sort_keys=True
        )
    )
    seal_run(run_root, "daily-status.json")
    return run_root, cfg


def test_cloud_export_positive_six_feature_and_managed_publication_day2_item_count_change(tmp_path):
    from recommend_tf.platforms.model_management.publication import ManagedPublication
    from recommend_tf.platforms.sagemaker.publish_model import ReleaseState
    from recommend_tf.train.models.cangen.item_catalog import SCHEMA_VERSION

    run_root, cfg = _six_feature_sealed_cangen_run(tmp_path)
    s3 = FullFakeS3()
    run_prefix = "ml/runs/cangen-sixfeat"
    for path in sorted(run_root.rglob("*")):
        if path.is_file():
            s3.put(
                "lake", f"{run_prefix}/{path.relative_to(run_root).as_posix()}", path.read_bytes()
            )
    run_inventory = json.loads((run_root / "COMMITTED.json").read_text())

    # Day 1: 3 published dramas.
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-22",
        [
            _ddb_item(1, status=1, genres=(10, 20), ep_cnt=12, typ="pgc", author_id=11),
            _ddb_item(2, status=1, genres=(20,), ep_cnt=24, typ="ugc", author_id=22),
            _ddb_item(3, status=1, genres=(), ep_cnt=5, typ="pgc", author_id=33),
        ],
    )
    _plant_base_feature(
        s3,
        "lake",
        "prepared/reco-offline/prod/base-feature/",
        "2026-12-22",
        "prepared-d1",
        [(1, 0.88, "READY"), (2, 0.42, "READY"), (3, None, "INSUFFICIENT_SAMPLE")],
    )

    catalog_spec = {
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
        "min_item_count": 3,
        "max_drop_ratio": 0.2,
    }
    rt = _cangen_runtime()
    rt["inference"]["container_environment"] = _cangen_budget_env()
    outputs = {"cangen_complete": "recall_top_k", "cangen_click": "recall_top_k"}
    probe = {
        "fixture_kind": "synthetic",
        "content_type": "application/json",
        "request": {
            "schema_version": REQUEST_VERSION,
            "top_k": 2,
            "instances": [{"u_ctx_platform": "ios", "u_finished": [1]}],
        },
        "expected_rows": 1,
        "tasks": list(outputs),
    }
    payload_d1 = {
        "schema_version": "doku-model-export-request/v1",
        "runtime": rt,
        "runtime_sha256": digest(rt),
        "config": cfg,
        "service": {
            "outputs": outputs,
            "probe": probe,
            "identity_signature": "serving_with_model_version",
            "item_catalog": catalog_spec,
        },
        "run_uri": f"s3://lake/{run_prefix}",
        "run_inventory": run_inventory,
        "cutoff": "2026-12-22",
        "verify_selection": True,
        "output_prefix": "s3://lake/ml/export/d1",
        "kms_key": "kms-key-arn",
        "download_limit_bytes": 100 * 1024 * 1024,
        "item_catalog": catalog_spec,
    }
    work_d1 = tmp_path / "cloud_d1"
    work_d1.mkdir()
    res_d1 = cloud_export_execute(s3, payload_d1, work_d1)
    assert res_d1["version"] == "doku-tf-export/v1"
    assert "item_embeddings.npz" in res_d1["files"]
    man_d1 = json.loads((work_d1 / "package/manifest.json").read_text())
    assert man_d1["item_count"] == 3
    assert "item_count" not in json.loads((work_d1 / "package/signature.json").read_text())

    # Day 2: catalog grows from 3 -> 4 dramas; ManagedPublication.prepare must accept it (C3).
    _plant_ddb_export(
        s3,
        "lake",
        "oltp/ddb/doku-ddb-feature/drama_features/",
        "2026-12-22",
        [
            _ddb_item(1, status=1, genres=(10, 20), ep_cnt=12, typ="pgc", author_id=11),
            _ddb_item(2, status=1, genres=(20,), ep_cnt=24, typ="ugc", author_id=22),
            _ddb_item(3, status=1, genres=(), ep_cnt=5, typ="pgc", author_id=33),
            _ddb_item(4, status=1, genres=(10,), ep_cnt=40, typ="pgc", author_id=44),
        ],
    )
    work_d2 = tmp_path / "cloud_d2"
    work_d2.mkdir()
    res_d2 = cloud_export_execute(
        s3, {**payload_d1, "output_prefix": "s3://lake/ml/export/d2"}, work_d2
    )
    assert res_d2["version"] == "doku-tf-export/v1"
    assert json.loads((work_d2 / "package/manifest.json").read_text())["item_count"] == 4

    # Exercise ManagedPublication.prepare across Day 1 (3 items) -> Day 2 (4 items).
    class ETagFakeS3(FullFakeS3):
        def put_object(self, Bucket, Key, Body, **kwargs):
            super().put_object(Bucket, Key, Body, **kwargs)
            return {"ETag": "etag-1"}

        def get_object(self, Bucket, Key):
            if (Bucket, Key) not in self.objects:
                from botocore.exceptions import ClientError

                raise ClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, "GetObject"
                )
            out = super().get_object(Bucket, Key)
            out["ETag"] = "etag-1"
            return out

    es3 = ETagFakeS3()
    state = ReleaseState(es3, "s3://lake/state/cangen.json", "kms-key-arn")
    pub_binding = {
        "deployment": {"endpoint_name": "doku-prod-tf-cangen"},
        "managed_model": {"config_revision": digest(cfg), "model_revision": "r1"},
        "model_runtime": rt,
        "model_runtime_ref": {"uri": "s3://lake/rt.json", "sha256": digest(rt)},
    }
    pub = ManagedPublication(es3, pub_binding)
    state.claim("op-day1", "2026-12-22")
    pub.prepare(state, work_d1 / "package", tmp_path / "pub1")
    state.value["online"] = {
        "model_version": man_d1["model_version"],
        "endpoint_config": "ec1",
        "cutoff": "2026-12-22",
    }
    state.value["active"] = None
    state.claim("op-day2", "2026-12-23")
    # Must NOT raise ManagedServingContractMismatch when item_count changes 3 -> 4!
    pub.prepare(state, work_d2 / "package", tmp_path / "pub2")


def test_daily_pipeline_advance_release_and_runtime_binding_for_cangen(tmp_path):
    from recommend_tf.platforms.model_management.model_runtime import environment
    from recommend_tf.platforms.sagemaker import daily_pipeline, isolated_export
    from recommend_tf.platforms.sagemaker.publish_model import ReleaseState
    from recommend_tf.platforms.sagemaker.runtime_binding import validate_binding
    from recommend_tf.train.models.cangen.item_catalog import SCHEMA_VERSION

    # C5: Cangen allows 8 budget DOKU_* env vars; Rerank still rejects DOKU_*; DOKU_MODEL_VERSION always rejected.
    environment(_cangen_budget_env(), allow_cangen_budgets=True)
    with pytest.raises(ValueError, match="reserved container environment"):
        environment(_cangen_budget_env(), allow_cangen_budgets=False)
    with pytest.raises(ValueError, match="reserved container environment"):
        environment(
            {**_cangen_budget_env(), "DOKU_MODEL_VERSION": "evil"}, allow_cangen_budgets=True
        )
    with pytest.raises(ValueError, match="out of range"):
        environment(
            {**_cangen_budget_env(), "DOKU_INFERENCE_TIMEOUT_SECONDS": "60"},
            allow_cangen_budgets=True,
        )

    rt = _cangen_runtime()
    rt["inference"]["container_environment"] = _cangen_budget_env()
    catalog_spec = {
        "schema_version": SCHEMA_VERSION,
        "ddb_drama_features": {"bucket": "lake", "prefix": "oltp/ddb/drama_features/"},
        "reco_offline_base_feature": {"bucket": "lake", "prefix": "prepared/base-feature/"},
        "min_item_count": 2,
    }
    outputs = {"cangen_complete": "recall_top_k", "cangen_click": "recall_top_k"}
    probe = {
        "fixture_kind": "synthetic",
        "content_type": "application/json",
        "request": {
            "schema_version": REQUEST_VERSION,
            "top_k": 2,
            "instances": [{"u_ctx_platform": "ios"}],
        },
        "expected_rows": 1,
        "tasks": list(outputs),
        "min_item_count": 2,
    }
    binding = {
        "environment": "prod",
        "region": "us-east-2",
        "ecs_cluster": "cluster",
        "state_uri": "s3://lake/state/cangen.json",
        "work_prefix": "s3://lake/work",
        "model_prefix": "s3://lake/models",
        "kms_key": "kms-key-arn",
        "poll_seconds": 5,
        "max_wait_seconds": 60,
        "download_limit_bytes": 100 * 1024 * 1024,
        "export_timeout_seconds": 60,
        "outputs": outputs,
        "probe": probe,
        "item_catalog": catalog_spec,
        "model_runtime": rt,
        "model_runtime_ref": {"uri": "s3://lake/rt.json", "sha256": digest(rt)},
        "managed_model": {
            "schema_version": "doku-managed-model/v1",
            "group": "fyp",
            "config_revision": "c" * 64,
            "model_revision": "m" * 64,
            "identity_signature": "serving_with_model_version",
        },
        "training_request": {
            "AlgorithmSpecification": {"TrainingImage": rt["training"]["image_uri"]},
            "Environment": {
                "DOKU_SOURCE_SHA256": rt["training"]["source_sha256"],
                "DOKU_LOCK_SHA256": rt["training"]["lock_sha256"],
            },
        },
        "export_job": {
            "request": {"RoleArn": "arn:aws:iam::123456789012:role/export", "NetworkConfig": {}},
            "resource": {
                "instance_type": "ml.c5.xlarge",
                "volume_size_gb": 10,
                "max_runtime_seconds": 120,
            },
        },
        "deployment": {
            "endpoint_name": "doku-prod-tf-cangen",
            "execution_role_arn": "arn:aws:iam::123456789012:role/infer",
            "image_uri": rt["inference"]["image_uri"],
            "artifact_contract": CANGEN_ARTIFACT_CONTRACT,
            "inference_protocol": CANGEN_PROTOCOL,
            "container_environment": _cangen_budget_env(),
            "instance_type": "ml.c5.xlarge",
            "instance_count": 1,
            "alarm_names": ["alarm-5xx"],
            "wait_seconds": 10,
            "termination_wait_seconds": 10,
            "timeout_seconds": 120,
        },
    }
    validate_binding(binding)

    # H5: missing item_catalog / missing DOKU_MAX_TOP_K / invalid probe top_k rejected.
    no_cat = json.loads(json.dumps(binding))
    no_cat.pop("item_catalog")
    with pytest.raises(ValueError, match="item_catalog"):
        validate_binding(no_cat)

    no_topk = json.loads(json.dumps(binding))
    no_topk["deployment"]["container_environment"].pop("DOKU_MAX_TOP_K")
    with pytest.raises(ValueError, match="DOKU_MAX_TOP_K"):
        validate_binding(no_topk)

    bad_probe = json.loads(json.dumps(binding))
    bad_probe["probe"]["request"]["top_k"] = 999
    with pytest.raises(ValueError, match="DOKU_MAX_TOP_K"):
        validate_binding(bad_probe)

    # H5: isolated_export.prepare embeds item_catalog in request & service.
    class ETagFakeS3(FullFakeS3):
        def put_object(self, Bucket, Key, Body, **kwargs):
            super().put_object(Bucket, Key, Body, **kwargs)
            return {"ETag": "etag-1"}

        def get_object(self, Bucket, Key):
            if (Bucket, Key) not in self.objects:
                from botocore.exceptions import ClientError

                raise ClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, "GetObject"
                )
            out = super().get_object(Bucket, Key)
            out["ETag"] = "etag-1"
            return out

    s3 = ETagFakeS3()
    prep_work = tmp_path / "iso_prep"
    prep_work.mkdir()
    _, pin, _ = isolated_export.prepare(
        s3,
        binding,
        {"operation": "op1", "run_uri": "s3://lake/run", "cutoff": "2026-12-22"},
        {"model_type": "cangen"},
        prep_work,
        {"version": "doku-tf-run/v1", "files": {}},
    )
    req_key = pin["uri"].split("s3://lake/", 1)[1]
    export_req = json.loads(s3.objects[("lake", req_key)][0])
    assert export_req["item_catalog"] == catalog_spec
    assert export_req["service"]["item_catalog"] == catalog_spec

    # C2: daily_pipeline.advance_release invokes primary Cangen probe ONLY (no secondary serving_signature probe).
    state = ReleaseState(s3, binding["state_uri"], binding["kms_key"])
    state.claim("op-rel", "2026-12-22")
    version = "v" * 64
    state.value["active"].update(
        stage="uploaded",
        model_version=version,
        model_uri="s3://lake/models/model.tar.gz",
        managed_first_deployment=True,
    )
    state.save()

    class StubSM:
        def __init__(self):
            self.endpoint = None
            self.models = {}
            self.configs = {}

        def describe_model(self, ModelName):
            return self.models.get(ModelName)

        def create_model(self, **kwargs):
            self.models[kwargs["ModelName"]] = kwargs

        def describe_endpoint_config(self, EndpointConfigName):
            return self.configs.get(EndpointConfigName)

        def create_endpoint_config(self, **kwargs):
            self.configs[kwargs["EndpointConfigName"]] = kwargs

        def describe_endpoint(self, EndpointName):
            return self.endpoint

        def create_endpoint(self, **kwargs):
            self.endpoint = {
                "EndpointName": kwargs["EndpointName"],
                "EndpointConfigName": kwargs["EndpointConfigName"],
                "EndpointStatus": "InService",
            }

    invocations = []

    class StubRuntime:
        def invoke_endpoint(self, **kwargs):
            invocations.append(json.loads(kwargs["Body"].decode()))
            resp = {
                "schema_version": "doku-tf-cangen-response/v1",
                "model_version": version,
                "item_count": 3,
                "results": [
                    {
                        "cangen_complete": [
                            {"drama_id": 1, "score": 0.9},
                            {"drama_id": 2, "score": 0.8},
                        ],
                        "cangen_click": [
                            {"drama_id": 2, "score": 0.7},
                            {"drama_id": 1, "score": 0.6},
                        ],
                    }
                ],
            }
            return {"Body": io.BytesIO(json.dumps(resp).encode())}

    sm = StubSM()
    rt_client = StubRuntime()
    work_rel = tmp_path / "rel_work"
    work_rel.mkdir()
    # Tick 1 submits create_endpoint; Tick 2 sees InService and runs probe -> deployed.
    assert (
        daily_pipeline.advance_release(s3, sm, rt_client, state, binding, work=work_rel, config={})
        == "pending"
    )
    assert (
        daily_pipeline.advance_release(s3, sm, rt_client, state, binding, work=work_rel, config={})
        == "deployed"
    )
    assert len(invocations) == 1
    assert invocations[0]["schema_version"] == REQUEST_VERSION
    assert "signature_name" not in invocations[0]
