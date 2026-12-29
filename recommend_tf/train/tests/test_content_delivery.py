"""Tests for Spec 040: immutable content-backfill v2/v3 ingestion and TF pretrained vectors."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.datasvr.content_delivery import (
    CONTENT_VERSION_COLUMN,
    ContentDelivery,
    DailyContentLookup,
    load_daily_content_lookup,
    load_materialized_dictionaries,
    validate_content_delivery_config,
)
from recommend_tf.train.comm.datasvr.prepared import (
    digest as prepared_digest,
)
from recommend_tf.train.comm.datasvr.prepared import (
    input_columns,
    prepare,
)
from recommend_tf.train.comm.datasvr.prepared import (
    rows as prepared_rows,
)
from recommend_tf.train.comm.datasvr.published_dataset import PublishedDataset
from recommend_tf.train.comm.input_pipeline import InputPipeline
from recommend_tf.train.comm.training_input import train
from recommend_tf.train.experiment import execute as run_experiment
from recommend_tf.train.export_model import execute as export_run
from recommend_tf.train.models.rerank.data_utils import migrate_experiment
from recommend_tf.train.models.rerank.model_params import parameters
from recommend_tf.train.models.rerank.rerank_model import (
    PRETRAINED_VECTOR_COLLECTION,
    model_fn,
    pretrained_vector_features,
)
from recommend_tf.train.tests.experiment_fixture import make_experiment


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _signed(body: dict[str, Any]) -> bytes:
    signed = dict(body)
    signed["content_sha256"] = _sha256(_canonical(body))
    return _canonical(signed)


def _write_vector_parquet(
    path: Path,
    drama_ids: list[int],
    vectors: np.ndarray,
    *,
    outlines: list[bool] | None = None,
) -> tuple[str, str]:
    dim = vectors.shape[1]
    data: dict[str, Any] = {
        "i_drama_id": pa.array(drama_ids, type=pa.int64()),
        "content_vector": pa.array(vectors.tolist(), type=pa.list_(pa.float32(), dim)),
    }
    if outlines is not None:
        data["has_episode_outlines"] = pa.array(outlines, type=pa.bool_())
    pq.write_table(pa.table(data), path)
    return path.as_uri(), _sha256(path.read_bytes())


def _build_delivery(
    root: Path,
    dataset_manifest: dict[str, Any],
    *,
    splits: dict[str, list[int]],
    drama_ids: list[int],
    dim: int = 8,
    version: str = "drama-fyp-content-delivery/v3",
    seed: int = 7,
    corrupt_drama_id: bool = False,
) -> tuple[str, str, dict[str, np.ndarray]]:
    """Create a verified local v2 or v3 content-backfill delivery matching dataset_manifest."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "vectors").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    # Row 0 is zero vector; remaining rows are unit-norm float32 vectors.
    n = len(drama_ids)
    v49 = np.zeros((n, dim), dtype=np.float32)
    raw49 = rng.standard_normal((n - 1, dim)).astype(np.float32)
    raw49 /= np.linalg.norm(raw49, axis=1, keepdims=True)
    v49[1:] = raw49

    v495 = v49.copy()
    outlines = [False] + [i % 2 == 1 for i in range(1, n)]
    for i in range(1, n):
        if outlines[i]:
            vec = rng.standard_normal(dim).astype(np.float32)
            v495[i] = vec / np.linalg.norm(vec)

    uri49, sha49 = _write_vector_parquet(root / "vectors" / "cu49.parquet", drama_ids, v49)
    uri495, sha495 = _write_vector_parquet(
        root / "vectors" / "cu495.parquet", drama_ids, v495, outlines=outlines
    )
    id_to_idx = {did: idx for idx, did in enumerate(drama_ids) if did > 0}

    parts = dataset_manifest["partitions"]
    split_ptrs: dict[str, Any] = {}
    for split_name, day_indices in splits.items():
        plan_id = _sha256(f"{root.name}-{split_name}".encode())
        run_dir = root / "runs" / plan_id
        day_entries = []
        for day_idx in day_indices:
            part = parts[day_idx]
            day_str = part["event_time_from"][:10]
            day_dir = run_dir / f"date={day_str}"
            day_dir.mkdir(parents=True, exist_ok=True)
            shard_path = Path(part["uri"].removeprefix("file://"))
            shard_ids = pq.read_table(shard_path, columns=["i_drama_id"])["i_drama_id"].to_pylist()
            if corrupt_drama_id:
                shard_ids[0] = shard_ids[0] + 99999
            cidx = [id_to_idx.get(did, 0) for did in shard_ids]
            idx_path = day_dir / "indices.parquet"
            pq.write_table(
                pa.table(
                    {
                        "i_drama_id": pa.array(shard_ids, type=pa.int64()),
                        "content_index": pa.array(cidx, type=pa.int32()),
                    }
                ),
                idx_path,
            )
            idx_sha = _sha256(idx_path.read_bytes())
            rel_path = str(idx_path.relative_to(root))
            day_manifest = {
                "run": f"runs/{plan_id}",
                "path": rel_path,
                "sha256": idx_sha,
                "totals": {"rows": len(shard_ids)},
                "slices": [
                    {
                        "uri": part["uri"],
                        "sha256": part["sha256"],
                        "start": 0,
                        "rows": len(shard_ids),
                        "event_time_from": part["event_time_from"],
                        "event_time_to": part["event_time_to"],
                    }
                ],
            }
            day_manifest_path = day_dir / "manifest.json"
            day_manifest_bytes = _signed(day_manifest)
            day_manifest_path.write_bytes(day_manifest_bytes)
            day_entries.append(
                {
                    "date": day_str,
                    "manifest_uri": day_manifest_path.as_uri(),
                    "manifest_sha256": _sha256(day_manifest_bytes),
                    "totals": {"rows": len(shard_ids)},
                }
            )
        split_manifest = {
            "version": version,
            "days": day_entries,
        }
        split_manifest_path = run_dir / "manifest.json"
        split_manifest_bytes = _signed(split_manifest)
        split_manifest_path.write_bytes(split_manifest_bytes)
        split_ptrs[split_name] = {
            "manifest_uri": split_manifest_path.as_uri(),
            "manifest_sha256": _sha256(split_manifest_bytes),
        }

    delivery: dict[str, Any] = {
        "version": version,
        "dataset_id": "drama-fyp-rank",
        "dimension": dim,
        "missing_index": 0,
        "vectors_uri": uri49,
        "vectors_sha256": sha49,
        **split_ptrs,
    }
    if version == "drama-fyp-content-delivery/v3":
        delivery["dictionaries"] = {
            "cu4plus9": {"uri": uri49, "sha256": sha49},
            "cu4plus9plus5": {
                "uri": uri495,
                "sha256": sha495,
                "outline_flag": "has_episode_outlines",
            },
        }
    delivery_path = root / "delivery.json"
    delivery_bytes = _canonical(delivery)
    delivery_path.write_bytes(delivery_bytes)
    return delivery_path.as_uri(), _sha256(delivery_bytes), {"cu4plus9": v49, "cu4plus9plus5": v495}


def _migrated_config(
    raw_exp: dict[str, Any],
    *,
    content_delivery: dict[str, str] | None = None,
    vector_dicts: list[str] | None = None,
    flags: list[str] | None = None,
    with_dense_l2: bool = False,
) -> dict[str, Any]:
    exp = deepcopy(raw_exp)
    exp["max_epochs"] = 2
    exp["selection"] = {"task_losses": {"completion": 1.0}, "mode": "min"}
    if content_delivery is not None:
        exp["content_delivery"] = content_delivery
    if vector_dicts:
        proj: dict[str, Any] = {
            "dims": [16, 8],
            "acts": ["relu", "relu"],
            "norms": ["ln", "ln"],
            "layer_dropout": 0.9,
        }
        exp["input_features"]["content_emb"] = {
            "input_type": "pretrained_vector",
            "features": list(vector_dicts),
            "projection": proj,
        }
        exp["dnn_inputs"].append("content_emb")
    if flags:
        exp["input_features"]["content_flags"] = {
            "input_type": "scalar",
            "features": list(flags),
        }
        exp["dnn_inputs"].append("content_flags")

    dtypes = {
        "i_drama_id": "int64",
        "u_skipped__drama_id": "int64",
        "u_drama_interests__id": "int64",
        "u_drama_interests__weight": "float32",
        "i_genre_v2_ids": "int64",
        "u_onboarding_genre_ids": "int64",
        "ctx_platform": "str",
        "i_episode_dur_s": "float32",
        "u_expose_count_7d_all": "float32",
        "completion": "int64",
        "non_fast_swipe": "int64",
        "immersive_click": "int64",
        "watch_duration_ms": "float32",
        "video_finish_seen": "int64",
    }
    cfg = migrate_experiment(
        exp,
        dtypes,
        {"optimizer": "adam", "learning_rate": 0.005},
        shuffle_buffer_size=32,
    )
    if with_dense_l2 and vector_dicts:
        cfg["model"]["input_features"]["content_emb"]["projection"]["regs"] = [0.0, 0.001]
        cfg["model"]["dense_use_weight_decay"] = True
    return cfg


def test_baseline_cu49_cu495_dual_and_forward_validation(tmp_path: Path) -> None:
    raw = make_experiment(tmp_path / "fixture", model="dnn", rows_per_day=24)
    dataset_manifest = json.loads((tmp_path / "fixture/dataset/manifest.json").read_text())

    # Primary delivery: days 0,2,3,4,5 (skip day 1 to verify slice selection is honored for baseline too),
    # validation day 6. Drama IDs 1..7 present; drama 0 & 8 missing -> content_index == 0.
    primary_uri, primary_sha, _ = _build_delivery(
        tmp_path / "delivery_v3",
        dataset_manifest,
        splits={"train": [0, 2, 3, 4, 5], "validation": [6]},
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
        seed=11,
    )
    # Independent forward_validation for test day 7 with DIFFERENT row count & permuted order.
    test_uri, test_sha, _ = _build_delivery(
        tmp_path / "delivery_forward",
        dataset_manifest,
        splits={"forward_validation": [7]},
        drama_ids=[0, 8, 6, 4, 2, 1],
        dim=8,
        seed=29,
    )
    delivery_cfg = {
        "uri": primary_uri,
        "sha256": primary_sha,
        "test_uri": test_uri,
        "test_sha256": test_sha,
    }

    variants = [
        ("baseline", None, None, False),
        ("cu49", ["cu4plus9"], ["content_present"], True),
        ("cu495", ["cu4plus9plus5"], ["content_present", "has_episode_outlines"], False),
        ("dual", ["cu4plus9", "cu4plus9plus5"], ["content_present", "has_episode_outlines"], False),
    ]
    for name, dicts, flags, l2 in variants:
        cfg = _migrated_config(
            raw,
            content_delivery=delivery_cfg,
            vector_dicts=dicts,
            flags=flags,
            with_dense_l2=l2,
        )
        run_root = tmp_path / f"run_{name}"
        status = run_experiment(cfg, run_root)
        assert status["status"] == "completed"
        assert status["test"] == "completed"
        # Train split excluded day 1 (5 days * 24 rows = 120 rows).
        train_meta = json.loads((run_root / "prepared/train/complete.json").read_text())
        assert train_meta["rows"] == 5 * 24
        test_metrics = json.loads((run_root / "test/metrics.json").read_text())
        assert test_metrics["loss"]["completion"] is not None

        if dicts:
            # Verify independent forward_validation dictionary materialized with different shape.
            train_vecs = load_materialized_dictionaries(
                run_root / "prepared/content_vectors", dicts
            )
            test_vecs = load_materialized_dictionaries(
                run_root / "prepared/content_vectors_test", dicts
            )
            for d in dicts:
                assert train_vecs[d].shape == (8, 8)
                assert test_vecs[d].shape == (6, 8)
            # Export must succeed with direct float32[B, D] vector inputs and no content_index.
            export_dir = tmp_path / f"export_{name}"
            export_run(
                run_root,
                export_dir,
                outputs={"completion": "probability", "fast_swipe": "probability"},
            )
            sig = json.loads((export_dir / "signature.json").read_text())
            fcfg = json.loads((export_dir / "feature-config.json").read_text())
            assert "item__content_index" not in sig["inputs"]
            assert sig["inputs"]["item__content_present"]["dtype"] == "float32"
            assert sig["inputs"]["item__content_present"]["shape"] == [None]
            for d in dicts:
                assert sig["inputs"][f"item__{d}"]["dtype"] == "float32"
                assert sig["inputs"][f"item__{d}"]["shape"] == [None, 8]
            assert fcfg["pretrained_vectors"] == {d: 8 for d in dicts}


def test_pretrained_vectors_frozen_and_missing_rows_zeroed() -> None:
    tf.disable_eager_execution()
    dim = 6
    table_data = np.array(
        [
            [0.0] * dim,
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    model_cfg = {
        "input_features": {
            "item_id": {"input_type": "embed", "features": ["i_drama_id"], "from": "item"},
            "content_emb": {
                "input_type": "pretrained_vector",
                "features": ["cu4plus9"],
                "from": "item",
                "projection": {
                    "dims": [8, 4],
                    "acts": ["relu", "relu"],
                    "norms": ["ln", "ln"],
                },
            },
        },
        "embed_name": {"i_drama_id": "drama"},
        "embed_dim": {"*": 4},
        "dnn_inputs": ["item_id", "content_emb"],
        "output_layer": {"dims": [8], "acts": ["relu"], "norms": [""]},
        "tasks": {
            "completion": {
                "dims": [4],
                "acts": ["relu"],
                "norms": [""],
                "label": "completion",
                "num_outputs": 1,
                "loss_type": "logloss",
                "predict_fn": "sigmoid",
            }
        },
        "optimizer": "adam",
        "learning_rate": 0.05,
    }
    params = parameters(model_cfg, {"drama": {"dtype": "int64", "keys": [1, 2]}})
    params.pretrained_vector_shapes = {"cu4plus9": table_data.shape}

    with tf.Graph().as_default():
        tf.set_random_seed(42)
        ph = {
            "item": {
                "i_drama_id": tf.placeholder(tf.int64, [None]),
                "content_index": tf.placeholder(tf.int32, [None]),
                "completion": tf.placeholder(tf.int64, [None]),
            }
        }
        with tf.variable_scope("model", reuse=tf.AUTO_REUSE):
            built = model_fn(ph, None, tf.estimator.ModeKeys.TRAIN, params)
            projected = pretrained_vector_features(ph, tf.estimator.ModeKeys.EVAL, params)[
                "content_emb"
            ]

        pretrained_vars = tf.get_collection(PRETRAINED_VECTOR_COLLECTION)
        assert len(pretrained_vars) == 1
        table_var = pretrained_vars[0]
        assert table_var not in tf.trainable_variables()
        assert table_var not in tf.global_variables()

        init_ph = tf.placeholder(tf.float32, shape=table_data.shape)
        assign_op = tf.assign(table_var, init_ph)
        with tf.Session() as sess:
            sess.run([tf.global_variables_initializer(), tf.tables_initializer()])
            sess.run(assign_op, {init_ph: table_data})
            # Force non-zero biases so we prove zero-masking is genuinely active.
            for var in tf.trainable_variables():
                if "bias" in var.name or "beta" in var.name:
                    sess.run(tf.assign(var, np.ones(var.shape.as_list(), dtype=np.float32)))

            feed_dict = {
                ph["item"]["i_drama_id"]: np.array([1, 2, 1], dtype=np.int64),
                ph["item"]["content_index"]: np.array([0, 1, 2], dtype=np.int32),
                ph["item"]["completion"]: np.array([1, 0, 1], dtype=np.int64),
            }
            for _ in range(5):
                sess.run(built["train_op"], feed_dict)

            # Frozen dictionary must be bit-for-bit unchanged.
            after_table = sess.run(table_var)
            assert np.array_equal(after_table, table_data)

            # Row 0 (content_index == 0) must be strictly all zeros after projection.
            out = sess.run(projected, feed_dict)
            assert np.all(out[0] == 0.0)
            assert np.any(out[1] != 0.0)


def test_content_delivery_fail_closed_and_v2_support(tmp_path: Path) -> None:
    raw = make_experiment(tmp_path / "fixture", model="dnn", rows_per_day=16)
    dataset_manifest = json.loads((tmp_path / "fixture/dataset/manifest.json").read_text())

    # 1. pretrained_vector without content_delivery must fail.
    cfg_no_delivery = _migrated_config(raw, vector_dicts=["cu4plus9"])
    with pytest.raises(ValueError, match="require content_delivery"):
        train(
            cfg_no_delivery,
            tmp_path / "run_no_delivery",
            model_parameters=parameters,
            splits=("train", "validation"),
        )

    # 1b. daily content_delivery without any pretrained_vector feature must fail closed.
    cfg_unused_delivery = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": "file:///tmp/unused"},
    )
    with pytest.raises(
        ValueError, match="daily content_delivery requires at least one pretrained_vector feature"
    ):
        train(
            cfg_unused_delivery,
            tmp_path / "run_unused_delivery",
            model_parameters=parameters,
            splits=("train", "validation"),
        )

    # 2. Bad delivery SHA-256 must fail.
    v2_uri, v2_sha, _ = _build_delivery(
        tmp_path / "delivery_v2",
        dataset_manifest,
        splits={"train": [0, 1, 2, 3, 4, 5], "validation": [6]},
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
        version="drama-fyp-content-delivery/v2",
    )
    cfg_bad_sha = _migrated_config(
        raw,
        content_delivery={"uri": v2_uri, "sha256": "0" * 64},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train(
            cfg_bad_sha,
            tmp_path / "run_bad_sha",
            model_parameters=parameters,
            splits=("train", "validation"),
        )

    # 3. Corrupted i_drama_id alignment must fail.
    bad_uri, bad_sha, _ = _build_delivery(
        tmp_path / "delivery_corrupt",
        dataset_manifest,
        splits={"train": [0, 1, 2, 3, 4, 5], "validation": [6]},
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
        corrupt_drama_id=True,
    )
    cfg_corrupt = _migrated_config(
        raw,
        content_delivery={"uri": bad_uri, "sha256": bad_sha},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="i_drama_id alignment mismatch"):
        train(
            cfg_corrupt,
            tmp_path / "run_corrupt",
            model_parameters=parameters,
            splits=("train", "validation"),
        )

    # 4. Valid v2 delivery works seamlessly for cu4plus9.
    cfg_v2 = _migrated_config(
        raw,
        content_delivery={"uri": v2_uri, "sha256": v2_sha},
        vector_dicts=["cu4plus9"],
        flags=["content_present"],
    )
    metrics = train(
        cfg_v2,
        tmp_path / "run_v2",
        model_parameters=parameters,
        splits=("train", "validation"),
    )
    assert len(metrics) == 2

    # 5. Unpaired test_uri / test_sha256 rejected.
    with pytest.raises(ValueError, match="must be paired"):
        validate_content_delivery_config(
            {"content_delivery": {"uri": v2_uri, "sha256": v2_sha, "test_uri": v2_uri}}
        )


def _build_daily_v1(
    root: Path,
    dataset_manifest: dict[str, Any],
    *,
    drama_ids: list[int],
    dim: int = 8,
    seed: int = 19,
    mutate_last_day_drama: int | None = None,
) -> tuple[str, dict[str, str]]:
    """Build local drama-content-embedding-daily/v1 directories for every partition date."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(drama_ids)
    base49 = np.zeros((n, dim), dtype=np.float32)
    raw49 = rng.standard_normal((n - 1, dim)).astype(np.float32)
    raw49 /= np.linalg.norm(raw49, axis=1, keepdims=True)
    base49[1:] = raw49

    base495 = base49.copy()
    base_outlines = [False] + [i % 2 == 1 for i in range(1, n)]
    for i in range(1, n):
        if base_outlines[i]:
            vec = rng.standard_normal(dim).astype(np.float32)
            base495[i] = vec / np.linalg.norm(vec)

    dates = sorted({p["event_time_from"][:10] for p in dataset_manifest["partitions"]})
    daily_sha: dict[str, str] = {}
    for idx_day, dt in enumerate(dates):
        day_dir = root / f"dt={dt}"
        day_dir.mkdir(parents=True, exist_ok=True)
        v49 = base49.copy()
        v495 = base495.copy()
        outlines = list(base_outlines)
        if mutate_last_day_drama is not None and idx_day == len(dates) - 1:
            pos = drama_ids.index(mutate_last_day_drama)
            new_vec = rng.standard_normal(dim).astype(np.float32)
            new_vec /= np.linalg.norm(new_vec)
            v495[pos] = new_vec
            outlines[pos] = not outlines[pos]

        uri49, sha49 = _write_vector_parquet(day_dir / "cu4plus9.parquet", drama_ids, v49)
        uri495, sha495 = _write_vector_parquet(
            day_dir / "cu4plus9plus5.parquet", drama_ids, v495, outlines=outlines
        )
        manifest_body = {
            "version": "drama-content-embedding-daily/v1",
            "dataset_id": "drama-fyp-rank",
            "environment": "prod",
            "dt": dt,
            "dimension": dim,
            "missing_drama_id": 0,
            "missing_index": 0,
            "vector_dtype": "float32",
            "vector_semantics_version": "cohere-v4-text/v1",
            "dictionaries": {
                "cu4plus9": {"uri": uri49, "sha256": sha49, "num_rows": n, "num_dramas": n - 1},
                "cu4plus9plus5": {
                    "uri": uri495,
                    "sha256": sha495,
                    "num_rows": n,
                    "num_dramas": n - 1,
                    "outline_flag": "has_episode_outlines",
                },
            },
        }
        mraw = _signed(manifest_body)
        (day_dir / "manifest.json").write_bytes(mraw)
        daily_sha[dt] = _sha256(mraw)
    return root.as_uri(), daily_sha


def test_daily_v1_dedup_point_in_time_and_end_to_end(tmp_path: Path) -> None:
    """Daily v1 merges unchanged dramas, preserves point-in-time changes, and trains end-to-end."""
    # Config validation checks for daily mode.
    with pytest.raises(ValueError, match="Unsupported daily content_delivery keys"):
        validate_content_delivery_config(
            {"content_delivery": {"daily_root_uri": "file:///tmp/x", "uri": "file:///tmp/y"}}
        )
    with pytest.raises(ValueError, match="Invalid date key"):
        validate_content_delivery_config(
            {
                "content_delivery": {
                    "daily_root_uri": "file:///tmp/x",
                    "daily_sha256": {"20261215": "a" * 64},
                }
            }
        )
    with pytest.raises(ValueError, match="Invalid date key"):
        validate_content_delivery_config(
            {
                "content_delivery": {
                    "daily_root_uri": "file:///tmp/x",
                    "daily_sha256": {"2026-02-31": "a" * 64},
                }
            }
        )

    raw = make_experiment(tmp_path / "daily_exp", model="dnn", rows_per_day=16)
    dataset_manifest = json.loads((tmp_path / "daily_exp/dataset/manifest.json").read_text())
    # Leave drama 7 out of dictionary to verify missing_index=0 fallback; mutate drama 2 on last day.
    daily_root, daily_sha = _build_daily_v1(
        tmp_path / "daily_v1",
        dataset_manifest,
        drama_ids=[0, 1, 2, 3, 4, 5, 6],
        dim=8,
        mutate_last_day_drama=2,
    )
    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9", "cu4plus9plus5"],
        flags=["content_present", "has_episode_outlines"],
    )
    out_dir = tmp_path / "daily_run"
    status = run_experiment(cfg, out_dir)
    assert status["status"] == "completed"
    assert (out_dir / "test/metrics.json").exists()

    # Deduplication check: 7 base rows (0..6) + 1 mutated version of drama 2 on last day = 8 rows.
    prepared_dir = out_dir / "prepared" / "content_vectors"
    assert prepared_dir.is_dir()
    mats = load_materialized_dictionaries(prepared_dir, ["cu4plus9", "cu4plus9plus5"])
    assert mats["cu4plus9"].shape == (8, 8)
    assert mats["cu4plus9plus5"].shape == (8, 8)
    assert np.all(mats["cu4plus9"][0] == 0.0)
    assert np.all(mats["cu4plus9plus5"][0] == 0.0)

    # Export daily v1 run to SavedModel and verify direct-vector serving signature & mask.
    daily_export = tmp_path / "daily_export"
    export_run(
        out_dir,
        daily_export,
        outputs={"completion": "probability", "fast_swipe": "probability"},
    )
    sig = json.loads((daily_export / "signature.json").read_text())
    assert "item__content_index" not in sig["inputs"]
    assert sig["inputs"]["item__cu4plus9plus5"]["shape"] == [None, 8]
    assert sig["inputs"]["item__content_present"]["shape"] == [None]
    assert sig["inputs"]["item__has_episode_outlines"]["shape"] == [None]
    fcfg = json.loads((daily_export / "feature-config.json").read_text())
    assert fcfg["pretrained_vectors"] == {"cu4plus9": 8, "cu4plus9plus5": 8}
    assert fcfg["dtypes"]["content_present"] == "float32"
    assert fcfg["dtypes"]["has_episode_outlines"] == "float32"
    with tf.Graph().as_default(), tf.Session() as sess:
        meta = tf.saved_model.loader.load(
            sess, [tf.saved_model.tag_constants.SERVING], str(daily_export / "saved_model")
        )
        sdef = meta.signature_def["serving_default"]
        graph = tf.get_default_graph()
        base_feed: dict[Any, Any] = {}
        for k, tinfo in sdef.inputs.items():
            tensor = graph.get_tensor_by_name(tinfo.name)
            shape = [2 if d is None else d for d in tensor.shape.as_list()]
            if tensor.dtype == tf.string:
                base_feed[tensor] = np.full(shape, "", dtype=object)
            elif tensor.dtype.is_floating:
                base_feed[tensor] = np.zeros(shape, dtype=np.float32)
            else:
                base_feed[tensor] = np.zeros(shape, dtype=np.int64)
        # Row 0 & Row 1 both have content_present=0; Row 1 passes non-zero vectors -> must match Row 0.
        v49_t = graph.get_tensor_by_name(sdef.inputs["item__cu4plus9"].name)
        v495_t = graph.get_tensor_by_name(sdef.inputs["item__cu4plus9plus5"].name)
        base_feed[v49_t][1] = np.ones(8, dtype=np.float32)
        base_feed[v495_t][1] = np.ones(8, dtype=np.float32)
        out_t = graph.get_tensor_by_name(sdef.outputs["completion"].name)
        preds = sess.run(out_t, base_feed)
        np.testing.assert_allclose(preds[0], preds[1], rtol=1e-6, atol=1e-7)

    # Tampered daily manifest SHA-256 must fail closed.
    first_dt = next(iter(daily_sha))
    bad_sha = dict(daily_sha)
    bad_sha[first_dt] = "0" * 64
    cfg_bad = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": bad_sha},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train(
            cfg_bad,
            tmp_path / "daily_bad_sha",
            model_parameters=parameters,
            splits=("train", "validation"),
        )

    # Incomplete daily_sha256 (missing a split date) must fail closed.
    partial_sha = {k: v for k, v in daily_sha.items() if k != first_dt}
    cfg_partial = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": partial_sha},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="missing dates"):
        train(
            cfg_partial,
            tmp_path / "daily_partial_sha",
            model_parameters=parameters,
            splits=("train", "validation"),
        )


def test_config_schema_declares_content_delivery() -> None:
    """Authoritative config.schema.json declares both v2/v3 and daily_v1 content_delivery shapes."""
    schema_path = Path(__file__).resolve().parents[1] / "comm" / "config.schema.json"
    schema = json.loads(schema_path.read_text())
    cd_schema = schema["properties"]["content_delivery"]
    assert "oneOf" in cd_schema and len(cd_schema["oneOf"]) == 2
    try:
        import jsonschema
    except ImportError:
        return
    validator = jsonschema.Draft202012Validator(schema)
    valid_digest = "a" * 64
    valid_cases = [
        {"content_delivery": {"uri": "s3://b/d.json", "sha256": valid_digest}},
        {
            "content_delivery": {
                "uri": "s3://b/d.json",
                "sha256": valid_digest,
                "test_uri": "s3://b/t.json",
                "test_sha256": valid_digest,
            }
        },
        {"content_delivery": {"daily_root_uri": "s3://b/daily"}},
        {
            "content_delivery": {
                "daily_root_uri": "s3://b/daily",
                "daily_sha256": {"2026-12-15": valid_digest},
                "use_sample_version": False,
            }
        },
    ]
    for case in valid_cases:
        assert list(validator.iter_errors(case)) == []

    invalid_cases = [
        {
            "content_delivery": {
                "uri": "s3://b/d.json",
                "sha256": valid_digest,
                "daily_root_uri": "s3://x",
            }
        },
        {
            "content_delivery": {
                "uri": "s3://b/d.json",
                "sha256": valid_digest,
                "test_uri": "s3://b/t.json",
            }
        },
        {
            "content_delivery": {
                "daily_root_uri": "s3://b/daily",
                "daily_sha256": {"20261215": valid_digest},
            }
        },
        {"content_delivery": {"daily_root_uri": "s3://b/daily", "use_sample_version": "true"}},
        {"content_delivery": {"daily_root_uri": "s3://b/daily", "extra": 1}},
    ]
    for case in invalid_cases:
        assert list(validator.iter_errors(case)), f"Expected schema error for {case}"


def test_daily_v1_struct_v2_export_and_probes(tmp_path: Path) -> None:
    """padded-struct (doku-tf-inference/v2) export supports pretrained_vector & synthetic probes."""
    from recommend_tf.inference.artifact_loader import load as load_artifact
    from recommend_tf.train.tests.test_daily_publication import fixture as daily_fixture
    from recommend_tf.train.tests.test_inference_contract import TASKS
    from recommend_tf.train.tests.test_struct_input import add_struct_to_manifest

    cfg, _ = daily_fixture(tmp_path / "src")
    cfg = add_struct_to_manifest(cfg)
    cfg["max_epochs"] = 1
    manifest_uri = cfg["dataset_config"]["dataset"]["manifest_uri"]
    manifest_path = Path(manifest_uri.removeprefix("file://"))
    dataset_manifest = json.loads(manifest_path.read_text())
    daily_root, daily_sha = _build_daily_v1(
        tmp_path / "daily_v1_struct",
        dataset_manifest,
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
    )
    cfg["content_delivery"] = {"daily_root_uri": daily_root, "daily_sha256": daily_sha}
    cfg["model"]["input_features"]["content_emb"] = {
        "from": "item",
        "features": ["cu4plus9plus5"],
        "input_type": "pretrained_vector",
        "combiner": "concat",
        "projection": {"dims": [4], "acts": ["relu"], "norms": ["ln"]},
    }
    cfg["model"]["input_features"]["content_flags"] = {
        "from": "item",
        "features": ["content_present", "has_episode_outlines"],
        "input_type": "scalar",
        "combiner": "concat",
    }
    cfg["model"]["dnn_inputs"] = list(cfg["model"]["dnn_inputs"]) + [
        "content_emb",
        "content_flags",
    ]
    run_dir = tmp_path / "struct_run"
    status = run_experiment(cfg, run_dir)
    assert status["status"] == "completed"

    layout = {"version": "padded-struct/v1", "array_widths": {"profile.weights": 14}}
    pkg_dir = tmp_path / "struct_pkg"
    export_run(
        run_dir,
        pkg_dir,
        input_layout=layout,
        outputs=TASKS,
        include_discovery_serving_version=True,
    )
    artifact = load_artifact(pkg_dir)
    assert artifact["signature"]["version"] == "doku-tf-signature/v2"
    assert "item__content_index" not in artifact["signature"]["inputs"]
    assert artifact["signature"]["inputs"]["item__cu4plus9plus5"]["shape"] == [None, 8]
    assert artifact["config"]["pretrained_vectors"] == {"cu4plus9plus5": 8}
    assert artifact["config"]["dtypes"]["content_present"] == "float32"
    assert artifact["config"]["dtypes"]["has_episode_outlines"] == "float32"

    probes = json.loads((pkg_dir / "synthetic-probes.json").read_text())
    with tf.Graph().as_default(), tf.Session() as sess:
        meta = tf.saved_model.loader.load(sess, ["serve"], str(pkg_dir / "saved_model"))
        sdef = meta.signature_def["serving_with_model_version"]
        fd = {
            sess.graph.get_tensor_by_name(sdef.inputs[k].name): v
            for k, v in probes[0]["inputs"].items()
        }
        out = sess.run(
            {k: sess.graph.get_tensor_by_name(v.name) for k, v in sdef.outputs.items()},
            fd,
        )
        assert out["__doku_model_version"].tolist() == [artifact["version"].encode()]
        for task in TASKS:
            assert np.isfinite(out[task]).all()


def _build_daily_v1_for_dates(
    root: Path,
    dates: list[str],
    *,
    drama_ids: list[int],
    dim: int = 8,
    seed: int = 23,
    mutate_drama_every_day: int | None = None,
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Build daily_v1 dictionaries for explicit dates and return (root_uri, file_sha, ver_str)."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(drama_ids)
    base49 = np.zeros((n, dim), dtype=np.float32)
    raw49 = rng.standard_normal((n - 1, dim)).astype(np.float32)
    raw49 /= np.linalg.norm(raw49, axis=1, keepdims=True)
    base49[1:] = raw49
    base495 = base49.copy()
    base_outlines = [False] + [i % 2 == 1 for i in range(1, n)]

    daily_sha: dict[str, str] = {}
    ver_strings: dict[str, str] = {}
    for idx_day, dt in enumerate(dates):
        day_dir = root / f"dt={dt}"
        day_dir.mkdir(parents=True, exist_ok=True)
        v49 = base49.copy()
        v495 = base495.copy()
        outlines = list(base_outlines)
        if mutate_drama_every_day is not None and idx_day > 0:
            pos = drama_ids.index(mutate_drama_every_day)
            vec = rng.standard_normal(dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            v49[pos] = vec
            v495[pos] = vec
            outlines[pos] = idx_day % 2 == 1
        uri49, sha49 = _write_vector_parquet(day_dir / "cu4plus9.parquet", drama_ids, v49)
        uri495, sha495 = _write_vector_parquet(
            day_dir / "cu4plus9plus5.parquet", drama_ids, v495, outlines=outlines
        )
        manifest_body = {
            "version": "drama-content-embedding-daily/v1",
            "dataset_id": "drama-fyp-rank",
            "environment": "prod",
            "dt": dt,
            "dimension": dim,
            "missing_drama_id": 0,
            "missing_index": 0,
            "vector_dtype": "float32",
            "vector_semantics_version": "cohere-v4-text/v1",
            "dictionaries": {
                "cu4plus9": {"uri": uri49, "sha256": sha49, "num_rows": n, "num_dramas": n - 1},
                "cu4plus9plus5": {
                    "uri": uri495,
                    "sha256": sha495,
                    "num_rows": n,
                    "num_dramas": n - 1,
                    "outline_flag": "has_episode_outlines",
                },
            },
        }
        mraw = _signed(manifest_body)
        (day_dir / "manifest.json").write_bytes(mraw)
        daily_sha[dt] = _sha256(mraw)
        ver_strings[dt] = f"{dt}:{json.loads(mraw)['content_sha256'][:12]}"
    return root.as_uri(), daily_sha, ver_strings


def _add_version_column_to_dataset(
    dataset_dir: Path,
    version_fn: Any,
    *,
    feature_spec_version: str = "fyp-rank-features/v10",
    skip_dates: set[str] | None = None,
) -> None:
    """Rewrite local test dataset shards and contracts to include i_cu_emb_version."""
    manifest_path = dataset_dir / "manifest.json"
    feat_path = dataset_dir / "contracts" / "features.json"
    manifest = json.loads(manifest_path.read_text())
    feat_contract = json.loads(feat_path.read_text())
    skip = skip_dates or set()
    if all(f["name"] != "i_cu_emb_version" for f in feat_contract["features"]):
        feat_contract["features"].append(
            {
                "name": "i_cu_emb_version",
                "source": "content_embedding.i_cu_emb_version",
                "part": "scalar",
                "dtype": "string",
            }
        )
    feat_contract["feature_spec_version"] = feature_spec_version
    feat_bytes = json.dumps(feat_contract, sort_keys=True).encode()
    feat_path.write_bytes(feat_bytes)
    for part in manifest["partitions"]:
        dt = part["event_time_from"][:10]
        if dt in skip:
            continue
        shard_path = Path(part["uri"].removeprefix("file://"))
        table = pq.read_table(shard_path)
        ver_values = version_fn(dt, table.num_rows)
        table = table.append_column("i_cu_emb_version", pa.array(ver_values, type=pa.string()))
        pq.write_table(table, shard_path)
        part["sha256"] = _sha256(shard_path.read_bytes())
    manifest["feature_schema_version"] = feature_spec_version
    if "projection_sha256" in manifest:
        from recommend_tf.train.comm.datasvr.daily_contracts import digest as daily_digest

        manifest["projection_sha256"] = daily_digest(feat_contract)
    if "contract_sha256" in manifest:
        manifest["contract_sha256"]["features"] = _sha256(feat_bytes)
    manifest.pop("content_sha256", None)
    manifest_path.write_bytes(_signed(manifest))


def _day_map(cd: ContentDelivery, dt: str) -> dict[int, int]:
    assert cd.daily_lookup is not None
    assert cd.dt_to_id is not None
    ids, idxs = cd.daily_lookup.tables[cd.dt_to_id[dt]]
    return {int(k): int(v) for k, v in zip(ids.tolist(), idxs.tolist(), strict=True)}


def test_daily_v1_sample_version_resolution_timeout_and_ablation(tmp_path: Path) -> None:
    """Sample-level i_cu_emb_version resolves cross-midnight dt-1, '' -> 0, NULL -> dt, and toggles cleanly."""
    from datetime import date, timedelta

    raw = make_experiment(tmp_path / "ver_exp", model="dnn", rows_per_day=6)
    dataset_dir = tmp_path / "ver_exp" / "dataset"
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    part_dates = sorted({p["event_time_from"][:10] for p in manifest["partitions"]})
    prev_dt = (date.fromisoformat(part_dates[0]) - timedelta(days=1)).isoformat()

    daily_root, daily_sha, ver_strings = _build_daily_v1_for_dates(
        tmp_path / "daily_v1_ver",
        [prev_dt, *part_dates],
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
        mutate_drama_every_day=2,
    )

    # Set row 0 -> prev_dt (cross-midnight dt-1!), row 1 -> "" (Valkey timeout), row 2 -> None (NULL), rest -> dt.
    def _versions_for_day(dt: str, n: int) -> list[str | None]:
        out: list[str | None] = [ver_strings[dt]] * n
        out[0] = ver_strings[prev_dt]
        out[1] = ""
        out[2] = None
        return out

    _add_version_column_to_dataset(dataset_dir, _versions_for_day)

    # Also set i_drama_id=2 on rows 0, 1, 2 of first partition so we can directly inspect vector indices.
    first_part = json.loads((dataset_dir / "manifest.json").read_text())["partitions"][0]
    first_shard = Path(first_part["uri"].removeprefix("file://"))
    tbl = pq.read_table(first_shard)
    ids = tbl["i_drama_id"].to_pylist()
    ids[0] = ids[1] = ids[2] = 2
    idx_col = tbl.schema.get_field_index("i_drama_id")
    tbl = tbl.set_column(idx_col, "i_drama_id", pa.array(ids, type=pa.int64()))
    pq.write_table(tbl, first_shard)
    m = json.loads((dataset_dir / "manifest.json").read_text())
    m["partitions"][0]["sha256"] = _sha256(first_shard.read_bytes())
    m.pop("content_sha256", None)
    (dataset_dir / "manifest.json").write_bytes(_signed(m))

    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9", "cu4plus9plus5"],
        flags=["content_present", "has_episode_outlines"],
    )
    dataset = PublishedDataset(cfg["dataset_config"])
    cd = ContentDelivery(
        dataset,
        cfg["content_delivery"],
        ["cu4plus9", "cu4plus9plus5"],
        tmp_path / "prep_ver_on",
        need_outlines=True,
        splits=("train", "validation", "test"),
    )
    assert prev_dt in cd.primary_meta["days"]
    assert cd.primary_meta["use_sample_version"] is True

    first_batch = next(cd.iter_batches("train", {"i_drama_id", CONTENT_VERSION_COLUMN}))
    assert cd.daily_lookup is not None
    vids = np.asarray(first_batch[CONTENT_VERSION_COLUMN], dtype=np.int16)
    cidx = cd.daily_lookup.lookup_array(vids, np.asarray(first_batch["i_drama_id"], dtype=np.int64))
    assert cd.daily_lookup.outlines is not None
    # Row 0 uses prev_dt vector, Row 1 ("") -> 0, Row 2 (None) -> part_dates[0] vector (distinct from prev_dt!).
    assert vids[0] == cd.dt_to_id[prev_dt]
    assert vids[1] == 0
    assert vids[2] == cd.dt_to_id[part_dates[0]]
    assert cidx[0] == _day_map(cd, prev_dt)[2]
    assert cidx[1] == 0
    assert not bool(cd.daily_lookup.outlines[cidx[1]])
    assert cidx[2] == _day_map(cd, part_dates[0])[2]
    assert cidx[0] != cidx[2]

    # Ablation toggle: use_sample_version=False ignores i_cu_emb_version (including "" and prev_dt)
    # and does not touch or download shards during ContentDelivery initialization.
    ablation_sha = {dt: daily_sha[dt] for dt in part_dates}
    fresh_dataset = PublishedDataset(cfg["dataset_config"])
    shard_calls = 0
    orig_shard = fresh_dataset._shard

    def _counting_shard(part: dict[str, Any]) -> Path:
        nonlocal shard_calls
        shard_calls += 1
        return orig_shard(part)

    fresh_dataset._shard = _counting_shard  # type: ignore[method-assign]
    cd_off = ContentDelivery(
        fresh_dataset,
        {"daily_root_uri": daily_root, "daily_sha256": ablation_sha, "use_sample_version": False},
        ["cu4plus9", "cu4plus9plus5"],
        tmp_path / "prep_ver_off",
        need_outlines=True,
        splits=("train", "validation", "test"),
    )
    assert shard_calls == 0
    assert prev_dt not in cd_off.primary_meta["days"]
    off_batch = next(cd_off.iter_batches("train", {"i_drama_id", CONTENT_VERSION_COLUMN}))
    assert cd_off.daily_lookup is not None
    off_cidx = cd_off.daily_lookup.lookup_array(
        np.asarray(off_batch[CONTENT_VERSION_COLUMN], dtype=np.int16),
        np.asarray(off_batch["i_drama_id"], dtype=np.int64),
    )
    assert off_cidx[0] == _day_map(cd_off, part_dates[0])[2]
    assert off_cidx[1] == _day_map(cd_off, part_dates[0])[2]

    # End-to-end training & export must never leak i_cu_emb_version or content_version_id into serving signature.
    run_dir = tmp_path / "ver_run"
    status = run_experiment(cfg, run_dir)
    assert status["status"] == "completed"
    # Verify prepared parquet contains content_version_id (int16) and ZERO derived content columns.
    prep_schema = pq.read_schema(run_dir / "prepared" / "train" / "000000.parquet")
    assert prep_schema.field(CONTENT_VERSION_COLUMN).type == pa.int16()
    for legacy_col in ("content_index", "content_present", "has_episode_outlines"):
        assert legacy_col not in prep_schema.names
    export_dir = tmp_path / "ver_export"
    export_run(
        run_dir,
        export_dir,
        outputs={"completion": "probability", "fast_swipe": "probability"},
    )
    sig = json.loads((export_dir / "signature.json").read_text())
    fcfg = json.loads((export_dir / "feature-config.json").read_text())
    assert "item__i_cu_emb_version" not in sig["inputs"]
    assert "item__content_version_id" not in sig["inputs"]
    assert "i_cu_emb_version" not in fcfg["dtypes"]
    assert CONTENT_VERSION_COLUMN not in fcfg["dtypes"]


def test_daily_v1_mixed_v9_and_v10_daily_freeze(tmp_path: Path) -> None:
    """Merged daily window with v9 (no i_cu_emb_version) + v10 (with i_cu_emb_version) resolves seamlessly."""
    from recommend_tf.train.comm.datasvr.daily_contracts import digest as daily_digest
    from recommend_tf.train.comm.datasvr.daily_dataset import freeze as freeze_daily

    raw = make_experiment(tmp_path / "mixed_src", model="dnn", rows_per_day=4)
    src_dir = tmp_path / "mixed_src" / "dataset"
    src_manifest = json.loads((src_dir / "manifest.json").read_text())
    src_features = json.loads((src_dir / "contracts" / "features.json").read_text())
    src_labels = json.loads((src_dir / "contracts" / "labels.json").read_text())
    part_dates = sorted({p["event_time_from"][:10] for p in src_manifest["partitions"]})
    day1, day2 = part_dates[0], part_dates[1]

    daily_root, daily_sha, ver_strings = _build_daily_v1_for_dates(
        tmp_path / "daily_v1_mixed",
        [day1, day2],
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
        mutate_drama_every_day=2,
    )

    ready_sources = []
    for idx, dt in enumerate((day1, day2)):
        ddir = tmp_path / f"day_{dt}"
        (ddir / "contracts").mkdir(parents=True)
        part = deepcopy(
            next(p for p in src_manifest["partitions"] if p["event_time_from"][:10] == dt)
        )
        shard_dst = ddir / "part-00000.parquet"
        tbl = pq.read_table(Path(part["uri"].removeprefix("file://")))
        ids = [2] * tbl.num_rows
        tbl = tbl.set_column(
            tbl.schema.get_field_index("i_drama_id"), "i_drama_id", pa.array(ids, type=pa.int64())
        )
        fc = deepcopy(src_features)
        if idx == 0:
            fc["feature_spec_version"] = "fyp-rank-features/v9"
        else:
            fc["feature_spec_version"] = "fyp-rank-features/v10"
            fc["features"].append(
                {
                    "name": "i_cu_emb_version",
                    "source": "content_embedding.i_cu_emb_version",
                    "part": "scalar",
                    "dtype": "string",
                }
            )
            vers = [ver_strings[day1], "", None, ver_strings[day2]][: tbl.num_rows]
            tbl = tbl.append_column("i_cu_emb_version", pa.array(vers, type=pa.string()))
        pq.write_table(tbl, shard_dst)
        part["uri"] = shard_dst.as_uri()
        part["sha256"] = _sha256(shard_dst.read_bytes())

        fbytes = json.dumps(fc, sort_keys=True).encode()
        lbytes = json.dumps(src_labels, sort_keys=True).encode()
        (ddir / "contracts" / "features.json").write_bytes(fbytes)
        (ddir / "contracts" / "labels.json").write_bytes(lbytes)
        day_manifest = {
            "manifest_version": "doku-train-dataset-manifest/v1",
            "dataset_id": "drama-fyp-rank",
            "dataset_version": f"day-{dt}",
            "environment": "prod",
            "as_of_ms": src_manifest["as_of_ms"],
            "feature_schema_version": fc["feature_spec_version"],
            "label_definition_version": src_manifest["label_definition_version"],
            "label_config_version": "drama-fyp-request-drama-5m-1h/v1",
            "projection_sha256": daily_digest(fc),
            "row_count": part["rows"],
            "partitions": [part],
            "contract_sha256": {"features": _sha256(fbytes), "labels": _sha256(lbytes)},
        }
        mbytes = _signed(day_manifest)
        (ddir / "manifest.json").write_bytes(mbytes)
        ready_sources.append(
            {
                "date": dt,
                "status": "published",
                "manifest_uri": (ddir / "manifest.json").as_uri(),
                "manifest_sha256": _sha256(mbytes),
                "contract_sha256": {"features": _sha256(fbytes), "labels": _sha256(lbytes)},
                "maturity_evidence": {"contract": "fixture"},
            }
        )

    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9"],
        flags=["content_present"],
    )
    cfg["online_config"] = {"training_date": 1, "validation_date": 1}
    ready = {
        "version": "doku-tf-dataset-ready/v1",
        "timezone": "UTC",
        "cutoff": day2,
        "sources": ready_sources,
    }
    resolved = freeze_daily(cfg, ready, tmp_path / "frozen_mixed")

    dataset = PublishedDataset(resolved["dataset_config"])
    cd = ContentDelivery(
        dataset,
        resolved["content_delivery"],
        ["cu4plus9"],
        tmp_path / "prep_mixed",
        splits=("train", "validation"),
    )
    train_batch = next(cd.iter_batches("train", {"i_drama_id", CONTENT_VERSION_COLUMN}))
    val_batch = next(cd.iter_batches("validation", {"i_drama_id", CONTENT_VERSION_COLUMN}))
    assert cd.daily_lookup is not None
    train_cidx = cd.daily_lookup.lookup_array(
        np.asarray(train_batch[CONTENT_VERSION_COLUMN], dtype=np.int16),
        np.asarray(train_batch["i_drama_id"], dtype=np.int64),
    )
    val_cidx = cd.daily_lookup.lookup_array(
        np.asarray(val_batch[CONTENT_VERSION_COLUMN], dtype=np.int16),
        np.asarray(val_batch["i_drama_id"], dtype=np.int64),
    )
    # Day 1 (v9, no column) uses day1 lookup; Day 2 (v10) resolves day1, "", None->day2, day2.
    assert all(x == _day_map(cd, day1)[2] for x in train_cidx.tolist())
    assert val_cidx.tolist() == [
        _day_map(cd, day1)[2],
        0,
        _day_map(cd, day2)[2],
        _day_map(cd, day2)[2],
    ]
    assert (val_cidx > 0).astype(np.float32).tolist() == [1.0, 0.0, 1.0, 1.0]


def test_daily_v1_sample_version_fail_closed(tmp_path: Path) -> None:
    """Malformed i_cu_emb_version or sha12 mismatch must fail closed."""
    raw = make_experiment(tmp_path / "bad_fmt", model="dnn", rows_per_day=4)
    ds_dir = tmp_path / "bad_fmt" / "dataset"
    manifest = json.loads((ds_dir / "manifest.json").read_text())
    part_dates = sorted({p["event_time_from"][:10] for p in manifest["partitions"]})
    daily_root, daily_sha, _ = _build_daily_v1_for_dates(
        tmp_path / "daily_v1_bad",
        part_dates,
        drama_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        dim=8,
    )

    # 1. Malformed format
    _add_version_column_to_dataset(ds_dir, lambda _dt, n: ["not-a-version"] * n)
    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="Invalid i_cu_emb_version format"):
        ContentDelivery(
            PublishedDataset(cfg["dataset_config"]),
            cfg["content_delivery"],
            ["cu4plus9"],
            tmp_path / "prep_bad_fmt",
            splits=("train", "validation"),
        )

    # 2. Valid format but wrong 12-hex content_sha256 prefix
    raw2 = make_experiment(tmp_path / "bad_sha12", model="dnn", rows_per_day=4)
    ds_dir2 = tmp_path / "bad_sha12" / "dataset"
    _add_version_column_to_dataset(ds_dir2, lambda dt, n: [f"{dt}:{'0' * 12}"] * n)
    cfg2 = _migrated_config(
        raw2,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9"],
    )
    with pytest.raises(ValueError, match="version mismatch"):
        ContentDelivery(
            PublishedDataset(cfg2["dataset_config"]),
            cfg2["content_delivery"],
            ["cu4plus9"],
            tmp_path / "prep_bad_sha12",
            splits=("train", "validation"),
        )


def _base_seq_model_cfg() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    dtypes = {
        "i_drama_id": "int64",
        "u_skipped__drama_id": "int64",
        "u_drama_interests__id": "int64",
        "u_drama_interests__weight": "float32",
        "i_episode_dur_s": "float32",
        "completion": "int64",
        CONTENT_VERSION_COLUMN: "int16",
    }
    histories = {
        "skipped": {"max_hist_size": 3, "truncate": "tail", "duplicates": "preserve"},
        "interests_content": {
            "max_hist_size": 2,
            "truncate": "top_weight",
            "duplicates": "sum_weights",
            "tie_break": "raw_id_ascending",
        },
    }
    model_cfg: dict[str, Any] = {
        "feature_transformations": [
            {"expr": "i_drama_id_content = i_drama_id", "apply_to": ["item"]},
            {"expr": "u_skipped_content = u_skipped__drama_id", "apply_to": ["skipped"]},
            {"expr": "u_skipped_cu49 = u_skipped__drama_id", "apply_to": ["skipped"]},
        ],
        "input_features": {
            "item_id": {"from": "item", "input_type": "embed", "features": ["i_drama_id"]},
            "content_emb": {
                "from": "item",
                "input_type": "pretrained_vector",
                "features": ["i_drama_id_content"],
            },
            "content_flags": {
                "from": "item",
                "input_type": "scalar",
                "features": ["content_present", "has_episode_outlines"],
            },
            "skipped": {
                "from": "skipped",
                "input_type": "embed",
                "features": ["u_skipped__drama_id"],
                "history_pooling": "attention",
                "hist_attn_query": "item_id",
            },
            "skipped_content": {
                "from": "skipped",
                "input_type": "pretrained_vector",
                "features": ["u_skipped_content"],
                "history_pooling": "attention",
                "hist_attn_query": "content_emb",
            },
            "skipped_cu49": {
                "from": "skipped",
                "input_type": "pretrained_vector",
                "features": ["u_skipped_cu49"],
                "history_pooling": "mean",
            },
            "interests_content": {
                "from": "interests_content",
                "input_type": "pretrained_vector",
                "features": ["u_drama_interests__id"],
                "weight_feature": "u_drama_interests__weight",
                "history_pooling": "weighted_mean",
            },
        },
        "embed_name": {"i_drama_id": "drama", "u_skipped__drama_id": "drama"},
        "pretrained_embed_name": {
            "i_drama_id_content": "cu4plus9plus5",
            "u_skipped_content": ["cu4plus9", "cu4plus9plus5"],
            "u_skipped_cu49": "cu4plus9",
            "u_drama_interests__id": "cu4plus9plus5",
        },
        "embed_dim": {"*": 4},
        "dnn_inputs": [
            "item_id",
            "content_emb",
            "content_flags",
            "skipped",
            "skipped_content",
            "skipped_cu49",
            "interests_content",
        ],
        "output_layer": {"dims": [8], "acts": ["relu"], "norms": [""]},
        "tasks": {
            "completion": {
                "dims": [4],
                "acts": ["relu"],
                "norms": [""],
                "label": "completion",
                "num_outputs": 1,
                "loss_type": "logloss",
                "predict_fn": "sigmoid",
            }
        },
    }
    return model_cfg, dtypes, histories


def test_pretrained_embed_name_schema_rename_and_fail_closed() -> None:
    from recommend_tf.train.comm.content_delivery_contract import (
        history_content_sources,
        required_dictionaries,
        target_content_source_field,
        validate_content_delivery_model_compat,
    )

    model_cfg, dtypes, histories = _base_seq_model_cfg()
    params = parameters(model_cfg, dtypes=dtypes, histories=histories)
    assert required_dictionaries(params) == ["cu4plus9plus5", "cu4plus9"]
    assert target_content_source_field(params) == "i_drama_id"
    assert history_content_sources(params) == {
        "skipped": ["u_skipped__drama_id"],
        "interests_content": ["u_drama_interests__id"],
    }
    assert params.input_features["content_emb"]["pretrained_dictionaries"] == ["cu4plus9plus5"]
    assert params.input_features["skipped_content"]["pretrained_source_field"] == (
        "u_skipped__drama_id"
    )
    assert params.input_features["skipped_content"]["pretrained_dictionaries"] == [
        "cu4plus9",
        "cu4plus9plus5",
    ]

    # 1. History pretrained_vector on legacy v2/v3 content_delivery must fail closed.
    with pytest.raises(ValueError, match="require daily content_delivery"):
        validate_content_delivery_model_compat(
            {"uri": "s3://b/delivery.json", "sha256": "a" * 64}, params
        )

    # 2. daily_v1 item_filter referencing deferred content columns must fail closed.
    for col in ("content_index", "content_present", "has_episode_outlines"):
        with pytest.raises(ValueError, match="does not support"):
            validate_content_delivery_model_compat(
                {"daily_root_uri": "s3://b/daily"},
                params,
                item_filter=f"{col} > 0",
            )

    # 3. Non-rename arithmetic transformation on pretrained_vector alias fails closed.
    bad_arith = deepcopy(model_cfg)
    bad_arith["feature_transformations"][1]["expr"] = "u_skipped_content = u_skipped__drama_id + 1"
    with pytest.raises(ValueError, match="single-step rename"):
        parameters(bad_arith, dtypes=dtypes, histories=histories)

    # 4. Chained rename alias fails closed.
    bad_chain = deepcopy(model_cfg)
    bad_chain["feature_transformations"].append(
        {"expr": "u_skipped_chain = u_skipped_content", "apply_to": ["skipped"]}
    )
    bad_chain["input_features"]["skipped_content"]["features"] = ["u_skipped_chain"]
    bad_chain["pretrained_embed_name"]["u_skipped_chain"] = bad_chain["pretrained_embed_name"].pop(
        "u_skipped_content"
    )
    with pytest.raises(ValueError, match="cannot be chained"):
        parameters(bad_chain, dtypes=dtypes, histories=histories)

    # 5. Rename alias overwriting existing input column fails closed.
    bad_overwrite = deepcopy(model_cfg)
    bad_overwrite["feature_transformations"].append(
        {"expr": "i_episode_dur_s = i_drama_id", "apply_to": ["item"]}
    )
    bad_overwrite["input_features"]["content_emb"]["features"] = ["i_episode_dur_s"]
    bad_overwrite["pretrained_embed_name"]["i_episode_dur_s"] = bad_overwrite[
        "pretrained_embed_name"
    ].pop("i_drama_id_content")
    with pytest.raises(ValueError, match="cannot overwrite input column"):
        parameters(bad_overwrite, dtypes=dtypes, histories=histories)

    # 6. Non-integer source column fails closed.
    bad_dtype = deepcopy(model_cfg)
    bad_dtype["feature_transformations"][0]["expr"] = "i_drama_id_content = i_episode_dur_s"
    with pytest.raises(ValueError, match="must have integer dtype"):
        parameters(bad_dtype, dtypes=dtypes, histories=histories)

    # 7. History pretrained_vector without pretrained_embed_name entry fails closed.
    bad_unmapped = deepcopy(model_cfg)
    bad_unmapped["pretrained_embed_name"].pop("u_drama_interests__id")
    with pytest.raises(ValueError, match="must be declared in pretrained_embed_name"):
        parameters(bad_unmapped, dtypes=dtypes, histories=histories)

    # 8. Unused pretrained_embed_name entry fails closed.
    bad_unused = deepcopy(model_cfg)
    bad_unused["pretrained_embed_name"]["typo_field"] = "cu4plus9"
    with pytest.raises(ValueError, match="Unused pretrained_embed_name"):
        parameters(bad_unused, dtypes=dtypes, histories=histories)

    # 9. Conflicting histories policies on shared history domain fails closed.
    bad_hist = deepcopy(histories)
    bad_hist["skipped_content"] = {
        "max_hist_size": 10,
        "truncate": "tail",
        "duplicates": "preserve",
    }
    with pytest.raises(ValueError, match="Conflicting histories policies"):
        parameters(model_cfg, dtypes=dtypes, histories=bad_hist)

    # 10. Mismatched source ID field within shared history domain fails closed.
    bad_shared_src = deepcopy(model_cfg)
    bad_shared_src["feature_transformations"][1]["expr"] = (
        "u_skipped_content = u_drama_interests__id"
    )
    with pytest.raises(ValueError, match="matching source ID field"):
        parameters(bad_shared_src, dtypes=dtypes, histories=histories)

    # 11. Mixing legacy dictionary name and pretrained_embed_name in one Target group fails closed.
    bad_mix = deepcopy(model_cfg)
    bad_mix["input_features"]["content_emb"]["features"] = ["i_drama_id_content", "cu4plus9"]
    with pytest.raises(ValueError, match="Cannot mix legacy"):
        parameters(bad_mix, dtypes=dtypes, histories=histories)


def test_plan2_prepare_zero_sequence_columns_and_input_pipeline_modes(tmp_path: Path) -> None:
    """Plan II writes only content_version_id:int16 to prepared parquet and resolves Target+History identically across all InputPipeline modes."""
    from datetime import date, timedelta

    raw = make_experiment(tmp_path / "seq_exp", model="dnn", rows_per_day=6)
    dataset_dir = tmp_path / "seq_exp" / "dataset"
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    part_dates = sorted({p["event_time_from"][:10] for p in manifest["partitions"]})
    prev_dt = (date.fromisoformat(part_dates[0]) - timedelta(days=1)).isoformat()

    daily_root, daily_sha, ver_strings = _build_daily_v1_for_dates(
        tmp_path / "daily_v1_seq",
        [prev_dt, *part_dates],
        drama_ids=[0, 1, 2, 3, 4, 5, 6],
        dim=8,
        mutate_drama_every_day=2,
    )

    def _versions_for_day(dt: str, n: int) -> list[str | None]:
        out: list[str | None] = [ver_strings[dt]] * n
        out[0] = ver_strings[prev_dt]
        out[1] = ""
        out[2] = None
        return out

    _add_version_column_to_dataset(dataset_dir, _versions_for_day)

    # Customize train partition 0 rows to test exact sequence truncation, missing drama (7), empty [],
    # cross-midnight prev_dt (row 0), "" 3B zeroing (row 1), and NULL -> dt fallback (row 2).
    m = json.loads((dataset_dir / "manifest.json").read_text())
    p0 = m["partitions"][0]
    p0_path = Path(p0["uri"].removeprefix("file://"))
    tbl = pq.read_table(p0_path)
    n_rows = tbl.num_rows
    target_ids = [2, 2, 2, 7, 3, 4][:n_rows]
    # u_skipped__drama_id has >3 entries so tail truncation (max_hist_size=3) is exercised!
    skipped_seqs = [
        [1, 2, 7, 3],  # tail(3) -> [2, 7, 3] under prev_dt
        [2, 3, 4, 5],  # tail(3) -> [3, 4, 5] under ver="" -> all 0 (3B!)
        [99, 2, 4, 7],  # tail(3) -> [2, 4, 7] under NULL -> part_dates[0]
        [],  # empty history
        [1, 2],  # shorter than cap
        [6, 0, 5],  # zero ID in history -> maps to 0
    ][:n_rows]
    interest_ids = [
        [3, 2, 3, 1],  # sum_weights -> 3:(1+2=3), 2:2.5, 1:0.5 -> top_weight(2) -> [3, 2]
        [2, 4],  # ver="" -> all 0 (3B!)
        [7, 2, 5],  # top_weight(2) -> [5, 2]
        [],
        [2, 6, 4],
        [1],
    ][:n_rows]
    interest_weights = [
        [1.0, 2.5, 2.0, 0.5],
        [1.0, 2.0],
        [0.1, 2.0, 3.0],
        [],
        [1.0, 3.0, 2.0],
        [1.0],
    ][:n_rows]
    tbl = tbl.set_column(
        tbl.schema.get_field_index("i_drama_id"),
        "i_drama_id",
        pa.array(target_ids, type=pa.int64()),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index("u_skipped__drama_id"),
        "u_skipped__drama_id",
        pa.array(skipped_seqs, type=pa.list_(pa.int64())),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index("u_drama_interests__id"),
        "u_drama_interests__id",
        pa.array(interest_ids, type=pa.list_(pa.int64())),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index("u_drama_interests__weight"),
        "u_drama_interests__weight",
        pa.array(interest_weights, type=pa.list_(pa.float32())),
    )
    pq.write_table(tbl, p0_path)
    p0["sha256"] = _sha256(p0_path.read_bytes())
    m.pop("content_sha256", None)
    (dataset_dir / "manifest.json").write_bytes(_signed(m))

    model_cfg, dtypes, histories = _base_seq_model_cfg()
    params = parameters(model_cfg, dtypes=dtypes, histories=histories)
    migrated = _migrated_config(raw)
    dataset = PublishedDataset(migrated["dataset_config"])
    prep_root = tmp_path / "prepared_seq"
    cd = ContentDelivery(
        dataset,
        {"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        ["cu4plus9", "cu4plus9plus5"],
        prep_root,
        need_outlines=True,
        splits=("train",),
    )
    columns = set(dtypes)
    identity = prepared_digest({"test": "plan2_seq", "content": cd.identity_payload()})
    prepare(
        cd.iter_batches("train", columns),
        prep_root / "train",
        migrated["dataset_config"]["feature_default_values"],
        params,
        histories,
        "True",
        identity,
        1024 * 1024 * 64,
        dtypes=dtypes,
    )

    # 1. Verify prepared.parquet has ONLY content_version_id:int16 and ZERO derived content columns.
    schema = pq.read_schema(prep_root / "train" / "000000.parquet")
    assert schema.field(CONTENT_VERSION_COLUMN).type == pa.int16()
    for forbidden in (
        "content_index",
        "content_present",
        "has_episode_outlines",
        "u_skipped__drama_id__content_index",
        "u_drama_interests__id__content_index",
        "i_cu_emb_version",
    ):
        assert forbidden not in schema.names

    # 2. Verify lookup_index.npz reload & tamper detection.
    lookup = load_daily_content_lookup(prep_root / "content_vectors")
    assert isinstance(lookup, DailyContentLookup)
    assert lookup.outlines is not None

    # 3. Verify InputPipeline produces identical Target + History indices across rows, columns, and cached modes.
    cols = input_columns(params, dtypes)
    all_rows = list(prepared_rows(prep_root / "train", identity, columns=cols))
    # First 6 rows come from partition 0, rest from later days -> test both single-day and cross-day batch.
    batch_rows = all_rows[:10]
    mode_outputs = []
    for mode_cfg in (
        {"input_pipeline": {"batch_encoding": "rows"}},
        {"input_pipeline": {"batch_encoding": "columns", "encoded_cache_bytes": 0}},
        {"input_pipeline": {"batch_encoding": "columns", "encoded_cache_bytes": 16 * 1024 * 1024}},
    ):
        pipe = InputPipeline(mode_cfg, params, dtypes, content_lookup=lookup)
        enc1 = pipe.encode(batch_rows)
        enc2 = pipe.encode(batch_rows)
        if mode_cfg["input_pipeline"].get("encoded_cache_bytes"):
            assert pipe.hits >= 1
        mode_outputs.append((enc1, enc2))

    ref = mode_outputs[0][0]
    assert CONTENT_VERSION_COLUMN not in ref["item"]
    for enc1, enc2 in mode_outputs:
        for enc in (enc1, enc2):
            assert set(enc) == set(ref)
            for domain in ref:
                assert set(enc[domain]) == set(ref[domain])
                for field, arr in ref[domain].items():
                    np.testing.assert_array_equal(enc[domain][field], arr)

    # 4. Verify exact row-by-row lookup values for partition 0 rows (0..5):
    prev_map = _day_map(cd, prev_dt)
    day0_map = _day_map(cd, part_dates[0])
    assert prev_map[2] != day0_map[2]

    # Target checks:
    np.testing.assert_array_equal(
        ref["item"]["content_index"][:6],
        np.array([prev_map[2], 0, day0_map[2], 0, day0_map[3], day0_map[4]], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        ref["item"]["content_present"][:6],
        np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32),
    )
    assert ref["item"]["has_episode_outlines"][1] == 0.0
    assert ref["item"]["has_episode_outlines"][3] == 0.0

    # Shared-domain skipped history checks (tail(3) aligned with embed group):
    assert ref["skipped"]["length"][:6].tolist() == [3, 3, 3, 0, 2, 3]
    np.testing.assert_array_equal(
        ref["skipped"]["u_skipped__drama_id__content_index"][:6],
        np.array(
            [
                [prev_map[2], 0, prev_map[3]],  # row 0: prev_dt; drama 7 missing -> 0
                [0, 0, 0],  # row 1: ver == "" -> all 0 (3B!)
                [day0_map[2], day0_map[4], 0],  # row 2: NULL -> day0; drama 7 missing -> 0
                [0, 0, 0],  # row 3: empty []
                [day0_map[1], day0_map[2], 0],  # row 4: padded position -> 0
                [day0_map[6], 0, day0_map[5]],  # row 5: ID 0 -> 0
            ],
            dtype=np.int32,
        ),
    )

    # Pure content history checks (top_weight(2) + sum_weights, no embed group):
    assert ref["interests_content"]["length"][:6].tolist() == [2, 2, 2, 0, 2, 1]
    np.testing.assert_array_equal(
        ref["interests_content"]["u_drama_interests__id__content_index"][:6],
        np.array(
            [
                [prev_map[3], prev_map[2]],  # row 0: prev_dt; merged 3 (3.0) > 2 (2.5)
                [0, 0],  # row 1: ver == "" -> all 0 (3B!)
                [day0_map[5], day0_map[2]],  # row 2: NULL -> day0; 5 (3.0) > 2 (2.0)
                [0, 0],  # row 3: empty []
                [day0_map[6], day0_map[4]],  # row 4: 6 (3.0) > 4 (2.0)
                [day0_map[1], 0],  # row 5: 1 padded -> 0
            ],
            dtype=np.int32,
        ),
    )

    # 5. Tampered lookup_index.npz must fail closed.
    lookup_file = prep_root / "content_vectors" / "lookup_index.npz"
    lookup_file.write_bytes(lookup_file.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_daily_content_lookup(prep_root / "content_vectors")


def test_target_pretrained_embed_name_rename_end_to_end_train_and_export(tmp_path: Path) -> None:
    """New pretrained_embed_name + rename Target syntax trains, evaluates, and exports end-to-end."""
    raw = make_experiment(tmp_path / "rename_e2e", model="dnn", rows_per_day=12)
    dataset_manifest = json.loads((tmp_path / "rename_e2e/dataset/manifest.json").read_text())
    daily_root, daily_sha = _build_daily_v1(
        tmp_path / "daily_v1_rename",
        dataset_manifest,
        drama_ids=[0, 1, 2, 3, 4, 5, 6],
        dim=8,
        mutate_last_day_drama=2,
    )
    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9plus5"],
        flags=["content_present", "has_episode_outlines"],
    )
    cfg["max_epochs"] = 1
    cfg["input_pipeline"] = {"batch_encoding": "columns", "encoded_cache_bytes": 4 * 1024 * 1024}
    cfg["model"]["feature_transformations"].append(
        {"expr": "i_drama_id_content = i_drama_id", "apply_to": ["item"]}
    )
    cfg["model"]["input_features"]["content_emb"]["features"] = ["i_drama_id_content"]
    cfg["model"]["pretrained_embed_name"] = {"i_drama_id_content": "cu4plus9plus5"}

    run_dir = tmp_path / "rename_run"
    status = run_experiment(cfg, run_dir)
    assert status["status"] == "completed"
    assert status["test"] == "completed"

    export_dir = tmp_path / "rename_export"
    export_run(
        run_dir,
        export_dir,
        outputs={"completion": "probability", "fast_swipe": "probability"},
    )
    sig = json.loads((export_dir / "signature.json").read_text())
    fcfg = json.loads((export_dir / "feature-config.json").read_text())
    assert "item__content_version_id" not in sig["inputs"]
    assert "item__content_index" not in sig["inputs"]
    assert sig["inputs"]["item__cu4plus9plus5"]["shape"] == [None, 8]
    assert fcfg["pretrained_vectors"] == {"cu4plus9plus5": 8}
    assert CONTENT_VERSION_COLUMN not in fcfg["dtypes"]


def test_p1_p2_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for P1 shared-policy check and P2-2/3/4/5 review fixes."""
    from recommend_tf.train.comm import content_delivery_contract as cdc
    from recommend_tf.train.comm.datasvr import content_delivery as cd_mod
    from recommend_tf.train.models.rerank.model_params import parameters as model_parameters

    # P1: Shared history domain must fail closed when only one group declares a policy
    # or when group-level and domain-level policies disagree.
    base_model, base_dtypes, _ = _base_seq_model_cfg()
    tail_policy = {"max_hist_size": 3, "duplicates": "preserve", "truncate": "tail"}
    tail_policy_5 = {"max_hist_size": 5, "duplicates": "preserve", "truncate": "tail"}
    with pytest.raises(ValueError, match="Conflicting histories policies"):
        model_parameters(
            base_model,
            dtypes=base_dtypes,
            histories={
                "skipped_content": tail_policy,
                "interests_content": tail_policy,
            },
        )
    with pytest.raises(ValueError, match="Conflicting histories policies"):
        model_parameters(
            base_model,
            dtypes=base_dtypes,
            histories={
                "skipped": tail_policy,
                "skipped_content": tail_policy_5,
                "interests_content": tail_policy,
            },
        )
    # Matching domain-level policy passes cleanly.
    ok_params = model_parameters(
        base_model,
        dtypes=base_dtypes,
        histories={"skipped": tail_policy, "interests_content": tail_policy},
    )
    assert "skipped_content" in ok_params.input_features

    # P2-3: inject_content_dtypes fails closed if content_version_id collides with another dtype.
    with pytest.raises(ValueError, match="conflicts with daily content delivery"):
        cdc.inject_content_dtypes(
            {"i_drama_id": "int64", CONTENT_VERSION_COLUMN: "int64"},
            {"input_features": {}},
            has_pretrained_vectors=True,
            is_daily=True,
        )
    # Idempotent when dtype matches int16.
    assert (
        cdc.inject_content_dtypes(
            {"i_drama_id": "int64", CONTENT_VERSION_COLUMN: "int16"},
            {"input_features": {}},
            has_pretrained_vectors=True,
            is_daily=True,
        )[CONTENT_VERSION_COLUMN]
        == "int16"
    )

    # P2-4 & P2-5: ContentDelivery does not re-read lookup_index.npz from disk or retain
    # day_lookup/version_lookup; requesting only {content_version_id} without i_cu_emb_version
    # preserves exact shard row count.
    raw = make_experiment(tmp_path / "p2_exp", model="dnn", rows_per_day=4)
    dataset_manifest = json.loads((tmp_path / "p2_exp/dataset/manifest.json").read_text())
    daily_root, daily_sha = _build_daily_v1(
        tmp_path / "p2_daily",
        dataset_manifest,
        drama_ids=[0, 1, 2, 3, 4],
        dim=8,
    )
    cfg = _migrated_config(
        raw,
        content_delivery={"daily_root_uri": daily_root, "daily_sha256": daily_sha},
        vector_dicts=["cu4plus9plus5"],
        flags=["content_present"],
    )
    dataset = PublishedDataset(cfg["dataset_config"])
    reloads = 0
    orig_loader = cd_mod.load_daily_content_lookup

    def counting_loader(path: Path) -> DailyContentLookup:
        nonlocal reloads
        reloads += 1
        return orig_loader(path)

    monkeypatch.setattr(cd_mod, "load_daily_content_lookup", counting_loader)
    cd = ContentDelivery(
        dataset,
        cfg["content_delivery"],
        ["cu4plus9plus5"],
        tmp_path / "p2_prep",
        need_outlines=False,
        splits=("train", "validation", "test"),
    )
    assert reloads == 0
    assert not hasattr(cd, "day_lookup")
    assert not hasattr(cd, "version_lookup")
    assert cd.daily_lookup is not None
    expected_rows = sum(p["rows"] for p in dataset.partitions("train"))
    only_vid = list(cd.iter_batches("train", {CONTENT_VERSION_COLUMN}))
    assert sum(len(b[CONTENT_VERSION_COLUMN]) for b in only_vid) == expected_rows
    assert all(set(b) == {CONTENT_VERSION_COLUMN} for b in only_vid)

    # P2-2: InputPipeline precomputes content lookup plan once in __init__ rather than per batch.
    dtypes_with_vid = {**cfg["dtypes"], CONTENT_VERSION_COLUMN: "int16"}
    params = model_parameters(
        cfg["model"],
        dtypes=dtypes_with_vid,
        histories=cfg.get("histories", {}),
    )
    pipeline = InputPipeline(cfg, params, dtypes_with_vid, content_lookup=cd.daily_lookup)
    calls = 0
    orig_plan = cd_mod.content_lookup_plan

    def counting_plan(p: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_plan(p)

    monkeypatch.setattr(cdc, "content_lookup_plan", counting_plan)
    monkeypatch.setattr(cd_mod, "content_lookup_plan", counting_plan)
    from recommend_tf.train.comm.datasvr.prepared import organize

    raw_batch = next(cd.iter_batches("train", set(cfg["dtypes"]) | {CONTENT_VERSION_COLUMN}))
    n_rows = min(2, len(raw_batch[CONTENT_VERSION_COLUMN]))
    defaults = cfg["dataset_config"]["feature_default_values"]
    sample = [
        organize(
            {k: v[i] for k, v in raw_batch.items()},
            defaults,
            params.input_features,
            cfg.get("histories", {}),
        )
        for i in range(n_rows)
    ]
    pipeline.encode(sample)
    pipeline.encode(sample)
    assert calls == 0
