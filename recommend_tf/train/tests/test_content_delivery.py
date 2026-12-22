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
    load_materialized_dictionaries,
    validate_content_delivery_config,
)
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
