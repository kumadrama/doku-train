"""Spec 046 M1 tests: recall_metrics checkpoint selection, selected metrics & monitoring."""

import copy
import json

import pytest

from recommend_tf.train.comm.epoch_metrics import read_selected_metrics, write_selected_metrics
from recommend_tf.train.comm.selection import (
    build_selection_record,
    evaluate_selection,
    is_better,
    validate_selection,
)
from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.tests.cangen_fixture import prepare_fixture
from recommend_tf.train.tests.test_cangen_recall import recall_runtime_config


def _recall_selection_config():
    cfg = recall_runtime_config()
    cfg["model"]["recall_eval"]["ks"] = [1, 2, 50]
    cfg["selection"] = {
        "mode": "max",
        "aggregation": "weighted_mean",
        "recall_metrics": {
            "metric": "ndcg@50",
            "tasks": {
                "completion": 1.0,
                "immersive_click": 1.0,
            },
        },
    }
    return cfg


def test_validate_selection_rejects_ambiguous_or_invalid_recall_metrics():
    cfg = _recall_selection_config()
    spec = validate_selection(cfg)
    assert spec == {
        "kind": "recall_metrics",
        "mode": "max",
        "aggregation": "weighted_mean",
        "metric": "ndcg@50",
        "tasks": {"completion": 1.0, "immersive_click": 1.0},
    }

    # Mutually exclusive with task_losses.
    both = copy.deepcopy(cfg)
    both["selection"]["task_losses"] = {"completion": 1.0}
    with pytest.raises(ValueError, match="exactly one"):
        validate_selection(both)

    # Requires recall_eval.enabled=true.
    disabled = copy.deepcopy(cfg)
    disabled["model"]["recall_eval"]["enabled"] = False
    with pytest.raises(ValueError, match="recall_eval.enabled"):
        validate_selection(disabled)

    # Rejects metric not configured in ks.
    bad_metric = copy.deepcopy(cfg)
    bad_metric["selection"]["recall_metrics"]["metric"] = "ndcg@100"
    with pytest.raises(ValueError, match="not produced"):
        validate_selection(bad_metric)

    # Rejects task not in recall_eval.tasks.
    bad_task = copy.deepcopy(cfg)
    bad_task["selection"]["recall_metrics"]["tasks"]["watch_seconds"] = 1.0
    with pytest.raises(ValueError, match="unknown task"):
        validate_selection(bad_task)


def test_evaluate_selection_picks_higher_ndcg_even_when_val_loss_worse():
    spec = {
        "kind": "recall_metrics",
        "mode": "max",
        "aggregation": "weighted_mean",
        "metric": "ndcg@50",
        "tasks": {"t1": 1.0, "t2": 1.0},
    }
    ep1 = {
        "validation_loss": {"t1": 1.0, "t2": 1.0},
        "validation_recall_metrics": {
            "t1": {"ndcg@50": {"value": 0.30, "reason": None, "rows": 100}},
            "t2": {"ndcg@50": {"value": 0.40, "reason": None, "rows": 100}},
        },
    }
    ep2 = {
        "validation_loss": {"t1": 1.5, "t2": 1.5},
        "validation_recall_metrics": {
            "t1": {"ndcg@50": {"value": 0.36, "reason": None, "rows": 100}},
            "t2": {"ndcg@50": {"value": 0.44, "reason": None, "rows": 100}},
        },
    }
    ep3_missing = {
        "validation_loss": {"t1": 0.5, "t2": 0.5},
        "validation_recall_metrics": {
            "t1": {"ndcg@50": {"value": None, "reason": "no_positive_queries", "rows": 0}},
            "t2": {"ndcg@50": {"value": 0.90, "reason": None, "rows": 100}},
        },
    }

    s1, r1 = evaluate_selection(spec, ep1)
    assert r1 is None and pytest.approx(s1) == 0.35
    best = build_selection_record(spec, 1, s1, "/tmp/epoch-0001")

    s2, r2 = evaluate_selection(spec, ep2)
    assert r2 is None and pytest.approx(s2) == 0.40
    assert is_better(spec, s2, best)
    best = build_selection_record(spec, 2, s2, "/tmp/epoch-0002")
    assert best["epoch"] == 2
    assert best["metric"] == "ndcg@50"

    s3, r3 = evaluate_selection(spec, ep3_missing)
    assert s3 is None and r3 == "missing_recall_metric"


def test_training_pipeline_selects_by_recall_metric_and_persists_recall_metrics(tmp_path):
    prepared_root = tmp_path / "prepared"
    cfg = prepare_fixture(prepared_root, _recall_selection_config())

    run_root = tmp_path / "run"
    run(cfg, prepared_root, run_root / "training")

    selection = json.loads((run_root / "training/selection.json").read_text())
    assert selection["epoch"] in {1, 2}
    assert selection["metric"] == "ndcg@50"
    assert selection["mode"] == "max"
    assert selection["aggregation"] == "weighted_mean"
    assert selection["tasks"] == {"completion": 1.0, "immersive_click": 1.0}

    ep_record = json.loads(
        (run_root / f"training/epoch-metrics/{selection['epoch']:04d}.json").read_text()
    )
    expected = (
        ep_record["validation_recall_metrics"]["completion"]["ndcg@50"]["value"]
        + ep_record["validation_recall_metrics"]["immersive_click"]["ndcg@50"]["value"]
    ) / 2.0
    assert pytest.approx(selection["score"], abs=1e-9) == expected

    summary = write_selected_metrics(run_root, cfg)
    assert summary["status"] == "selected"
    assert "recall_metrics" in summary
    assert set(summary["recall_metrics"]) == {"completion", "immersive_click"}
    assert (
        summary["recall_metrics"]["completion"]["ndcg@50"]["value"]
        == ep_record["validation_recall_metrics"]["completion"]["ndcg@50"]["value"]
    )
    assert read_selected_metrics(run_root, cfg) == summary


def test_training_pipeline_resume_retains_best_selection_when_no_improvement(tmp_path):
    prepared_root = tmp_path / "prepared"
    cfg = prepare_fixture(prepared_root, _recall_selection_config())

    first_out = tmp_path / "run1/training"
    run(cfg, prepared_root, first_out)
    ep1_ckpt = first_out / "epoch-0001"
    ckpt_rec = json.loads((ep1_ckpt / "checkpoint.json").read_text())
    # Artificially raise stored best score above 1.0 so resumed epoch 2 cannot beat it.
    ckpt_rec["best"]["score"] = 99.0
    (ep1_ckpt / "checkpoint.json").write_text(json.dumps(ckpt_rec))

    resumed_out = tmp_path / "run2/training"
    run(cfg, prepared_root, resumed_out, resume=ep1_ckpt)

    resumed_sel = json.loads((resumed_out / "selection.json").read_text())
    assert resumed_sel["score"] == pytest.approx(99.0)
    assert resumed_sel["epoch"] == 1

    # Mismatched recall selection metadata on resume fails closed (even when identity matches).
    ckpt_bad = json.loads((ep1_ckpt / "checkpoint.json").read_text())
    ckpt_bad["best"]["metric"] = "hitrate@50"
    (ep1_ckpt / "checkpoint.json").write_text(json.dumps(ckpt_bad))
    with pytest.raises(ValueError, match="Checkpoint recall selection metadata mismatch"):
        run(cfg, prepared_root, tmp_path / "run3/training", resume=ep1_ckpt)


def test_training_pipeline_writes_unavailable_when_all_recall_metrics_missing(tmp_path):
    prepared_root = tmp_path / "prepared"
    cfg = _recall_selection_config()
    cfg["max_epochs"] = 1
    # Filter that matches zero validation rows -> value=None on all epochs.
    cfg["model"]["recall_eval"]["tasks"]["completion"]["filter"] = "completion > 999"
    cfg = prepare_fixture(prepared_root, cfg)

    out = tmp_path / "run_unavail/training"
    run(cfg, prepared_root, out)
    selection = json.loads((out / "selection.json").read_text())
    assert selection == {"status": "unavailable", "reason": "missing_recall_metric"}


def test_report_metrics_observation_supports_cangen_mixed_auc_and_mse_heads(tmp_path):
    from recommend_tf.platforms.monitoring.report_metrics import observation
    from recommend_tf.train.tests.test_cangen_export import _sealed_cangen_run

    run_root, cfg = _sealed_cangen_run(tmp_path)
    status = json.loads((run_root / "daily-status.json").read_text())
    status["training_completed_at_ms"] = 1798000001000
    (run_root / "daily-status.json").write_text(json.dumps(status, sort_keys=True))
    from recommend_tf.train.comm.artifact_integrity import seal_run

    (run_root / "COMMITTED.json").unlink()
    seal_run(run_root, "daily-status.json")

    binding = {
        "environment": "prod",
        "region": "us-east-2",
        "model_name": cfg["model_name"],
        "outputs": {
            "completion": "recall_top_k",
            "immersive_click": "recall_top_k",
            "watch_seconds": "recall_top_k",
        },
        "deployment": {"endpoint_name": "doku-prod-tf-cangen"},
        "monitoring": {"model_name": cfg["model_name"]},
    }
    event = observation(run_root, binding, run_uri="s3://lake/ml/runs/cangen-1")
    assert event["model_type"] == "cangen"
    assert "recall_metrics" in event
    by_task = {t["task"]: t for t in event["tasks"]}
    assert by_task["completion"]["metric_kind"] == "auc"
    assert by_task["immersive_click"]["metric_kind"] == "auc"
    assert by_task["watch_seconds"]["metric_kind"] == "mse"
