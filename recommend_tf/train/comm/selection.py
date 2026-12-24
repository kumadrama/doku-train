"""Checkpoint selection validation and scoring for task losses and recall metrics."""

import math
from pathlib import Path


def _valid_recall_metric_names(recall_cfg):
    names = {"mrr"}
    for k in recall_cfg.get("ks", ()):
        names.add(f"hitrate@{k}")
        names.add(f"ndcg@{k}")
    for k in recall_cfg.get("in_pool_top_k", ()):
        names.add(f"in_pool_hitrate@{k}")
    return names


def _validate_weights(weights, allowed_tasks, label):
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{label} must be a non-empty mapping")
    parsed = {}
    for task, weight in weights.items():
        if not isinstance(task, str) or task not in allowed_tasks:
            raise ValueError(f"{label} references unknown task: {task}")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"{label} weight for {task} must be numeric")
        value = float(weight)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} weight for {task} must be finite and positive")
        parsed[task] = value
    return parsed


def validate_selection(config):
    """Validate optional top-level selection config; returns normalized spec or None."""
    selection = config.get("selection")
    if not selection:
        return None
    if not isinstance(selection, dict):
        raise ValueError("selection must be a mapping")
    mode = selection.get("mode")
    if mode not in {"min", "max"}:
        raise ValueError("selection.mode must be 'min' or 'max'")

    has_losses = "task_losses" in selection and selection["task_losses"] is not None
    has_recall = "recall_metrics" in selection and selection["recall_metrics"] is not None
    if has_losses == has_recall:
        raise ValueError("selection must declare exactly one of task_losses or recall_metrics")

    model_cfg = config.get("model", {})
    model_tasks = set(model_cfg.get("tasks", ()))

    if has_losses:
        terms = _validate_weights(selection["task_losses"], model_tasks, "selection.task_losses")
        agg = selection.get("aggregation", "weighted_sum")
        if agg not in {"weighted_sum", "weighted_mean"}:
            raise ValueError("selection.aggregation must be 'weighted_sum' or 'weighted_mean'")
        return {
            "kind": "task_losses",
            "mode": mode,
            "aggregation": agg,
            "task_losses": terms,
        }

    recall_sel = selection["recall_metrics"]
    if not isinstance(recall_sel, dict):
        raise ValueError("selection.recall_metrics must be a mapping")
    recall_cfg = model_cfg.get("recall_eval")
    if not isinstance(recall_cfg, dict) or not recall_cfg.get("enabled"):
        raise ValueError("selection.recall_metrics requires model.recall_eval.enabled=true")
    metric = recall_sel.get("metric")
    valid_metrics = _valid_recall_metric_names(recall_cfg)
    if not isinstance(metric, str) or metric not in valid_metrics:
        raise ValueError(
            f"selection.recall_metrics.metric '{metric}' not produced by model.recall_eval"
        )
    recall_tasks = set(recall_cfg.get("tasks", ()))
    tasks = _validate_weights(
        recall_sel.get("tasks"), recall_tasks, "selection.recall_metrics.tasks"
    )
    agg = selection.get("aggregation", "weighted_mean")
    if agg not in {"weighted_sum", "weighted_mean"}:
        raise ValueError("selection.aggregation must be 'weighted_sum' or 'weighted_mean'")
    return {
        "kind": "recall_metrics",
        "mode": mode,
        "aggregation": agg,
        "metric": metric,
        "tasks": tasks,
    }


def evaluate_selection(spec, record):
    """Evaluate one epoch record against a validated selection spec.

    Returns ``(score, None)`` when computable, else ``(None, reason)``.
    """
    if spec["kind"] == "task_losses":
        terms = spec["task_losses"]
        losses = record.get("validation_loss", {})
        values = []
        for task, weight in terms.items():
            raw = losses.get(task)
            if raw is None or isinstance(raw, bool) or not math.isfinite(float(raw)):
                return None, "missing_task_loss"
            values.append((float(raw), weight))
        total = sum(v * w for v, w in values)
        if spec["aggregation"] == "weighted_mean":
            total /= sum(w for _, w in values)
        return total, None

    recall_map = record.get("validation_recall_metrics") or {}
    metric = spec["metric"]
    values = []
    for task, weight in spec["tasks"].items():
        task_metrics = recall_map.get(task)
        if not isinstance(task_metrics, dict):
            return None, "missing_recall_metric"
        entry = task_metrics.get(metric)
        raw = entry.get("value") if isinstance(entry, dict) else entry
        if raw is None or isinstance(raw, bool) or not math.isfinite(float(raw)):
            return None, "missing_recall_metric"
        values.append((float(raw), weight))
    total = sum(v * w for v, w in values)
    if spec["aggregation"] == "weighted_mean":
        total /= sum(w for _, w in values)
    return total, None


def is_better(spec, score, best):
    if best is None:
        return True
    return score < best["score"] if spec["mode"] == "min" else score > best["score"]


def build_selection_record(spec, epoch, score, checkpoint_path):
    record = {
        "epoch": epoch,
        "score": float(score),
        "checkpoint": str(Path(checkpoint_path).resolve()),
    }
    if spec["kind"] == "recall_metrics":
        record["metric"] = spec["metric"]
        record["mode"] = spec["mode"]
        record["aggregation"] = spec["aggregation"]
        record["tasks"] = dict(spec["tasks"])
    return record
