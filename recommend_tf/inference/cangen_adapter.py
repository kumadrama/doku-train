"""Versioned Cangen recall wire protocol and exact in-memory Top-K dot-product retrieval."""

import numpy as np

from .request_adapter import prepare

REQUEST_VERSION = "doku-tf-cangen-request/v1"
RESPONSE_VERSION = "doku-tf-cangen-response/v1"


def prepare_cangen(payload, artifact, *, max_batch, max_history, max_top_k):
    """Validate doku-tf-cangen-request/v1 and build TensorFlow Serving user_tower inputs."""
    if not isinstance(payload, dict):
        raise ValueError("request must be a JSON object")
    required = {"schema_version", "top_k", "instances"}
    allowed = required | {"tasks"}
    if not required <= set(payload) or set(payload) - allowed:
        raise ValueError("request keys must be schema_version, top_k, instances[, tasks]")
    if payload["schema_version"] != REQUEST_VERSION:
        raise ValueError("unsupported cangen request version")

    top_k = payload["top_k"]
    if type(top_k) is not int or not 1 <= top_k <= max_top_k:
        raise ValueError("top_k outside configured limit")

    available_tasks = artifact["signature"]["tasks"]
    raw_tasks = payload.get("tasks")
    if raw_tasks is None:
        tasks = list(available_tasks)
    else:
        if (
            not isinstance(raw_tasks, list)
            or not raw_tasks
            or len(set(raw_tasks)) != len(raw_tasks)
            or any(not isinstance(t, str) or t not in available_tasks for t in raw_tasks)
        ):
            raise ValueError("invalid requested tasks")
        tasks = list(raw_tasks)

    tf_payload, batch_size = prepare(
        {"schema_version": "doku-tf-request/v1", "instances": payload["instances"]},
        artifact,
        max_batch=max_batch,
        max_history=max_history,
    )
    return tf_payload, batch_size, top_k, tasks


def retrieve_top_k(backend_result, artifact, *, batch_size, top_k, tasks):
    """Compute exact dot-product Top-K per requested task in deterministic order."""
    outputs = backend_result.get("outputs") if isinstance(backend_result, dict) else None
    all_tasks = artifact["signature"]["tasks"]
    if isinstance(outputs, list) and len(all_tasks) == 1:
        outputs = {all_tasks[0]: outputs}
    if not isinstance(outputs, dict) or not set(tasks) <= set(outputs):
        raise ValueError("model output missing requested cangen tasks")

    emb_dim = artifact["signature"]["embedding_dim"]
    drama_ids = artifact["drama_ids"]
    item_count = int(drama_ids.shape[0])
    k = min(top_k, item_count)

    results = [{} for _ in range(batch_size)]
    for task in tasks:
        raw = outputs[task]
        u = np.asarray(raw, dtype=np.float32)
        if u.ndim != 2 or u.shape != (batch_size, emb_dim) or not np.isfinite(u).all():
            raise ValueError(f"invalid user embedding output for task {task}")
        item_mat = artifact["item_embeddings"][task]
        scores = np.matmul(u, item_mat.T)
        if not np.isfinite(scores).all():
            raise ValueError(f"non-finite retrieval score for task {task}")
        for row_idx in range(batch_size):
            row_scores = scores[row_idx]
            if k < item_count:
                thr = np.partition(row_scores, item_count - k)[item_count - k]
                above = np.flatnonzero(row_scores > thr)
                ordered = sorted(
                    above.tolist(), key=lambda i: (-float(row_scores[i]), int(drama_ids[i]))
                )
                rem = k - len(ordered)
                if rem > 0:
                    tied = np.flatnonzero(row_scores == thr)[:rem]
                    ordered.extend(tied.tolist())
                ordered = ordered[:k]
            else:
                ordered = sorted(
                    range(item_count), key=lambda i: (-float(row_scores[i]), int(drama_ids[i]))
                )
            results[row_idx][task] = [
                {"drama_id": int(drama_ids[i]), "score": float(row_scores[i])} for i in ordered
            ]

    return {
        "schema_version": RESPONSE_VERSION,
        "model_version": artifact["version"],
        "item_count": item_count,
        "results": results,
    }
