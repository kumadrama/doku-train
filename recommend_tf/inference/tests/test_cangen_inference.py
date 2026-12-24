"""Spec 046 M4 tests: Cangen artifact loading, Top-K dot-product retrieval & HTTP serving."""

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from recommend_tf.inference.app import handler
from recommend_tf.inference.artifact_loader import checksum, load
from recommend_tf.inference.cangen_adapter import (
    REQUEST_VERSION,
    RESPONSE_VERSION,
    prepare_cangen,
    retrieve_top_k,
)


def _write_cangen_artifact(root, *, drama_ids=(10, 20, 30, 40), emb_dim=4):
    root.mkdir(parents=True, exist_ok=True)
    (root / "saved_model").mkdir()
    (root / "saved_model/saved_model.pb").write_bytes(b"fake-pb")

    rng = np.random.default_rng(7)
    tasks = ["cangen_complete", "cangen_immersive_click", "cangen_watch"]
    npz_data = {"drama_ids": np.asarray(drama_ids, dtype=np.int64)}
    for task in tasks:
        raw = rng.standard_normal((len(drama_ids), emb_dim)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
        npz_data[f"emb_{task}"] = raw
    # Make task 0 have an intentional exact score tie between drama 10 and drama 20 for user [1,0,0,0].
    npz_data["emb_cangen_complete"][0] = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    npz_data["emb_cangen_complete"][1] = np.array([0.8, -0.6, 0.0, 0.0], dtype=np.float32)
    np.savez(str(root / "item_embeddings.npz"), **npz_data)

    signature = {
        "version": "doku-tf-cangen-signature/v1",
        "model_type": "cangen",
        "model_version": "cangen-v1-test",
        "input_stage": "organized_padded_features",
        "response_order": "request_order",
        "tasks": tasks,
        "embedding_dim": emb_dim,
        "inputs": {
            "item__ctx_platform": {
                "dtype": "string",
                "shape": [None],
                "tensor": "ctx_platform:0",
                "source_group": "item",
                "source_field": "ctx_platform",
            },
            "hist_finish__u_finished__drama_id": {
                "dtype": "int64",
                "shape": [None, None],
                "tensor": "hist_finish:0",
                "source_group": "hist_finish",
                "source_field": "u_finished__drama_id",
            },
            "hist_finish__length": {
                "dtype": "int64",
                "shape": [None],
                "tensor": "hist_finish_len:0",
                "source_group": "hist_finish",
                "source_field": "length",
            },
        },
        "outputs": {
            t: {"dtype": "float32", "shape": [None, emb_dim], "tensor": f"{t}:0"} for t in tasks
        },
        "output_units": {t: "recall_top_k" for t in tasks},
    }
    feature_config = {
        "required_raw_fields": ["ctx_platform", "u_finished__drama_id"],
        "defaults": {"ctx_platform": "", "u_finished__drama_id": []},
        "dtypes": {"ctx_platform": "str", "u_finished__drama_id": "int64"},
        "histories": {
            "hist_finish": {"max_hist_size": 3, "truncate": "tail", "duplicates": "preserve"}
        },
        "input_features": {
            "context": {"from": "item", "features": ["ctx_platform"]},
            "hist_finish": {
                "from": "hist_finish",
                "features": ["u_finished__drama_id"],
                "history_pooling": "mean",
            },
        },
    }
    (root / "signature.json").write_text(json.dumps(signature, sort_keys=True))
    (root / "feature-config.json").write_text(json.dumps(feature_config, sort_keys=True))

    files_map = {
        p.relative_to(root).as_posix(): checksum(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "version": "doku-tf-cangen-inference/v1",
        "model_version": "cangen-v1-test",
        "item_count": len(drama_ids),
        "files": files_map,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    return root


def test_artifact_loader_loads_cangen_and_rejects_tampering(tmp_path):
    root = _write_cangen_artifact(tmp_path / "pkg")
    artifact = load(root)
    assert artifact["contract"] == "doku-tf-cangen-inference/v1"
    assert artifact["version"] == "cangen-v1-test"
    assert artifact["drama_ids"].tolist() == [10, 20, 30, 40]
    assert set(artifact["item_embeddings"]) == {
        "cangen_complete",
        "cangen_immersive_click",
        "cangen_watch",
    }

    # Tampered NPZ fails SHA256 check.
    (root / "item_embeddings.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="invalid artifact inventory"):
        load(root)

    # Reject legacy dynamic item_count in signature.json (C3 invariant).
    root2 = _write_cangen_artifact(tmp_path / "pkg_bad_sig")
    sig = json.loads((root2 / "signature.json").read_text())
    sig["item_count"] = 4
    (root2 / "signature.json").write_text(json.dumps(sig, sort_keys=True))
    man = json.loads((root2 / "manifest.json").read_text())
    man["files"]["signature.json"] = checksum(root2 / "signature.json")
    (root2 / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    with pytest.raises(ValueError, match="unsupported cangen model signature"):
        load(root2)


def test_retrieve_top_k_boundary_tie_breaking_deterministic():
    drama_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    # Scores for user [1, 0] are [0.5, 0.5, 0.5, 0.5, 0.9] -> top-2 must be [50, 10].
    item_mat = np.array(
        [[0.5, 0.0], [0.5, 0.0], [0.5, 0.0], [0.5, 0.0], [0.9, 0.0]], dtype=np.float32
    )
    artifact = {
        "version": "tie-v1",
        "signature": {"tasks": ["t1"], "embedding_dim": 2},
        "drama_ids": drama_ids,
        "item_embeddings": {"t1": item_mat},
    }
    resp = retrieve_top_k(
        {"outputs": {"t1": [[1.0, 0.0]]}}, artifact, batch_size=1, top_k=2, tasks=["t1"]
    )
    assert [item["drama_id"] for item in resp["results"][0]["t1"]] == [50, 10]


def test_inference_app_imports_without_numpy_for_stdlib_rerank():
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['numpy'] = None; "
        "import recommend_tf.inference.app as app; "
        "assert hasattr(app, 'handler')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_cangen_adapter_exact_top_k_tie_break_and_validation(tmp_path):
    artifact = load(_write_cangen_artifact(tmp_path / "pkg"))
    payload = {
        "schema_version": REQUEST_VERSION,
        "top_k": 2,
        "tasks": ["cangen_complete", "cangen_watch"],
        "instances": [
            {"ctx_platform": "ios", "u_finished__drama_id": [1, 2, 3, 4]},  # truncated to tail 3
        ],
    }
    tf_payload, batch_size, top_k, tasks = prepare_cangen(
        payload, artifact, max_batch=4, max_history=10, max_top_k=50
    )
    assert batch_size == 1
    assert top_k == 2
    assert tasks == ["cangen_complete", "cangen_watch"]
    assert tf_payload["inputs"]["hist_finish__u_finished__drama_id"] == [[2, 3, 4]]
    assert tf_payload["inputs"]["hist_finish__length"] == [3]

    # User vector [1, 0, 0, 0] produces exact tie 0.8 on drama 10 and drama 20 -> drama 10 must come first.
    backend_out = {
        "outputs": {
            "cangen_complete": [[1.0, 0.0, 0.0, 0.0]],
            "cangen_immersive_click": [[0.0, 1.0, 0.0, 0.0]],
            "cangen_watch": [[0.0, 0.0, 1.0, 0.0]],
        }
    }
    resp = retrieve_top_k(backend_out, artifact, batch_size=1, top_k=2, tasks=tasks)
    assert resp["schema_version"] == RESPONSE_VERSION
    assert resp["model_version"] == "cangen-v1-test"
    assert resp["item_count"] == 4
    assert set(resp["results"][0]) == {"cangen_complete", "cangen_watch"}
    top_complete = resp["results"][0]["cangen_complete"]
    assert len(top_complete) == 2
    assert [x["drama_id"] for x in top_complete] == [10, 20]
    assert top_complete[0]["score"] == pytest.approx(0.8)
    assert top_complete[1]["score"] == pytest.approx(0.8)

    # Brute-force check on cangen_watch.
    expected_scores = np.matmul(
        np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
        artifact["item_embeddings"]["cangen_watch"].T,
    )[0]
    expected_order = sorted(
        range(4), key=lambda i: (-float(expected_scores[i]), int(artifact["drama_ids"][i]))
    )[:2]
    assert [x["drama_id"] for x in resp["results"][0]["cangen_watch"]] == [
        int(artifact["drama_ids"][i]) for i in expected_order
    ]

    # Invalid top_k / unknown task / unknown field.
    with pytest.raises(ValueError, match="top_k"):
        prepare_cangen(
            {**payload, "top_k": 100}, artifact, max_batch=4, max_history=10, max_top_k=50
        )
    with pytest.raises(ValueError, match="tasks"):
        prepare_cangen(
            {**payload, "tasks": ["unknown"]}, artifact, max_batch=4, max_history=10, max_top_k=50
        )
    with pytest.raises(ValueError, match="unknown input fields"):
        prepare_cangen(
            {**payload, "instances": [{"ctx_platform": "ios", "i_drama_id": 1}]},
            artifact,
            max_batch=4,
            max_history=10,
            max_top_k=50,
        )


def test_http_handler_serves_cangen_invocations_and_ping(tmp_path):
    artifact = load(_write_cangen_artifact(tmp_path / "pkg"))

    class StubBackend:
        def ready(self):
            return True

        def call(self, path, payload=None):
            assert path == "/versions/1:predict"
            batch = len(payload["inputs"]["item__ctx_platform"])
            return {
                "outputs": {
                    t: [[1.0, 0.0, 0.0, 0.0] for _ in range(batch)]
                    for t in artifact["signature"]["tasks"]
                }
            }

    limits = {
        "batch": 4,
        "history": 10,
        "request_bytes": 65536,
        "concurrency": 2,
        "timeout": 5,
        "top_k": 10,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(artifact, StubBackend(), limits))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base + "/ping") as resp:
            assert resp.status == 200
            assert json.loads(resp.read()) == {"ready": True}

        req_body = json.dumps(
            {
                "schema_version": REQUEST_VERSION,
                "top_k": 3,
                "instances": [{"ctx_platform": "android"}],
            }
        ).encode()
        req = Request(
            base + "/invocations", data=req_body, headers={"Content-Type": "application/json"}
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            body = json.loads(resp.read())
            assert body["schema_version"] == RESPONSE_VERSION
            assert body["model_version"] == "cangen-v1-test"
            assert body["item_count"] == 4
            assert len(body["results"]) == 1
            for task in artifact["signature"]["tasks"]:
                assert len(body["results"][0][task]) == 3

        # Malformed request -> 400.
        bad_req = Request(
            base + "/invocations",
            data=json.dumps({"schema_version": "bad"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(bad_req)
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
