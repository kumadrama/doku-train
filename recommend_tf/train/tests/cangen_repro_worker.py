"""Independent process cangen repeat/resume acceptance fixture."""

import hashlib
import json
import sys
from pathlib import Path

import tensorflow.compat.v1 as tf

from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.tests.cangen_fixture import prepare_fixture, runtime_config


def checkpoint(folder):
    reader = tf.train.load_checkpoint(str(folder / "model"))
    return {
        k: hashlib.sha256(reader.get_tensor(k).tobytes()).hexdigest()
        for k in reader.get_variable_to_shape_map()
    }


def logical(records):
    return [{k: v for k, v in r.items() if k != "stage_seconds"} for r in records]


def main():
    root = Path(sys.argv[1])
    root.mkdir()
    cfg = runtime_config()
    cfg["seed"] = int(sys.argv[2])
    # Stop at epoch 2 independent of metric improvements; restore before/after stop.
    prepare_fixture(root / "input", cfg)
    records = run(cfg, root / "input", root / "training")
    restored = run(cfg, root / "input", root / "restored", root / "training/epoch-0001")
    assert logical(restored) == logical(records[1:])
    full = checkpoint(root / "training/epoch-0002")
    assert full == checkpoint(root / "restored/epoch-0002")
    stopped = run(cfg, root / "input", root / "stopped", root / "training/epoch-0002")
    assert stopped == []
    (root / "result.json").write_text(json.dumps({"history": logical(records), "checkpoint": full}))


if __name__ == "__main__":
    main()
