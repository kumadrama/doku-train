"""Train, select using validation only, then evaluate the selected checkpoint on test."""

import json
from pathlib import Path

from .comm import timing
from .comm.artifact_integrity import seal_run
from .comm.training_input import train
from .comm.training_pipeline import evaluate_checkpoint


@timing.measured("experiment")
def execute(config, root, publish=None, local_root=None):
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)

    owned = False

    def created():
        nonlocal owned
        owned = True

    def sync(record=None):
        config_path = root / "experiment-config.json"
        if not config_path.exists():
            config_path.write_text(json.dumps(config, indent=2))
        if publish:
            publish(root)

    try:
        splits = (
            ("train", "validation", "test")
            if "data_sources" in config
            or any(k.startswith("test_") for k in config["dataset_config"]["split"])
            else ("train", "validation")
        )
        result = train(
            config,
            root,
            local_root=local_root,
            on_epoch=sync,
            splits=splits,
            on_created=created,
        )
        if isinstance(result, dict) and result.get("status") == "skipped":
            (root / "experiment-status.json").write_text(json.dumps(result))
            (root / "experiment-config.json").write_text(json.dumps(config, sort_keys=True))
            sync()
            return result
        selection = json.loads((root / "training/selection.json").read_text())
        if "checkpoint" not in selection:
            status = {
                "status": "trained_without_selection",
                "test": "not_run",
                "selection": selection,
            }
        elif not any(k.startswith("test_") for k in config["dataset_config"]["split"]):
            status = {
                "status": "completed",
                "selected_epoch": selection["epoch"],
                "test": "not_requested",
                "selection": selection,
            }
        else:
            runtime = json.loads((root / "resolved-config.json").read_text())
            checkpoint = Path(selection["checkpoint"])
            measured = evaluate_checkpoint(runtime, root / "prepared", checkpoint, root / "test")
            status = {
                "status": "completed",
                "selected_epoch": selection["epoch"],
                "test": measured.get("status", "completed"),
                **({"test_reason": measured["reason"]} if "reason" in measured else {}),
                "checkpoint": str(checkpoint),
                "test_identity": measured["identity"],
            }
        early_status = root / "training/early-stop.json"
        if early_status.exists():
            status["early_stop"] = json.loads(early_status.read_text())
        (root / "experiment-status.json").write_text(json.dumps(status, indent=2))
        (root / "experiment-config.json").write_text(json.dumps(config, sort_keys=True))
        seal_run(root, "experiment-status.json")
        sync()
        return status
    except Exception as error:
        if owned:
            (root / "COMMITTED.json").unlink(missing_ok=True)
            (root / "experiment-status.json").write_text(
                json.dumps({"status": "failed", "error_type": type(error).__name__})
            )
            try:
                sync()
            except Exception as upload_error:
                print(
                    json.dumps(
                        {
                            "event": "failure_upload_failed",
                            "error_type": type(upload_error).__name__,
                        }
                    ),
                    flush=True,
                )
        raise
