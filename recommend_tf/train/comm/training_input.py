"""Manifest-first composition root; normalized Finder model config is explicit."""

import json
import time
from pathlib import Path

from . import timing
from .datasvr.content_delivery import (
    CONTENT_DERIVED_COLUMNS,
    ContentDelivery,
    required_dictionaries,
    validate_content_delivery_config,
)
from .datasvr.prepared import digest, prepare
from .datasvr.published_dataset import PublishedDataset
from .early_stop import validate_early_stop
from .export_tasks import validate_export_tasks
from .input_types import preparation_types
from .learning_rate import validate_schedules
from .model_identity import model_name
from .runtime_budget import MemoryBudget
from .training_pipeline import run, source_identity


@timing.measured("prepare_and_train")
def train(
    config,
    root,
    local_root=None,
    on_epoch=None,
    *,
    model_parameters,
    splits=("train", "validation", "test"),
    frozen_input=None,
    on_created=None,
):
    validate_export_tasks(config)
    validate_early_stop(config)
    validate_schedules(config["model"], config["max_epochs"])
    preparation_types(config["dtypes"])
    content_cfg = validate_content_delivery_config(config)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    if on_created:
        on_created()
    budget = MemoryBudget(config["dataset_config"]["execution"]["memory_limit_bytes"])
    started = time.monotonic()
    try:
        budget.start()
        if "data_sources" in config:
            if content_cfg is not None:
                raise ValueError("content_delivery is not supported with data_sources")
            from copy import deepcopy

            from .datasvr.mixed_input import prepare_sources

            config = deepcopy(config)
            config.pop("export_tasks", None)
            config["dtypes"] = {
                k: "str" if v == "string" else v for k, v in config["dtypes"].items()
            }
            config["dtypes"]["datasvr_source"] = "int64"
            model_name(config)
            params = model_parameters(config["model"], dtypes=config["dtypes"])
            identity, count = prepare_sources(
                config, root, params, splits, source_identity(), local_root, frozen_input
            )
            if "train" in splits and not count:
                status = {"status": "skipped", "reason": "no_training_sources"}
                (root / "run-status.json").write_text(json.dumps(status))
                return status
        else:
            from copy import deepcopy

            config = deepcopy(config)
            dataset = PublishedDataset(
                config["dataset_config"], local_root=local_root, frozen_input=frozen_input
            )
            dataset.freeze(root / "input")
            model_name(config)
            raw_params = model_parameters(config["model"])
            dict_names = required_dictionaries(raw_params)
            if dict_names and content_cfg is None:
                raise ValueError("pretrained_vector features require content_delivery")
            content = None
            if content_cfg is not None:
                if dict_names:
                    config["dtypes"] = dict(config["dtypes"])
                    config["dtypes"].setdefault("content_index", "int32")
                for col, dtype in CONTENT_DERIVED_COLUMNS.items():
                    if any(
                        col in group["features"]
                        for group in raw_params.input_features.values()
                        if group["input_type"] != "pretrained_vector"
                    ):
                        config["dtypes"] = dict(config["dtypes"])
                        config["dtypes"].setdefault(col, dtype)
                need_outlines = "has_episode_outlines" in config["dtypes"]
                content = ContentDelivery(
                    dataset,
                    content_cfg,
                    dict_names,
                    root / "prepared",
                    need_outlines=need_outlines,
                )
            params = model_parameters(config["model"], dtypes=config["dtypes"])
            identity_payload = {
                "manifest": dataset.manifest,
                "source": source_identity(),
                "model": config["model"],
                "defaults": config["dataset_config"]["feature_default_values"],
                "histories": config["histories"],
                "item_filter": config["item_filter"],
                **preparation_types(config["dtypes"]),
            }
            if content is not None:
                identity_payload["content_delivery"] = content.identity_payload()
            identity = digest(identity_payload)
            # Explicit raw dtype mapping is checked against source columns by reader;
            # no hidden production source or current/latest pointer.
            columns = set(config["dtypes"])
            for split in splits:
                print(json.dumps({"event": "prepare_split", "split": split}), flush=True)

                def blocks(current_split=split):
                    source_iter = (
                        content.iter_batches(current_split, columns)
                        if content is not None
                        else dataset.iter_batches(current_split, columns)
                    )
                    for cols in source_iter:
                        # Reader already applied event-time splitting; omit audit-only columns.
                        names = sorted(columns)
                        yield {name: cols[name] for name in names}

                prepare(
                    blocks(),
                    root / "prepared" / split,
                    config["dataset_config"]["feature_default_values"],
                    params,
                    config["histories"],
                    config["item_filter"],
                    identity,
                    config["dataset_config"]["execution"]["cache_limit_bytes"],
                    dtypes=config["dtypes"],
                    allow_empty=(
                        split == "test" and content is not None and not content_cfg.get("test_uri")
                    ),
                )
        preparation_seconds = time.monotonic() - started
        runtime = {
            k: v
            for k, v in config.items()
            if k
            not in ("dataset_config", "histories", "item_filter", "online_config", "export_tasks")
        }
        runtime["prepared_identity"] = identity
        (root / "resolved-config.json").write_text(json.dumps(runtime, sort_keys=True))
        metrics = run(
            runtime,
            root / "prepared",
            root / "training",
            on_epoch=on_epoch,
            validate="validation" in splits,
        )
        (root / "run-resources.json").write_text(
            json.dumps(
                {
                    "prepare_seconds": preparation_seconds,
                    "total_seconds": time.monotonic() - started,
                    "sampled_peak_rss_bytes": budget.peak,
                }
            )
        )
        return metrics
    finally:
        budget.close()
