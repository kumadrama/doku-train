"""Manifest-first composition root; normalized Finder model config is explicit."""

import json
import time
from pathlib import Path

from ..models import resolve_model
from . import timing
from .config_contract import validate_envelope
from .datasvr.content_delivery import (
    ContentDelivery,
    content_flag_references,
    inject_content_dtypes,
    required_dictionaries,
    validate_content_delivery_config,
    validate_content_delivery_model_compat,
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
    model_parameters=None,
    splits=("train", "validation", "test"),
    frozen_input=None,
    on_created=None,
):
    validate_envelope(config)
    from .input_pipeline import options as validate_input_pipeline

    validate_input_pipeline(config)
    model = resolve_model(config.get("model_type", "rerank"))
    model_parameters = model_parameters or model.parameters
    validate_export_tasks(config)
    validate_early_stop(config)
    validate_schedules(config["model"], config["max_epochs"])
    preparation_types(config["dtypes"])
    content_cfg = validate_content_delivery_config(config)
    if "data_sources" not in config:
        model_name(config)
        raw_params = model_parameters(config["model"])
        dict_names = required_dictionaries(raw_params)
        if dict_names and content_cfg is None:
            raise ValueError("pretrained_vector features require content_delivery")
        if content_cfg is not None and "daily_root_uri" in content_cfg and not dict_names:
            raise ValueError(
                "daily content_delivery requires at least one pretrained_vector feature"
            )
        validate_content_delivery_model_compat(
            content_cfg, raw_params, item_filter=config.get("item_filter")
        )
        if content_cfg is None:
            params = model_parameters(
                config["model"], dtypes=config["dtypes"], histories=config["histories"]
            )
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
            content = None
            if content_cfg is not None:
                is_daily = "daily_root_uri" in content_cfg
                config["dtypes"] = inject_content_dtypes(
                    config["dtypes"],
                    config["model"],
                    has_pretrained_vectors=bool(dict_names),
                    is_daily=is_daily,
                )
                need_outlines = "has_episode_outlines" in content_flag_references(config["model"])
                content = ContentDelivery(
                    dataset,
                    content_cfg,
                    dict_names,
                    root / "prepared",
                    need_outlines=need_outlines,
                    splits=tuple(splits),
                )
                params = model_parameters(
                    config["model"], dtypes=config["dtypes"], histories=config["histories"]
                )
            identity_payload = {
                "manifest": dataset.manifest,
                "source": source_identity(),
                "model": config["model"],
                **({"model_type": config["model_type"]} if "model_type" in config else {}),
                "defaults": config["dataset_config"]["feature_default_values"],
                "histories": config["histories"],
                "item_filter": config["item_filter"],
                **preparation_types(config["dtypes"]),
            }
            if content is not None:
                content_payload = content.identity_payload()
                identity_payload["content_delivery"] = content_payload
                (root / "input/content-delivery.json").write_text(
                    json.dumps(content_payload, sort_keys=True)
                )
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
                        split == "test"
                        and content is not None
                        and not content.is_daily
                        and not content_cfg.get("test_uri")
                    ),
                )
        preparation_seconds = time.monotonic() - started
        runtime = {
            k: v
            for k, v in config.items()
            if k
            not in ("dataset_config", "histories", "item_filter", "online_config", "export_tasks")
        }
        # Rebuild the same position table on resume without keeping dataset paths.
        if getattr(params, "history_times", None):
            runtime["histories"] = config["histories"]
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
