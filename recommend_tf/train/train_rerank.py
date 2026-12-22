"""Offline explicit-split training composition root."""

from .comm.training_input import train as _train
from .models.rerank.model_params import parameters


def train(config, root, local_root=None, on_epoch=None, *, on_created=None):
    spec = config["dataset_config"]["split"]
    test = any(k.startswith("test_") for k in spec)
    splits = ("train", "validation", "test") if test else ("train", "validation")
    return _train(
        config,
        root,
        local_root=local_root,
        on_epoch=on_epoch,
        model_parameters=parameters,
        splits=splits,
        on_created=on_created,
    )
