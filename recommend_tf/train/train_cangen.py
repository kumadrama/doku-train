"""Manifest-first cangen composition root; configuration is explicit."""

from .comm.training_input import train as _train


def train(config, root, local_root=None, on_epoch=None, *, on_created=None):
    if config.get("model_type") != "cangen":
        raise ValueError("train_cangen requires model_type=cangen")
    return _train(config, root, local_root=local_root, on_epoch=on_epoch, on_created=on_created)


if __name__ == "__main__":
    from .run import main

    main(expected_model_type="cangen")
