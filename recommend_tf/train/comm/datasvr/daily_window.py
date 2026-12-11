"""Pure date/window resolution, usable by admission without the dataset reader."""

import copy
from datetime import date, timedelta


def window(config, cutoff):
    options = config["online_config"]
    if (
        set(options) - {"training_date", "validation_date", "first_day"}
        or type(options.get("training_date")) is not int
        or options["training_date"] <= 0
        or type(options.get("validation_date")) is not int
        or options["validation_date"] < 0
    ):
        raise ValueError(
            "online_config requires positive training_date and nonnegative validation_date"
        )
    end = date.fromisoformat(cutoff)
    if options["validation_date"] > 0:
        validation = [end - timedelta(days=i) for i in reversed(range(options["validation_date"]))]
        training = [
            validation[0] - timedelta(days=i)
            for i in reversed(range(1, options["training_date"] + 1))
        ]
    else:
        validation = []
        training = [end - timedelta(days=i) for i in reversed(range(options["training_date"]))]
    if "first_day" in options:
        first = date.fromisoformat(options["first_day"])
        training = [d for d in training if d >= first]
        if not training:
            raise ValueError("window requires at least one training day")
    return {
        "train": [d.isoformat() for d in training],
        "validation": [d.isoformat() for d in validation],
    }


def resolve_config(config, cutoff):
    result = copy.deepcopy(config)
    split = result["dataset_config"]["split"]
    for key in list(split):
        if key.startswith(("train_", "validation_", "test_")):
            del split[key]
    for name, days in window(config, cutoff).items():
        if days:
            split.update({f"{name}_dates": days, f"{name}_from": days[0], f"{name}_to": days[-1]})
        else:
            split[f"{name}_dates"] = []
    return result


def split_cutoff(config):
    split = config["dataset_config"]["split"]
    if split.get("validation_dates", True) and "validation_to" in split:
        return split["validation_to"]
    if not split.get("validation_dates") and "train_to" in split:
        return split["train_to"]
    return split["validation_to"]
