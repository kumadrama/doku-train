"""Synthetic four-task configuration; never a production experiment preset."""

from copy import deepcopy

from recommend_tf.train.comm.datasvr.prepared import prepare
from recommend_tf.train.models.cangen.model_params import parameters


def model_config():
    groups = {
        "drama": {"features": ["id"]},
        "tags": {"features": ["tags"], "from": "tags", "history_pooling": "mean"},
        "stable": {"features": ["stable"], "input_type": "scalar"},
        "profile": {"features": ["profile"]},
        "context": {"features": ["context"]},
        "statistics": {"features": ["stats"], "input_type": "scalar"},
        **{
            name: {"features": [name], "from": name, "history_pooling": "mean"}
            for name in ("skip", "finish", "enter")
        },
        "interest": {
            "features": ["interest"],
            "from": "interest",
            "history_pooling": "weighted_mean",
            "weight_feature": "interest_weight",
        },
    }
    tasks = {}
    for name, label, weight in [
        ("completion", "completion", 1),
        ("fast_swipe", "1 - non_fast_swipe", 1),
        ("immersive_click", "immersive_click", 3),
        ("watch_seconds", "log1p(clip(seconds, 0.0, 300.0))", 0.3),
    ]:
        duration = name == "watch_seconds"
        tasks[name] = dict(
            user_projection={"dims": [32], "acts": [""]},
            item_projection={"dims": [32], "acts": [""]},
            label=label,
            loss_type="mseloss" if duration else "logloss",
            predict_fn="softplus" if duration else "sigmoid",
            task_weight=weight,
            metrics={
                "log_mse": {"func": "mse"},
                "mae": {"func": "mae", "prediction": "expm1", "label": "clip(seconds, 0.0, 300.0)"},
                "rmse": {
                    "func": "rmse",
                    "prediction": "expm1",
                    "label": "clip(seconds, 0.0, 300.0)",
                },
            }
            if duration
            else {"auc": {"func": "auc"}, "logloss": {"func": "logloss"}},
        )
    return dict(
        input_features=groups,
        feature_roles={
            **{
                f: "user"
                for f in (
                    "profile",
                    "context",
                    "stats",
                    "skip",
                    "finish",
                    "enter",
                    "interest",
                    "interest_weight",
                )
            },
            **{f: "item" for f in ("id", "tags", "stable")},
            **{f: "label" for f in ("completion", "non_fast_swipe", "immersive_click", "duration")},
        },
        feature_transformations=[{"expr": "seconds = duration / 1000"}],
        embed_name={
            "id": "drama",
            **{f: "drama" for f in ("skip", "finish", "enter", "interest")},
            "tags": "tag",
            "profile": "profile",
            "context": "context",
        },
        embed_dim={"*": 4},
        user_tower_inputs=[
            "profile",
            "context",
            "statistics",
            "skip",
            "finish",
            "enter",
            "interest",
        ],
        item_tower_inputs=["drama", "tags", "stable"],
        user_tower_layer={"dims": [128, 64, 32], "acts": ["relu", "relu", ""]},
        item_tower_layer={"dims": [128, 64, 32], "acts": ["relu", "relu", ""]},
        tasks=tasks,
        optimizer="adam",
        learning_rate=0.001,
    )


def examples():
    return [
        dict(
            id=i % 3,
            tags=[i % 2],
            stable=float(i % 3),
            profile=i % 2,
            context=i % 2,
            stats=float(i % 4),
            skip=[0, 1][: i % 3],
            finish=[1, 1][: i % 3],
            enter=[2][: i % 2],
            interest=[1, 2][: i % 3],
            interest_weight=[1.0, 2.0][: i % 3],
            completion=i % 2,
            non_fast_swipe=i % 2,
            immersive_click=(i // 2) % 2,
            duration=[0.0, 10000.0, 400000.0][i % 3],
        )
        for i in range(9)
    ]


def runtime_config():
    return dict(
        model_type="cangen",
        model=model_config(),
        prepared_identity="cangen-fixture",
        dtypes={
            k: "float32" if k in {"stable", "stats", "interest_weight", "duration"} else "int64"
            for k in examples()[0]
        },
        batch_size=4,
        seed=42,
        max_epochs=3,
        shuffle_buffer_size=5,
        intra_op_threads=1,
        inter_op_threads=1,
        selection={
            "mode": "min",
            "task_losses": {
                "completion": 1,
                "fast_swipe": 1,
                "immersive_click": 3,
                "watch_seconds": 0.3,
            },
        },
        early_stop={
            "patient": 1,
            "metric": "auc",
            "min_delta": 1.0,
            "weight": {"completion": 0.25, "fast_swipe": 0.25, "immersive_click": 0.5},
        },
    )


def prepare_fixture(root, config=None):
    cfg = deepcopy(config or runtime_config())
    for split in ("train", "validation", "test"):
        data = examples()
        if split != "train":
            data[-1]["id"] = 99  # validation OOV never extends the vocabulary
        prepare(
            [data],
            root / split,
            {},
            parameters(cfg["model"]),
            {},
            "True",
            cfg["prepared_identity"],
            1000000,
        )
    return cfg
