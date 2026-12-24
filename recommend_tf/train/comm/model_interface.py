"""Narrow graph model contract; implementations are selected at the composition root."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ModelInterface:
    parameters: Callable
    transform_features: Callable
    model_fn: Callable
    fit_extra_state: Callable | None = None
    batch_adapter: Callable | None = None
    recall_evaluator: Callable | None = None
