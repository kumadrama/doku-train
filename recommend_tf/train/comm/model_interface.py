"""Narrow graph model contract; implementations are selected at the composition root."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ModelInterface:
    parameters: Callable
    transform_features: Callable
    model_fn: Callable
