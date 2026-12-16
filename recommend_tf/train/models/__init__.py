"""Explicit local model assembly; no model-name branches in the training loop."""

from ..comm.model_interface import ModelInterface


def resolve_model(model_type="rerank"):
    if model_type == "rerank":
        from .rerank.model_params import parameters
        from .rerank.rerank_model import model_fn, transform_features
    elif model_type == "cangen":
        from .cangen.cangen_model import model_fn, transform_features
        from .cangen.model_params import parameters
    else:
        raise ValueError("Unsupported TF model_type: " + str(model_type))
    return ModelInterface(parameters, transform_features, model_fn)
