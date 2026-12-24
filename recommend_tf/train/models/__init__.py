"""Explicit local model assembly; no model-name branches in the training loop."""

from ..comm.model_interface import ModelInterface


def resolve_parameters(model_type="rerank"):
    if model_type == "rerank":
        from .rerank.model_params import parameters

        return parameters
    if model_type == "cangen":
        from .cangen.model_params import parameters

        return parameters
    raise ValueError("Unsupported TF model_type: " + str(model_type))


def resolve_model(model_type="rerank"):
    if model_type == "rerank":
        from .rerank.model_params import parameters
        from .rerank.rerank_model import model_fn, transform_features

        return ModelInterface(parameters, transform_features, model_fn)
    if model_type == "cangen":
        from .cangen.candidate_queue import make_batch_adapter
        from .cangen.cangen_model import model_fn, transform_features
        from .cangen.logq import make_extra_state_collector
        from .cangen.model_params import parameters
        from .cangen.recall_eval import evaluate_recall

        return ModelInterface(
            parameters,
            transform_features,
            model_fn,
            fit_extra_state=make_extra_state_collector,
            batch_adapter=make_batch_adapter,
            recall_evaluator=evaluate_recall,
        )
    raise ValueError("Unsupported TF model_type: " + str(model_type))
