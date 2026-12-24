"""Shared Finder-derived graph features; extracted without changing rerank semantics."""

import ast
from functools import partial

import tensorflow.compat.v1 as tf

from .common_utils import eval_expr
from .input_domains import domain_view
from .sparse_pooling import validated_pair, weighted_sum

PREDICT = tf.estimator.ModeKeys.PREDICT


def transform_features(features, params):
    features = domain_view(features, getattr(params, "input_domain_plan", {}))
    features = tf.nest.map_structure(lambda x: x, features)  # deep copy
    for trans in params.feature_transformations:
        try:
            exprs = (
                [trans["expr"].replace("[*]", feat) for feat in trans["apply_to_features"]]
                if len(trans["apply_to_features"]) > 0
                else [trans["expr"]]
            )
            for expr in exprs:
                ast_tree = ast.parse(expr)
                assert len(ast_tree.body) == 1
                expr = ast_tree.body[0]
                assert isinstance(expr, ast.Assign)
                assert len(expr.targets) == 1
                assert isinstance(expr.targets[0], ast.Name)
                for feature_type in trans["apply_to"]:
                    variables = {**features[feature_type], **features}
                    key = expr.targets[0].id
                    val = eval_expr(expr.value, variables)
                    features[feature_type][key] = val
                    if key in params.debug_tensor_histogram:
                        tf.summary.histogram(f"feature_transform/{key}", val)
                    if key in params.debug_sample_age:
                        tf.summary.scalar(f"debug_sample_age/{key}", val)
        except:  # pylint: disable=bare-except
            tf.logging.error("error applying transformation: %s", trans)
            raise
    return features


def scalar_features(features, mode, params):
    outputs = {}
    for name, options in params.input_features.items():
        if options["input_type"] != "scalar":
            continue
        from_feats = features[options["from"]]
        xs = []
        for feat in options["features"]:
            x = from_feats[feat]
            x = tf.cast(x, tf.float32)
            if isinstance(x, tf.SparseTensor):
                x = tf.sparse_tensor_to_dense(x)
            else:
                x = tf.expand_dims(x, axis=1)
            if mode == PREDICT:
                key_from, key_feat = params.broadcast_feat.split("/")
                batch_size = tf.shape(features[key_from][key_feat])[0]
                x = tf.tile(x, [batch_size // tf.shape(x)[0]] + [1] * (x.shape.rank - 1))
            xs.append(x)
        combiner = options.get("combiner", params.embed_combiner)
        combine_fn = {
            "concat": partial(tf.concat, axis=-1),
            "sum": tf.add_n,
        }[combiner]
        outputs[name] = combine_fn(xs)
    return outputs


def embedded_features(features, mode, params):
    from recommend_tf.train.comm.vocab_manager import lookup

    outputs, lengths, sparse_lengths = {}, {}, {}
    ps_embeddings = {}
    for name, options in params.input_features.items():
        if options["input_type"] != "embed":
            continue
        source = features[options["from"]]
        xs = []
        for field in options["features"]:
            table_name = params.embed_name[field]
            if options.get("pooling") == "weighted_sum":
                labels, weights = validated_pair(source[field], source[options["weight_feature"]])
                looked_up = lookup(labels.values, table_name, params)
                if params.sparse_use_weight_decay:
                    ps_embeddings.setdefault(table_name, []).append(looked_up)
                xs.append(weighted_sum(looked_up, labels, weights))
                continue
            valid = (
                tf.sequence_mask(source["length"], tf.shape(source[field])[1])
                if options.get("history_pooling")
                else None
            )
            value = lookup(source[field], table_name, params, valid)
            if params.sparse_use_weight_decay:
                ps_embeddings.setdefault(table_name, []).append(
                    tf.boolean_mask(value, valid) if valid is not None else value
                )
            if options.get("history_pooling"):
                lengths[name] = source["length"]
            xs.append(value)
        if options["combiner"] != "concat":
            raise ValueError("Current path supports concat input groups")
        outputs[name] = tf.concat(xs, axis=-1)
    return outputs, lengths, sparse_lengths, ps_embeddings


def attention_layer(params, mode, inputs, lengths, sparse_lengths, features):
    scores = {}
    for name, options in params.input_features.items():
        pooling = options.get("history_pooling")
        if not pooling:
            continue
        xh = inputs[name]
        mask = tf.sequence_mask(lengths[name], tf.shape(xh)[1], dtype=tf.float32)
        if pooling == "attention":
            xt = inputs[options["hist_attn_query"]][:, tf.newaxis, :]
            score = tf.matmul(xt, xh, transpose_b=True) / params.attn_scale
            score += (1 - mask[:, tf.newaxis, :]) * tf.float32.min
            score = tf.nn.softmax(score)
            # Explicit empty-history adaptation; no attention probability on padding.
            score *= mask[:, tf.newaxis, :]
            inputs[name] = tf.squeeze(tf.matmul(score, xh), axis=1)
            scores[name] = tf.squeeze(score, axis=1)
        elif pooling == "weighted_mean":
            weights = tf.cast(features[options["from"]][options["weight_feature"]], tf.float32)
            weights *= mask
            inputs[name] = tf.math.divide_no_nan(
                tf.reduce_sum(xh * weights[:, :, None], axis=1),
                tf.reduce_sum(weights, axis=1, keepdims=True),
            )
        elif pooling == "mean":
            inputs[name] = tf.math.divide_no_nan(
                tf.reduce_sum(xh * mask[:, :, None], axis=1),
                tf.reduce_sum(mask, axis=1, keepdims=True),
            )
        else:
            raise ValueError("Unsupported history pooling: " + pooling)
    return scores
