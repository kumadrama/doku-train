"""Finder cangen Dense and tower functions with Spec 045 norms/dropouts."""

import tensorflow.compat.v1 as tf

from ...comm.layernorm import LayerNorm

TRAIN = tf.estimator.ModeKeys.TRAIN


def dnn_layer(layer, x, mode, debug_name):
    # Modern MLP order for BN/LN/BNR: Linear -> Norm -> Activation -> Dropout.
    # For L2 (and legacy Spec 029 no-norm layers): Dense(act) -> Dropout -> L2,
    # keeping Spec 029 op names/weights and Finder linear+L2 outputs bit-identical.
    act_fn = {"relu": tf.nn.relu, "": None}
    initializer = tf.keras.initializers.VarianceScaling()
    dims = layer["dims"]
    acts = layer["acts"]
    norms = layer.get("norms") or [""] * len(dims)
    dropouts = layer.get("dropouts") or [0.0] * len(dims)
    regs = layer.get("regs") or []
    regularizer = tf.keras.regularizers.L1L2(l1=regs[0], l2=regs[1]) if regs else None
    is_train = mode == TRAIN
    for i, (dim, act, norm, drop) in enumerate(zip(dims, acts, norms, dropouts)):
        with tf.variable_scope(f"layer_{i}", reuse=tf.AUTO_REUSE):
            pre_norm = norm in ("bn", "bnr", "ln")
            x = tf.layers.dense(
                x,
                units=dim,
                activation=None if pre_norm else act_fn[act],
                kernel_initializer=initializer,
                kernel_regularizer=regularizer,
                bias_regularizer=None,
            )
            if norm == "bn":
                x = tf.layers.batch_normalization(x, training=is_train)
            elif norm == "bnr":
                x = x + tf.layers.batch_normalization(x, training=is_train)
            elif norm == "ln":
                x = LayerNorm(x).forward(x)
            if pre_norm and act_fn[act] is not None:
                x = act_fn[act](x)
            if drop > 0.0:
                x = tf.layers.dropout(x, rate=drop, training=is_train)
            if norm == "l2":
                x = tf.nn.l2_normalize(x, axis=-1)
            tf.add_to_collection(f"finder_debug/{debug_name}_layer_{i}", x)
    return x


def user_tower(mode, params, inputs, scope_name="user_tower"):
    x = tf.concat([inputs[name] for name in params.user_tower_inputs], axis=1)
    with tf.variable_scope(scope_name, reuse=tf.AUTO_REUSE):
        return dnn_layer(params.user_tower_layer, x, mode, "user_tower")


def item_tower(mode, params, inputs, scope_name="item_tower"):
    x = tf.concat([inputs[name] for name in params.item_tower_inputs], axis=1)
    with tf.variable_scope(scope_name, reuse=tf.AUTO_REUSE):
        return dnn_layer(params.item_tower_layer, x, mode, "item_tower")
