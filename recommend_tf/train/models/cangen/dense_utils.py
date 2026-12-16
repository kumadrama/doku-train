"""Finder cangen Dense and tower functions, with private debug dependencies removed."""

import tensorflow.compat.v1 as tf


def dnn_layer(layer, x, mode, debug_name):
    # Finder cangen order: Dense(activation) then normalization. The supported
    # first-version path explicitly has no normalization or dropout.
    act_fn = {"relu": tf.nn.relu, "": None}
    initializer = tf.keras.initializers.VarianceScaling()
    regs = layer["regs"]
    regularizer = tf.keras.regularizers.L1L2(l1=regs[0], l2=regs[1]) if regs else None
    for i, (dim, act) in enumerate(zip(layer["dims"], layer["acts"])):
        with tf.variable_scope(f"layer_{i}", reuse=tf.AUTO_REUSE):
            x = tf.layers.dense(
                x,
                units=dim,
                activation=act_fn[act],
                kernel_initializer=initializer,
                kernel_regularizer=regularizer,
                bias_regularizer=None,
            )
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
