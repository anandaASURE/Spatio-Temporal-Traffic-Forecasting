
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_convlstm(h=495, w=436, t_in=12, c_in=6, c_out=12, filters=16):
    """
    Input:  (batch, 12, 495, 436, 6)
    Output: (batch, 495, 436, 12)
    Predicts volume and speed for the next 6 frames.
    """
    inp = layers.Input((t_in, h, w, c_in))

    # Pad spatial dimensions so they divide cleanly through pooling.
    x = layers.TimeDistributed(
        layers.ZeroPadding2D(((0, 1), (0, 12)))
    )(inp)  # (batch, 12, 496, 448, 6)

    x = layers.ConvLSTM2D(
        filters, 3, padding="same",
        return_sequences=True, activation="tanh"
    )(x)

    x = layers.ConvLSTM2D(
        filters, 3, padding="same",
        return_sequences=False, activation="tanh"
    )(x)

    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(c_out, 1, activation="sigmoid")(x)
    out = layers.Cropping2D(((0, 1), (0, 12)))(out)

    return Model(inp, out, name="convlstm")


def masked_mae(y_true, y_pred):
    tgt, m = y_true[..., :12], y_true[..., 12:]
    return tf.reduce_sum(tf.abs(tgt - y_pred) * m) / (
        tf.reduce_sum(m) + 1e-6
    )
