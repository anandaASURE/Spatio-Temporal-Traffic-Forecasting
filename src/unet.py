import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from data_loader import read_window
from preprocess import prep


def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return layers.Conv2D(f, 3, padding="same", activation="relu")(x)


def build_unet(h=495, w=436, c_in=72, c_out=12, base=16):
    inp = layers.Input((h, w, c_in))
    x = layers.ZeroPadding2D(((0, 1), (0, 12)))(inp)           # 495x436 -> 496x448
    e1 = conv_block(x, base)
    e2 = conv_block(layers.MaxPooling2D()(e1), base * 2)
    e3 = conv_block(layers.MaxPooling2D()(e2), base * 4)
    e4 = conv_block(layers.MaxPooling2D()(e3), base * 8)
    #====================================================
    b  = conv_block(layers.MaxPooling2D()(e4), base * 16)
    #====================================================
    d4 = conv_block(layers.Concatenate()([layers.UpSampling2D()(b),  e4]), base * 8)
    d3 = conv_block(layers.Concatenate()([layers.UpSampling2D()(d4), e3]), base * 4)
    d2 = conv_block(layers.Concatenate()([layers.UpSampling2D()(d3), e2]), base * 2)
    d1 = conv_block(layers.Concatenate()([layers.UpSampling2D()(d2), e1]), base)
    out = layers.Conv2D(c_out, 1, activation="sigmoid")(d1)
    out = layers.Cropping2D(((0, 1), (0, 12)))(out)            # back to 495x436
    return Model(inp, out, name="unet")


def masked_mae(y_true, y_pred):
    tgt, m = y_true[..., :12], y_true[..., 12:]
    return tf.reduce_sum(tf.abs(tgt - y_pred) * m) / (tf.reduce_sum(m) + 1e-6)


def make_dataset(idx, batch=4, shuffle=True):
    def gen():
        order = np.random.permutation(len(idx)) if shuffle else range(len(idx))
        for i in order:
            f, s = idx[i]
            x, y = read_window(f, s)
            yield prep(x, y)
    spec = (tf.TensorSpec((495, 436, 72), tf.float32),
            tf.TensorSpec((495, 436, 24), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=spec) \
                          .batch(batch).prefetch(2)