import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return layers.Conv2D(f, 3, padding="same", activation="relu")(x)

# Helper function to distribute the block over time cleanly
def time_distributed_conv_block(x, f):
    x = layers.TimeDistributed(layers.Conv2D(f, 3, padding="same", activation="relu"))(x)
    return layers.TimeDistributed(layers.Conv2D(f, 3, padding="same", activation="relu"))(x)

def build_convgru(h=495, w=436, t_in=12, c_in=6, c_out=12, base=16):
    inp = layers.Input((t_in, h, w, c_in))
    
    # Pad: 495x436 -> 496x448
    x = layers.TimeDistributed(layers.ZeroPadding2D(((0, 1), (0, 12))))(inp)
    
    # Encoder with corrected filter arguments and time distribution
    e1 = time_distributed_conv_block(x, base)
    
    x2 = layers.TimeDistributed(layers.MaxPooling2D())(e1)
    e2 = time_distributed_conv_block(x2, base * 2)
    
    x3 = layers.TimeDistributed(layers.MaxPooling2D())(e2)
    e3 = time_distributed_conv_block(x3, base * 4)
    
    x4 = layers.TimeDistributed(layers.MaxPooling2D())(e3)
    e4 = time_distributed_conv_block(x4, base * 8)