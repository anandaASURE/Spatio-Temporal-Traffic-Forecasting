"""
diffusion.py -- Residual diffusion refiner on top of a FROZEN U-Net.

    residual  R = truth - P          (what the U-Net gets wrong)
    diffusion learns  p(R | P, last frames)
    final forecast  =  clip(P + R_sample, 0, 1)

Channel layout (same as the U-Net output / prep() target):
    0-5   = volume  +5..+30 min
    6-11  = speed   +5..+30 min
Conditioning (16 ch) = [P (12), last frame vol+spd (2), previous frame vol+spd (2)]
"""
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RES_SCALE = 4.0          # residual is multiplied by this so it has std ~ 0.3-0.5
N_FUT = 12               # 6 volume + 6 speed
COND_CH = 16             # P(12) + last(2) + prev(2)
H0, W0 = 495, 436        # real map size
HP, WP = 496, 448        # padded size (divisible by 8)


# ---------------- noise schedule (cosine) ----------------
def np_alpha_bar(t):
    t = np.asarray(t, dtype=np.float64)
    ab = np.cos((t + 0.008) / 1.008 * np.pi / 2.0) ** 2
    return np.clip(ab, 1e-4, 0.9999)


# ---------------- conditioning + crop sampling ----------------
def build_cond(P, x_raw):
    """P: (H,W,12) U-Net forecast, x_raw: (12,H,W,3) raw uint8 input frames."""
    last = x_raw[-1, ..., :2].astype(np.float32) / 255.0
    prev = x_raw[-2, ..., :2].astype(np.float32) / 255.0
    return np.concatenate([P.astype(np.float32), last, prev], axis=-1)


def sample_crops(x_raw, rng, crop=128, k=4, n_cand=48):
    """Pick k crop corners, biased towards crops that contain roads (uses INPUT frames only)."""
    occ = (x_raw[..., 0] > 0).any(axis=0)
    ii = np.pad(occ.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = occ.shape
    rs = rng.integers(0, H - crop + 1, n_cand)
    cs = rng.integers(0, W - crop + 1, n_cand)
    cnt = ii[rs + crop, cs + crop] - ii[rs, cs + crop] - ii[rs + crop, cs] + ii[rs, cs]
    p = cnt + 20.0
    p = p / p.sum()
    pick = rng.choice(n_cand, size=k, replace=False, p=p)
    return [(int(rs[i]), int(cs[i])) for i in pick]


# ---------------- training data (U-Net forecast computed on the fly) ----------------
class ResidualDiffusionData(keras.utils.PyDataset):
    def __init__(self, windows, unet, read_window, prep, steps_per_epoch=500,
                 win_per_batch=2, crops_per_win=4, crop=128, **kw):
        super().__init__(**kw)
        self.windows, self.unet = windows, unet
        self.read_window, self.prep = read_window, prep
        self.steps, self.wpb, self.cpw, self.crop = steps_per_epoch, win_per_batch, crops_per_win, crop

    def __len__(self):
        return self.steps

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        R_l, C_l, M_l = [], [], []
        for _ in range(self.wpb):
            f, s = self.windows[int(rng.integers(len(self.windows)))]
            x, y = self.read_window(f, s)
            X, Y = self.prep(x, y)
            P = np.asarray(self.unet.predict_on_batch(X[None]))[0]
            cond = build_cond(P, x)
            R = (Y[..., :N_FUT] - P) * RES_SCALE
            m = Y[..., N_FUT:2 * N_FUT]
            for r, c in sample_crops(x, rng, self.crop, self.cpw):
                sl = (slice(r, r + self.crop), slice(c, c + self.crop))
                R_l.append(R[sl]); C_l.append(cond[sl]); M_l.append(m[sl])
        x0 = np.stack(R_l).astype(np.float32)
        cond = np.stack(C_l).astype(np.float32)
        m = np.stack(M_l).astype(np.float32)
        B = len(x0)
        t = rng.uniform(0.001, 1.0, (B, 1, 1, 1))
        ab = np_alpha_bar(t)
        eps = rng.standard_normal(x0.shape)
        z = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps          # noisy residual
        v = np.sqrt(ab) * eps - np.sqrt(1 - ab) * x0          # what the network must predict
        y_pack = np.concatenate([v, 1.0 + 4.0 * m], axis=-1).astype(np.float32)
        return ({"z": z.astype(np.float32), "cond": cond, "t": t.reshape(B, 1).astype(np.float32)},
                y_pack)


def weighted_v_loss(y_true, y_pred):
    """y_true = [v target (12) | pixel weights (12)]."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    v, w = y_true[..., :N_FUT], y_true[..., N_FUT:2 * N_FUT]
    return tf.reduce_sum(w * tf.square(v - y_pred)) / (tf.reduce_sum(w) + 1e-6)


# ---------------- denoiser network ----------------
@keras.utils.register_keras_serializable(package="diff")
class TimeEmbedding(layers.Layer):
    def __init__(self, dim=128, **kw):
        super().__init__(**kw)
        self.dim = dim

    def call(self, t):
        t = tf.cast(t, tf.float32)
        half = self.dim // 2
        freqs = tf.exp(-math.log(10000.0) * tf.range(half, dtype=tf.float32) / half)
        ang = t * 1000.0 * freqs[None, :]
        return tf.concat([tf.sin(ang), tf.cos(ang)], axis=-1)

    def get_config(self):
        c = super().get_config()
        c.update(dim=self.dim)
        return c


def _res_block(x, ch, temb):
    h = layers.GroupNormalization(groups=8)(x)
    h = layers.Activation("swish")(h)
    h = layers.Conv2D(ch, 3, padding="same")(h)
    t = layers.Dense(ch)(layers.Activation("swish")(temb))
    h = h + layers.Reshape((1, 1, ch))(t)
    h = layers.GroupNormalization(groups=8)(h)
    h = layers.Activation("swish")(h)
    h = layers.Conv2D(ch, 3, padding="same")(h)
    if x.shape[-1] != ch:
        x = layers.Conv2D(ch, 1)(x)
    return x + h


def build_denoiser(base=32, temb_dim=128, cond_ch=COND_CH):
    z = keras.Input((None, None, N_FUT), name="z")
    c = keras.Input((None, None, cond_ch), name="cond")
    t = keras.Input((1,), name="t")

    te = TimeEmbedding(temb_dim, dtype="float32")(t)
    te = layers.Dense(temb_dim * 2, activation="swish")(te)
    te = layers.Dense(temb_dim * 2)(te)

    x = layers.Concatenate()([z, c])
    x = layers.Conv2D(base, 3, padding="same")(x)

    skips = []
    for m in (1, 2, 4):
        x = _res_block(x, base * m, te)
        x = _res_block(x, base * m, te)
        skips.append(x)
        x = layers.AveragePooling2D(2)(x)
    x = _res_block(x, base * 4, te)
    x = _res_block(x, base * 4, te)
    for m, s in zip((4, 2, 1), reversed(skips)):
        x = layers.UpSampling2D(2, interpolation="bilinear")(x)
        x = layers.Concatenate()([x, s])
        x = _res_block(x, base * m, te)
        x = _res_block(x, base * m, te)

    x = layers.Activation("swish")(layers.GroupNormalization(groups=8)(x))
    out = layers.Conv2D(N_FUT, 3, padding="same", dtype="float32",
                        kernel_initializer="zeros", name="v_out")(x)
    return keras.Model([z, c, t], out, name="denoiser")


# ---------------- sampling (DDIM) ----------------
def ddim_sample(denoiser, cond, steps=20, n=1, seed=None, noise_scale=1.0):
    """cond: (H,W,16) un-padded. Returns residual samples (n,H,W,12) in REAL units."""
    rng = np.random.default_rng(seed)
    H, W = cond.shape[:2]
    c = np.pad(cond[None], ((0, 0), (0, HP - H), (0, WP - W), (0, 0)))
    c = np.repeat(c, n, axis=0).astype(np.float32)
    z = (rng.standard_normal((n, HP, WP, N_FUT)) * noise_scale).astype(np.float32)
    ts = np.linspace(1.0, 0.0, steps + 1)
    x0 = None
    for i in range(steps):
        t, s = ts[i], ts[i + 1]
        ab_t, ab_s = float(np_alpha_bar(t)), float(np_alpha_bar(s))
        tt = np.full((n, 1), t, np.float32)
        v = np.asarray(denoiser([z, c, tt], training=False))
        x0 = np.sqrt(ab_t) * z - np.sqrt(1 - ab_t) * v
        x0 = np.clip(x0, -RES_SCALE, RES_SCALE)
        eps = (z - np.sqrt(ab_t) * x0) / np.sqrt(1 - ab_t)
        z = (np.sqrt(ab_s) * x0 + np.sqrt(1 - ab_s) * eps).astype(np.float32)
    return x0[:, :H, :W] / RES_SCALE


def refine(unet, denoiser, X, x_raw, n=3, steps=20, seed=0, noise_scale=1.0):
    P = np.asarray(unet.predict_on_batch(X[None]))[0]
    R = ddim_sample(denoiser, build_cond(P, x_raw), steps=steps, n=n, seed=seed, noise_scale=noise_scale)
    return P, np.clip(P[None] + R, 0.0, 1.0)


# ---------------- training helpers ----------------
class EMACallback(keras.callbacks.Callback):
    """Keeps a moving average of the weights (gives better samples than raw weights).
    After every epoch the EMA weights are written to `path`."""
    def __init__(self, path, decay=0.999):
        super().__init__()
        self.path, self.decay, self.shadow, self.n = str(path), decay, None, 0

    def on_train_begin(self, logs=None):
        self.shadow = [np.array(w, dtype=np.float32) for w in self.model.get_weights()]

    def on_train_batch_end(self, batch, logs=None):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for s, w in zip(self.shadow, self.model.get_weights()):
            s *= d
            s += (1.0 - d) * w

    def on_epoch_end(self, epoch, logs=None):
        backup = self.model.get_weights()
        self.model.set_weights(self.shadow)
        self.model.save_weights(self.path)
        self.model.set_weights(backup)


class TimeLimit(keras.callbacks.Callback):
    def __init__(self, minutes):
        super().__init__()
        self.limit = minutes * 60.0

    def on_train_begin(self, logs=None):
        import time
        self.t0 = time.time()

    def on_train_batch_end(self, batch, logs=None):
        import time
        if time.time() - self.t0 > self.limit:
            print(f"\nTime limit of {self.limit/60:.0f} min reached - stopping.")
            self.model.stop_training = True