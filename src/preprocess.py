import numpy as np

HEAD_CODES = (1, 85, 170, 255)

def prep(x, y):
    """x: (12,H,W,3) raw, y: (6,H,W,3) raw.
    Returns X (H,W,72)  = 12 frames x [volume, speed, 4 one-hot heading]
            Y (H,W,24)  = [volume x6, speed x6, mask x6, mask x6]
    Values scaled by /255. Mask = volume > 0 in the target frames."""
    vol = x[..., 0].astype(np.float32) / 255.0
    spd = x[..., 1].astype(np.float32) / 255.0
    head = np.stack([(x[..., 2] == c) for c in HEAD_CODES], axis=-1).astype(np.float32)
    feat = np.concatenate([vol[..., None], spd[..., None], head], axis=-1)   # (12,H,W,6)
    X = np.transpose(feat, (1, 2, 0, 3)).reshape(x.shape[1], x.shape[2], -1)  # (H,W,72)

    yv = y[..., 0].astype(np.float32) / 255.0
    ys = y[..., 1].astype(np.float32) / 255.0
    m = (y[..., 0] > 0).astype(np.float32)
    Y = np.transpose(np.concatenate([yv, ys, m, m], axis=0), (1, 2, 0))       # (H,W,24)
    return X, Y