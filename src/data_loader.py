# Step 1: window loader (new file src/data_loader.py)

# # All three models need this,
# #  so it comes first. It reads 
# #  only the 18 frames a window needs, 
# #  never a whole day, and a window never crosses a file.

from pathlib import Path
import h5py
import numpy as np

T_IN, T_OUT = 12, 6
FRAMES_PER_DAY = 288


def list_days(split_dir):
    """All day files in a folder, sorted by date."""
    return sorted(Path(split_dir).glob("*_100m_bins.h5"))


def window_index(files, stride=1):
    """(file, start_frame) for every window that fits inside one day.
    288 - 18 + 1 = 271 start positions per day."""
    n_starts = FRAMES_PER_DAY - (T_IN + T_OUT) + 1
    return [(f, s) for f in files for s in range(0, n_starts, stride)]


def read_window(path, start, crop=None):
    """Raw window as stored. Returns x (12,H,W,3) and y (6,H,W,3).
    crop = (row0, row1, col0, col1) is optional, for fast debugging."""
    with h5py.File(path, "r") as f:
        w = f["array"][start:start + T_IN + T_OUT]
    if crop is not None:
        r0, r1, c0, c1 = crop
        w = w[:, r0:r1, c0:c1, :]
    return w[:T_IN], w[T_IN:]