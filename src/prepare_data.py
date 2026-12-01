"""Reusable data-preparation helpers. Original HDF5 files are only read, never modified."""
from pathlib import Path
from collections import defaultdict
import datetime as dt
import random
import shutil
import re

import h5py
import pandas as pd

DATE_RE = re.compile(r"^(\d{8})")


def find_split_files(data_dir, city, split):
    """All .h5 files whose *directory* path has a part containing both city and split
    (e.g. 'Berlin_training'). The parent folder 'Berlin_2018' is not enough on its own,
    so splits and cities cannot be mixed up."""
    city, split = city.lower(), split.lower()
    matches = []
    for path in Path(data_dir).rglob("*.h5"):
        dirs = [p.lower() for p in path.relative_to(data_dir).parent.parts]
        if any(d.endswith("_sampled") for d in dirs):      # never re-find our own copies
            continue
        if any(city in d and split in d for d in dirs):
            matches.append(path)
    return sorted(matches)


def file_date(path):
    m = DATE_RE.match(Path(path).name)
    if not m:
        raise ValueError(f"No YYYYMMDD prefix in {path}")
    return dt.datetime.strptime(m.group(1), "%Y%m%d").date()


def check_files(files, expected_frames=288, key="array"):
    """Read only the shape of each file. Returns (good_files, report DataFrame)."""
    rows = []
    for p in files:
        with h5py.File(p, "r") as f:
            shape = f[key].shape if key in f else None
        rows.append({"path": Path(p), "shape": shape,
                     "ok": shape is not None and shape[0] == expected_frames})
    report = pd.DataFrame(rows)
    return [r.path for r in report.itertuples() if r.ok], report


def sample_files(files, n, seed=42):
    """Reproducible sample of n files, balanced over weekdays (Mon..Sun) and spread over
    the calendar. Rationale: traffic has a weekly cycle, so every weekday should appear
    about equally often. Remaining slots go to randomly chosen weekdays."""
    files = sorted(Path(p) for p in files)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n >= len(files):
        return files
    rng = random.Random(seed)
    by_wd = defaultdict(list)
    for p in files:
        by_wd[file_date(p).weekday()].append(p)

    base, extra = divmod(n, 7)
    extra_days = set(rng.sample(range(7), extra))
    chosen, leftovers = [], 0
    for wd in range(7):
        want = base + (1 if wd in extra_days else 0)
        pool = sorted(by_wd[wd])
        take = min(want, len(pool))
        leftovers += want - take
        # evenly spaced picks through the year, random start -> spreads over seasons
        if take:
            step = len(pool) / take
            off = rng.random() * step
            idx = sorted({min(int(off + i * step), len(pool) - 1) for i in range(take)})
            picked = [pool[i] for i in idx]
            chosen += picked
            by_wd[wd] = [p for p in pool if p not in picked]
    if leftovers or len(chosen) < n:
        rest = sorted(p for wd in by_wd.values() for p in wd if p not in chosen)
        chosen += rng.sample(rest, min(n - len(chosen), len(rest)))
    return sorted(chosen)


def save_manifest(files, output_path, project_root, city, split, seed=None):
    project_root = Path(project_root).resolve()
    rows = []
    for p in files:
        d = file_date(p)
        rows.append({"city": city, "split": split, "filename": Path(p).name,
                     "date": d.isoformat(), "weekday": d.strftime("%a"),
                     "relative_path": str(Path(p).resolve().relative_to(project_root)),
                     "seed": seed})
    df = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def inspect_h5(file_path):
    info = {}
    with h5py.File(file_path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                info[name] = {"shape": obj.shape, "dtype": str(obj.dtype)}
        f.visititems(visit)
    return info


def copy_sampled(files, dest_dir, dry_run=False):
    """Copy selected files into dest_dir (originals untouched). Skips a file if a copy of
    identical size already exists, and verifies the size after copying.
    Returns list of destination paths."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for src in files:
        src = Path(src)
        dst = dest_dir / src.name
        if not dry_run:
            if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
                shutil.copy2(src, dst)
            if dst.stat().st_size != src.stat().st_size:
                raise IOError(f"Size mismatch after copying {src} -> {dst}")
        out.append(dst)
    return out