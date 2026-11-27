"""Optional causal model features from the remaining BIG IDEAs Lab source fields."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import glucose_data5 as gd


ACC_AXES = ("acc_x", "acc_y", "acc_z")
NUTRIENTS = ("dietary_fiber", "sugar", "protein", "total_fat")
SENSOR_FEATURES = ["bvp_mean", "bvp_std", "ibi_mean", "ibi_std", "ibi_rmssd",
                   *[f"{axis}_{stat}" for axis in ACC_AXES for stat in ("mean", "std")], "activity_std"]
QUALITY_FEATURES = ["bvp_observations", "ibi_observations", "acc_observations"]
NUTRIENT_FEATURES = [f"{col}_{minutes}m" for col in NUTRIENTS for minutes in (30, 120)]
EXTENDED_FEATURES = SENSOR_FEATURES + QUALITY_FEATURES + NUTRIENT_FEATURES + ["study_gender_female"]
BASELINE_LAB_FEATURE = "baseline_hba1c"


def aggregate_bins(path, grid, signals, *, magnitude=False, ibi=False):
    """Stream raw readings into right-closed five-minute bins, keeping memory bounded."""
    names = [*signals, "activity"] if magnitude else list(signals)
    sums = np.zeros((len(grid), len(names)))
    squares = np.zeros_like(sums)
    counts = np.zeros(len(grid), dtype=np.int64)
    pair_squares = np.zeros(len(grid))
    pair_counts = np.zeros(len(grid), dtype=np.int64)
    if path.is_file():
        delta = pd.Timedelta(gd.FREQ).value
        left = grid[0].value - delta
        previous_ns, previous_value = None, None
        with pd.read_csv(path, skipinitialspace=True, chunksize=750_000) as reader:
            for chunk in reader:
                chunk.columns = chunk.columns.str.strip().str.lower()
                time_col = gd._find_time_col(chunk, ["datetime", "datatime", "timestamp", "time"])
                if time_col is None or not set(signals).issubset(chunk.columns):
                    raise ValueError(f"Unrecognized wearable columns in {path.name}")
                ts = gd._parse_time_column(chunk[time_col], base_time=grid[0])
                keep = (ts > pd.Timestamp(left)) & (ts <= grid[-1])
                xyz = chunk.loc[keep, list(signals)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(xyz).all(axis=1)
                if ibi:
                    finite &= xyz[:, 0] > 0
                times = pd.DatetimeIndex(ts[keep]).as_unit("ns").asi8[finite]
                if times.size == 0:
                    continue
                bins = (times - left - 1) // delta
                values = xyz[finite]
                if magnitude:
                    values = np.column_stack((values, np.linalg.norm(values, axis=1)))
                counts += np.bincount(bins, minlength=len(grid))
                for col in range(values.shape[1]):
                    signal = values[:, col]
                    sums[:, col] += np.bincount(bins, weights=signal, minlength=len(grid))
                    squares[:, col] += np.bincount(bins, weights=signal ** 2, minlength=len(grid))
                if ibi:
                    if previous_ns is None:
                        previous_ns, previous_value = times[0], values[0, 0]
                    gaps = np.diff(times, prepend=previous_ns)
                    differences = np.diff(values[:, 0], prepend=previous_value)
                    adjacent = (gaps > 0) & (gaps <= 3_000_000_000)
                    adjacent &= (times - gaps - left - 1) // delta == bins
                    pair_squares += np.bincount(bins[adjacent], weights=differences[adjacent] ** 2, minlength=len(grid))
                    pair_counts += np.bincount(bins[adjacent], minlength=len(grid))
                    previous_ns, previous_value = times[-1], values[-1, 0]
    mean = np.divide(sums, counts[:, None], where=counts[:, None] > 0, out=np.full_like(sums, np.nan))
    mean_square = np.divide(squares, counts[:, None], where=counts[:, None] > 0,
                            out=np.full_like(squares, np.nan))
    std = np.sqrt(np.maximum(mean_square - mean ** 2, 0))
    result = {f"{name}_{stat}": values[:, i] for i, name in enumerate(names)
              for stat, values in (("mean", mean), ("std", std))}
    if ibi:
        result["ibi_rmssd"] = np.sqrt(np.divide(pair_squares, pair_counts, where=pair_counts > 0,
                                                out=np.full_like(pair_squares, np.nan)))
    return pd.DataFrame(result, index=grid), counts


def _subject_features(folder, subject, grid, cache_dir, use_cache, refresh_cache):
    source = folder / subject
    paths = {kind: source / f"{kind}_{subject}.csv" for kind in ("BVP", "IBI", "ACC", "Food_Log")}
    stamp = (tuple((str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else str(p)
                   for p in paths.values()), grid.index[0], grid.index[-1], len(grid))
    key = hashlib.sha256(repr(stamp).encode()).hexdigest()[:16]
    cache = cache_dir / f"full_features_v1_{subject}_{key}.parquet"
    if use_cache and not refresh_cache and cache.is_file():
        features = pd.read_parquet(cache)
        if features.index.equals(grid.index):
            return features

    bvp, bvp_count = aggregate_bins(paths["BVP"], grid.index, ("bvp",))
    ibi, ibi_count = aggregate_bins(paths["IBI"], grid.index, ("ibi",), ibi=True)
    acc, acc_count = aggregate_bins(paths["ACC"], grid.index, ACC_AXES, magnitude=True)
    features = pd.concat([bvp, ibi, acc.drop(columns="activity_mean")], axis=1)
    features[QUALITY_FEATURES] = np.column_stack((bvp_count, ibi_count, acc_count))
    # Follow the same meal-log availability rule as the base grid.
    if grid["meal_event"].notna().any():
        meals = gd._load_food_events(paths["Food_Log"], extra_nutrients=NUTRIENTS)
        meal_ns = pd.DatetimeIndex(meals["meal_time"]).as_unit("ns").asi8
        grid_ns = grid.index.as_unit("ns").asi8
        for col in NUTRIENTS:
            for minutes in (30, 120):
                features[f"{col}_{minutes}m"] = gd._rolling_event_sum(grid_ns, meal_ns, meals[col].to_numpy(), minutes)
    else:
        features[NUTRIENT_FEATURES] = np.nan
    if use_cache:
        with NamedTemporaryFile(dir=cache_dir, suffix=".parquet", delete=False) as file:
            temporary = Path(file.name)
        try:
            features.to_parquet(temporary)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    return features


def add_full_features(folder, grids, cache_dir, use_cache=True, refresh_cache=False, baseline_labs=False):
    folder, cache_dir = Path(folder), Path(cache_dir)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    demographics = folder / "Demographics.csv"
    demo = pd.read_csv(demographics, dtype={"ID": str}) if demographics.is_file() else pd.DataFrame()
    if not demo.empty:
        demo.index = demo["ID"].str.zfill(3)
        if not demo.index.is_unique:
            raise ValueError("Demographics.csv contains duplicate participant IDs")

    def enrich(item):
        subject, grid = item
        features = _subject_features(folder, subject, grid, cache_dir, use_cache, refresh_cache)
        row = demo.loc[subject] if subject in demo.index else {}
        features["study_gender_female"] = {"FEMALE": 1.0, "MALE": 0.0}.get(row.get("Gender"), np.nan)
        if baseline_labs:
            features[BASELINE_LAB_FEATURE] = pd.to_numeric(row.get("HbA1c", np.nan), errors="coerce")
        print(f"Extended wearable and meal features ready for {subject}", flush=True)
        return subject, grid.join(features)

    with ThreadPoolExecutor(max_workers=2) as workers:
        return dict(workers.map(enrich, grids.items()))
