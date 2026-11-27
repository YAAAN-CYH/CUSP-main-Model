"""
glucose_data4.py - 多模态数据加载与滑窗（支持 EDA/TEMP/进食日志，因果时间对齐）
"""

from __future__ import annotations

import glob
import hashlib
import os
import pickle
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
FREQ = "5min"
STEPS_PER_HOUR = 12
L_DEFAULT = 24
H_DEFAULT = 6
SPLIT_RATIOS = (0.70, 0.15, 0.15)
MAX_INPUT_MISSING = 0.20
OUT_OF_RANGE_MAP = {"low": 40.0, "high": 400.0}

# 第一版进食特征：只使用时间、碳水和热量，不使用杂乱的文本/单位字段。
MEAL_FEATURES = [
    "meal_event",
    "carb_30m",
    "carb_120m",
    "calorie_120m",
    "minutes_since_meal",
]
MEAL_TIME_CAP_MIN = 360.0  # 距离上次进食超过 6h 时统一截断为 360min

# 预处理缓存目录（存放 load_all_patient_grids 的结果）
CACHE_DIR = ".cache_grids"


# ----------------------------------------------------------------------------
# 0. 预处理缓存工具
# ----------------------------------------------------------------------------
def _compute_folder_fingerprint(folder: str) -> str:
    """
    基于所有相关 CSV 文件的路径、大小、修改时间（外加 FREQ 配置）算一个指纹。

    只要任何一个原始文件被新增/修改/删除，指纹就会变化，缓存自动失效，
    不需要用户手动清理；数据没变时则直接命中缓存。
    """
    patient_folders = sorted(glob.glob(os.path.join(folder, "[0-9][0-9][0-9]")))
    items = []
    for pf in patient_folders:
        if not os.path.isdir(pf):
            continue
        for fp in sorted(glob.glob(os.path.join(pf, "*.csv"))):
            st = os.stat(fp)
            items.append(f"{fp}:{st.st_size}:{int(st.st_mtime)}")
    key_str = "|".join(items) + f"|FREQ={FREQ}"
    return hashlib.md5(key_str.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------
# 1. 读取 Dexcom
# ----------------------------------------------------------------------------
def _find_col(columns, *keywords) -> str:
    for c in columns:
        low = str(c).strip().lower()
        if all(k in low for k in keywords):
            return c
    raise KeyError(f"找不到包含 {keywords} 的列，实际列名: {list(columns)}")


def load_dexcom_csv(path: str, patient_id: str | None = None) -> pd.DataFrame:
    if patient_id is None:
        m = re.search(r"(\d{3})", os.path.basename(path))
        patient_id = m.group(1) if m else os.path.basename(path)

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    ts_col = _find_col(df.columns, "timestamp")
    gv_col = _find_col(df.columns, "glucose", "value")
    et_col = _find_col(df.columns, "event", "type")

    is_egv = df[et_col].astype(str).str.strip().str.upper() == "EGV"
    df = df.loc[is_egv].copy()

    df["ts"] = pd.to_datetime(df[ts_col], errors="coerce")
    raw = df[gv_col].astype(str).str.strip()
    normalized = raw.str.lower().map(OUT_OF_RANGE_MAP)
    df["glucose"] = np.where(
        normalized.notna(), normalized, pd.to_numeric(raw, errors="coerce")
    ).astype(float)

    df = df.dropna(subset=["ts"]).sort_values("ts")
    df["pid"] = str(patient_id)
    return df[["pid", "ts", "glucose"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. 核心：按 Dexcom 5 分钟时间轴对齐高频多模态数据
# ----------------------------------------------------------------------------
def _parse_offset(s):
    """将 '28:50.0' 或 'HH:MM:SS' 转为 Timedelta（仅保留旧数据兼容）。"""
    s = str(s).strip()
    parts = s.split(":")
    if len(parts) == 2:  # MM:SS.s
        return pd.Timedelta(minutes=int(parts[0]), seconds=float(parts[1]))
    if len(parts) == 3:  # HH:MM:SS.s
        return pd.Timedelta(hours=int(parts[0]), minutes=int(parts[1]), seconds=float(parts[2]))
    return pd.Timedelta(seconds=float(s))


def _read_flexible_csv(filepath):
    """读取逗号或制表符分隔文件，并统一列名。"""
    try:
        df = pd.read_csv(filepath, skipinitialspace=True)
        # 某些“CSV”实际是 tab 分隔，读出来会只有一列。
        if df.shape[1] == 1:
            df_tab = pd.read_csv(filepath, sep="\t", skipinitialspace=True)
            if df_tab.shape[1] > 1:
                df = df_tab
    except Exception:
        df = pd.read_csv(filepath, sep="\t", skipinitialspace=True)
    df.columns = df.columns.str.strip().str.lower()
    return df


def _parse_time_column(series, base_time=None):
    """
    解析传感器时间列。

    重要：若文件已经包含完整绝对时间（例如 2020/2/21 9:19:06），
    直接使用该绝对时间，绝不会再把它平移到 Dexcom 的起始时刻。
    只有旧式纯 offset（如 28:50.0）才会使用 base_time。
    """
    s = series.astype(str).str.strip()
    nonempty = s[s.ne("") & s.ne("nan")]
    if nonempty.empty:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    sample = nonempty.iloc[0]
    looks_absolute = any(token in sample for token in ("/", "-", "T"))

    if looks_absolute:
        # pandas >= 2 支持 mixed；旧版本自动退回普通解析。
        try:
            parsed = pd.to_datetime(s, format="mixed", errors="coerce")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(s, errors="coerce")
        return pd.Series(parsed, index=series.index)

    # 兼容纯 offset 时间。用户当前数据为绝对 datetime，不会走这里。
    try:
        deltas = s.apply(_parse_offset)
    except Exception:
        try:
            parsed = pd.to_datetime(s, format="mixed", errors="coerce")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(s, errors="coerce")
        return pd.Series(parsed, index=series.index)

    if base_time is None:
        return deltas
    return base_time + deltas


def _find_time_col(df: pd.DataFrame, candidates=None):
    if candidates is None:
        candidates = ["datetime", "datatime", "timestamp", "time"]
    for cand in candidates:
        if cand in df.columns:
            return cand
    return None


def make_glucose_grid(df_dex: pd.DataFrame, freq: str = FREQ,
                      causal: bool = False) -> pd.Series:
    """
    以第一条 Dexcom 的真实 timestamp 为锚点建立规则 5 分钟时间轴。

    例如第一条为 11:08:36，则网格为
    11:08:36, 11:13:36, 11:18:36, ...，不会 round 到 11:10:00。
    对少量采样抖动仅允许在半个采样周期内做 nearest 匹配；真正缺失的
    Dexcom 点仍保持 NaN。
    """
    if df_dex.empty:
        raise ValueError("Dexcom 数据为空，无法建立时间轴")

    s = df_dex.dropna(subset=["ts"]).set_index("ts")["glucose"].astype(float).sort_index()
    if s.empty:
        raise ValueError("Dexcom 没有有效 timestamp")

    # 极少数完全相同 timestamp 的重复值先取均值，保证索引唯一。
    s = s.groupby(level=0).mean().sort_index()
    delta = pd.Timedelta(freq)
    start = s.index.min()
    end = s.index.max()
    if causal:
        # Offset the grid so normal sampling jitter does not hide the newest reading.
        start += pd.Timedelta("1min")
        full_grid = pd.date_range(start, end + delta, freq=delta)
        glucose = s.dropna().reindex(full_grid, method="ffill", tolerance=min(pd.Timedelta("2min"), delta / 2))
        return glucose.rename("glucose")
    full_grid = pd.date_range(start=start, end=end, freq=delta)

    # Dexcom 理论上 5 分钟一次；这里仅容忍 < 2.5 分钟的时间抖动，绝不跨一个周期填补缺失。
    tolerance = delta / 2
    glucose_series = s.reindex(full_grid, method="nearest", tolerance=tolerance)
    glucose_series.name = "glucose"
    return glucose_series


def _aggregate_sensor_to_grid(
    filepath: str | None,
    value_col: str,
    full_grid: pd.DatetimeIndex,
    freq: str = FREQ,
    time_col_candidates=None,
    base_time=None,
    sensor_name: str | None = None,
) -> pd.Series:
    """
    将高频传感器聚合到 Dexcom 网格。

    对每个 Dexcom 时刻 t，仅使用 (t-5min, t] 内已经发生的传感器记录并取均值，
    因此不会使用 t 之后的未来信息。传感器早于 Dexcom 开始记录完全没问题；
    只截取与建模时间轴相关的部分。
    """
    name = sensor_name or value_col
    empty = pd.Series(index=full_grid, dtype=float, name=value_col)
    if filepath is None or not os.path.exists(filepath):
        return empty

    df = _read_flexible_csv(filepath)
    time_col = _find_time_col(df, time_col_candidates)
    if time_col is None:
        print(f"警告：{filepath} 缺少 datetime/timestamp/time 列，跳过 {name}。")
        return empty
    if value_col not in df.columns:
        print(f"警告：{filepath} 缺少列 '{value_col}'，跳过 {name}。")
        return empty

    df = df[[time_col, value_col]].copy()
    df["abs_time"] = _parse_time_column(df[time_col], base_time=base_time)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["abs_time", value_col]).sort_values("abs_time")
    if df.empty:
        print(f"警告：{filepath} 没有可解析的 {name} 数据。")
        return empty

    delta = pd.Timedelta(freq)
    left = full_grid[0] - delta
    right = full_grid[-1]
    overlap = df.loc[(df["abs_time"] > left) & (df["abs_time"] <= right), ["abs_time", value_col]].copy()
    if overlap.empty:
        print(
            f"警告：{name} 与 Dexcom 时间范围没有重叠："
            f"sensor={df['abs_time'].min()} ~ {df['abs_time'].max()}, "
            f"Dexcom={full_grid[0]} ~ {full_grid[-1]}"
        )
        return empty

    # 向量化地把任意 sensor timestamp 映射到其“右端 Dexcom bin”：(t-5min, t] -> t。
    freq_ns = int(delta.value)
    anchor_ns = int(full_grid[0].value)
    sensor_ns = pd.DatetimeIndex(overlap["abs_time"]).as_unit("ns").asi8
    diff_ns = sensor_ns - anchor_ns
    bin_idx = np.floor_divide(diff_ns + freq_ns - 1, freq_ns)
    endpoint_ns = anchor_ns + bin_idx * freq_ns
    overlap["grid_time"] = pd.to_datetime(endpoint_ns)

    aggregated = overlap.groupby("grid_time", sort=True)[value_col].mean()
    out = aggregated.reindex(full_grid).astype(float)
    out.name = value_col
    return out


def _aggregate_acc_to_grid(
    filepath: str | None,
    full_grid: pd.DatetimeIndex,
    freq: str = FREQ,
    base_time=None,
) -> pd.Series:
    """ACC 三轴先计算 magnitude=sqrt(x^2+y^2+z^2)，再对前 5 分钟取均值。"""
    empty = pd.Series(index=full_grid, dtype=float, name="activity")
    if filepath is None or not os.path.exists(filepath):
        return empty

    sep = ","
    header = pd.read_csv(filepath, sep=sep, skipinitialspace=True, nrows=0)
    if len(header.columns) == 1:
        sep = "\t"
        header = pd.read_csv(filepath, sep=sep, skipinitialspace=True, nrows=0)
    raw_columns = dict(zip(header.columns.str.strip().str.lower(), header.columns))
    header.columns = list(raw_columns)
    time_col = _find_time_col(header, ["datetime", "datatime", "timestamp", "time", "offset"])
    if time_col is None:
        print(f"警告：{filepath} 缺少时间列，跳过 ACC。")
        return empty

    def axis_col(axis):
        preferred = [f"acc_{axis}", f"acc{axis}", axis]
        for c in preferred:
            if c in header.columns:
                return c
        for c in header.columns:
            low = c.lower()
            if axis in low and "acc" in low:
                return c
        return None

    x_col, y_col, z_col = axis_col("x"), axis_col("y"), axis_col("z")
    if x_col is None or y_col is None or z_col is None:
        print(f"警告：{filepath} 未找到完整 ACC 三轴，实际列: {list(header.columns)}")
        return empty

    delta = pd.Timedelta(freq)
    left = full_grid[0] - delta
    right = full_grid[-1]
    axes = [x_col, y_col, z_col]
    sums = np.zeros(len(full_grid))
    counts = np.zeros(len(full_grid), dtype=np.int64)
    # ACC CSVs can exceed 1 GB. Combine per-bin sums and counts across chunks.
    with pd.read_csv(filepath, sep=sep, skipinitialspace=True, chunksize=1_000_000,
                     usecols=[raw_columns[c] for c in [time_col, *axes]]) as chunks:
        for chunk in chunks:
            chunk.columns = chunk.columns.str.strip().str.lower()
            times = _parse_time_column(chunk[time_col], base_time=base_time)
            valid = (times > left) & (times <= right)
            xyz = chunk.loc[valid, axes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(xyz).all(axis=1)
            time_ns = pd.DatetimeIndex(times[valid]).as_unit("ns").asi8[finite]
            bin_idx = (time_ns - left.value - 1) // delta.value
            activity = np.linalg.norm(xyz[finite], axis=1)
            sums += np.bincount(bin_idx, weights=activity, minlength=len(full_grid))
            counts += np.bincount(bin_idx, minlength=len(full_grid))
    if not counts.any():
        print(f"警告：{filepath} 在 Dexcom 时间范围内没有有效 ACC 数据。")
    values = np.divide(sums, counts, out=np.full(len(full_grid), np.nan), where=counts > 0)
    return pd.Series(values, index=full_grid, name="activity")



def _empty_meal_features(full_grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Food log 缺失/无法解析时返回全 NaN，避免把“没有日志”误当成“没有进食”。"""
    return pd.DataFrame(
        np.nan,
        index=full_grid,
        columns=MEAL_FEATURES,
        dtype=float,
    )


def _load_food_events(filepath: str | None, extra_nutrients=()) -> pd.DataFrame:
    """
    读取 Food_Log_XXX.csv，并把同一 time_begin 的多条食物记录合并成一次进食事件。

    第一版只保留：
      - meal_time
      - total_carb (g)
      - calorie (kcal)

    对同一顿饭的多条记录求和。若某顿饭中任一条记录的目标营养字段缺失，
    该顿饭对应的营养总量记为 NaN，而不是错误地把缺失当作 0。
    """
    if filepath is None or not os.path.exists(filepath):
        return pd.DataFrame(columns=["meal_time", "total_carb", "calorie"])

    df = _read_flexible_csv(filepath)
    if len(df.columns) == 11 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", df.columns[0]):
        # PhysioNet 1.1.3 includes a headerless food log with no time_end column.
        df = pd.read_csv(filepath, header=None, usecols=[2, 7, 8])
        df.columns = ["time_begin", "calorie", "total_carb"]
    if df.empty:
        return pd.DataFrame(columns=["meal_time", "total_carb", "calorie"])

    # 优先使用 time_begin；若没有，则尝试完整 datetime/timestamp，最后才拼 date + time。
    time_col = None
    for cand in ("time_begin", "datetime", "datatime", "timestamp"):
        if cand in df.columns:
            time_col = cand
            break

    if time_col is not None:
        try:
            meal_time = pd.to_datetime(df[time_col], format="mixed", errors="coerce")
        except (TypeError, ValueError):
            meal_time = pd.to_datetime(df[time_col], errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        combined = df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip()
        try:
            meal_time = pd.to_datetime(combined, format="mixed", errors="coerce")
        except (TypeError, ValueError):
            meal_time = pd.to_datetime(combined, errors="coerce")
    else:
        raise ValueError(
            f"{filepath} 中找不到进食时间列；需要 time_begin，或 date + time。"
        )

    required = ["total_carb", "calorie"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{filepath} 缺少进食特征所需列 {missing}，实际列: {list(df.columns)}"
        )

    nutrients = [*required, *extra_nutrients]
    work = pd.DataFrame({"meal_time": meal_time,
                         **{col: pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
                            for col in nutrients}}).dropna(subset=["meal_time"])

    if work.empty:
        return pd.DataFrame(columns=["meal_time", "total_carb", "calorie"])

    def strict_sum(s: pd.Series) -> float:
        # 如果这一顿饭中的某个 food item 没有营养值，不把它偷偷当成 0。
        if s.isna().any():
            return float("nan")
        return float(s.sum())

    meals = (
        work.groupby("meal_time", as_index=False, sort=True)
        .agg({col: strict_sum for col in nutrients})
        .sort_values("meal_time")
        .reset_index(drop=True)
    )
    return meals


def _rolling_event_sum(
    grid_ns: np.ndarray,
    event_ns: np.ndarray,
    values: np.ndarray,
    window_min: float,
) -> np.ndarray:
    """
    对每个网格时刻 t 计算 (t-window, t] 内事件值总和。

    若窗口内存在营养值缺失的进食事件，则该时刻结果为 NaN；
    若窗口内没有进食事件，则结果为 0。
    """
    if len(event_ns) == 0:
        return np.zeros(len(grid_ns), dtype=float)

    window_ns = int(pd.Timedelta(minutes=window_min).value)
    right = np.searchsorted(event_ns, grid_ns, side="right")
    # lower boundary 使用 side='right'，因此精确位于 t-window 的事件被排除，形成 (t-window, t]。
    left = np.searchsorted(event_ns, grid_ns - window_ns, side="right")

    finite = np.isfinite(values)
    safe_values = np.where(finite, values, 0.0)
    prefix_sum = np.concatenate([[0.0], np.cumsum(safe_values, dtype=float)])
    prefix_missing = np.concatenate([[0], np.cumsum(~finite, dtype=np.int64)])

    out = prefix_sum[right] - prefix_sum[left]
    missing_count = prefix_missing[right] - prefix_missing[left]
    out = out.astype(float, copy=False)
    out[missing_count > 0] = np.nan
    return out


def _meal_features_to_grid(
    filepath: str | None,
    full_grid: pd.DatetimeIndex,
    freq: str = FREQ,
    time_cap_min: float = MEAL_TIME_CAP_MIN,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    将稀疏进食日志变成与 Dexcom 网格一一对应的因果特征。

    对每个 Dexcom 时刻 t，只允许使用 meal_time <= t 的信息：
      meal_event        : (t-5min, t] 是否发生过进食（0/1）
      carb_30m          : (t-30min, t] 总碳水 g
      carb_120m         : (t-120min, t] 总碳水 g
      calorie_120m      : (t-120min, t] 总热量 kcal
      minutes_since_meal: 距离最近一次已发生进食的分钟数，最大截断 360min

    因此绝不会使用预测 anchor 之后的未来进食信息。
    """
    if filepath is None or not os.path.exists(filepath):
        if verbose:
            print(f"  Food log 缺失：{filepath}；meal features 记为 NaN")
        return _empty_meal_features(full_grid)

    try:
        meals = _load_food_events(filepath)
    except Exception as e:
        print(f"警告：Food log 解析失败 {filepath}: {e}")
        return _empty_meal_features(full_grid)

    if meals.empty:
        print(f"警告：{filepath} 没有可解析的进食事件；meal features 记为 NaN")
        return _empty_meal_features(full_grid)

    grid_ns = full_grid.as_unit("ns").asi8
    meal_times = pd.DatetimeIndex(meals["meal_time"])
    meal_ns = meal_times.as_unit("ns").asi8
    carbs = meals["total_carb"].to_numpy(dtype=float)
    calories = meals["calorie"].to_numpy(dtype=float)

    # 至少要求食物日志与建模时间段存在合理关联。
    # 允许第一条日志早于 Dexcom，因为 minutes_since_meal / rolling history 需要过去信息。
    if meal_times.min() > full_grid[-1] or meal_times.max() < full_grid[0] - pd.Timedelta(minutes=time_cap_min):
        print(
            f"警告：Food log 与 Dexcom 建模时间范围无有效重叠："
            f"food={meal_times.min()} ~ {meal_times.max()}, "
            f"Dexcom={full_grid[0]} ~ {full_grid[-1]}；meal features 记为 NaN"
        )
        return _empty_meal_features(full_grid)

    # 5 分钟是否刚发生过进食；只由事件时间决定，不依赖营养字段是否完整。
    freq_min = pd.Timedelta(freq).total_seconds() / 60.0
    ones = np.ones(len(meal_ns), dtype=float)
    meal_event = _rolling_event_sum(grid_ns, meal_ns, ones, freq_min)
    meal_event = (meal_event > 0).astype(float)

    carb_30m = _rolling_event_sum(grid_ns, meal_ns, carbs, 30.0)
    carb_120m = _rolling_event_sum(grid_ns, meal_ns, carbs, 120.0)
    calorie_120m = _rolling_event_sum(grid_ns, meal_ns, calories, 120.0)

    # 最近一次 meal_time <= t；未来 meal 永远不会被选中。
    right = np.searchsorted(meal_ns, grid_ns, side="right")
    prev_idx = right - 1
    minutes_since = np.full(len(full_grid), float(time_cap_min), dtype=float)
    has_prev = prev_idx >= 0
    if np.any(has_prev):
        delta_ns = grid_ns[has_prev] - meal_ns[prev_idx[has_prev]]
        delta_min = delta_ns / pd.Timedelta(minutes=1).value
        minutes_since[has_prev] = np.clip(delta_min, 0.0, float(time_cap_min))

    out = pd.DataFrame(
        {
            "meal_event": meal_event,
            "carb_30m": carb_30m,
            "carb_120m": carb_120m,
            "calorie_120m": calorie_120m,
            "minutes_since_meal": minutes_since,
        },
        index=full_grid,
        dtype=float,
    )

    if verbose:
        in_range = meals.loc[
            (meals["meal_time"] <= full_grid[-1])
            & (meals["meal_time"] >= full_grid[0] - pd.Timedelta(minutes=time_cap_min))
        ]
        print(
            f"  Food log: {len(meals)} 个去重进食时间，"
            f"其中 {len(in_range)} 个与当前 Dexcom 时间段相关；"
            f"meal_event 网格点数={int(out['meal_event'].sum())}"
        )

    return out

def to_uniform_grid_multimodal(
    dex_path: str,
    hr_path: str | None,
    acc_path: str | None,
    eda_path: str | None,
    temp_path: str | None,
    food_path: str | None = None,
    freq: str = FREQ,
    verbose: bool = False,
    causal_glucose: bool = False,
) -> pd.DataFrame:
    """
    生成以 Dexcom 为基准的规则多模态时间表。

    - Dexcom：保留第一条真实 timestamp 的秒级偏移作为 5min 网格锚点；
    - HR/EDA/TEMP：每个时刻 t 使用 (t-5min, t] 的均值；
    - ACC：三轴 magnitude 后再对 (t-5min, t] 取均值；
    - Food log：将稀疏进食事件转为 5 个因果 meal features；
    - 所有传感器使用各自真实绝对 datetime，不再按 Dexcom 起点平移；
    - 所有特征只使用 t 及之前的信息，避免 future leakage。
    """
    df_dex = load_dexcom_csv(dex_path)
    glucose_series = make_glucose_grid(df_dex, freq=freq, causal=causal_glucose)
    full_grid = glucose_series.index

    # 仅供旧式纯 offset 文件兼容；对于用户当前绝对 datetime 数据不会参与时间换算。
    base_time = full_grid[0]

    hr_series = _aggregate_sensor_to_grid(
        hr_path, "hr", full_grid, freq,
        ["datetime", "datatime", "timestamp", "time"], base_time, "HR"
    )
    acc_series = _aggregate_acc_to_grid(acc_path, full_grid, freq, base_time)
    eda_series = _aggregate_sensor_to_grid(
        eda_path, "eda", full_grid, freq,
        ["datetime", "datatime", "timestamp", "time"], base_time, "EDA"
    )
    temp_series = _aggregate_sensor_to_grid(
        temp_path, "temp", full_grid, freq,
        ["datetime", "datatime", "timestamp", "time"], base_time, "TEMP"
    )
    meal_df = _meal_features_to_grid(
        food_path,
        full_grid,
        freq=freq,
        time_cap_min=MEAL_TIME_CAP_MIN,
        verbose=verbose,
    )

    # 固定列集合与顺序，方便不同 feature set 共用同一份预处理结果。
    combined = pd.DataFrame(
        {
            "glucose": glucose_series,
            "hr": hr_series,
            "activity": acc_series,
            "eda": eda_series,
            "temp": temp_series,
        },
        index=full_grid,
    )
    combined = pd.concat([combined, meal_df], axis=1)

    if verbose:
        coverage = {c: float(combined[c].notna().mean()) for c in combined.columns}
        print(
            f"  时间轴 {full_grid[0]} ~ {full_grid[-1]}, n={len(full_grid)}, "
            f"coverage={{{', '.join(f'{k}:{v:.1%}' for k, v in coverage.items())}}}"
        )

    return combined


# ----------------------------------------------------------------------------
# 3. 滑动窗口（支持多特征）
# ----------------------------------------------------------------------------
def _time_of_day_features(times: pd.DatetimeIndex) -> np.ndarray:
    minutes = times.hour * 60 + times.minute
    theta = 2 * np.pi * minutes / 1440.0
    return np.stack([np.sin(theta), np.cos(theta)], axis=-1)


def make_windows(
    grid: pd.DataFrame,
    L: int = L_DEFAULT,
    H: int = H_DEFAULT,
    max_input_missing: float = MAX_INPUT_MISSING,
    use_tod: bool = False,
    require_current_glucose: bool = True,
):
    """
    向量化滑窗。

    与旧实现保持相同筛选规则：
    1) 未来 H 步 glucose 不能缺失；
    2) 当前时刻 glucose 不能缺失；
    3) 输入窗口总体缺失率不能超过 max_input_missing。

    但不再逐窗口 Python for-loop，因此在数万样本上会快很多。
    """
    v = grid.to_numpy(dtype=float)  # (n, F)
    t = pd.DatetimeIndex(grid.index)
    n, f = v.shape
    m = n - L - H + 1
    out_f = f + 2 if use_tod else f
    if m <= 0:
        return (
            np.empty((0, L, out_f), dtype=np.float32),
            np.empty((0, H, 1), dtype=np.float32),
            pd.DatetimeIndex([]),
        )

    # sliding_window_view 在 axis=0 时得到 (n-L+1, F, L)，转成 (N, L, F)。
    x_view = np.lib.stride_tricks.sliding_window_view(v, window_shape=L, axis=0)
    x_all = np.transpose(x_view[:m], (0, 2, 1))

    glucose = v[:, 0]
    y_view = np.lib.stride_tricks.sliding_window_view(glucose, window_shape=H)
    y_all = y_view[L:L + m, :, None]

    valid = ~np.isnan(y_all).any(axis=(1, 2))
    if require_current_glucose:
        valid &= ~np.isnan(x_all[:, -1, 0])
    valid &= (np.isnan(x_all).mean(axis=(1, 2)) <= max_input_missing)

    if not np.any(valid):
        return (
            np.empty((0, L, out_f), dtype=np.float32),
            np.empty((0, H, 1), dtype=np.float32),
            pd.DatetimeIndex([]),
        )

    X = np.asarray(x_all[valid], dtype=np.float32)
    Y = np.asarray(y_all[valid], dtype=np.float32)
    anchors = pd.DatetimeIndex(t[L - 1:L - 1 + m][valid])

    if use_tod:
        tod = _time_of_day_features(t)
        tod_view = np.lib.stride_tricks.sliding_window_view(tod, window_shape=L, axis=0)
        tod_all = np.transpose(tod_view[:m], (0, 2, 1))
        X = np.concatenate([X, np.asarray(tod_all[valid], dtype=np.float32)], axis=-1)

    return X, Y, anchors


# ----------------------------------------------------------------------------
# 4. 数据集组装（支持特征子集）
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray
    pid_train: np.ndarray
    pid_val: np.ndarray
    pid_test: np.ndarray
    t_test: pd.DatetimeIndex
    # train/val 的窗口锚点时间。保留默认空值以兼容旧代码中手工构造 Dataset 的写法。
    t_train: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))
    t_val: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))
    norm: dict = field(default_factory=dict)
    L: int = L_DEFAULT
    H: int = H_DEFAULT

    @property
    def n_features(self) -> int:
        return self.X_train.shape[-1]

    @property
    def n_orig_features(self) -> int:
        return len(next(iter(self.norm.values()))[0]) if self.norm else self.X_train.shape[-1]

    def summary(self) -> str:
        return (
            f"train {self.X_train.shape}  val {self.X_val.shape}  "
            f"test {self.X_test.shape}   (L={self.L}, H={self.H}, "
            f"F={self.n_features}, 患者数={len(self.norm)})"
        )


def build_dataset(
    grids: dict[str, pd.DataFrame],
    L: int = L_DEFAULT,
    H: int = H_DEFAULT,
    ratios: tuple[float, float, float] = SPLIT_RATIOS,
    use_tod: bool = False,
    max_input_missing: float = MAX_INPUT_MISSING,
    feature_cols: list[str] | None = None,
) -> Dataset:
    buckets = {k: {"X": [], "Y": [], "pid": [], "t": []} for k in ("train", "val", "test")}
    norm = {}

    for pid, grid in sorted(grids.items()):
        if feature_cols is not None:
            missing_cols = [c for c in feature_cols if c not in grid.columns]
            if missing_cols:
                raise ValueError(
                    f"患者 {pid} 缺少指定特征列 {missing_cols}，可用列: {list(grid.columns)}"
                )
            available = list(feature_cols)
            grid = grid[available]
        else:
            available = list(grid.columns)

        n = len(grid)
        i_tr = int(n * ratios[0])
        i_va = int(n * (ratios[0] + ratios[1]))
        segments = {
            "train": grid.iloc[:i_tr],
            "val": grid.iloc[i_tr:i_va],
            "test": grid.iloc[i_va:],
        }

        train_vals = segments["train"].to_numpy(dtype=float)
        # 不用 np.nanmean/nanstd 直接处理全 NaN 列，避免 RuntimeWarning 和 NaN 标准化参数。
        finite = np.isfinite(train_vals)
        counts = finite.sum(axis=0)
        sums = np.where(finite, train_vals, 0.0).sum(axis=0)
        means = np.divide(sums, counts, out=np.zeros(train_vals.shape[1], dtype=float), where=counts > 0)
        centered = np.where(finite, train_vals - means, 0.0)
        var = np.divide((centered ** 2).sum(axis=0), counts,
                        out=np.ones(train_vals.shape[1], dtype=float), where=counts > 0)
        stds = np.sqrt(var)
        stds[~np.isfinite(stds) | (stds < 1e-6)] = 1.0
        norm[pid] = (means, stds)

        for split, seg in segments.items():
            X, Y, t = make_windows(seg, L, H, max_input_missing, use_tod)
            if len(X) == 0:
                continue
            buckets[split]["X"].append(X)
            buckets[split]["Y"].append(Y)
            buckets[split]["pid"].append(np.full(len(X), pid, dtype=object))
            buckets[split]["t"].append(t)

    def _cat(split, key):
        arrs = buckets[split][key]
        if not arrs:
            raise ValueError(f"{split} 集为空，检查数据长度或 L/H 设置")
        return np.concatenate(arrs, axis=0)

    return Dataset(
        X_train=_cat("train", "X"), Y_train=_cat("train", "Y"),
        X_val=_cat("val", "X"),     Y_val=_cat("val", "Y"),
        X_test=_cat("test", "X"),   Y_test=_cat("test", "Y"),
        pid_train=_cat("train", "pid"),
        pid_val=_cat("val", "pid"),
        pid_test=_cat("test", "pid"),
        t_train=pd.DatetimeIndex(np.concatenate(buckets["train"]["t"])),
        t_val=pd.DatetimeIndex(np.concatenate(buckets["val"]["t"])),
        t_test=pd.DatetimeIndex(np.concatenate(buckets["test"]["t"])),
        norm=norm, L=L, H=H,
    )


# ----------------------------------------------------------------------------
# 5. 标准化（支持所有特征列）
# ----------------------------------------------------------------------------
def normalize(arr: np.ndarray, pids: np.ndarray, norm: dict) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    first_pid = next(iter(norm.keys()))
    n_orig = len(norm[first_pid][0])
    F = arr.shape[-1]
    if n_orig > F:
        n_orig = F

    for pid in np.unique(pids):
        mask = (pids == pid)
        means, stds = norm[pid]
        if len(means) < n_orig:
            means = np.pad(means, (0, n_orig - len(means)), constant_values=0.0)
            stds = np.pad(stds, (0, n_orig - len(stds)), constant_values=1.0)
        out[mask, :, :n_orig] = (out[mask, :, :n_orig] - means[:n_orig]) / stds[:n_orig]
    return out


def denormalize(arr: np.ndarray, pids: np.ndarray, norm: dict) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    first_pid = next(iter(norm.keys()))
    n_orig = len(norm[first_pid][0])
    F = arr.shape[-1]
    if n_orig > F:
        n_orig = F

    for pid in np.unique(pids):
        mask = (pids == pid)
        means, stds = norm[pid]
        if len(means) < n_orig:
            means = np.pad(means, (0, n_orig - len(means)), constant_values=0.0)
            stds = np.pad(stds, (0, n_orig - len(stds)), constant_values=1.0)
        out[mask, :, :n_orig] = out[mask, :, :n_orig] * stds[:n_orig] + means[:n_orig]
    return out


def fit_global_normalizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    仅使用训练样本拟合一个全局标准化器。

    主要用于严格 LOSO：held-out patient 的任何统计量都不会参与 mean/std 估计。
    X_train 期望形状为 (N, L, F)。由于滑窗会重复覆盖相邻时间点，这里的统计量
    是按训练窗口中的观测值估计的；关键性质是它只依赖训练患者。
    """
    x = np.asarray(X_train, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"X_train 应为 3 维数组 (N, L, F)，实际 shape={x.shape}")
    if x.shape[0] == 0:
        raise ValueError("X_train 为空，无法拟合全局标准化器")

    flat = x.reshape(-1, x.shape[-1])
    empty = np.isnan(flat).all(axis=0)
    if np.any(empty):
        flat = flat.copy()
        flat[:, empty] = 0
    means = np.nanmean(flat, axis=0)
    stds = np.nanstd(flat, axis=0)

    # 某一整列如果全为 NaN，则使用 0/1，避免产生 NaN 标准化参数。
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.where(np.isfinite(stds) & (stds >= 1e-6), stds, 1.0)
    return means.astype(np.float32), stds.astype(np.float32)


def normalize_global(arr: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """使用同一组全局 mean/std 标准化 X 或 Y；Y 会自动只使用 glucose 的第 1 维统计量。"""
    out = np.asarray(arr, dtype=np.float32).copy()
    means = np.asarray(means, dtype=np.float32).reshape(-1)
    stds = np.asarray(stds, dtype=np.float32).reshape(-1)
    if out.ndim < 2:
        raise ValueError(f"arr 至少应为 2 维，实际 shape={out.shape}")
    n = min(out.shape[-1], len(means), len(stds))
    if n == 0:
        raise ValueError("没有可用于标准化的特征统计量")
    safe_stds = stds[:n].copy()
    safe_stds[~np.isfinite(safe_stds) | (safe_stds < 1e-6)] = 1.0
    out[..., :n] = (out[..., :n] - means[:n]) / safe_stds
    return out


def denormalize_global(arr: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """normalize_global 的逆变换；预测输出通常只有 glucose 一维。"""
    out = np.asarray(arr, dtype=np.float32).copy()
    means = np.asarray(means, dtype=np.float32).reshape(-1)
    stds = np.asarray(stds, dtype=np.float32).reshape(-1)
    if out.ndim < 2:
        raise ValueError(f"arr 至少应为 2 维，实际 shape={out.shape}")
    n = min(out.shape[-1], len(means), len(stds))
    if n == 0:
        raise ValueError("没有可用于反标准化的特征统计量")
    safe_stds = stds[:n].copy()
    safe_stds[~np.isfinite(safe_stds) | (safe_stds < 1e-6)] = 1.0
    out[..., :n] = out[..., :n] * safe_stds + means[:n]
    return out


# ---- 残差模式函数（未改动，保持兼容） ----
def get_anchor(X: np.ndarray) -> np.ndarray:
    return X[:, -1:, 0:1].astype(np.float32).copy()


def residualize(X: np.ndarray, Y: np.ndarray | None, anchor: np.ndarray):
    Xr = X.astype(np.float32).copy()
    Xr[..., 0:1] -= anchor
    Yr = None if Y is None else (Y.astype(np.float32) - anchor)
    return Xr, Yr


def de_residualize(pred: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    return pred.astype(np.float32) + anchor


def residual_scales(Y_res: np.ndarray, pids: np.ndarray) -> dict:
    scales = {}
    for pid in np.unique(pids):
        v = Y_res[pids == pid]
        s = float(np.nanstd(v))
        scales[pid] = s if np.isfinite(s) and s > 1e-6 else 1.0
    return scales


def apply_scale(arr: np.ndarray, pids: np.ndarray, scales: dict, inverse: bool = False) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    s = np.array([scales[p] for p in pids], dtype=np.float32)[:, None]
    out[..., 0] = out[..., 0] * s if inverse else out[..., 0] / s
    return out


# ----------------------------------------------------------------------------
# 6. 便捷入口（支持单患者数据加载）
# ----------------------------------------------------------------------------

def load_patient_data(folder: str, pid: str, feature_cols: list[str] | None = None,
                      L: int = L_DEFAULT, H: int = H_DEFAULT,
                      use_tod: bool = False, verbose: bool = False):
    """
    加载单个患者的数据并构建 Dataset（按时间划分训练/验证/测试）

    当前目录结构：
        folder/
            001/
                Dexcom_001.csv
                HR_001.csv
                ACC_001.csv
                EDA_001.csv
                TEMP_001.csv
                Food_Log_001.csv
            002/
                ...
    """

    patient_folder = os.path.join(folder, pid)

    dex_path = os.path.join(patient_folder, f"Dexcom_{pid}.csv")
    if not os.path.exists(dex_path):
        raise FileNotFoundError(f"未找到 {dex_path}")

    hr_path = os.path.join(patient_folder, f"HR_{pid}.csv")
    acc_path = os.path.join(patient_folder, f"ACC_{pid}.csv")
    eda_path = os.path.join(patient_folder, f"EDA_{pid}.csv")
    temp_path = os.path.join(patient_folder, f"TEMP_{pid}.csv")
    food_path = os.path.join(patient_folder, f"Food_Log_{pid}.csv")

    grid = to_uniform_grid_multimodal(
        dex_path=dex_path,
        hr_path=hr_path,
        acc_path=acc_path,
        eda_path=eda_path,
        temp_path=temp_path,
        food_path=food_path,
        verbose=verbose,
    )

    grids = {pid: grid}

    ds = build_dataset(
        grids,
        L=L,
        H=H,
        use_tod=use_tod,
        feature_cols=feature_cols
    )

    if verbose:
        print(f"患者 {pid}: {ds.summary()}")

    return ds


def load_all_patient_grids(
    folder: str,
    verbose: bool = False,
    use_cache: bool = True,
    cache_dir: str = CACHE_DIR,
    refresh_cache: bool = False,
    causal_glucose: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    一次性读取所有患者的原始多模态 CSV，并缓存为 5 分钟 grid。

    这是 run_comparison 的高速入口：Model 1/2/3 共用同一批 grid，
    不会再为三个 feature set 重复读取 ACC/HR/EDA/TEMP 大文件三次。

    新增磁盘缓存：结果会以 pickle 形式存到 `cache_dir` 下，文件名包含
    根据所有原始 CSV 的路径/大小/修改时间算出的指纹。下次运行时，只要
    原始数据没变，就直接从缓存反序列化，跳过重新读取和重采样这一步
    （通常是整个流程里最耗时的部分）。

    参数：
        use_cache: 是否尝试读取/写入缓存，默认为 True。
        refresh_cache: 为 True 时强制重新计算并覆盖缓存（数据没变但想强制刷新时使用）。
    """
    os.makedirs(cache_dir, exist_ok=True)
    fingerprint = _compute_folder_fingerprint(folder)
    grid_mode = "causal" if causal_glucose else "nearest"
    cache_path = os.path.join(cache_dir, f"grids_v3_{grid_mode}_{fingerprint}.pkl")

    if use_cache and not refresh_cache and os.path.exists(cache_path):
        print(f"命中预处理缓存，直接加载: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    patient_folders = sorted(glob.glob(os.path.join(folder, "[0-9][0-9][0-9]")))
    patient_folders = [p for p in patient_folders if os.path.isdir(p)]
    if not patient_folders:
        raise ValueError(
            f"在 {folder} 下未找到 001/002/... 患者子文件夹。\n"
            f"预期目录形式：{folder}/001/Dexcom_001.csv"
        )

    grids = {}
    total = len(patient_folders)
    for i, patient_folder in enumerate(patient_folders, start=1):
        pid = os.path.basename(patient_folder)
        dex_path = os.path.join(patient_folder, f"Dexcom_{pid}.csv")
        if not os.path.exists(dex_path):
            print(f"警告：患者文件夹 {pid} 中没有 Dexcom_{pid}.csv，跳过")
            continue

        hr_path = os.path.join(patient_folder, f"HR_{pid}.csv")
        acc_path = os.path.join(patient_folder, f"ACC_{pid}.csv")
        eda_path = os.path.join(patient_folder, f"EDA_{pid}.csv")
        temp_path = os.path.join(patient_folder, f"TEMP_{pid}.csv")
        food_path = os.path.join(patient_folder, f"Food_Log_{pid}.csv")

        print(f"  [{i:02d}/{total:02d}] 读取并对齐患者 {pid} ...")
        if not os.path.exists(food_path):
            print(f"      提示：缺少 Food_Log_{pid}.csv；该患者 meal 模型样本将因 meal 特征缺失而被过滤")
        grids[pid] = to_uniform_grid_multimodal(
            dex_path=dex_path,
            hr_path=hr_path,
            acc_path=acc_path,
            eda_path=eda_path,
            temp_path=temp_path,
            food_path=food_path,
            freq=FREQ,
            verbose=verbose,
            causal_glucose=causal_glucose,
        )

    if not grids:
        raise ValueError(f"在 {folder} 下没有成功加载任何患者数据")

    if use_cache:
        tmp_path = cache_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(grids, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)  # 原子替换，避免中途崩溃留下半个缓存文件
        print(f"已将预处理结果缓存到 {cache_path}")

    return grids


def prepare_comparison_datasets(
    folder: str,
    feature_sets: dict[str, list[str]],
    L: int = L_DEFAULT,
    H: int = H_DEFAULT,
    use_tod: bool = False,
    verbose: bool = False,
    ratios: tuple[float, float, float] = SPLIT_RATIOS,
    max_input_missing: float = MAX_INPUT_MISSING,
    use_cache: bool = True,
    cache_dir: str = CACHE_DIR,
    refresh_cache: bool = False,
) -> dict[str, Dataset]:
    """
    为多个 feature set 一次性准备数据。

    原始 CSV（含 Food Log）只读一次；随后在内存中的同一批 patient grids 上构建不同 feature set。
    各 feature set 仍保持各自原来的缺失率筛选规则，之后 run_comparison 会再取
    (pid, anchor_time) 交集，从而与之前的公平比较逻辑完全兼容。

    use_cache / refresh_cache 会透传给 load_all_patient_grids，用于控制磁盘缓存。
    """
    if not feature_sets:
        raise ValueError("feature_sets 为空")

    grids = load_all_patient_grids(
        folder,
        verbose=verbose,
        use_cache=use_cache,
        cache_dir=cache_dir,
        refresh_cache=refresh_cache,
    )
    datasets = {}
    for name, cols in feature_sets.items():
        datasets[name] = build_dataset(
            grids,
            L=L,
            H=H,
            ratios=ratios,
            use_tod=use_tod,
            max_input_missing=max_input_missing,
            feature_cols=cols,
        )
    return datasets


def load_all_patients(folder: str, feature_cols: list[str] | None = None,
                      L: int = L_DEFAULT, H: int = H_DEFAULT,
                      use_tod: bool = False,
                      verbose: bool = False) -> dict[str, Dataset]:
    """
    加载所有患者的数据。

    预期目录结构：
        folder/
            001/
                Dexcom_001.csv
                HR_001.csv
                ACC_001.csv
                EDA_001.csv
                TEMP_001.csv
                Food_Log_001.csv
            002/
                ...
    """

    datasets = {}

    # 查找根目录下的患者子文件夹
    patient_folders = sorted(glob.glob(os.path.join(folder, "[0-9][0-9][0-9]")))

    for patient_folder in patient_folders:

        if not os.path.isdir(patient_folder):
            continue

        pid = os.path.basename(patient_folder)

        # 确保里面确实存在对应的 Dexcom 文件
        dex_path = os.path.join(patient_folder, f"Dexcom_{pid}.csv")

        if not os.path.exists(dex_path):
            print(f"警告：患者文件夹 {pid} 中没有找到 Dexcom_{pid}.csv，跳过")
            continue

        try:
            ds = load_patient_data(
                folder,
                pid,
                feature_cols=feature_cols,
                L=L,
                H=H,
                use_tod=use_tod,
                verbose=verbose
            )

            datasets[pid] = ds

        except Exception as e:
            print(f"警告：加载患者 {pid} 失败：{e}")
            raise

    if not datasets:
        raise ValueError(
            f"在 {folder} 下未找到有效患者数据。\n"
            f"预期目录形式：{folder}/001/Dexcom_001.csv"
        )

    return datasets

# ============================================================================
# 7. 【新增】合并所有患者数据（用于 run_comparison.py）
# ============================================================================
def prepare_multimodal(folder: str, feature_cols: list[str] | None = None,
                       L: int = L_DEFAULT, H: int = H_DEFAULT,
                       use_tod: bool = False, verbose: bool = False,
                       ratios: tuple[float, float, float] = SPLIT_RATIOS):
    """
    加载文件夹内所有患者的数据，并按时间划分合并成一个大的 Dataset。
    专为 run_comparison.py 设计，用于对比不同特征组合。
    """
    # 加载所有患者的 Dataset 对象（每个患者内部已按时间划分）
    all_datasets = load_all_patients(folder, feature_cols, L, H, use_tod, verbose)
    if not all_datasets:
        raise ValueError(f"在 {folder} 中未找到任何患者数据！")

    # 初始化合并列表
    X_train_list, Y_train_list, pid_train_list, t_train_list = [], [], [], []
    X_val_list, Y_val_list, pid_val_list, t_val_list = [], [], [], []
    X_test_list, Y_test_list, pid_test_list, t_test_list = [], [], [], []
    norm_dict = {}

    for pid, ds in all_datasets.items():
        if ds.X_train.shape[0] == 0:
            print(f"警告：患者 {pid} 训练集为空，跳过")
            continue
        
        X_train_list.append(ds.X_train)
        Y_train_list.append(ds.Y_train)
        pid_train_list.append(ds.pid_train)
        t_train_list.append(ds.t_train)

        X_val_list.append(ds.X_val)
        Y_val_list.append(ds.Y_val)
        pid_val_list.append(ds.pid_val)
        t_val_list.append(ds.t_val)

        X_test_list.append(ds.X_test)
        Y_test_list.append(ds.Y_test)
        pid_test_list.append(ds.pid_test)
        t_test_list.append(ds.t_test)

        # 合并归一化参数（每个患者有自己的均值和标准差）
        norm_dict.update(ds.norm)

    # 沿第 0 维（样本数）拼接
    X_train = np.concatenate(X_train_list, axis=0)
    Y_train = np.concatenate(Y_train_list, axis=0)
    pid_train = np.concatenate(pid_train_list, axis=0)
    t_train = pd.DatetimeIndex(np.concatenate(t_train_list))

    X_val = np.concatenate(X_val_list, axis=0)
    Y_val = np.concatenate(Y_val_list, axis=0)
    pid_val = np.concatenate(pid_val_list, axis=0)
    t_val = pd.DatetimeIndex(np.concatenate(t_val_list))

    X_test = np.concatenate(X_test_list, axis=0)
    Y_test = np.concatenate(Y_test_list, axis=0)
    pid_test = np.concatenate(pid_test_list, axis=0)
    t_test = pd.DatetimeIndex(np.concatenate(t_test_list))

    if verbose:
        print(f"合并完成：训练集 {X_train.shape[0]} 条，验证集 {X_val.shape[0]} 条，测试集 {X_test.shape[0]} 条")

    # 返回合并后的 Dataset
    return Dataset(
        X_train=X_train, Y_train=Y_train,
        X_val=X_val, Y_val=Y_val,
        X_test=X_test, Y_test=Y_test,
        pid_train=pid_train, pid_val=pid_val, pid_test=pid_test,
        t_train=t_train, t_val=t_val, t_test=t_test,
        norm=norm_dict, L=L, H=H
    )


# ----------------------------------------------------------------------------
# 可选测试
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # 简单测试
    pass
