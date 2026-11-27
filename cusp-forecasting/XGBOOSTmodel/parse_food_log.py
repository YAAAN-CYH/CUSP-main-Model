"""
解析 16 个 Food_Log CSV → 每餐聚合表 food_log.parquet。

规则:
  - 同一受试者时间间隔 ≤ 30 分钟的食物条目合并为"一顿饭"
  - 每餐聚合: 开始时间、条目数、总碳水/卡路里/糖/蛋白/脂肪
  - 时间优先用 time_begin, 缺失时用 date + time

输出列: subject_id(int16), meal_start(datetime64[us]),
        n_items, total_carb, calorie, sugar, protein, total_fat (float32)
"""
import os

import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("CUSP_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "big"))
MEAL_GAP = pd.Timedelta("30min")


def find_file(folder: str, name: str):
    target = name.lower()
    for f in os.listdir(folder):
        if f.lower() == target:
            return os.path.join(folder, f)
    return None


# 003 的 Food_Log 没有表头, 列顺序与标准表头不同 (缺 dietary_fiber/total_fat)
COLS_003 = ["date", "time", "time_begin", "logged_food", "amount", "unit",
            "searched_food", "calorie", "total_carb", "sugar", "protein"]

NUM_COLS = ["total_carb", "calorie", "sugar", "protein", "total_fat"]


def parse_subject(s: int) -> pd.DataFrame:
    path = find_file(os.path.join(BASE_DIR, f"{s:03d}"),
                     f"food_log_{s:03d}.csv")
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        first = fh.readline()
    if first.lstrip().startswith("date"):
        df = pd.read_csv(path)
    else:  # 003: 无表头
        df = pd.read_csv(path, header=None, names=COLS_003)
    df.columns = [c.strip() for c in df.columns]
    if len(df) == 0:
        return None

    # 就餐时间: 优先 time_begin, 否则 date + time (兼容 time/time_of_day 及两种日期格式)
    t = (pd.to_datetime(df["time_begin"], errors="coerce")
         if "time_begin" in df.columns
         else pd.Series(pd.NaT, index=df.index, dtype="datetime64[us]"))
    time_col = "time" if "time" in df.columns else "time_of_day"
    raw = df["date"].astype(str) + " " + df[time_col].astype(str)
    fb1 = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    fb2 = pd.to_datetime(raw, format="%m/%d/%Y %H:%M:%S", errors="coerce")
    fb3 = pd.to_datetime(raw, format="%m/%d/%Y %H:%M", errors="coerce")
    df["t"] = t.fillna(fb1.fillna(fb2).fillna(fb3))
    df = df.dropna(subset=["t"]).sort_values("t")

    # 30 分钟内归为一餐
    df["meal_id"] = (df["t"].diff() > MEAL_GAP).cumsum()
    num_cols = [c for c in NUM_COLS if c in df.columns]
    meals = (df.groupby("meal_id")
             .agg(meal_start=("t", "min"),
                  n_items=("logged_food", "size"),
                  **{c: (c, "sum") for c in num_cols})
             .reset_index(drop=True))
    for c in NUM_COLS:  # 缺的列补 NaN (如 003 的 total_fat)
        if c not in meals.columns:
            meals[c] = np.nan
    meals.insert(0, "subject_id", np.int16(s))
    return meals


def main():
    frames = []
    for s in range(1, 17):
        m = parse_subject(s)
        n = 0 if m is None else len(m)
        print(f"subject {s:03d}: {n} 餐", flush=True)
        if m is not None:
            frames.append(m)
    meals = pd.concat(frames, ignore_index=True)
    # 数值列转 float32 (碳水/卡路里总量对 ML 特征来说 float32 精度足够)
    for c in ["total_carb", "calorie", "sugar", "protein", "total_fat"]:
        meals[c] = meals[c].astype("float32")
    meals.to_parquet("food_log.parquet", index=False)
    print(f"\n共 {len(meals)} 餐 -> food_log.parquet")
    print(meals.groupby("subject_id")["total_carb"].agg(["count", "mean"]).round(1).to_string())


if __name__ == "__main__":
    main()
