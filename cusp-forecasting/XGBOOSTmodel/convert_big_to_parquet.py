"""
将 BIG 数据集（16 位受试者）的 6 类生理信号 CSV 提取为干净的 Parquet 长表。

输出布局（与原始目录镜像）:
  parquet_output/<subject>/<signal>_<subject>.parquet   如 parquet_output/001/bvp_001.parquet

每个 parquet 文件的列:
  subject_id : int16
  datetime   : datetime64 (naive，本地时间)
  <signal>   : float32  (dexcom 额外有 glucose_rate 列)

格式处理:
  - bvp/eda/temp/ibi : "2020-02-13 15:28:50.000000"（微秒）
  - hr               : "2/13/20 15:29"（美式日期 + BOM 头）
  - dexcom           : 前 12 行是元数据/告警设置，需定位真实表头；只提取 EGV（血糖读数）行
"""
import os
import sys
import time

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("CUSP_DATA_DIR", os.path.join(SCRIPT_DIR, "big"))
OUT_DIR = os.environ.get("CUSP_PARQUET_DIR", os.path.join(SCRIPT_DIR, "parquet_output"))
SUBJECTS = [f"{i:03d}" for i in range(1, 17)]
# 可用命令行参数指定只转换部分信号，如: python convert_big_to_parquet.py hr,dexcom
SIGNALS = sys.argv[1].split(",") if len(sys.argv) > 1 else \
    ["bvp", "eda", "temp", "ibi", "hr", "dexcom", "acc"]

FMT_USEC = "%Y-%m-%d %H:%M:%S.%f"  # bvp / eda / temp / ibi
FMT_SEC = "%Y-%m-%d %H:%M:%S"      # dexcom EGV 行
FMT_HR = "%m/%d/%y %H:%M"          # hr 001: "2/13/20 15:29"
FMT_HR_SEC = "%Y-%m-%d %H:%M:%S"   # hr 002-016: "2020-02-21 09:19:16"


def find_file(folder: str, name: str):
    """大小写不敏感地查找文件（Dexcom/HR 等首字母实际是大写）。"""
    target = name.lower()
    for f in os.listdir(folder):
        if f.lower() == target:
            return os.path.join(folder, f)
    return None


def read_regular(path: str, value_col: str) -> pd.DataFrame:
    """bvp/eda/temp/ibi：pyarrow 引擎快速读取，时间列先按字符串读再统一解析。"""
    df = pd.read_csv(path, engine="pyarrow")
    df.columns = [c.strip() for c in df.columns]
    dt = pd.to_datetime(df["datetime"], format=FMT_USEC, errors="coerce").astype("datetime64[us]")
    out = pd.DataFrame({"datetime": dt, value_col: df[value_col].astype("float32")})
    return out.dropna(subset=["datetime"])


def read_acc(path: str) -> pd.DataFrame:
    """acc：三轴加速度 (1/64 g)，32 Hz。与 bvp/eda 相同的时间戳格式。"""
    df = pd.read_csv(path, engine="pyarrow")
    df.columns = [c.strip() for c in df.columns]
    dt = pd.to_datetime(df["datetime"], format=FMT_USEC,
                        errors="coerce").astype("datetime64[us]")
    out = pd.DataFrame({"datetime": dt,
                        "acc_x": df["acc_x"].astype("float32"),
                        "acc_y": df["acc_y"].astype("float32"),
                        "acc_z": df["acc_z"].astype("float32")})
    return out.dropna(subset=["datetime"])


def read_hr(path: str) -> pd.DataFrame:
    """hr：部分受试者带 BOM（utf-8-sig 兼容有无）；日期格式不统一：
    001 是美式 "2/13/20 15:29"，002-016 是 ISO "2020-02-21 09:19:16"。两段式解析。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    dt = pd.to_datetime(df["datetime"], format=FMT_HR_SEC, errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt[mask] = pd.to_datetime(df.loc[mask, "datetime"],
                                  format=FMT_HR, errors="coerce")
    out = pd.DataFrame({"datetime": dt.astype("datetime64[us]"),
                        "hr": df["hr"].astype("float32")})
    return out.dropna(subset=["datetime"])


def read_dexcom(path: str) -> pd.DataFrame:
    """dexcom：跳过元数据行，定位真实表头，只提取 EGV 血糖读数。"""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    header_idx = 0
    for i, ln in enumerate(lines):
        if "Event Type" in ln:  # 取最后一次出现 = 真实数据表头
            header_idx = i

    df = pd.read_csv(path, skiprows=header_idx)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Event Type"] == "EGV"].copy()

    dt = pd.to_datetime(df["Timestamp (YYYY-MM-DDThh:mm:ss)"],
                        format=FMT_SEC, errors="coerce").astype("datetime64[us]")
    out = pd.DataFrame({
        "datetime": dt,
        "glucose": pd.to_numeric(df["Glucose Value (mg/dL)"],
                                 errors="coerce").astype("float32"),
        "glucose_rate": pd.to_numeric(df["Glucose Rate of Change (mg/dL/min)"],
                                      errors="coerce").astype("float32"),
    })
    return out.dropna(subset=["datetime"])


def convert_subject(subject: str) -> None:
    folder = os.path.join(BASE_DIR, subject)
    out_folder = os.path.join(OUT_DIR, subject)
    os.makedirs(out_folder, exist_ok=True)

    for sig in SIGNALS:
        path = find_file(folder, f"{sig}_{subject}.csv")
        if path is None:
            print(f"[{subject}] {sig}: file not found, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            if sig == "hr":
                df = read_hr(path)
            elif sig == "dexcom":
                df = read_dexcom(path)
            elif sig == "acc":
                df = read_acc(path)
            else:
                df = read_regular(path, sig)
            df.insert(0, "subject_id", np.int16(int(subject)))
            out = os.path.join(out_folder, f"{sig}_{subject}.parquet")
            df.to_parquet(out, index=False, engine="pyarrow",
                          compression="zstd", compression_level=3,
                          row_group_size=1_000_000)
            print(f"[{subject}] {sig}: {len(df):,} rows -> {out} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{subject}] {sig}: FAILED {e!r}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    for s in SUBJECTS:
        convert_subject(s)
    print(f"\nAll done. Total elapsed {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
