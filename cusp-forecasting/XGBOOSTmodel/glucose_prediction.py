"""
30 分钟超前血糖预测。默认运行 XGBoost 直接与残差模型的 LOSO 比较。

--fusion 运行两模型的共同评估并输出融合预测。
--legacy 运行原 A–E 特征组合比较，供原绘图脚本使用。
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent
LEGACY_PARQUET_DIR = Path(r"d:\agent\parquet_output")
PARQUET_DIR = Path(os.environ.get("CUSP_PARQUET_DIR", ROOT_DIR / "parquet_output"))
if "CUSP_PARQUET_DIR" not in os.environ and not PARQUET_DIR.exists() and LEGACY_PARQUET_DIR.exists():
    PARQUET_DIR = LEGACY_PARQUET_DIR
FOOD_LOG_PATH = ROOT_DIR / "food_log.parquet"
if not FOOD_LOG_PATH.exists():
    FOOD_LOG_PATH = Path("food_log.parquet")

HORIZON = pd.Timedelta("30min")
WEAR_WINDOW = "15min"                 # 可穿戴特征滑动窗
TOL_WEAR = pd.Timedelta("2min")       # 可穿戴 asof 容差 (1 分钟网格)
TOL_GLU = pd.Timedelta("5min")        # 血糖 asof 容差 (5 分钟读数)

WEAR_COLS = ["hr_mean", "hr_std", "bvp_mean", "bvp_std", "bvp_min", "bvp_max",
             "eda_mean", "eda_std", "temp_mean", "ibi_mean", "ibi_rmssd"]
ACC_COLS = ["acc_enmo_mean", "acc_enmo_std", "acc_active_frac"]
FOOD_COLS = ["min_since_meal", "carb_1h", "carb_2h"]
GLUCOSE_COLS = ["glucose", "delta_15", "glu_mean_30", "glu_std_30"]
TIME_COLS = ["hour_sin", "hour_cos"]

MODELS = {
    "A_glucose_only":   GLUCOSE_COLS + TIME_COLS,
    "B_glucose_wear":   GLUCOSE_COLS + WEAR_COLS + TIME_COLS,
    "C_wear_only":      WEAR_COLS + TIME_COLS,
    "D_wear_acc_food":  WEAR_COLS + ACC_COLS + FOOD_COLS + TIME_COLS,
    "E_glucose_all":    GLUCOSE_COLS + WEAR_COLS + ACC_COLS + FOOD_COLS + TIME_COLS,
}

PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse",
          "max_depth": 6, "eta": 0.05, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 1}


def tree_features(samples, feature_names):
    """Build lag, trend and coverage features from the shared forecast windows."""
    x = samples.windows
    glucose = x[:, :, 0]
    names = [*feature_names, "hour_sin", "hour_cos"]
    frame = pd.DataFrame(x[:, -1, :], columns=names)
    frame["glucose"] = samples.anchors
    frame["glucose_delta_15"] = glucose[:, -1] - glucose[:, -4]
    from TEFNmodel.full_features import SENSOR_FEATURES

    derived = {}
    standard_signals = ("glucose", "hr", "activity", "eda", "temp")
    for signal in (*standard_signals, *[name for name in SENSOR_FEATURES if name in feature_names]):
        channel = x[:, :, feature_names.index(signal)]
        steps_to_check = (3, 6, 12, 24) if signal in standard_signals else (3, 12)
        for steps in steps_to_check:
            values = pd.DataFrame(channel[:, -steps:])
            derived[f"{signal}_mean_{steps}"] = values.mean(axis=1)
            derived[f"{signal}_std_{steps}"] = values.std(axis=1, ddof=0)
            derived[f"{signal}_observed_{steps}"] = values.notna().mean(axis=1)
    for steps in (1, 2, 3, 6, 9, 12, 15, 18, 23):
        lag = glucose[:, -steps - 1]
        derived[f"glucose_lag_{steps}"] = lag
        derived[f"glucose_change_from_{steps}"] = samples.anchors - lag
    base = [*names, "glucose_delta_15", "glucose_mean_6", "glucose_std_6"]
    return pd.concat([frame, pd.DataFrame(derived, index=frame.index)], axis=1), base


def xgb_candidates(samples, frame, base_features, indices, val_weights, args):
    """Train direct and residual candidates, scored on the same validation patients."""

    truth = samples.targets[:, -1, 0]
    anchor = samples.anchors
    train, val = indices["train"], indices["validation"]
    variants = [
        ("direct_baseline", base_features, False, PARAMS),
        ("residual_depth3", list(frame.columns), True,
         {**PARAMS, "max_depth": 3, "min_child_weight": 12, "reg_lambda": 8}),
        ("residual_depth4", list(frame.columns), True,
         {**PARAMS, "max_depth": 4, "eta": 0.035, "min_child_weight": 8, "reg_lambda": 5}),
    ]
    reports, predictions = [], {}
    for name, features, residual, parameters in variants:
        offset = anchor if residual else np.zeros_like(anchor)
        label = truth - offset
        params = {**parameters, "tree_method": "hist", "nthread": args.threads, "seed": args.seed}
        dtrain = xgb.DMatrix(frame.loc[train, features], label=label[train], nthread=args.threads)
        dval = xgb.DMatrix(frame.loc[val, features], label=label[val], weight=val_weights, nthread=args.threads)
        model = xgb.train(params, dtrain, num_boost_round=args.xgb_rounds,
                          evals=[(dval, "validation")], early_stopping_rounds=30, verbose_eval=False)
        pred = {}
        for part, idx in indices.items():
            if part == "train":
                continue
            values = model.inplace_predict(frame.loc[idx, features], iteration_range=(0, model.best_iteration + 1))
            pred[part] = values.astype(float) + offset[idx]
        val_mse = np.average((truth[val] - pred["validation"]) ** 2, weights=val_weights)
        reports.append({"model": "xgboost", "candidate": name, "best_rounds": model.best_iteration + 1,
                        "val_rmse": float(np.sqrt(val_mse))})
        predictions[name] = pred
    return reports, predictions


def minute_wear_features(s: int) -> pd.DataFrame:
    """受试者 s 的 1 分钟可穿戴聚合 → 15 分钟滑动窗均值 (minute 索引)。"""
    d = f"{s:03d}"

    def read(sig, col):
        return (pd.read_parquet(PARQUET_DIR / d / f"{sig}_{d}.parquet")
                .set_index("datetime")[col])

    hr = read("hr", "hr").resample("1min").agg(hr_mean="mean", hr_std="std")
    bvp = (read("bvp", "bvp").resample("1min")
           .agg(bvp_mean="mean", bvp_std="std", bvp_min="min", bvp_max="max"))
    eda = read("eda", "eda").resample("1min").agg(eda_mean="mean", eda_std="std")
    temp = read("temp", "temp").resample("1min").agg(temp_mean="mean")
    ibi = read("ibi", "ibi")
    ibi_mean = ibi.resample("1min").mean()
    ibi_rmssd = ibi.resample("1min").apply(
        lambda x: np.sqrt(np.mean(np.diff(x.values) ** 2)) if len(x) > 1 else np.nan)

    grid = hr.join([bvp, eda, temp, ibi_mean.rename("ibi_mean"),
                    ibi_rmssd.rename("ibi_rmssd")], how="left")
    return grid[WEAR_COLS].rolling(WEAR_WINDOW, min_periods=5).mean()


def minute_acc_features(s: int) -> pd.DataFrame:
    """受试者 s 的分钟级活动强度 (ENMO) 聚合 → 15 分钟滑动窗均值。

    ENMO = max(0, 合加速度/64 - 1g), 单位 g; active = ENMO > 0.1g 的采样占比。
    """
    d = f"{s:03d}"
    acc = pd.read_parquet(PARQUET_DIR / d / f"acc_{d}.parquet")
    mag = (np.sqrt(acc["acc_x"] ** 2 + acc["acc_y"] ** 2
                   + acc["acc_z"] ** 2) / 64.0).astype("float32")
    enmo = (mag - 1.0).clip(lower=0)
    m = pd.DataFrame({"enmo": enmo.values, "active": (enmo.values > 0.1)},
                     index=acc["datetime"])
    r = m.resample("1min").agg(acc_enmo_mean=("enmo", "mean"),
                               acc_enmo_std=("enmo", "std"),
                               acc_active_frac=("active", "mean"))
    return r.rolling(WEAR_WINDOW, min_periods=5).mean()


def asof_g(t: pd.Series, g: pd.Series, shift: pd.Timedelta) -> np.ndarray:
    """每个预测时刻 t 最近一次血糖读数在 t+shift 时刻的值 (向后对齐)。"""
    keys = pd.DataFrame({"datetime": t + shift})
    right = g.rename("g").reset_index()
    return pd.merge_asof(keys, right, on="datetime",
                         direction="backward", tolerance=TOL_GLU)["g"].values


def subject_rows(s: int, wear: pd.DataFrame, acc: pd.DataFrame,
                 meals: pd.DataFrame) -> pd.DataFrame:
    """受试者 s 的预测样本: 每个血糖读数时刻一行。"""
    d = f"{s:03d}"
    dex = pd.read_parquet(PARQUET_DIR / d / f"dexcom_{d}.parquet")
    g = (dex.dropna(subset=["glucose"]).set_index("datetime")["glucose"]
         .astype("float64"))
    g = g[~g.index.duplicated(keep="last")].sort_index()
    if len(g) < 100:
        return None

    t = g.index
    rows = pd.DataFrame({"datetime": t})
    rows["glucose"] = g.values                      # 当前血糖
    rows["delta_15"] = (g.values
                        - asof_g(t, g, -pd.Timedelta("15min")))  # 15 分钟变化
    r30 = g.rolling("30min", min_periods=2).agg(["mean", "std"])
    rows["glu_mean_30"] = pd.merge_asof(
        rows[["datetime"]], r30.reset_index(), on="datetime",
        direction="backward", tolerance=pd.Timedelta("1min"))["mean"].values
    rows["glu_std_30"] = pd.merge_asof(
        rows[["datetime"]], r30.reset_index(), on="datetime",
        direction="backward", tolerance=pd.Timedelta("1min"))["std"].values

    # 目标: t + 30min 的血糖
    rows["y"] = asof_g(t, g, HORIZON)

    # 可穿戴: 预测时刻前 15 分钟窗口聚合
    wt = pd.merge_asof(rows[["datetime"]], wear.reset_index(), on="datetime",
                       direction="backward", tolerance=TOL_WEAR)
    rows[WEAR_COLS] = wt[WEAR_COLS].values

    # 加速度: 预测时刻前 15 分钟活动强度
    ac = pd.merge_asof(rows[["datetime"]], acc.reset_index(), on="datetime",
                       direction="backward", tolerance=TOL_WEAR)
    rows[ACC_COLS] = ac[ACC_COLS].values

    # 进食特征: 距上一餐分钟数, 前 1h/2h 累计碳水 (外部分记录, 天然无泄漏)
    t_ns = rows["datetime"].astype("datetime64[ns]").astype("int64").values
    if meals is not None and len(meals) > 0:
        mt = meals["meal_start"].astype("datetime64[ns]").astype("int64").values
        cum = np.cumsum(np.concatenate([[0.0], meals["total_carb"].fillna(0).values]))
        hi = np.searchsorted(mt, t_ns, side="right")          # ≤t 的餐数
        lo1 = np.searchsorted(mt, t_ns - 3_600_000_000_000, side="right")
        lo2 = np.searchsorted(mt, t_ns - 7_200_000_000_000, side="right")
        rows["min_since_meal"] = np.where(hi > 0,
                                          (t_ns - mt[np.maximum(hi - 1, 0)]) / 6e10,
                                          np.nan)
        rows["carb_1h"] = cum[hi] - cum[lo1]
        rows["carb_2h"] = cum[hi] - cum[lo2]
    else:
        rows["min_since_meal"] = np.nan
        rows["carb_1h"] = np.nan
        rows["carb_2h"] = np.nan
    rows[FOOD_COLS] = rows[FOOD_COLS].astype("float32")

    h = t.hour + t.minute / 60
    rows["hour_sin"] = np.sin(2 * np.pi * h / 24)
    rows["hour_cos"] = np.cos(2 * np.pi * h / 24)
    rows.insert(0, "subject_id", np.int16(s))
    return rows


def build_dataset() -> pd.DataFrame:
    meals_all = pd.read_parquet(FOOD_LOG_PATH)
    frames = []
    for s in range(1, 17):
        wear = minute_wear_features(s)
        acc = minute_acc_features(s)
        meals = meals_all[meals_all["subject_id"] == s].sort_values("meal_start")
        r = subject_rows(s, wear, acc, meals)
        if r is not None:
            frames.append(r)
        print(f"subject {s:03d}: {len(r):,} 行", flush=True)
    data = pd.concat(frames, ignore_index=True)
    n0 = len(data)
    # 样本过滤: 目标/当前血糖存在, 且至少 1 个 (可穿戴|加速度) 特征有效
    data = data.dropna(subset=["y", "glucose"])
    data = data[data[WEAR_COLS + ACC_COLS].notna().any(axis=1)]
    print(f"过滤后 {len(data):,} 行 (原始 {n0:,}, 丢弃 {n0 - len(data):,})",
          flush=True)
    return data.reset_index(drop=True)


def train_predict(train_df, test_df, features):
    """训练集内随机留 2 人做早停验证, 返回测试集预测。"""
    train_subs = train_df["subject_id"].unique()
    rng = np.random.RandomState(int(test_df["subject_id"].iloc[0]))
    val_subs = set(rng.choice(train_subs, size=min(2, len(train_subs)),
                              replace=False))
    tr = train_df[~train_df["subject_id"].isin(val_subs)]
    va = train_df[train_df["subject_id"].isin(val_subs)]

    dtr = xgb.DMatrix(tr[features], label=tr["y"])
    dva = xgb.DMatrix(va[features], label=va["y"])
    dte = xgb.DMatrix(test_df[features])
    bst = xgb.train(PARAMS, dtr, num_boost_round=1500, evals=[(dva, "val")],
                    early_stopping_rounds=50, verbose_eval=False)
    return predict_best(bst, dte)


def predict_best(booster, matrix):
    """Use the validation-selected trees from a booster trained with early stopping."""
    return booster.predict(matrix, iteration_range=(0, booster.best_iteration + 1))


def run_legacy_experiment():
    data = build_dataset()

    pred = pd.DataFrame({
        "subject_id": data["subject_id"], "datetime": data["datetime"],
        "y": data["y"], "pred_persistence": data["glucose"]})
    for name, feats in MODELS.items():
        print(f"\n=== LOSO: {name} ({len(feats)} features) ===", flush=True)
        for s in range(1, 17):
            tr = data[data["subject_id"] != s]
            te = data[data["subject_id"] == s]
            if len(te) == 0:
                continue
            p = train_predict(tr, te, feats)
            pred.loc[te.index, f"pred_{name}"] = p
            rmse = float(np.sqrt(np.mean((p - te["y"]) ** 2)))
            print(f"  fold {s:02d}: RMSE {rmse:6.2f} mg/dL", flush=True)

    # ---------- 汇总指标 ----------
    def metrics(yh):
        rmse = np.sqrt(np.mean((yh - pred["y"]) ** 2))
        mae = np.mean(np.abs(yh - pred["y"]))
        return rmse, mae

    rows = []
    for name in ["pred_persistence"] + [f"pred_{m}" for m in MODELS]:
        rmse, mae = metrics(pred[name])
        rows.append({"model": name.replace("pred_", ""),
                     "RMSE_mg_dL": round(rmse, 2), "MAE_mg_dL": round(mae, 2)})
    print("\n===== 汇总 (全部受试者合并) =====")
    print(pd.DataFrame(rows).to_string(index=False))

    pred.to_parquet("glucose_predictions.parquet", index=False)
    print(f"\n逐样本预测已保存: glucose_predictions.parquet")

    # ---------- 特征重要度 (全量数据训练, gain) ----------
    rng = np.random.RandomState(0)
    subs = data["subject_id"].unique()
    val_subs = set(rng.choice(subs, size=2, replace=False))
    tr = data[~data["subject_id"].isin(val_subs)]
    va = data[data["subject_id"].isin(val_subs)]

    for name in ["E_glucose_all", "D_wear_acc_food"]:
        feats = MODELS[name]
        bst = xgb.train(PARAMS, xgb.DMatrix(tr[feats], label=tr["y"]),
                        num_boost_round=1500,
                        evals=[(xgb.DMatrix(va[feats], label=va["y"]), "val")],
                        early_stopping_rounds=50, verbose_eval=False)
        # xgboost 3.x 的 get_score 已直接返回特征名
        imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(
            ascending=False)
        print(f"\n=== 模型 {name} 特征重要度 (gain) ===")
        print(imp.round(0).to_string())


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--legacy" in argv:
        parser = argparse.ArgumentParser(description="Run the original XGBoost A–E feature comparison.")
        parser.add_argument("--legacy", action="store_true")
        parser.parse_args(argv)
        run_legacy_experiment()
        return

    if not __package__:
        sys.path.insert(0, str(ROOT_DIR.parent))
    from run_cusp_fusion import main as run_forecasts

    run_forecasts(argv, default_model="xgboost")


if __name__ == "__main__":
    main()
