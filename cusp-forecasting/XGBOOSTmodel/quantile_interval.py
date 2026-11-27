"""
运行 CUSP 的 90% 预测区间实验。--legacy 复现模型 E 的原分位数分析。

一次训练同时输出 90% 预测区间 [q05, q95] 与中位数点预测 q50。
协议与主实验一致: 16 折留一受试者, 训练集内随机留 2 人早停。

评估:
  1) 覆盖率 — 真实值落在区间内的比例 (目标 ≈90%)
  2) 区间宽度 — 平均/中位宽度 (越窄越好)
  3) 分场景校准 — 夜间/空腹/餐后/快速变化/低血糖/高血糖 各自的覆盖率与宽度
     (理想: 每个场景覆盖率都接近 90%, 难场景区间更宽)

输出: quantile_predictions.parquet (逐样本 y, q05, q50, q95) + 图表 + 指标表
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

if __package__:
    from . import glucose_prediction as gp
else:
    import glucose_prediction as gp

FEATURES = gp.MODELS["E_glucose_all"]
ALPHAS = [0.05, 0.5, 0.95]
PARAMS = {"objective": "reg:quantileerror", "quantile_alpha": ALPHAS,
          "max_depth": 6, "eta": 0.05, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 1}


INTERVAL_METHODS = ("constant", "raw", "cqr", "adaptive")
TARGET_COVERAGE = 0.90


def weighted_quantile(values, weights, level):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    rank = np.searchsorted(cumulative, level * cumulative[-1], side="left")
    return float(values[order[rank]])


def evaluate_bands(samples, frame, indices, point, val_weights, cal_weights, args):
    """Fit conditional residual quantiles and calibrate using held-out participants."""
    train, val = indices["train"], indices["validation"]
    cal, test = indices["calibration"], indices["test"]
    anchor, y = samples.anchors, samples.targets[:, -1, 0]
    residual = y - anchor
    tr = xgb.DMatrix(frame.iloc[train], label=residual[train], nthread=args.threads)
    va = xgb.DMatrix(frame.iloc[val], label=residual[val], weight=val_weights, nthread=args.threads)
    params = {**PARAMS, "quantile_alpha": [0.05, 0.95], "tree_method": "hist", "max_depth": 3,
              "min_child_weight": 12, "reg_lambda": 8, "nthread": args.threads, "seed": args.seed}
    model = xgb.train(params, tr, num_boost_round=args.xgb_rounds, evals=[(va, "validation")],
                      early_stopping_rounds=30, verbose_eval=False)

    def raw_band(idx):
        bounds = gp.predict_best(model, xgb.DMatrix(frame.iloc[idx], nthread=args.threads))
        if bounds.shape != (len(idx), 2) or not np.isfinite(bounds).all():
            raise ValueError("Expected two finite residual quantiles for each sample")
        return np.sort(bounds, axis=1).astype(float) + anchor[idx, None]

    cal_raw, test_raw = raw_band(cal), raw_band(test)
    cal_center, test_center = point["calibration"], point["test"]
    errors = np.abs(y[cal] - cal_center)
    radius = weighted_quantile(errors, cal_weights, TARGET_COVERAGE)
    outside = np.maximum(cal_raw[:, 0] - y[cal], y[cal] - cal_raw[:, 1])
    expansion = max(0.0, weighted_quantile(outside, cal_weights, TARGET_COVERAGE))
    cal_scale = np.maximum(5.0, (cal_raw[:, 1] - cal_raw[:, 0]) / 2)
    test_scale = np.maximum(5.0, (test_raw[:, 1] - test_raw[:, 0]) / 2)
    ratio = weighted_quantile(errors / cal_scale, cal_weights, TARGET_COVERAGE)
    adaptive_radius = ratio * test_scale
    bands = {
        "constant": np.column_stack((test_center - radius, test_center + radius)),
        "raw": test_raw,
        "cqr": test_raw + np.array([-expansion, expansion]),
        "adaptive": np.column_stack((test_center - adaptive_radius, test_center + adaptive_radius)),
    }
    report = {"best_rounds": model.best_iteration + 1, "constant_radius": radius,
              "cqr_expansion": expansion, "adaptive_multiplier": ratio, "target_coverage": TARGET_COVERAGE}
    return bands, report


def interval_summary(predictions):
    """Report coverage and width with equal weight for each participating subject."""
    rows = []
    threshold = 1 - TARGET_COVERAGE
    scenarios = {"all": np.ones(len(predictions), dtype=bool),
                 "post_meal_90min": predictions["minutes_since_meal"].between(0, 90),
                 "meal_context_unavailable": predictions["minutes_since_meal"].isna()}
    if "pred_persistence" in predictions:
        scenarios["rapid_change_gt10"] = (predictions["y"] - predictions["pred_persistence"]).abs() > 10
    for scenario, keep in scenarios.items():
        subset = predictions.loc[keep]
        if subset.empty:
            continue
        truth = subset["y"].to_numpy()
        for method in INTERVAL_METHODS:
            lo = subset[f"pi90_{method}_lower"].to_numpy()
            hi = subset[f"pi90_{method}_upper"].to_numpy()
            inside = (lo <= truth) & (truth <= hi)
            width = hi - lo
            score = width + (2 / threshold) * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
            metrics = pd.DataFrame({"coverage": inside, "mean_width": width, "interval_score": score})
            by_subject = metrics.groupby(subset["subject_id"].to_numpy()).mean()
            rows.append({"scenario": scenario, "method": method, "n_samples": len(subset),
                         "n_subjects": len(by_subject), **by_subject.mean().to_dict(),
                         "min_subject_coverage": by_subject["coverage"].min(),
                         "max_subject_coverage": by_subject["coverage"].max()})
    return pd.DataFrame(rows)


def run_legacy_experiment():
    data = gp.build_dataset()
    print(f"样本 {len(data):,}", flush=True)

    out = pd.DataFrame({"subject_id": data["subject_id"],
                        "datetime": data["datetime"], "y": data["y"]})
    for s in range(1, 17):
        tr = data[data["subject_id"] != s]
        te = data[data["subject_id"] == s]
        if len(te) == 0:
            continue
        train_subs = tr["subject_id"].unique()
        rng = np.random.RandomState(s)
        val_subs = set(rng.choice(train_subs, size=2, replace=False))
        fit = tr[~tr["subject_id"].isin(val_subs)]
        va = tr[tr["subject_id"].isin(val_subs)]
        bst = xgb.train(PARAMS, xgb.DMatrix(fit[FEATURES], label=fit["y"]),
                        num_boost_round=1500,
                        evals=[(xgb.DMatrix(va[FEATURES], label=va["y"]), "val")],
                        early_stopping_rounds=50, verbose_eval=False)
        p = np.asarray(gp.predict_best(bst, xgb.DMatrix(te[FEATURES])))
        if p.ndim == 1:
            p = p.reshape(-1, len(ALPHAS))
        out.loc[te.index, "q05_raw"] = p[:, 0]
        out.loc[te.index, "q50"] = p[:, 1]
        out.loc[te.index, "q95_raw"] = p[:, 2]

        # ---------- 共形校正 (CQR): 用 2 个验证受试者算校正量 ----------
        pv = np.asarray(gp.predict_best(bst, xgb.DMatrix(va[FEATURES])))
        if pv.ndim == 1:
            pv = pv.reshape(-1, len(ALPHAS))
        yv = va["y"].values
        scores = np.maximum(pv[:, 0] - yv, yv - pv[:, 2])  # 一致性分数
        n = len(scores)
        q_corr = np.quantile(scores, (n + 1) * (1 - 0.1) / n)  # 90% 覆盖校正量
        out.loc[te.index, "q05"] = p[:, 0] - q_corr
        out.loc[te.index, "q95"] = p[:, 2] + q_corr
        print(f"fold {s:02d}: 完成 ({len(te):,} 样本, 校正量 {q_corr:.1f})",
              flush=True)

    out.to_parquet("quantile_predictions.parquet", index=False)

    # ---------- 评估 ----------
    y = out["y"].values
    for tag in ["", "_raw"]:
        lo, hi = out[f"q05{tag}"].values, out[f"q95{tag}"].values
        in_band = (y >= lo) & (y <= hi)
        width = hi - lo
        name = "共形校正后" if tag == "" else "原始分位数"
        print(f"\n[{name}] 总体: 覆盖率 {in_band.mean()*100:.1f}% (目标 90%), "
              f"平均宽度 {width.mean():.1f} mg/dL, 中位宽度 {np.median(width):.1f}")
        print(f"[{name}] 边界可靠性: q05 以下 {np.mean(y < lo)*100:.1f}% 样本, "
              f"q95 以上 {np.mean(y > hi)*100:.1f}% 样本 (理想各 ~5%)")
    print(f"\nq50 点预测: RMSE {np.sqrt(np.mean((out['q50']-y)**2)):.2f}  "
          f"MAE {np.mean(np.abs(out['q50']-y)):.2f}  (对照 E: 14.08 / 9.65)")

    # 分场景校准 (共形校正后 vs 原始)
    cur = data["glucose"].values
    min_since_meal = data["min_since_meal"].values
    hour = data["datetime"].dt.hour.values
    scen = {
        "夜间 0-6 点": hour < 6,
        "空腹 >4h": min_since_meal > 240,
        "正常 70-180": (y >= 70) & (y <= 180),
        "餐后 90 分钟内": min_since_meal <= 90,
        "快速变化 |Δ|>10": np.abs(y - cur) > 10,
        "低血糖 <70": y < 70,
        "高血糖 >180": y > 180,
    }
    rows = []
    for name, m in scen.items():
        band_c = (y >= out["q05"]) & (y <= out["q95"])
        band_r = (y >= out["q05_raw"]) & (y <= out["q95_raw"])
        rows.append({"场景": name, "样本数": int(m.sum()),
                     "校正后覆盖%": round(band_c[m].mean() * 100, 1),
                     "原始覆盖%": round(band_r[m].mean() * 100, 1),
                     "校正后宽度": round((out["q95"] - out["q05"])[m].mean(), 1)})
    res = pd.DataFrame(rows)
    print("\n分场景校准:")
    print(res.to_string(index=False))
    res.to_csv("quantile_scenario_calibration.csv", index=False)

    # 逐受试者覆盖率
    cov = out.groupby("subject_id").apply(
        lambda g: np.mean((g["y"] >= g["q05"]) & (g["y"] <= g["q95"])),
        include_groups=False)
    print(f"\n逐受试者覆盖率: 最低 {cov.min()*100:.0f}%, 最高 {cov.max()*100:.0f}%")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--legacy" in argv:
        parser = argparse.ArgumentParser(description="Run the original model E quantile comparison.")
        parser.add_argument("--legacy", action="store_true")
        parser.parse_args(argv)
        run_legacy_experiment()
        return
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_cusp_fusion import main as run_forecasts

    run_forecasts(argv, default_model="xgboost", intervals_default=True)


if __name__ == "__main__":
    main()
