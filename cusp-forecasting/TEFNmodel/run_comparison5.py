"""
TEFN 30 分钟血糖预测。默认按受试者留出评估直接与残差配置。

--fusion 运行两模型的共同评估并输出融合预测。
--legacy 运行原多模态与进食特征增益对比并生成图表。
"""

import os
import argparse
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import pandas as pd
import numpy as np

if __package__:
    from . import glucose_data5 as gd
    from . import glucose_metrics22 as gm
else:
    import glucose_data5 as gd
    import glucose_metrics22 as gm


# ---------- 0. 对齐不同特征组合的样本 ----------
def _sample_keys(ds, split):
    """用 (pid, anchor_time) 唯一标识一个滑窗样本。"""
    pids = np.asarray(getattr(ds, f"pid_{split}"), dtype=object)
    times = pd.DatetimeIndex(getattr(ds, f"t_{split}"))
    if len(pids) != len(times):
        raise ValueError(
            f"{split} 集 pid 数量 ({len(pids)}) 与时间戳数量 ({len(times)}) 不一致"
        )
    return [(str(pid), int(ts_ns)) for pid, ts_ns in zip(pids, times.asi8)]


def align_datasets_on_common_samples(ds_dict):
    """
    将所有 feature set 的 train/val/test 都限制到共同有效的滑窗样本。

    这样所有模型不仅测试集完全相同，训练集和验证集也完全使用相同
    (patient, anchor time) 样本，避免因为多模态缺失率不同导致不公平比较。
    函数原地修改 ds_dict 中的 Dataset，并返回它。
    """
    if not ds_dict:
        raise ValueError("ds_dict 为空，无法做公共样本对齐")

    names = list(ds_dict.keys())
    ref_name = names[0]

    for split in ("train", "val", "test"):
        keys_by_model = {name: _sample_keys(ds, split) for name, ds in ds_dict.items()}

        common_keys = set(keys_by_model[ref_name])
        for name in names[1:]:
            common_keys &= set(keys_by_model[name])

        if not common_keys:
            counts = {name: len(keys) for name, keys in keys_by_model.items()}
            raise ValueError(f"{split} 集没有共同有效样本，各模型样本数: {counts}")

        # 以第一个模型的时间顺序作为统一顺序。
        canonical_keys = [k for k in keys_by_model[ref_name] if k in common_keys]
        if len(canonical_keys) != len(set(canonical_keys)):
            raise ValueError(f"参考模型 {ref_name} 的 {split} 集存在重复 (pid, time) 样本")

        before_counts = {}
        for name, ds in ds_dict.items():
            keys = keys_by_model[name]
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name} 的 {split} 集存在重复 (pid, time) 样本")
            index_map = {k: i for i, k in enumerate(keys)}
            indices = np.asarray([index_map[k] for k in canonical_keys], dtype=int)

            before_counts[name] = len(keys)
            setattr(ds, f"X_{split}", getattr(ds, f"X_{split}")[indices])
            setattr(ds, f"Y_{split}", getattr(ds, f"Y_{split}")[indices])
            setattr(ds, f"pid_{split}", getattr(ds, f"pid_{split}")[indices])
            setattr(ds, f"t_{split}", pd.DatetimeIndex(getattr(ds, f"t_{split}")[indices]))

        # 同一 (pid, time) 的目标血糖必须一致，否则说明数据对齐逻辑有问题。
        ref_y = getattr(ds_dict[ref_name], f"Y_{split}")
        for name in names[1:]:
            cur_y = getattr(ds_dict[name], f"Y_{split}")
            if ref_y.shape != cur_y.shape or not np.allclose(ref_y, cur_y, equal_nan=True):
                raise ValueError(f"{split} 集对齐后 {name} 与 {ref_name} 的 Y 不一致")

        print(f"公共样本对齐 [{split}]: {before_counts} -> {len(canonical_keys)}")

    return ds_dict


def fit_tefn_batches(tefn, norm_x, norm_y, indices, val_weights, args):
    """Use the PyPOTS TEFN network and stop on the requested horizon's validation loss."""
    import torch

    network, optimizer = tefn.model, tefn.optimizer
    device = next(network.parameters()).device
    x = torch.as_tensor(norm_x, device=device)
    observed = torch.isfinite(x)
    x = x.masked_fill(~observed, 0)
    mask = observed.to(x.dtype)
    y = torch.as_tensor(norm_y, device=device)
    splits = {key: torch.as_tensor(value, device=device) for key, value in indices.items()}
    weights = torch.as_tensor(val_weights, dtype=x.dtype, device=device)
    train, val = splits["train"], splits["validation"]

    def forecast(idx):
        return network({"X": x[idx], "missing_mask": mask[idx]})["forecasting"]

    def predict(idx):
        with torch.inference_mode():
            return torch.cat([forecast(batch) for batch in idx.split(args.batch_size)])

    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        network.train()
        ordering = torch.randperm(len(train), device=device)
        for batch in train[ordering].split(args.batch_size):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(forecast(batch), y[batch]).backward()
            optimizer.step()

        network.eval()
        squared_error = (predict(val)[:, -1, 0] - y[val, -1, 0]).square()
        val_loss = (torch.dot(squared_error, weights) / weights.sum()).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(network.state_dict())
        if epoch - best_epoch >= 5:
            break
    if best_state is None:
        raise ValueError("TEFN validation loss was never finite")
    network.load_state_dict(best_state)
    output = {part: predict(idx).cpu().numpy() for part, idx in splits.items() if part != "train"}
    return output, best_epoch


def tefn_candidates(samples, indices, val_weights, args):
    """Train TEFN point forecasts with training-patient scaling and horizon-specific early stopping."""
    import torch
    from pypots.forecasting import TEFN
    from pypots.optim import Adam

    train, val = indices["train"], indices["validation"]
    horizon = samples.targets.shape[1]
    variants = [
        ("direct_baseline", 24, False),
        ("residual_24", 24, True),
        ("residual_12", 12, True),
    ]
    reports, predictions = [], {}
    for name, steps, residual in variants:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        x = samples.windows[:, -steps:, :]
        means, stds = gd.fit_global_normalizer(x[train])
        if not np.isfinite(x[train, :, 0]).any():
            means[0] = float(samples.targets[train].mean())
            stds[0] = max(float(samples.targets[train].std()), 1.0)
        norm_x = gd.normalize_global(x, means, stds)
        offsets = samples.anchors if residual else np.full(len(x), means[0], dtype=np.float32)
        y = (samples.targets - offsets[:, None, None]) / stds[0]
        if residual:
            norm_x[:, :, 0] = (x[:, :, 0] - offsets[:, None]) / stds[0]

        model = TEFN(n_steps=steps, n_features=x.shape[-1], n_pred_steps=horizon,
                     n_pred_features=1, n_fod=2, apply_nonstationary_norm=not residual,
                     optimizer=Adam(lr=args.lr), device=args.device, verbose=False)
        outputs, best_epoch = fit_tefn_batches(model, norm_x, y, indices, val_weights, args)
        pred = {}
        for part, output in outputs.items():
            idx = indices[part]
            if output.shape != (len(idx), horizon, 1) or not np.isfinite(output).all():
                raise ValueError(f"Unexpected {name} forecasting output for {part}: {output.shape}")
            pred[part] = output[:, -1, 0].astype(float) * stds[0] + offsets[idx]
        val_errors = samples.targets[val, -1, 0] - pred["validation"]
        val_rmse = float(np.sqrt(np.average(val_errors ** 2, weights=val_weights)))
        reports.append({"model": "tefn", "candidate": name, "history_steps": steps, "best_epoch": best_epoch,
                        "val_rmse": val_rmse})
        predictions[name] = pred
        print(f"  TEFN {name}: val RMSE {reports[-1]['val_rmse']:.3f}", flush=True)
    return reports, predictions


# ---------- 1. 训练函数（返回预测值用于画图）----------
def train_and_evaluate(ds, model_name="TEFN", epochs=30, batch_size=128, lr=1e-3):
    import pypots.forecasting as pf
    from pypots.optim import Adam

    # 标准化
    Xtr = gd.normalize(ds.X_train, ds.pid_train, ds.norm)
    Ytr = gd.normalize(ds.Y_train, ds.pid_train, ds.norm)
    Xva = gd.normalize(ds.X_val, ds.pid_val, ds.norm)
    Yva = gd.normalize(ds.Y_val, ds.pid_val, ds.norm)
    Xte = gd.normalize(ds.X_test, ds.pid_test, ds.norm)

    common = dict(
        n_steps=ds.L,
        n_features=ds.n_features,
        n_pred_steps=ds.H,
        n_pred_features=1,
        batch_size=batch_size,
        epochs=epochs,
        patience=min(10, epochs),
        optimizer=Adam(lr=lr),
        saving_path=f"./ckpt/comparison_{ds.n_features}f",
        model_saving_strategy="best",
        verbose=False,
    )
    if model_name == "TEFN":
        common.update(n_fod=2, apply_nonstationary_norm=True)

    model = pf.TEFN(**common)
    model.fit(train_set={"X": Xtr, "X_pred": Ytr},
              val_set={"X": Xva, "X_pred": Yva})

    result = model.predict({"X": Xte})
    key = "forecasting" if "forecasting" in result else list(result.keys())[0]
    pred_norm = np.asarray(result[key], dtype=np.float32)
    if pred_norm.ndim == 2:
        pred_norm = pred_norm[..., None]
    
    # 反标准化并裁剪
    pred = gd.denormalize(pred_norm[:, :ds.H, :1], ds.pid_test, ds.norm)
    pred = np.clip(pred, 40.0, 400.0)

    # 提取真实值
    y_true = ds.Y_test[:, :, 0]  # (N, H)
    y_pred = pred[:, :, 0]       # (N, H)

    # 计算最后一步 (30分钟) 指标
    y_true_last = y_true[:, ds.H-1]
    y_pred_last = y_pred[:, ds.H-1]
    
    metrics = {
        "RMSE": gm.rmse(y_true_last, y_pred_last),
        "MAE": gm.mae(y_true_last, y_pred_last),
        "MARD": gm.mard(y_true_last, y_pred_last),
    }
    # Persistence 基线
    pers_pred = ds.X_test[:, -1, 0]  # 当前血糖
    pers_rmse = gm.rmse(y_true_last, pers_pred)
    metrics["Skill_%"] = 100 * (1 - metrics["RMSE"] / pers_rmse) if pers_rmse > 0 else float('nan')
    metrics["n_samples"] = len(y_true_last)
    
    return metrics, y_true, y_pred, ds.pid_test, ds.t_test

# ---------- 2. 生成数据质量报告 ----------
def generate_data_quality_report(folder):
    """只读取 Dexcom 生成质量报告；不再为了报告预加载所有高频 wearable 文件。"""
    print("\n生成数据质量报告...")
    rows = []

    patient_ids = sorted(
        name for name in os.listdir(folder)
        if len(name) == 3 and name.isdigit() and os.path.isdir(os.path.join(folder, name))
    )
    if not patient_ids:
        raise ValueError(f"在 {folder} 下未找到 001/002/... 患者子文件夹")

    for pid in patient_ids:
        dex_path = os.path.join(folder, pid, f"Dexcom_{pid}.csv")
        if not os.path.exists(dex_path):
            print(f"警告：{pid} 缺少 Dexcom_{pid}.csv，质量报告跳过")
            continue

        df = gd.load_dexcom_csv(dex_path)
        if df.empty:
            print(f"警告：{pid} Dexcom 无有效 EGV，质量报告跳过")
            continue

        df["ts"] = pd.to_datetime(df["ts"])
        start = df["ts"].min()
        end = df["ts"].max()
        days = (end - start).total_seconds() / 86400

        # 与正式 preprocessing 使用同一套“以第一条真实 Dexcom timestamp 为锚点”的 5min grid。
        s = gd.make_glucose_grid(df, freq=gd.FREQ)
        n_grid = len(s)
        n_obs = int(s.notna().sum())
        missing_rate = 1 - (n_obs / n_grid) if n_grid else float("nan")

        is_na = s.isna().astype(int)
        gaps = is_na.groupby((is_na != is_na.shift()).cumsum()).sum()
        gaps = gaps[gaps > 0]
        n_gaps = len(gaps)
        longest_gap = int(gaps.max() * 5) if len(gaps) > 0 else 0

        rows.append({
            "pid": pid,
            "start": start,
            "end": end,
            "days": round(days, 2),
            "n_grid": n_grid,
            "n_observed": n_obs,
            "missing_rate": round(missing_rate, 4),
            "n_gaps": n_gaps,
            "longest_gap_min": longest_gap,
            "glucose_min": float(s.min()),
            "glucose_max": float(s.max()),
            "glucose_mean": float(s.mean()),
        })

    df_report = pd.DataFrame(rows)
    df_report.to_csv("data_quality_report.csv", index=False)
    print("已保存 data_quality_report.csv")
    return df_report

# ---------- 3. 画图函数 ----------
def plot_comparison_results(ds_dict, preds_dict, pids_dict=None, times_dict=None):
    """
    ds_dict: {'Model 1': ds, ...}
    preds_dict: {'Model 1': y_pred, ...}, shape (N, H)

    数据集在训练前已经通过 align_datasets_on_common_samples 对齐，因此每个模型的
    test (pid, time) 顺序一致。这里仍做显式检查，避免画图时悄悄错位。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not ds_dict:
        raise ValueError("ds_dict 为空，无法画图")

    names = list(ds_dict.keys())
    ref_name = names[0]
    ref_ds = ds_dict[ref_name]

    # 选患者 001 作为示例；若公共测试集中没有 001，则使用第一个公共患者。
    common_pids = set(map(str, np.unique(ref_ds.pid_test)))
    for name in names[1:]:
        common_pids &= set(map(str, np.unique(ds_dict[name].pid_test)))
    if not common_pids:
        raise ValueError("所有模型的测试集中没有共同患者，无法绘制对比时间序列")

    target_pid = "001" if "001" in common_pids else sorted(common_pids)[0]
    if target_pid != "001":
        print(f"警告：公共测试样本中未找到患者 001，改用患者 {target_pid}")

    ref_mask = np.asarray(ref_ds.pid_test, dtype=str) == target_pid
    ref_times = pd.DatetimeIndex(ref_ds.t_test[ref_mask])
    y_true = ref_ds.Y_test[ref_mask, :, 0]  # 修复：真实值也必须只取 target patient

    if len(y_true) == 0:
        raise ValueError(f"患者 {target_pid} 没有可绘制的测试样本")

    # 再检查每个模型的该患者时间戳和预测长度是否完全一致。
    patient_preds = {}
    for name, ds in ds_dict.items():
        mask = np.asarray(ds.pid_test, dtype=str) == target_pid
        cur_times = pd.DatetimeIndex(ds.t_test[mask])
        cur_pred = np.asarray(preds_dict[name])[mask]
        if len(cur_times) != len(ref_times) or not np.array_equal(cur_times.asi8, ref_times.asi8):
            raise ValueError(f"{name} 的患者 {target_pid} 测试时间戳与参考模型不一致")
        if len(cur_pred) != len(y_true):
            raise ValueError(f"{name} 的患者 {target_pid} 预测数量与真实值不一致")
        patient_preds[name] = cur_pred

    # 只取前 200 个点避免太挤
    idx = np.arange(min(200, len(y_true)))

    # ----- 图1: 时间序列 (t+30min) -----
    plt.figure(figsize=(13, 4.5))
    plt.plot(ref_times[idx], y_true[idx, ref_ds.H-1], 'k-', lw=2,
             label='Actual (t+30min)')
    for name, pred in patient_preds.items():
        plt.plot(ref_times[idx], pred[idx, ref_ds.H-1], '--', lw=1.2,
                 alpha=0.8, label=name)
    plt.title(f"Patient {target_pid} — 30-min ahead glucose forecast (feature comparison)")
    plt.ylabel("Glucose (mg/dL)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("comparison_timeseries.png", dpi=150)
    plt.close()
    print("已保存 comparison_timeseries.png")

    # ----- 图2: 误差随预测步长变化 -----
    plt.figure(figsize=(7, 5))
    for name, pred in preds_dict.items():
        ds = ds_dict[name]
        rmse_list = []
        for h in range(ds.H):
            yt_h = ds.Y_test[:, h, 0]
            yp_h = pred[:, h]
            rmse_list.append(gm.rmse(yt_h, yp_h))
        horizons_min = np.arange(1, ds.H+1) * 5
        plt.plot(horizons_min, rmse_list, marker='o', label=name)
    plt.xlabel("Prediction horizon (min)")
    plt.ylabel("RMSE (mg/dL)")
    plt.title("Error growth with horizon (feature comparison)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("comparison_error_vs_horizon.png", dpi=150)
    plt.close()
    print("已保存 comparison_error_vs_horizon.png")

    # ----- 图3: 散点图（模型较多时自动排成多行）-----
    import math
    n_models = len(preds_dict)
    ncols = min(3, n_models)
    nrows = int(math.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, pred) in zip(axes, preds_dict.items()):
        ds = ds_dict[name]
        yt = ds.Y_test[:, ds.H-1, 0]
        yp = pred[:, ds.H-1]
        ax.scatter(yt, yp, s=4, alpha=0.3, color='#1f77b4')
        lim = [40, max(300, float(np.nanmax([yt.max(), yp.max()])) + 20)]
        ax.plot(lim, lim, 'k--', lw=1)
        ax.plot(lim, [v*1.2 for v in lim], color='grey', lw=0.8)
        ax.plot(lim, [v*0.8 for v in lim], color='grey', lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Reference (mg/dL)")
        ax.set_ylabel("Predicted (mg/dL)")
        ax.set_title(f"{name} (±20% band)")
        ax.grid(alpha=0.25)
    for ax in axes[n_models:]:
        ax.set_visible(False)
    plt.tight_layout()
    plt.savefig("comparison_scatter_grid.png", dpi=150)
    plt.close()
    print("已保存 comparison_scatter_grid.png")

# ---------- 4. 主函数 ----------
def run_legacy_experiment(argv):
    import warnings

    parser = argparse.ArgumentParser(description="对比不同特征组合的预测性能")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--data", required=True, help="数据文件夹路径")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-cache", action="store_true",
                         help="禁用预处理缓存，每次都重新读取并解析原始 CSV")
    parser.add_argument("--refresh-cache", action="store_true",
                         help="强制重新计算预处理结果并覆盖已有缓存")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    # 生成数据质量报告
    generate_data_quality_report(args.data)

    # 特征组合：保留原来的 3 个 wearable 模型，并新增 3 个 meal ablation。
    # Meal 第一版只使用因果、数值化且相对稳健的 5 个特征：
    #   meal_event, carb_30m, carb_120m, calorie_120m, minutes_since_meal
    meal = list(gd.MEAL_FEATURES)
    feature_sets = {
        "Model 1 (Glucose only)": ["glucose"],
        "Model 2 (+HR+Activity)": ["glucose", "hr", "activity"],
        "Model 3 (+EDA+TEMP)": ["glucose", "hr", "activity", "eda", "temp"],
        "Model 4 (+Meal)": ["glucose"] + meal,
        "Model 5 (+HR+Activity+Meal)": ["glucose", "hr", "activity"] + meal,
        "Model 6 (All+Meal)": ["glucose", "hr", "activity", "eda", "temp"] + meal,
    }

    results = {}
    preds_dict = {}
    ds_dict = {}
    pids_dict = {}
    times_dict = {}

    print("\nMeal features:", ", ".join(gd.MEAL_FEATURES))
    print(f"minutes_since_meal 截断上限: {gd.MEAL_TIME_CAP_MIN:.0f} min")

    # 高速路径：所有原始 CSV 只读取、解析和 5min 聚合一次。
    # 随后在内存中的同一批 patient grids 上构建全部 feature set。
    print("\n一次性读取并按 Dexcom 时间轴对齐多模态数据...")
    t0 = time.perf_counter()
    ds_dict = gd.prepare_comparison_datasets(
        args.data,
        feature_sets=feature_sets,
        L=gd.L_DEFAULT,
        H=gd.H_DEFAULT,
        use_tod=False,
        verbose=False,
        use_cache=not args.no_cache,
        refresh_cache=args.refresh_cache,
    )
    elapsed = time.perf_counter() - t0

    print(f"\n数据预处理与全部特征组合构建完成，用时 {elapsed:.1f} 秒")
    for name, ds in ds_dict.items():
        print(f"  {name}: F={ds.n_features}, train={len(ds.X_train)}, "
              f"val={len(ds.X_val)}, test={len(ds.X_test)}")

    # 不同 feature set 的 missing-rate 条件仍可能留下略不同的窗口；
    # 保留之前的公共样本交集作为最后一道公平性检查。
    print("\n对齐所有模型的公共滑窗样本...")
    align_datasets_on_common_samples(ds_dict)

    for name, ds in ds_dict.items():
        print(f"\n{'='*60}")
        print(f"训练 {name} ...")
        print(f"  对齐后: 特征数 {ds.n_features}, 训练集 {ds.X_train.shape[0]} 样本, "
              f"验证集 {ds.X_val.shape[0]} 样本, 测试集 {ds.X_test.shape[0]} 样本")

        metrics, y_true, y_pred, pids, times = train_and_evaluate(
            ds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
        )
        results[name] = metrics
        preds_dict[name] = y_pred
        pids_dict[name] = pids
        times_dict[name] = times

        print(f"  RMSE: {metrics['RMSE']:.3f}, MAE: {metrics['MAE']:.3f}, "
              f"MARD: {metrics['MARD']:.2f}%, Skill: {metrics['Skill_%']:.2f}%")

    # 保存对比表 (30分钟)
    df_compare = pd.DataFrame(results).T.round(3)
    df_compare = df_compare[["RMSE", "MAE", "MARD", "Skill_%", "n_samples"]]
    df_compare.to_csv("comparison_results.csv")
    print("\n已保存 comparison_results.csv")

    # 保存总体指标 (包含 N 和 Skill，类似 results_overall.csv)
    df_overall = df_compare.copy()
    df_overall.to_csv("comparison_overall_metrics.csv")
    print("已保存 comparison_overall_metrics.csv")

    # 画图
    plot_comparison_results(ds_dict, preds_dict, pids_dict, times_dict)

    # 打印最终汇总
    print("\n" + "="*60)
    print("多模态/进食特征增益对比表 (30-min horizon)")
    print("="*60)
    print(df_compare.to_string())

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--legacy" in argv:
        run_legacy_experiment(argv)
        return

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_cusp_fusion import main as run_forecasts

    run_forecasts(argv, default_model="tefn")


if __name__ == "__main__":
    main()
