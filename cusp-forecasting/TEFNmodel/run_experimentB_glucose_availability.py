"""
Experiment B: How much glucose is actually necessary?

Goal
----
Keep the forecasting model and non-glucose modalities fixed, and progressively
reduce the glucose measurements visible in each 2-hour input window.

Default conditions for L=24, 5-min sampling:
    G24: 24 glucose points (every 5 min)
    G12: 12 glucose points (every 10 min)
    G8 :  8 glucose points (every 15 min)
    G4 :  4 glucose points (every 30 min)
    G2 :  2 glucose points (every 60 min)
    G1 :  only the most recent glucose point
    G0 :  no glucose in the input window

All conditions use the SAME train/val/test windows and the SAME other features:
    HR + Activity + EDA + TEMP + Meal + Time-of-day

Glucose masking is applied AFTER the original windows are constructed, so the
original MAX_INPUT_MISSING rule does not remove sparse-glucose conditions.
Targets Y are never masked.

Two extra input channels are appended:
    glucose_observed      : 1 if glucose is visible at that timestep, else 0
    glucose_age_norm      : minutes since last visible glucose, scaled to [0, 1]
                            within the input window (1 means no recent value)

This script leaves glucose_data5.py and glucose_metrics22.py unchanged.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import glucose_data5 as gd
import glucose_metrics22 as gm

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# 0. Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# -----------------------------------------------------------------------------
# 1. Experiment-B glucose availability conditions
# -----------------------------------------------------------------------------
def build_availability_conditions(L: int) -> dict[str, dict]:
    """
    Create scheduled glucose masks anchored at the prediction time t.

    For L=24 this yields exactly G24/G12/G8/G4/G2/G1/G0.
    For a different L, conditions that cannot be represented exactly are skipped.
    """
    requested = [24, 12, 8, 4, 2, 1, 0]
    conditions = {}

    for n_keep in requested:
        if n_keep > L:
            continue

        if n_keep == 0:
            keep = np.zeros(L, dtype=bool)
            cadence_steps = None
        elif n_keep == 1:
            keep = np.zeros(L, dtype=bool)
            keep[-1] = True
            cadence_steps = None
        else:
            # For the standard L=24 experiment, L must be divisible by n_keep.
            # This gives regular sampling ending exactly at the current time t.
            if L % n_keep != 0:
                continue
            cadence_steps = L // n_keep
            keep = np.zeros(L, dtype=bool)
            keep[np.arange(L - 1, -1, -cadence_steps)] = True

        name = f"G{n_keep}"
        conditions[name] = {
            "n_keep": int(n_keep),
            "keep_mask": keep,
            "cadence_steps": cadence_steps,
        }

    required = {"G24", "G12", "G8", "G4", "G2", "G1", "G0"}
    if L == 24 and set(conditions) != required:
        raise RuntimeError(f"L=24 时应得到 {sorted(required)}，实际得到 {sorted(conditions)}")
    return conditions


def _append_glucose_availability_features(
    X: np.ndarray,
    keep_mask: np.ndarray,
    freq_min: float,
) -> tuple[np.ndarray, dict]:
    """
    Mask glucose channel X[..., 0] according to keep_mask and append:
      1) glucose_observed (0/1)
      2) glucose_age_norm (0~1)

    Existing Dexcom NaNs remain NaN even if the scheduled position is retained.
    """
    X = np.asarray(X, dtype=np.float32).copy()
    if X.ndim != 3:
        raise ValueError(f"X 应为 (N, L, F)，实际 shape={X.shape}")

    N, L, _ = X.shape
    keep_mask = np.asarray(keep_mask, dtype=bool)
    if keep_mask.shape != (L,):
        raise ValueError(f"keep_mask shape 应为 ({L},)，实际 {keep_mask.shape}")

    # Scheduled visibility AND actually observed glucose in the original data.
    scheduled = np.broadcast_to(keep_mask[None, :], (N, L))
    originally_observed = np.isfinite(X[:, :, 0])
    observed = scheduled & originally_observed

    # Hide all non-visible glucose values. Y is untouched elsewhere.
    X[:, :, 0] = np.where(observed, X[:, :, 0], np.nan)

    # Explicit missingness channel.
    observed_feature = observed.astype(np.float32)

    # Time since last visible glucose within this input window.
    # If no glucose has appeared yet, use the full history length as the cap.
    positions = np.arange(L, dtype=np.int32)[None, :]
    seen_positions = np.where(observed, positions, -1)
    last_seen = np.maximum.accumulate(seen_positions, axis=1)
    age_steps = positions - last_seen
    age_steps = np.where(last_seen >= 0, age_steps, L)

    cap_min = float(L * freq_min)
    age_min = np.minimum(age_steps.astype(np.float32) * float(freq_min), cap_min)
    age_norm = age_min / cap_min if cap_min > 0 else age_min

    # Append after original + TOD features. gd.normalize() only standardizes the
    # original physical features; these two channels stay naturally scaled 0~1.
    X_aug = np.concatenate(
        [X, observed_feature[..., None], age_norm[..., None]],
        axis=-1,
    ).astype(np.float32)

    visible_counts = observed.sum(axis=1)
    stats = {
        "actual_mean_glucose_points": float(np.mean(visible_counts)),
        "actual_median_glucose_points": float(np.median(visible_counts)),
        "actual_min_glucose_points": int(np.min(visible_counts)) if len(visible_counts) else 0,
        "actual_max_glucose_points": int(np.max(visible_counts)) if len(visible_counts) else 0,
    }
    return X_aug, stats


def make_sparse_dataset(base_ds, condition: dict, freq_min: float):
    """Deep-copy one common base Dataset and apply the same masking to all splits."""
    ds = copy.deepcopy(base_ds)
    split_stats = {}

    for split in ("train", "val", "test"):
        X = getattr(ds, f"X_{split}")
        X_aug, stats = _append_glucose_availability_features(
            X,
            keep_mask=condition["keep_mask"],
            freq_min=freq_min,
        )
        setattr(ds, f"X_{split}", X_aug)
        split_stats[split] = stats

    return ds, split_stats


# -----------------------------------------------------------------------------
# 2. Fair persistence baseline using only visible glucose
# -----------------------------------------------------------------------------
def last_visible_glucose(X: np.ndarray) -> np.ndarray:
    """Return the last finite glucose in each input window; NaN if none exists."""
    g = np.asarray(X[:, :, 0], dtype=float)
    valid = np.isfinite(g)
    N, L = g.shape

    # Largest valid column index in each row.
    idx_grid = np.broadcast_to(np.arange(L)[None, :], (N, L))
    last_idx = np.max(np.where(valid, idx_grid, -1), axis=1)

    out = np.full(N, np.nan, dtype=float)
    ok = last_idx >= 0
    if np.any(ok):
        out[ok] = g[np.arange(N)[ok], last_idx[ok]]
    return out


# -----------------------------------------------------------------------------
# 3. TEFN training/evaluation
# -----------------------------------------------------------------------------
def train_and_evaluate(
    ds,
    condition_name: str,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
):
    import pypots.forecasting as pf
    from pypots.optim import Adam

    # Reset the seed before every condition to make comparisons less noisy.
    set_seed(seed)

    # Per-patient normalization exactly as in the original run_comparison.
    # Masked glucose values remain NaN; PyPOTS already receives missing values
    # in the original workflow, so this preserves the same missing-data pathway.
    Xtr = gd.normalize(ds.X_train, ds.pid_train, ds.norm)
    Ytr = gd.normalize(ds.Y_train, ds.pid_train, ds.norm)
    Xva = gd.normalize(ds.X_val, ds.pid_val, ds.norm)
    Yva = gd.normalize(ds.Y_val, ds.pid_val, ds.norm)
    Xte = gd.normalize(ds.X_test, ds.pid_test, ds.norm)

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", condition_name)
    common = dict(
        n_steps=ds.L,
        n_features=ds.n_features,
        n_pred_steps=ds.H,
        n_pred_features=1,
        batch_size=batch_size,
        epochs=epochs,
        patience=10,
        optimizer=Adam(lr=lr),
        saving_path=f"./ckpt/experimentB_{safe_name}",
        model_saving_strategy="best",
        verbose=False,
    )
    common.update(n_fod=2, apply_nonstationary_norm=True)

    model = pf.TEFN(**common)
    model.fit(
        train_set={"X": Xtr, "X_pred": Ytr},
        val_set={"X": Xva, "X_pred": Yva},
    )

    result = model.predict({"X": Xte})
    key = "forecasting" if "forecasting" in result else list(result.keys())[0]
    pred_norm = np.asarray(result[key], dtype=np.float32)
    if pred_norm.ndim == 2:
        pred_norm = pred_norm[..., None]

    pred = gd.denormalize(pred_norm[:, : ds.H, :1], ds.pid_test, ds.norm)
    pred = np.clip(pred, 40.0, 400.0)

    y_true = ds.Y_test[:, :, 0]
    y_pred = pred[:, :, 0]

    # Main result: t+30 min when H=6 and freq=5 min.
    y_true_last = y_true[:, ds.H - 1]
    y_pred_last = y_pred[:, ds.H - 1]

    metrics = {
        "RMSE": gm.rmse(y_true_last, y_pred_last),
        "MAE": gm.mae(y_true_last, y_pred_last),
        "MARD": gm.mard(y_true_last, y_pred_last),
        "n_samples": int(len(y_true_last)),
    }

    # Fair baseline: use only the most recent glucose that THIS condition can see.
    pers_pred = last_visible_glucose(ds.X_test)
    ok = np.isfinite(pers_pred) & np.isfinite(y_true_last)
    if np.any(ok):
        pers_rmse = gm.rmse(y_true_last[ok], pers_pred[ok])
        skill = 100.0 * (1.0 - metrics["RMSE"] / pers_rmse) if pers_rmse > 0 else np.nan
    else:
        pers_rmse = np.nan
        skill = np.nan

    metrics["Persistence_RMSE"] = pers_rmse
    metrics["Skill_%"] = skill
    metrics["Persistence_n"] = int(ok.sum())

    # Horizon-wise RMSE for the second plot.
    horizon_rmse = []
    for h in range(ds.H):
        horizon_rmse.append(gm.rmse(y_true[:, h], y_pred[:, h]))

    return metrics, y_true, y_pred, np.asarray(horizon_rmse, dtype=float)


# -----------------------------------------------------------------------------
# 4. Plots
# -----------------------------------------------------------------------------
def plot_density_curve(df: pd.DataFrame, out_path: str) -> None:
    p = df.sort_values("planned_glucose_points")
    plt.figure(figsize=(7.5, 5.0))
    plt.plot(p["planned_glucose_points"], p["RMSE"], marker="o")
    plt.xlabel("Planned glucose measurements in previous 2 h")
    plt.ylabel("30-min RMSE (mg/dL)")
    plt.title("Experiment B: glucose availability vs forecast error")
    plt.xticks(p["planned_glucose_points"].astype(int).tolist())
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_horizon_curves(horizon_dict: dict[str, np.ndarray], freq_min: float, out_path: str) -> None:
    plt.figure(figsize=(8.0, 5.5))
    for name, values in horizon_dict.items():
        horizons = np.arange(1, len(values) + 1) * freq_min
        plt.plot(horizons, values, marker="o", label=name)
    plt.xlabel("Prediction horizon (min)")
    plt.ylabel("RMSE (mg/dL)")
    plt.title("Experiment B: error growth with forecast horizon")
    plt.grid(alpha=0.25)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_recovery_ratio(df: pd.DataFrame, out_path: str) -> None:
    p = df.sort_values("planned_glucose_points")
    plt.figure(figsize=(7.5, 5.0))
    plt.plot(p["planned_glucose_points"], p["RMSE_relative_to_G24_%"], marker="o")
    plt.axhline(10.0, linestyle="--", linewidth=1.2)
    plt.xlabel("Planned glucose measurements in previous 2 h")
    plt.ylabel("RMSE increase vs G24 (%)")
    plt.title("Performance loss relative to dense glucose")
    plt.xticks(p["planned_glucose_points"].astype(int).tolist())
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# -----------------------------------------------------------------------------
# 5. Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment B: progressively reduce glucose availability while keeping multimodal features fixed"
    )
    parser.add_argument("--data", required=True, help="患者数据根目录")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recovery-tolerance",
        type=float,
        default=0.10,
        help="相对 G24 RMSE 允许恶化比例；0.10 表示 10%%",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    # Parse 5-min frequency from gd.FREQ. The current project uses 5min.
    freq_min = pd.Timedelta(gd.FREQ).total_seconds() / 60.0
    L = gd.L_DEFAULT
    H = gd.H_DEFAULT
    history_min = L * freq_min
    horizon_min = H * freq_min

    print("=" * 72)
    print("Experiment B — How much glucose is actually necessary?")
    print("=" * 72)
    print(f"Input history: {history_min:.0f} min ({L} steps)")
    print(f"Forecast horizon: {horizon_min:.0f} min ({H} steps)")
    print("Fixed non-glucose inputs: HR + Activity + EDA + TEMP + Meal + TOD")
    print("Glucose is masked AFTER common windows are built; Y is never masked.")

    # Fixed physical feature set. Time-of-day is appended by make_windows(use_tod=True).
    feature_cols = ["glucose", "hr", "activity", "eda", "temp"] + list(gd.MEAL_FEATURES)

    print("\nPreparing ONE common base dataset...")
    t0 = time.perf_counter()
    base_dict = gd.prepare_comparison_datasets(
        args.data,
        feature_sets={"ExperimentB_Base": feature_cols},
        L=L,
        H=H,
        use_tod=True,
        verbose=False,
        use_cache=not args.no_cache,
        refresh_cache=args.refresh_cache,
    )
    base_ds = base_dict["ExperimentB_Base"]
    elapsed = time.perf_counter() - t0

    print(
        f"Base dataset ready in {elapsed:.1f}s: "
        f"train={len(base_ds.X_train)}, val={len(base_ds.X_val)}, "
        f"test={len(base_ds.X_test)}, base F={base_ds.n_features}"
    )
    print("Note: base F includes 2 TOD channels; each sparse condition appends 2 glucose-availability channels.")

    conditions = build_availability_conditions(L)
    # Train from dense to sparse for intuitive logs.
    order = [name for name in ["G24", "G12", "G8", "G4", "G2", "G1", "G0"] if name in conditions]

    results = {}
    horizon_dict = {}

    for name in order:
        condition = conditions[name]
        ds, split_stats = make_sparse_dataset(base_ds, condition, freq_min=freq_min)

        n_keep = condition["n_keep"]
        cadence_steps = condition["cadence_steps"]
        if n_keep == 0:
            cadence_min = np.nan
            description = "no glucose"
        elif n_keep == 1:
            cadence_min = np.nan
            description = "latest glucose only"
        else:
            cadence_min = cadence_steps * freq_min
            description = f"every {cadence_min:.0f} min, anchored at t"

        print("\n" + "=" * 72)
        print(f"Training {name}: planned {n_keep}/{L} glucose points ({description})")
        print(
            "Actual visible glucose points/window "
            f"train={split_stats['train']['actual_mean_glucose_points']:.2f}, "
            f"val={split_stats['val']['actual_mean_glucose_points']:.2f}, "
            f"test={split_stats['test']['actual_mean_glucose_points']:.2f}"
        )
        print(f"Model input feature count after augmentation: {ds.n_features}")

        metrics, y_true, y_pred, horizon_rmse = train_and_evaluate(
            ds,
            condition_name=name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )

        row = dict(metrics)
        row.update(
            {
                "planned_glucose_points": int(n_keep),
                "planned_density_%": 100.0 * n_keep / L,
                "cadence_min": cadence_min,
                "actual_mean_glucose_points_test": split_stats["test"]["actual_mean_glucose_points"],
                "actual_median_glucose_points_test": split_stats["test"]["actual_median_glucose_points"],
                "input_features": int(ds.n_features),
            }
        )
        results[name] = row
        horizon_dict[name] = horizon_rmse

        print(
            f"{name}: RMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, "
            f"MARD={metrics['MARD']:.2f}%, "
            f"Persistence_RMSE={metrics['Persistence_RMSE']:.3f}, "
            f"Skill={metrics['Skill_%']:.2f}%"
            if np.isfinite(metrics["Persistence_RMSE"])
            else
            f"{name}: RMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, "
            f"MARD={metrics['MARD']:.2f}%, Persistence/Skill=N/A"
        )

    df = pd.DataFrame(results).T

    # Dense G24 is the predeclared reference for relative recovery.
    if "G24" not in df.index:
        raise RuntimeError("缺少 G24，无法计算相对恢复性能")
    dense_rmse = float(df.loc["G24", "RMSE"])
    df["RMSE_relative_to_G24_%"] = 100.0 * (df["RMSE"] / dense_rmse - 1.0)
    threshold = dense_rmse * (1.0 + args.recovery_tolerance)
    df[f"within_{int(args.recovery_tolerance * 100)}pct_of_G24"] = df["RMSE"] <= threshold

    # Reorder for readability.
    preferred_cols = [
        "planned_glucose_points",
        "planned_density_%",
        "cadence_min",
        "actual_mean_glucose_points_test",
        "RMSE",
        "MAE",
        "MARD",
        "Persistence_RMSE",
        "Skill_%",
        "RMSE_relative_to_G24_%",
        f"within_{int(args.recovery_tolerance * 100)}pct_of_G24",
        "n_samples",
        "input_features",
    ]
    df = df[preferred_cols]

    out_csv = "experimentB_glucose_availability_results.csv"
    df.round(4).to_csv(out_csv)

    # Automatically report the sparsest tested condition that meets the tolerance.
    ok_df = df[df[f"within_{int(args.recovery_tolerance * 100)}pct_of_G24"]].copy()
    if len(ok_df):
        sparsest_name = ok_df["planned_glucose_points"].astype(float).idxmin()
        sparsest_points = int(df.loc[sparsest_name, "planned_glucose_points"])
        sparsest_rmse = float(df.loc[sparsest_name, "RMSE"])
    else:
        sparsest_name = None
        sparsest_points = None
        sparsest_rmse = None

    plot_density_curve(df, "experimentB_rmse_vs_glucose_density.png")
    plot_horizon_curves(horizon_dict, freq_min, "experimentB_error_vs_horizon.png")
    plot_recovery_ratio(df, "experimentB_relative_rmse_vs_density.png")

    print("\n" + "=" * 72)
    print(f"Experiment B summary ({horizon_min:.0f}-min horizon)")
    print("=" * 72)
    print(df.round(3).to_string())
    print(f"\nDense G24 RMSE = {dense_rmse:.3f} mg/dL")
    print(
        f"Recovery criterion: RMSE <= G24 * (1 + {args.recovery_tolerance:.0%}) "
        f"= {threshold:.3f} mg/dL"
    )
    if sparsest_name is not None:
        print(
            f"Sparsest tested condition meeting criterion: {sparsest_name} "
            f"({sparsest_points} glucose points / previous {history_min:.0f} min), "
            f"RMSE={sparsest_rmse:.3f}"
        )
    else:
        print("No tested sparse condition met the recovery criterion.")

    print("\nSaved:")
    print(f"  {out_csv}")
    print("  experimentB_rmse_vs_glucose_density.png")
    print("  experimentB_error_vs_horizon.png")
    print("  experimentB_relative_rmse_vs_density.png")


if __name__ == "__main__":
    main()