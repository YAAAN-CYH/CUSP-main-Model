"""
Experiment D: Density x Recency of sparse glucose measurements
===============================================================

Research question
-----------------
If no glucose input is not reliable enough, how much sparse / intermittent glucose
information is minimally required, together with wearable + meal features, to recover
forecasting performance close to dense CGM?

This experiment crosses two factors:
  1) glucose density: number of scheduled glucose points visible in the 2-hour input;
  2) glucose recency: age (minutes) of the latest scheduled glucose point at forecast time t.

Default CORE conditions (L=24, 5-min sampling)
----------------------------------------------
Reference:
  Dense_G24 : all 24 glucose points, every 5 min (dense-CGM reference)

4-point schedules, 30-min cadence:
  G4_A0   : ages [0, 30, 60, 90] min
  G4_A15  : ages [15, 45, 75, 105] min

2-point schedules, 60-min cadence:
  G2_A0   : ages [0, 60] min
  G2_A15  : ages [15, 75] min
  G2_A30  : ages [30, 90] min
  G2_A45  : ages [45, 105] min

1-point schedules:
  G1_A0, G1_A15, G1_A30, G1_A45, G1_A60, G1_A90, G1_A115

NoG:
  no glucose visible in the input window

All conditions use the SAME train/val/test windows and the SAME non-glucose features:
  HR + Activity + EDA + TEMP + 5 Meal features + Time-of-day.
Targets Y are never masked.

Confidence intervals
--------------------
Same design as Experiment C:
  * train each condition with multiple random seeds;
  * hierarchical patient-cluster bootstrap;
  * each bootstrap replicate chooses one trained seed and resamples patients with replacement;
  * all windows belonging to a sampled patient are retained as a cluster;
  * paired comparison uses the SAME seed and SAME resampled patients for the sparse condition
    and Dense_G24 reference.

Primary recovery criterion
-------------------------
A sparse condition is considered recovered / non-inferior only when the UPPER bound of the
paired confidence interval for relative RMSE increase vs Dense_G24 is <= the prespecified
margin (default 10%).

This is intentionally conservative and directly answers the practical question:
  "What is the sparsest and stalest glucose schedule that is still within 10% of dense CGM
   with 95% confidence?"
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import re
import time
import warnings
from collections import OrderedDict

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
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass
    except Exception:
        pass


def parse_seeds(text: str) -> list[int]:
    vals = []
    for part in text.split(","):
        part = part.strip()
        if part:
            vals.append(int(part))
    if not vals:
        raise ValueError("--seeds 至少需要一个整数，例如 42,52,62,72,82")
    if len(set(vals)) != len(vals):
        raise ValueError("--seeds 中不要重复同一个 seed")
    return vals


# -----------------------------------------------------------------------------
# 1. Density x recency conditions
# -----------------------------------------------------------------------------
def _mask_from_ages(L: int, freq_min: float, ages_min: list[float]) -> np.ndarray:
    """Create a scheduled visibility mask from explicit glucose ages relative to t."""
    keep = np.zeros(L, dtype=bool)
    max_age = (L - 1) * freq_min

    for age in ages_min:
        if age < -1e-9 or age > max_age + 1e-9:
            raise ValueError(
                f"glucose age={age} min 超出当前窗口可表示范围 0~{max_age:.1f} min"
            )
        steps_float = age / freq_min
        steps = int(round(steps_float))
        if not np.isclose(steps_float, steps):
            raise ValueError(
                f"age={age} min 不是采样间隔 {freq_min:g} min 的整数倍"
            )
        idx = L - 1 - steps
        keep[idx] = True

    if int(keep.sum()) != len(set(float(a) for a in ages_min)):
        raise ValueError(f"ages_min={ages_min} 映射到重复时间点")
    return keep


def _add_condition(
    conditions: OrderedDict[str, dict],
    name: str,
    L: int,
    freq_min: float,
    ages_min: list[float],
    cadence_min: float | None,
    group: str,
) -> None:
    ages = sorted([float(x) for x in ages_min])
    keep = _mask_from_ages(L, freq_min, ages)
    latest_age = float(min(ages)) if ages else np.nan
    conditions[name] = {
        "keep_mask": keep,
        "planned_glucose_points": int(len(ages)),
        "planned_latest_age_min": latest_age,
        "planned_ages_min": ages,
        "cadence_min": float(cadence_min) if cadence_min is not None else np.nan,
        "density_group": group,
    }


def build_density_recency_conditions(
    L: int,
    freq_min: float,
    grid_mode: str = "core",
) -> OrderedDict[str, dict]:
    """
    Build Experiment-D schedules.

    core (recommended first run): targeted grid around the G1/G2/G4 breakpoint.
    fine: all feasible 5-min recency shifts for G1, G2@60-min cadence, G4@30-min cadence.
          This is computationally expensive.
    """
    max_age = (L - 1) * freq_min
    if not np.isclose(freq_min, 5.0) or L != 24:
        print(
            "提示：默认 Experiment D 条件按 L=24, FREQ=5min 设计；"
            "当前配置不同，将只保留可表示的条件。"
        )

    conditions: OrderedDict[str, dict] = OrderedDict()

    # Dense reference: every point in the input window.
    dense_ages = [i * freq_min for i in range(L)]
    _add_condition(
        conditions,
        "Dense_G24",
        L,
        freq_min,
        dense_ages,
        cadence_min=freq_min,
        group="Dense",
    )

    def feasible(ages):
        return all(0 <= a <= max_age + 1e-9 for a in ages)

    if grid_mode == "core":
        # 4 points, 30-min cadence. With a 115-min oldest timestamp, A15 is the
        # latest shifted schedule that still retains four full 30-min-spaced points
        # among the pre-specified 15-min recency grid.
        for latest_age in [0, 15]:
            ages = [latest_age + 30 * k for k in range(4)]
            if feasible(ages):
                _add_condition(
                    conditions, f"G4_A{latest_age}", L, freq_min, ages,
                    cadence_min=30, group="G4"
                )

        # 2 points, 60-min cadence.
        for latest_age in [0, 15, 30, 45]:
            ages = [latest_age, latest_age + 60]
            if feasible(ages):
                _add_condition(
                    conditions, f"G2_A{latest_age}", L, freq_min, ages,
                    cadence_min=60, group="G2"
                )

        # One glucose point: reuse the key recency levels from Experiment C.
        single_ages = [0, 15, 30, 45, 60, 90]
        if max_age not in single_ages:
            single_ages.append(max_age)
        for latest_age in single_ages:
            if latest_age <= max_age + 1e-9:
                label = int(latest_age) if float(latest_age).is_integer() else latest_age
                _add_condition(
                    conditions, f"G1_A{label}", L, freq_min, [latest_age],
                    cadence_min=np.nan, group="G1"
                )

    elif grid_mode == "fine":
        # Fine 5-min recency sweep. Potentially many TEFN trainings.
        # G4: age + 3*30 <= max_age
        latest = 0.0
        while latest + 90 <= max_age + 1e-9:
            ages = [latest + 30 * k for k in range(4)]
            label = int(latest) if float(latest).is_integer() else latest
            _add_condition(
                conditions, f"G4_A{label}", L, freq_min, ages,
                cadence_min=30, group="G4"
            )
            latest += freq_min

        # G2: age + 60 <= max_age
        latest = 0.0
        while latest + 60 <= max_age + 1e-9:
            ages = [latest, latest + 60]
            label = int(latest) if float(latest).is_integer() else latest
            _add_condition(
                conditions, f"G2_A{label}", L, freq_min, ages,
                cadence_min=60, group="G2"
            )
            latest += freq_min

        # G1: every representable age.
        latest = 0.0
        while latest <= max_age + 1e-9:
            label = int(latest) if float(latest).is_integer() else latest
            _add_condition(
                conditions, f"G1_A{label}", L, freq_min, [latest],
                cadence_min=np.nan, group="G1"
            )
            latest += freq_min
    else:
        raise ValueError("--grid-mode 只能是 core 或 fine")

    # No-glucose control.
    conditions["NoG"] = {
        "keep_mask": np.zeros(L, dtype=bool),
        "planned_glucose_points": 0,
        "planned_latest_age_min": np.nan,
        "planned_ages_min": [],
        "cadence_min": np.nan,
        "density_group": "NoG",
    }

    return conditions


def _append_glucose_availability_features(
    X: np.ndarray,
    keep_mask: np.ndarray,
    freq_min: float,
) -> tuple[np.ndarray, dict]:
    """
    Mask glucose X[...,0] according to a scheduled mask and append:
      1) glucose_observed: 0/1 at each historical step
      2) glucose_age_norm: causal time since last visible glucose, scaled to [0,1]

    Original Dexcom NaNs remain unavailable even at scheduled positions.
    """
    X = np.asarray(X, dtype=np.float32).copy()
    if X.ndim != 3:
        raise ValueError(f"X 应为 (N,L,F)，实际 shape={X.shape}")

    N, L, _ = X.shape
    keep_mask = np.asarray(keep_mask, dtype=bool)
    if keep_mask.shape != (L,):
        raise ValueError(f"keep_mask shape 应为 ({L},)，实际 {keep_mask.shape}")

    scheduled = np.broadcast_to(keep_mask[None, :], (N, L))
    originally_observed = np.isfinite(X[:, :, 0])
    observed = scheduled & originally_observed

    # Hide non-visible glucose. Targets Y are not changed anywhere.
    X[:, :, 0] = np.where(observed, X[:, :, 0], np.nan)

    observed_feature = observed.astype(np.float32)

    # Causal age since the latest actually visible glucose at every historical step.
    positions = np.arange(L, dtype=np.int32)[None, :]
    seen_positions = np.where(observed, positions, -1)
    last_seen = np.maximum.accumulate(seen_positions, axis=1)
    age_steps = positions - last_seen
    age_steps = np.where(last_seen >= 0, age_steps, L)

    cap_min = float(L * freq_min)
    age_min = np.minimum(age_steps.astype(np.float32) * float(freq_min), cap_min)
    age_norm = age_min / cap_min if cap_min > 0 else age_min

    X_aug = np.concatenate(
        [X, observed_feature[..., None], age_norm[..., None]], axis=-1
    ).astype(np.float32)

    visible_counts = observed.sum(axis=1)
    has_visible = visible_counts > 0
    anchor_age = age_min[:, -1].astype(float)
    anchor_age = np.where(has_visible, anchor_age, np.nan)

    # Actual age of last visible glucose may be older than the scheduled latest age
    # if that scheduled Dexcom point was originally missing but an older scheduled point exists.
    stats = {
        "actual_mean_glucose_points": float(np.mean(visible_counts)),
        "actual_median_glucose_points": float(np.median(visible_counts)),
        "actual_visible_fraction": float(np.mean(has_visible)),
        "actual_mean_anchor_age_min": (
            float(np.nanmean(anchor_age)) if np.any(has_visible) else np.nan
        ),
    }
    return X_aug, stats


def make_condition_dataset(base_ds, condition: dict, freq_min: float):
    """Deep-copy the common base Dataset and apply one D-condition to all splits."""
    ds = copy.deepcopy(base_ds)
    split_stats = {}
    for split in ("train", "val", "test"):
        X = getattr(ds, f"X_{split}")
        X_aug, stats = _append_glucose_availability_features(
            X, condition["keep_mask"], freq_min
        )
        setattr(ds, f"X_{split}", X_aug)
        split_stats[split] = stats
    return ds, split_stats


# -----------------------------------------------------------------------------
# 2. Metrics and fair persistence baseline
# -----------------------------------------------------------------------------
def last_visible_glucose(X: np.ndarray) -> np.ndarray:
    """Return the last finite glucose in each input window; NaN if none exists."""
    g = np.asarray(X[:, :, 0], dtype=float)
    valid = np.isfinite(g)
    N, L = g.shape
    idx_grid = np.broadcast_to(np.arange(L)[None, :], (N, L))
    last_idx = np.max(np.where(valid, idx_grid, -1), axis=1)

    out = np.full(N, np.nan, dtype=float)
    ok = last_idx >= 0
    if np.any(ok):
        out[ok] = g[np.arange(N)[ok], last_idx[ok]]
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": gm.rmse(y_true, y_pred),
        "MAE": gm.mae(y_true, y_pred),
        "MARD": gm.mard(y_true, y_pred),
    }


# -----------------------------------------------------------------------------
# 3. TEFN training / prediction
# -----------------------------------------------------------------------------
def train_and_predict(
    ds,
    condition_name: str,
    seed: int,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
):
    import pypots.forecasting as pf
    from pypots.optim import Adam

    set_seed(seed)

    Xtr = gd.normalize(ds.X_train, ds.pid_train, ds.norm)
    Ytr = gd.normalize(ds.Y_train, ds.pid_train, ds.norm)
    Xva = gd.normalize(ds.X_val, ds.pid_val, ds.norm)
    Yva = gd.normalize(ds.Y_val, ds.pid_val, ds.norm)
    Xte = gd.normalize(ds.X_test, ds.pid_test, ds.norm)

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", condition_name)
    ckpt_dir = f"./ckpt/experimentD_{safe_name}_seed{seed}"

    common = dict(
        n_steps=ds.L,
        n_features=ds.n_features,
        n_pred_steps=ds.H,
        n_pred_features=1,
        batch_size=batch_size,
        epochs=epochs,
        patience=10,
        optimizer=Adam(lr=lr),
        saving_path=ckpt_dir,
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

    y_true = ds.Y_test[:, :, 0].astype(float)
    y_pred = pred[:, :, 0].astype(float)
    return y_true, y_pred


# -----------------------------------------------------------------------------
# 4. Hierarchical patient-cluster bootstrap CI
# -----------------------------------------------------------------------------
def _build_pid_index(pids: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    pids = np.asarray(pids, dtype=str)
    unique = np.unique(pids)
    mapping = {pid: np.flatnonzero(pids == pid) for pid in unique}
    return unique, mapping


def hierarchical_bootstrap_ci(
    y_true: np.ndarray,
    pred_by_seed: np.ndarray,
    pids: np.ndarray,
    n_boot: int,
    bootstrap_seed: int,
    ref_pred_by_seed: np.ndarray | None = None,
    ci: float = 0.95,
    reference_label: str = "Dense_G24",
) -> dict[str, float]:
    """
    Hierarchical bootstrap identical in spirit to Experiment C.

    Each replicate:
      * choose one trained seed;
      * resample patient clusters with replacement;
      * include all windows for each selected patient;
      * compute metrics;
      * if reference predictions are provided, compute paired delta and relative RMSE
        using the SAME seed and SAME patient sample.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred_by_seed = np.asarray(pred_by_seed, dtype=float)
    if pred_by_seed.ndim != 2:
        raise ValueError("pred_by_seed 应为 (n_seeds, n_samples)")
    if pred_by_seed.shape[1] != len(y_true):
        raise ValueError("pred_by_seed 与 y_true 样本数不一致")

    if ref_pred_by_seed is not None:
        ref_pred_by_seed = np.asarray(ref_pred_by_seed, dtype=float)
        if ref_pred_by_seed.shape != pred_by_seed.shape:
            raise ValueError("ref_pred_by_seed shape 必须与 pred_by_seed 完全一致")

    unique_pids, pid_to_idx = _build_pid_index(pids)
    if len(unique_pids) < 2:
        raise ValueError("patient-cluster bootstrap 至少需要 2 个测试患者")

    rng = np.random.default_rng(bootstrap_seed)
    n_seeds = pred_by_seed.shape[0]
    n_patients = len(unique_pids)

    rmse_vals = np.empty(n_boot, dtype=float)
    mae_vals = np.empty(n_boot, dtype=float)
    mard_vals = np.empty(n_boot, dtype=float)
    delta_vals = np.full(n_boot, np.nan, dtype=float)
    relative_vals = np.full(n_boot, np.nan, dtype=float)

    for b in range(n_boot):
        seed_idx = int(rng.integers(0, n_seeds))
        sampled_pids = rng.choice(unique_pids, size=n_patients, replace=True)
        idx = np.concatenate([pid_to_idx[str(pid)] for pid in sampled_pids])

        yt = y_true[idx]
        yp = pred_by_seed[seed_idx, idx]
        m = compute_metrics(yt, yp)
        rmse_vals[b] = m["RMSE"]
        mae_vals[b] = m["MAE"]
        mard_vals[b] = m["MARD"]

        if ref_pred_by_seed is not None:
            ref_yp = ref_pred_by_seed[seed_idx, idx]
            ref_rmse = gm.rmse(yt, ref_yp)
            if ref_rmse > 0:
                delta_vals[b] = m["RMSE"] - ref_rmse
                relative_vals[b] = 100.0 * (m["RMSE"] / ref_rmse - 1.0)

    alpha = (1.0 - ci) / 2.0
    lo_q = 100.0 * alpha
    hi_q = 100.0 * (1.0 - alpha)

    def qpair(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return np.nan, np.nan
        return tuple(np.percentile(values, [lo_q, hi_q]))

    rmse_lo, rmse_hi = qpair(rmse_vals)
    mae_lo, mae_hi = qpair(mae_vals)
    mard_lo, mard_hi = qpair(mard_vals)
    delta_lo, delta_hi = qpair(delta_vals)
    rel_lo, rel_hi = qpair(relative_vals)

    key = re.sub(r"[^A-Za-z0-9]+", "_", reference_label).strip("_")
    return {
        "RMSE_CI_low": rmse_lo,
        "RMSE_CI_high": rmse_hi,
        "MAE_CI_low": mae_lo,
        "MAE_CI_high": mae_hi,
        "MARD_CI_low": mard_lo,
        "MARD_CI_high": mard_hi,
        f"Delta_RMSE_vs_{key}_CI_low": delta_lo,
        f"Delta_RMSE_vs_{key}_CI_high": delta_hi,
        f"RMSE_relative_to_{key}_CI_low_%": rel_lo,
        f"RMSE_relative_to_{key}_CI_high_%": rel_hi,
        "bootstrap_replicates": int(n_boot),
        "n_test_patients": int(n_patients),
    }


# -----------------------------------------------------------------------------
# 5. Plots
# -----------------------------------------------------------------------------
def plot_rmse_with_ci(df: pd.DataFrame, out_path: str) -> None:
    labels = df.index.tolist()
    x = np.arange(len(labels))
    y = df["RMSE_mean"].to_numpy(dtype=float)
    lo = df["RMSE_CI_low"].to_numpy(dtype=float)
    hi = df["RMSE_CI_high"].to_numpy(dtype=float)
    yerr = np.vstack([np.maximum(0, y - lo), np.maximum(0, hi - y)])

    plt.figure(figsize=(13.0, 6.0))
    plt.errorbar(x, y, yerr=yerr, marker="o", capsize=3)
    plt.xticks(x, labels, rotation=55, ha="right")
    plt.xlabel("Density x recency condition")
    plt.ylabel("30-min RMSE (mg/dL)")
    plt.title("Experiment D: density x recency with hierarchical bootstrap CI")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def plot_relative_loss_with_ci(
    df: pd.DataFrame,
    tolerance_pct: float,
    out_path: str,
) -> None:
    labels = df.index.tolist()
    x = np.arange(len(labels))
    y = df["RMSE_relative_to_Dense_G24_mean_%"].to_numpy(dtype=float)
    lo = df["RMSE_relative_to_Dense_G24_CI_low_%"].to_numpy(dtype=float)
    hi = df["RMSE_relative_to_Dense_G24_CI_high_%"].to_numpy(dtype=float)
    yerr = np.vstack([np.maximum(0, y - lo), np.maximum(0, hi - y)])

    plt.figure(figsize=(13.0, 6.0))
    plt.errorbar(x, y, yerr=yerr, marker="o", capsize=3)
    plt.axhline(tolerance_pct, linestyle="--", linewidth=1.2)
    plt.axhline(0.0, linestyle=":", linewidth=1.0)
    plt.xticks(x, labels, rotation=55, ha="right")
    plt.xlabel("Density x recency condition")
    plt.ylabel("RMSE increase vs Dense_G24 (%)")
    plt.title("Experiment D: paired performance loss vs dense-CGM reference")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _heatmap_matrix(df: pd.DataFrame, value_col: str):
    sub = df[(df["planned_glucose_points"] > 0) & (df.index != "Dense_G24")].copy()
    densities = sorted(sub["planned_glucose_points"].astype(int).unique(), reverse=True)
    ages = sorted(sub["planned_latest_glucose_age_min"].dropna().astype(float).unique())

    matrix = np.full((len(densities), len(ages)), np.nan, dtype=float)
    for i, d in enumerate(densities):
        for j, age in enumerate(ages):
            rows = sub[
                (sub["planned_glucose_points"].astype(int) == d)
                & np.isclose(sub["planned_latest_glucose_age_min"].astype(float), age)
            ]
            if len(rows):
                matrix[i, j] = float(rows.iloc[0][value_col])
    return densities, ages, matrix


def plot_density_recency_heatmap(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    cbar_label: str,
    out_path: str,
) -> None:
    densities, ages, matrix = _heatmap_matrix(df, value_col)
    if matrix.size == 0:
        return

    masked = np.ma.masked_invalid(matrix)
    plt.figure(figsize=(10.5, 5.0))
    im = plt.imshow(masked, aspect="auto")
    plt.colorbar(im, label=cbar_label)
    plt.xticks(np.arange(len(ages)), [f"{a:g}" for a in ages])
    plt.yticks(np.arange(len(densities)), [str(d) for d in densities])
    plt.xlabel("Latest glucose age (min)")
    plt.ylabel("Planned glucose points in input window")
    plt.title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                plt.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def plot_horizon_seed_mean(
    horizon_by_condition: dict[str, np.ndarray],
    freq_min: float,
    out_path: str,
) -> None:
    plt.figure(figsize=(10.0, 6.0))
    for name, arr in horizon_by_condition.items():
        arr = np.asarray(arr, dtype=float)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        horizons = np.arange(1, len(mean) + 1) * freq_min
        plt.plot(horizons, mean, marker="o", label=name)
        plt.fill_between(horizons, mean - sd, mean + sd, alpha=0.08)
    plt.xlabel("Prediction horizon (min)")
    plt.ylabel("RMSE (mg/dL)")
    plt.title("Experiment D: horizon error (mean ± seed SD)")
    plt.grid(alpha=0.25)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment D: density x recency sparse-glucose schedules with "
            "multi-seed hierarchical patient-cluster bootstrap CI"
        )
    )
    parser.add_argument("--data", required=True, help="患者数据根目录")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62,72,82",
        help="重复训练 seeds，逗号分隔；默认 5 个",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="hierarchical patient-cluster bootstrap 次数，默认 2000",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20260911)
    parser.add_argument(
        "--ci",
        type=float,
        default=0.95,
        help="置信区间水平，默认 0.95",
    )
    parser.add_argument(
        "--noninferiority-margin",
        type=float,
        default=0.10,
        help="相对 Dense_G24 允许的 RMSE 恶化比例；0.10 表示 10%%",
    )
    parser.add_argument(
        "--grid-mode",
        choices=["core", "fine"],
        default="core",
        help=(
            "core=推荐的精简 density×recency 条件；"
            "fine=每 5min 平移的细网格，训练次数很多"
        ),
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    if args.bootstrap < 200:
        raise ValueError("--bootstrap 建议至少 200；正式结果建议 1000~5000")
    if not (0.5 < args.ci < 1.0):
        raise ValueError("--ci 应在 (0.5, 1.0) 之间")

    seeds = parse_seeds(args.seeds)
    set_seed(seeds[0])

    freq_min = pd.Timedelta(gd.FREQ).total_seconds() / 60.0
    L = gd.L_DEFAULT
    H = gd.H_DEFAULT
    history_nominal_min = L * freq_min
    oldest_age_min = (L - 1) * freq_min
    horizon_min = H * freq_min

    print("=" * 88)
    print("Experiment D — Density x Recency: minimum sparse glucose requirement")
    print("=" * 88)
    print(f"Input: {L} steps x {freq_min:.0f} min (nominal {history_nominal_min:.0f}-min history)")
    print(f"Oldest timestamp: t-{oldest_age_min:.0f} min")
    print(f"Forecast horizon: {horizon_min:.0f} min")
    print("Fixed non-glucose inputs: HR + Activity + EDA + TEMP + Meal + TOD")
    print("Reference: Dense_G24 (all 24 glucose points)")
    print(f"Grid mode: {args.grid_mode}")
    print(f"Training seeds: {seeds}")
    print(f"CI: {args.ci:.0%}, bootstrap={args.bootstrap} patient-cluster replicates")

    # Same base physical features as Experiments B/C; TOD is appended by make_windows.
    feature_cols = ["glucose", "hr", "activity", "eda", "temp"] + list(gd.MEAL_FEATURES)

    print("\nPreparing ONE common base dataset...")
    t0 = time.perf_counter()
    base_dict = gd.prepare_comparison_datasets(
        args.data,
        feature_sets={"ExperimentD_Base": feature_cols},
        L=L,
        H=H,
        use_tod=True,
        verbose=False,
        use_cache=not args.no_cache,
        refresh_cache=args.refresh_cache,
    )
    base_ds = base_dict["ExperimentD_Base"]
    elapsed = time.perf_counter() - t0
    print(
        f"Base dataset ready in {elapsed:.1f}s: "
        f"train={len(base_ds.X_train)}, val={len(base_ds.X_val)}, "
        f"test={len(base_ds.X_test)}, base F={base_ds.n_features}"
    )

    conditions = build_density_recency_conditions(L, freq_min, args.grid_mode)
    print(f"Experiment D conditions: {len(conditions)}")
    print("  " + ", ".join(conditions.keys()))
    print(f"Total TEFN trainings = {len(conditions)} x {len(seeds)} = {len(conditions) * len(seeds)}")

    condition_store: dict[str, dict] = {}
    per_seed_rows = []
    horizon_by_condition = {}

    for cond_idx, (name, condition) in enumerate(conditions.items(), start=1):
        ds, split_stats = make_condition_dataset(base_ds, condition, freq_min)

        age_text = (
            "no glucose"
            if name == "NoG"
            else f"latest age={condition['planned_latest_age_min']:.0f} min"
        )
        ages_text = ",".join(f"{x:g}" for x in condition["planned_ages_min"])
        print("\n" + "=" * 88)
        print(
            f"[{cond_idx}/{len(conditions)}] {name}: "
            f"planned points={condition['planned_glucose_points']}, {age_text}, "
            f"ages=[{ages_text}]"
        )
        print(
            "Actual mean visible glucose points/window: "
            f"train={split_stats['train']['actual_mean_glucose_points']:.3f}, "
            f"val={split_stats['val']['actual_mean_glucose_points']:.3f}, "
            f"test={split_stats['test']['actual_mean_glucose_points']:.3f}"
        )
        print(
            f"Actual test visible fraction={split_stats['test']['actual_visible_fraction']:.3f}; "
            f"mean latest age={split_stats['test']['actual_mean_anchor_age_min']:.2f} min"
            if np.isfinite(split_stats['test']['actual_mean_anchor_age_min'])
            else f"Actual test visible fraction={split_stats['test']['actual_visible_fraction']:.3f}; latest age=N/A"
        )
        print(f"Model input features after augmentation: {ds.n_features}")

        preds_seed = []
        horizon_seed = []
        y_true_reference = None

        for seed in seeds:
            print(f"  training seed {seed} ...", flush=True)
            y_true, y_pred = train_and_predict(
                ds,
                condition_name=name,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )

            if y_true_reference is None:
                y_true_reference = y_true
            elif not np.allclose(y_true_reference, y_true, equal_nan=True):
                raise RuntimeError(f"{name}: 不同 seed 的 y_true 不一致")

            y_true_last = y_true[:, H - 1]
            y_pred_last = y_pred[:, H - 1]
            met = compute_metrics(y_true_last, y_pred_last)

            pers_pred = last_visible_glucose(ds.X_test)
            ok = np.isfinite(pers_pred) & np.isfinite(y_true_last)
            pers_rmse = gm.rmse(y_true_last[ok], pers_pred[ok]) if np.any(ok) else np.nan
            skill = (
                100.0 * (1.0 - met["RMSE"] / pers_rmse)
                if np.isfinite(pers_rmse) and pers_rmse > 0
                else np.nan
            )

            per_seed_rows.append(
                {
                    "condition": name,
                    "density_group": condition["density_group"],
                    "planned_glucose_points": condition["planned_glucose_points"],
                    "planned_latest_glucose_age_min": condition["planned_latest_age_min"],
                    "planned_cadence_min": condition["cadence_min"],
                    "planned_ages_min": ages_text,
                    "seed": seed,
                    "RMSE": met["RMSE"],
                    "MAE": met["MAE"],
                    "MARD": met["MARD"],
                    "Persistence_RMSE": pers_rmse,
                    "Skill_%": skill,
                    "n_samples": len(y_true_last),
                    "n_test_patients": len(np.unique(ds.pid_test)),
                }
            )
            preds_seed.append(y_pred_last)

            h_rmse = [gm.rmse(y_true[:, h], y_pred[:, h]) for h in range(H)]
            horizon_seed.append(h_rmse)

            print(
                f"    RMSE={met['RMSE']:.3f}, MAE={met['MAE']:.3f}, "
                f"MARD={met['MARD']:.2f}%"
            )

        condition_store[name] = {
            "condition": condition,
            "split_stats": split_stats,
            "ds": ds,
            "y_true_last": y_true_reference[:, H - 1],
            "pred_by_seed": np.stack(preds_seed, axis=0),
        }
        horizon_by_condition[name] = np.asarray(horizon_seed, dtype=float)

    reference_name = "Dense_G24"
    if reference_name not in condition_store:
        raise RuntimeError(f"Experiment D 缺少 reference={reference_name}")

    ref_store = condition_store[reference_name]
    ref_preds = ref_store["pred_by_seed"]
    ref_y = ref_store["y_true_last"]

    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_rows = {}

    # For same-density recency comparisons, map G1/G2/G4 -> A0 reference if available.
    same_density_ref = {
        "G1": "G1_A0",
        "G2": "G2_A0",
        "G4": "G4_A0",
    }

    for cond_idx, (name, store) in enumerate(condition_store.items()):
        pred_by_seed = store["pred_by_seed"]
        yt = store["y_true_last"]
        ds = store["ds"]
        condition = store["condition"]
        stats = store["split_stats"]["test"]

        if not np.allclose(yt, ref_y, equal_nan=True):
            raise RuntimeError(f"{name}: y_true 与 Dense_G24 不一致，无法 paired bootstrap")
        if not np.array_equal(
            np.asarray(ds.pid_test, dtype=str),
            np.asarray(ref_store["ds"].pid_test, dtype=str),
        ):
            raise RuntimeError(f"{name}: pid_test 与 Dense_G24 不一致")

        seed_metrics = per_seed_df[per_seed_df["condition"] == name].copy()
        ref_seed_metrics = per_seed_df[per_seed_df["condition"] == reference_name].copy()

        # Order by seed to guarantee matched model seeds.
        seed_metrics = seed_metrics.sort_values("seed")
        ref_seed_metrics = ref_seed_metrics.sort_values("seed")
        if seed_metrics["seed"].tolist() != ref_seed_metrics["seed"].tolist():
            raise RuntimeError(f"{name}: seed 列表与 Dense_G24 不一致")

        mean_rmse = float(seed_metrics["RMSE"].mean())
        mean_mae = float(seed_metrics["MAE"].mean())
        mean_mard = float(seed_metrics["MARD"].mean())
        rmse_seed_sd = (
            float(seed_metrics["RMSE"].std(ddof=1)) if len(seed_metrics) > 1 else 0.0
        )

        rmse_relative_seed = 100.0 * (
            seed_metrics["RMSE"].to_numpy(dtype=float)
            / ref_seed_metrics["RMSE"].to_numpy(dtype=float)
            - 1.0
        )
        relative_mean = float(np.mean(rmse_relative_seed))
        delta_mean = float(
            np.mean(
                seed_metrics["RMSE"].to_numpy(dtype=float)
                - ref_seed_metrics["RMSE"].to_numpy(dtype=float)
            )
        )

        boot = hierarchical_bootstrap_ci(
            y_true=yt,
            pred_by_seed=pred_by_seed,
            pids=ds.pid_test,
            n_boot=args.bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            ref_pred_by_seed=ref_preds,
            ci=args.ci,
            reference_label=reference_name,
        )

        # Optional paired recency penalty relative to the A0 schedule with same density.
        density_group = condition["density_group"]
        within_density_ref_name = same_density_ref.get(density_group)
        recency_delta_mean = np.nan
        recency_relative_mean = np.nan
        recency_delta_ci_low = np.nan
        recency_delta_ci_high = np.nan
        recency_relative_ci_low = np.nan
        recency_relative_ci_high = np.nan

        if (
            within_density_ref_name is not None
            and within_density_ref_name in condition_store
        ):
            dref_store = condition_store[within_density_ref_name]
            dref_metrics = per_seed_df[
                per_seed_df["condition"] == within_density_ref_name
            ].sort_values("seed")
            if dref_metrics["seed"].tolist() != seed_metrics["seed"].tolist():
                raise RuntimeError(f"{name}: same-density reference seed 不一致")

            recency_delta_mean = float(
                np.mean(
                    seed_metrics["RMSE"].to_numpy(dtype=float)
                    - dref_metrics["RMSE"].to_numpy(dtype=float)
                )
            )
            recency_relative_mean = float(
                np.mean(
                    100.0
                    * (
                        seed_metrics["RMSE"].to_numpy(dtype=float)
                        / dref_metrics["RMSE"].to_numpy(dtype=float)
                        - 1.0
                    )
                )
            )

            dboot = hierarchical_bootstrap_ci(
                y_true=yt,
                pred_by_seed=pred_by_seed,
                pids=ds.pid_test,
                n_boot=args.bootstrap,
                bootstrap_seed=args.bootstrap_seed,
                ref_pred_by_seed=dref_store["pred_by_seed"],
                ci=args.ci,
                reference_label=within_density_ref_name,
            )
            dkey = re.sub(r"[^A-Za-z0-9]+", "_", within_density_ref_name).strip("_")
            recency_delta_ci_low = dboot[f"Delta_RMSE_vs_{dkey}_CI_low"]
            recency_delta_ci_high = dboot[f"Delta_RMSE_vs_{dkey}_CI_high"]
            recency_relative_ci_low = dboot[f"RMSE_relative_to_{dkey}_CI_low_%"]
            recency_relative_ci_high = dboot[f"RMSE_relative_to_{dkey}_CI_high_%"]

        pers_rmse_mean = (
            float(seed_metrics["Persistence_RMSE"].mean())
            if seed_metrics["Persistence_RMSE"].notna().any()
            else np.nan
        )
        skill_mean = (
            float(seed_metrics["Skill_%"].mean())
            if seed_metrics["Skill_%"].notna().any()
            else np.nan
        )

        margin_pct = 100.0 * args.noninferiority_margin
        rel_ci_high = boot["RMSE_relative_to_Dense_G24_CI_high_%"]
        rel_ci_low = boot["RMSE_relative_to_Dense_G24_CI_low_%"]
        delta_ci_low = boot["Delta_RMSE_vs_Dense_G24_CI_low"]

        noninferior = bool(np.isfinite(rel_ci_high) and rel_ci_high <= margin_pct)
        significantly_worse = bool(
            np.isfinite(delta_ci_low) and delta_ci_low > 0
        )

        summary_rows[name] = {
            "density_group": density_group,
            "planned_glucose_points": condition["planned_glucose_points"],
            "planned_density_%": 100.0 * condition["planned_glucose_points"] / L,
            "planned_latest_glucose_age_min": condition["planned_latest_age_min"],
            "planned_cadence_min": condition["cadence_min"],
            "planned_ages_min": ",".join(f"{x:g}" for x in condition["planned_ages_min"]),
            "actual_mean_glucose_points_test": stats["actual_mean_glucose_points"],
            "actual_visible_fraction_test": stats["actual_visible_fraction"],
            "actual_mean_anchor_age_min_test": stats["actual_mean_anchor_age_min"],
            "RMSE_mean": mean_rmse,
            "RMSE_seed_SD": rmse_seed_sd,
            "RMSE_CI_low": boot["RMSE_CI_low"],
            "RMSE_CI_high": boot["RMSE_CI_high"],
            "MAE_mean": mean_mae,
            "MAE_CI_low": boot["MAE_CI_low"],
            "MAE_CI_high": boot["MAE_CI_high"],
            "MARD_mean": mean_mard,
            "MARD_CI_low": boot["MARD_CI_low"],
            "MARD_CI_high": boot["MARD_CI_high"],
            "Persistence_RMSE_mean": pers_rmse_mean,
            "Skill_mean_%": skill_mean,
            "Delta_RMSE_vs_Dense_G24_mean": delta_mean,
            "Delta_RMSE_vs_Dense_G24_CI_low": boot["Delta_RMSE_vs_Dense_G24_CI_low"],
            "Delta_RMSE_vs_Dense_G24_CI_high": boot["Delta_RMSE_vs_Dense_G24_CI_high"],
            "RMSE_relative_to_Dense_G24_mean_%": relative_mean,
            "RMSE_relative_to_Dense_G24_CI_low_%": rel_ci_low,
            "RMSE_relative_to_Dense_G24_CI_high_%": rel_ci_high,
            f"within_{int(margin_pct)}pct_of_Dense_G24_at_95CI": noninferior,
            "significantly_worse_than_Dense_G24_95CI": significantly_worse,
            "same_density_A0_reference": within_density_ref_name,
            "Recency_Delta_RMSE_vs_same_density_A0_mean": recency_delta_mean,
            "Recency_Delta_RMSE_vs_same_density_A0_CI_low": recency_delta_ci_low,
            "Recency_Delta_RMSE_vs_same_density_A0_CI_high": recency_delta_ci_high,
            "Recency_RMSE_relative_to_same_density_A0_mean_%": recency_relative_mean,
            "Recency_RMSE_relative_to_same_density_A0_CI_low_%": recency_relative_ci_low,
            "Recency_RMSE_relative_to_same_density_A0_CI_high_%": recency_relative_ci_high,
            "n_training_seeds": len(seeds),
            "n_samples": len(yt),
            "n_test_patients": boot["n_test_patients"],
            "bootstrap_replicates": boot["bootstrap_replicates"],
            "input_features": int(ds.n_features),
        }

    summary_df = pd.DataFrame(summary_rows).T

    per_seed_path = "experimentD_per_seed_results.csv"
    summary_path = "experimentD_density_recency_ci_results.csv"
    per_seed_df.round(5).to_csv(per_seed_path, index=False)
    summary_df.round(5).to_csv(summary_path)

    margin_pct = 100.0 * args.noninferiority_margin
    criterion_col = f"within_{int(margin_pct)}pct_of_Dense_G24_at_95CI"

    # Candidate table excludes Dense reference and NoG control.
    candidates = summary_df[
        (summary_df.index != "Dense_G24")
        & (summary_df.index != "NoG")
        & summary_df["planned_glucose_points"].astype(float).gt(0)
    ].copy()
    candidates = candidates.sort_values(
        ["planned_glucose_points", "planned_latest_glucose_age_min"],
        ascending=[True, False],
    )
    candidates_path = "experimentD_candidate_schedules.csv"
    candidates.round(5).to_csv(candidates_path)

    # Primary automatic answer: minimum number of points whose upper paired CI is <= margin.
    eligible = candidates[candidates[criterion_col].astype(bool)].copy()
    if len(eligible):
        min_points = int(eligible["planned_glucose_points"].astype(float).min())
        eligible_min = eligible[
            eligible["planned_glucose_points"].astype(float) == min_points
        ].copy()
        # Among schedules with the minimum point count, choose the stalest latest measurement
        # still satisfying the CI-based recovery criterion.
        best_name = eligible_min["planned_latest_glucose_age_min"].astype(float).idxmax()
        best_row = summary_df.loc[best_name]
        max_latest_age = float(best_row["planned_latest_glucose_age_min"])
    else:
        min_points = None
        best_name = None
        max_latest_age = np.nan

    plot_rmse_with_ci(summary_df, "experimentD_rmse_ci.png")
    plot_relative_loss_with_ci(
        summary_df,
        tolerance_pct=margin_pct,
        out_path="experimentD_relative_rmse_vs_dense_ci.png",
    )
    plot_density_recency_heatmap(
        summary_df,
        value_col="RMSE_relative_to_Dense_G24_mean_%",
        title="Experiment D: mean RMSE loss vs Dense_G24",
        cbar_label="RMSE increase vs Dense_G24 (%)",
        out_path="experimentD_density_recency_heatmap_mean.png",
    )
    plot_density_recency_heatmap(
        summary_df,
        value_col="RMSE_relative_to_Dense_G24_CI_high_%",
        title="Experiment D: upper 95% CI of RMSE loss vs Dense_G24",
        cbar_label="Upper CI of RMSE increase (%)",
        out_path="experimentD_density_recency_heatmap_upper95.png",
    )
    plot_horizon_seed_mean(
        horizon_by_condition,
        freq_min,
        "experimentD_error_vs_horizon_seed_variability.png",
    )

    display_cols = [
        "planned_glucose_points",
        "planned_latest_glucose_age_min",
        "planned_cadence_min",
        "RMSE_mean",
        "RMSE_seed_SD",
        "RMSE_CI_low",
        "RMSE_CI_high",
        "RMSE_relative_to_Dense_G24_mean_%",
        "RMSE_relative_to_Dense_G24_CI_low_%",
        "RMSE_relative_to_Dense_G24_CI_high_%",
        criterion_col,
        "significantly_worse_than_Dense_G24_95CI",
    ]

    print("\n" + "=" * 88)
    print(f"Experiment D summary — {horizon_min:.0f}-min forecast")
    print("=" * 88)
    print(summary_df[display_cols].round(3).to_string())
    print(
        f"\nPre-specified recovery / non-inferiority criterion: "
        f"upper {args.ci:.0%} paired CI of RMSE loss vs Dense_G24 "
        f"<= {args.noninferiority_margin:.0%}."
    )

    if best_name is not None:
        print("\nPrimary Experiment-D answer from the tested schedules:")
        print(
            f"  Minimum glucose points = {min_points}; among those, the oldest latest "
            f"measurement still meeting the criterion is {max_latest_age:.0f} min."
        )
        print(
            f"  Selected condition: {best_name}, ages=[{best_row['planned_ages_min']}], "
            f"RMSE={float(best_row['RMSE_mean']):.3f}, "
            f"relative loss={float(best_row['RMSE_relative_to_Dense_G24_mean_%']):.2f}% "
            f"(upper CI={float(best_row['RMSE_relative_to_Dense_G24_CI_high_%']):.2f}%)."
        )
    else:
        print("\nNo tested sparse schedule satisfied the CI-based recovery criterion.")

    print("\nSaved:")
    print(f"  {per_seed_path}")
    print(f"  {summary_path}")
    print(f"  {candidates_path}")
    print("  experimentD_rmse_ci.png")
    print("  experimentD_relative_rmse_vs_dense_ci.png")
    print("  experimentD_density_recency_heatmap_mean.png")
    print("  experimentD_density_recency_heatmap_upper95.png")
    print("  experimentD_error_vs_horizon_seed_variability.png")


if __name__ == "__main__":
    main()
