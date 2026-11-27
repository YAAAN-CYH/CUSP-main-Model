"""
Experiment C: How stale can the latest glucose measurement be?

Goal
----
Hold the forecasting model and all non-glucose modalities fixed, and vary ONLY
how old the single visible glucose measurement is inside each 2-hour input window.

Default conditions for L=24, 5-min sampling:
    Age0   : one glucose at t
    Age15  : one glucose at t-15 min
    Age30  : one glucose at t-30 min
    Age45  : one glucose at t-45 min
    Age60  : one glucose at t-60 min
    Age90  : one glucose at t-90 min
    Age115 : one glucose at t-115 min (earliest point in a 24 x 5-min window)
    NoG    : no glucose in the input window

All conditions use the SAME train/val/test windows and the SAME other features:
    HR + Activity + EDA + TEMP + Meal + Time-of-day

Targets Y are never masked.

Confidence intervals
--------------------
To avoid treating highly-overlapping sliding windows as independent samples, the
script uses a hierarchical patient-cluster bootstrap:
  1) train each condition with multiple random seeds;
  2) for each bootstrap replicate, randomly choose one trained seed;
  3) resample patients with replacement;
  4) include all test windows belonging to each sampled patient cluster;
  5) recompute RMSE / MAE / MARD.

This combines model-training stochasticity and between-patient sampling uncertainty.
The script also performs a paired bootstrap comparison against Age0 using the SAME
seed and SAME resampled patients in each replicate.  A condition is marked as
"within 10% of Age0 at 95% CI" only when the upper bound of the paired 95% CI for
relative RMSE increase is <= 10%.

Important interpretation
------------------------
This experiment isolates RECENCY: every AgeX condition exposes exactly one scheduled
glucose value.  It does not represent "dense CGM that stopped X minutes ago".
That would be a separate experiment where all older glucose values are retained.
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
# 1. Experiment-C recency conditions
# -----------------------------------------------------------------------------
def build_recency_conditions(L: int, freq_min: float) -> OrderedDict[str, dict]:
    """
    Create masks with exactly ONE scheduled glucose measurement at a fixed age.

    For the standard L=24 and 5-min sampling, the input samples are:
        t-115, t-110, ..., t-5, t
    so the oldest representable measurement is 115 min old, not exactly 120 min.
    """
    max_age = (L - 1) * freq_min

    requested_ages = [0, 15, 30, 45, 60, 90]
    # Add the oldest point explicitly. For L=24, freq=5 this is 115 min.
    if max_age not in requested_ages:
        requested_ages.append(max_age)

    conditions: OrderedDict[str, dict] = OrderedDict()
    for age in requested_ages:
        steps_float = age / freq_min
        steps = int(round(steps_float))
        if not np.isclose(steps_float, steps):
            continue
        if steps < 0 or steps >= L:
            continue

        keep = np.zeros(L, dtype=bool)
        index = L - 1 - steps
        keep[index] = True

        age_value = float(steps * freq_min)
        age_label = int(age_value) if float(age_value).is_integer() else age_value
        name = f"Age{age_label}"
        conditions[name] = {
            "age_min": age_value,
            "keep_mask": keep,
            "scheduled_index": int(index),
            "planned_glucose_points": 1,
        }

    conditions["NoG"] = {
        "age_min": np.nan,
        "keep_mask": np.zeros(L, dtype=bool),
        "scheduled_index": None,
        "planned_glucose_points": 0,
    }
    return conditions


def _append_glucose_availability_features(
    X: np.ndarray,
    keep_mask: np.ndarray,
    freq_min: float,
) -> tuple[np.ndarray, dict]:
    """
    Mask glucose channel X[..., 0] and append:
      1) glucose_observed (0/1)
      2) glucose_age_norm (0~1)

    The two appended channels make missingness and staleness explicit to TEFN.
    Existing Dexcom NaNs remain NaN even at the scheduled visible position.
    """
    X = np.asarray(X, dtype=np.float32).copy()
    if X.ndim != 3:
        raise ValueError(f"X 应为 (N, L, F)，实际 shape={X.shape}")

    N, L, _ = X.shape
    keep_mask = np.asarray(keep_mask, dtype=bool)
    if keep_mask.shape != (L,):
        raise ValueError(f"keep_mask shape 应为 ({L},)，实际 {keep_mask.shape}")

    scheduled = np.broadcast_to(keep_mask[None, :], (N, L))
    originally_observed = np.isfinite(X[:, :, 0])
    observed = scheduled & originally_observed

    # Hide every glucose value that is not visible under this condition.
    X[:, :, 0] = np.where(observed, X[:, :, 0], np.nan)

    observed_feature = observed.astype(np.float32)

    # Causal time-since-last-visible-glucose feature at every historical step.
    positions = np.arange(L, dtype=np.int32)[None, :]
    seen_positions = np.where(observed, positions, -1)
    last_seen = np.maximum.accumulate(seen_positions, axis=1)
    age_steps = positions - last_seen
    age_steps = np.where(last_seen >= 0, age_steps, L)

    cap_min = float(L * freq_min)
    age_min = np.minimum(age_steps.astype(np.float32) * float(freq_min), cap_min)
    age_norm = age_min / cap_min if cap_min > 0 else age_min

    X_aug = np.concatenate(
        [X, observed_feature[..., None], age_norm[..., None]],
        axis=-1,
    ).astype(np.float32)

    visible_counts = observed.sum(axis=1)
    # Age at forecast anchor t (last input step). If no visible glucose, NaN.
    anchor_age = age_min[:, -1].astype(float)
    has_visible = visible_counts > 0
    anchor_age = np.where(has_visible, anchor_age, np.nan)

    stats = {
        "actual_mean_glucose_points": float(np.mean(visible_counts)),
        "actual_median_glucose_points": float(np.median(visible_counts)),
        "actual_visible_fraction": float(np.mean(has_visible)),
        "actual_mean_anchor_age_min": float(np.nanmean(anchor_age)) if np.any(has_visible) else np.nan,
    }
    return X_aug, stats


def make_recency_dataset(base_ds, condition: dict, freq_min: float):
    """Deep-copy one common Dataset and apply the same recency mask to all splits."""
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
# 2. Metrics and fair baseline
# -----------------------------------------------------------------------------
def last_visible_glucose(X: np.ndarray) -> np.ndarray:
    """Return last finite glucose in each input window; NaN if none exists."""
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
    ckpt_dir = f"./ckpt/experimentC_{safe_name}_seed{seed}"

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
) -> dict[str, float]:
    """
    Hierarchical bootstrap:
      - randomly select one trained model seed per bootstrap replicate;
      - resample patients (clusters) with replacement;
      - keep all windows within each selected patient cluster.

    If ref_pred_by_seed is supplied, paired relative/delta RMSE is computed with
    the SAME selected seed and SAME patient bootstrap sample.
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
    delta_rmse_vals = np.full(n_boot, np.nan, dtype=float)
    relative_rmse_vals = np.full(n_boot, np.nan, dtype=float)

    for b in range(n_boot):
        seed_idx = int(rng.integers(0, n_seeds))
        sampled_pids = rng.choice(unique_pids, size=n_patients, replace=True)
        # Duplicated patient draws are intentionally duplicated in idx.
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
                delta_rmse_vals[b] = m["RMSE"] - ref_rmse
                relative_rmse_vals[b] = 100.0 * (m["RMSE"] / ref_rmse - 1.0)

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
    delta_lo, delta_hi = qpair(delta_rmse_vals)
    rel_lo, rel_hi = qpair(relative_rmse_vals)

    return {
        "RMSE_CI_low": rmse_lo,
        "RMSE_CI_high": rmse_hi,
        "MAE_CI_low": mae_lo,
        "MAE_CI_high": mae_hi,
        "MARD_CI_low": mard_lo,
        "MARD_CI_high": mard_hi,
        "Delta_RMSE_vs_Age0_CI_low": delta_lo,
        "Delta_RMSE_vs_Age0_CI_high": delta_hi,
        "RMSE_relative_to_Age0_CI_low_%": rel_lo,
        "RMSE_relative_to_Age0_CI_high_%": rel_hi,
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
    yerr = np.vstack([y - lo, hi - y])

    plt.figure(figsize=(9.0, 5.4))
    plt.errorbar(x, y, yerr=yerr, marker="o", capsize=4)
    plt.xticks(x, labels)
    plt.xlabel("Age of the only visible glucose measurement")
    plt.ylabel("30-min RMSE (mg/dL)")
    plt.title("Experiment C: glucose recency with 95% hierarchical bootstrap CI")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def plot_relative_loss_with_ci(df: pd.DataFrame, tolerance_pct: float, out_path: str) -> None:
    labels = df.index.tolist()
    x = np.arange(len(labels))
    y = df["RMSE_relative_to_Age0_mean_%"].to_numpy(dtype=float)
    lo = df["RMSE_relative_to_Age0_CI_low_%"].to_numpy(dtype=float)
    hi = df["RMSE_relative_to_Age0_CI_high_%"].to_numpy(dtype=float)
    yerr = np.vstack([y - lo, hi - y])

    plt.figure(figsize=(9.0, 5.4))
    plt.errorbar(x, y, yerr=yerr, marker="o", capsize=4)
    plt.axhline(tolerance_pct, linestyle="--", linewidth=1.2)
    plt.axhline(0.0, linestyle=":", linewidth=1.0)
    plt.xticks(x, labels)
    plt.xlabel("Age of the only visible glucose measurement")
    plt.ylabel("RMSE increase vs Age0 (%)")
    plt.title("Paired performance loss vs current-glucose condition")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def plot_horizon_seed_mean(horizon_by_condition: dict[str, np.ndarray], freq_min: float, out_path: str) -> None:
    """Plot mean horizon RMSE across training seeds, with seed-to-seed SD shading."""
    plt.figure(figsize=(9.0, 5.8))
    for name, arr in horizon_by_condition.items():
        arr = np.asarray(arr, dtype=float)  # (S, H)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        horizons = np.arange(1, len(mean) + 1) * freq_min
        plt.plot(horizons, mean, marker="o", label=name)
        plt.fill_between(horizons, mean - sd, mean + sd, alpha=0.10)
    plt.xlabel("Prediction horizon (min)")
    plt.ylabel("RMSE (mg/dL)")
    plt.title("Experiment C: horizon error (mean ± seed SD)")
    plt.grid(alpha=0.25)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment C: latest-glucose recency + hierarchical bootstrap confidence intervals"
    )
    parser.add_argument("--data", required=True, help="患者数据根目录")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62,72,82",
        help="重复训练 seeds，逗号分隔。默认 5 个 seeds。",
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
        help="相对 Age0 允许的 RMSE 恶化比例；0.10 表示 10%%",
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

    print("=" * 80)
    print("Experiment C — How stale can the latest glucose measurement be?")
    print("=" * 80)
    print(f"Input: {L} steps x {freq_min:.0f} min (nominal {history_nominal_min:.0f}-min history)")
    print(f"Oldest actual timestamp in a {L}-point window: t-{oldest_age_min:.0f} min")
    print(f"Forecast horizon: {horizon_min:.0f} min")
    print("Fixed non-glucose inputs: HR + Activity + EDA + TEMP + Meal + TOD")
    print("Each AgeX condition exposes exactly ONE scheduled glucose measurement.")
    print(f"Training seeds: {seeds}")
    print(f"CI: {args.ci:.0%}, hierarchical bootstrap={args.bootstrap} replicates")

    # Same physical feature set as Experiment B; TOD is appended by make_windows.
    feature_cols = ["glucose", "hr", "activity", "eda", "temp"] + list(gd.MEAL_FEATURES)

    print("\nPreparing ONE common base dataset...")
    t0 = time.perf_counter()
    base_dict = gd.prepare_comparison_datasets(
        args.data,
        feature_sets={"ExperimentC_Base": feature_cols},
        L=L,
        H=H,
        use_tod=True,
        verbose=False,
        use_cache=not args.no_cache,
        refresh_cache=args.refresh_cache,
    )
    base_ds = base_dict["ExperimentC_Base"]
    elapsed = time.perf_counter() - t0
    print(
        f"Base dataset ready in {elapsed:.1f}s: "
        f"train={len(base_ds.X_train)}, val={len(base_ds.X_val)}, "
        f"test={len(base_ds.X_test)}, base F={base_ds.n_features}"
    )

    conditions = build_recency_conditions(L, freq_min)

    # Store all condition predictions so paired bootstrap can use Age0 as reference.
    condition_store: dict[str, dict] = {}
    per_seed_rows = []
    horizon_by_condition = {}

    for cond_idx, (name, condition) in enumerate(conditions.items()):
        ds, split_stats = make_recency_dataset(base_ds, condition, freq_min)

        age_text = "no glucose" if name == "NoG" else f"t-{condition['age_min']:.0f} min"
        print("\n" + "=" * 80)
        print(f"Condition {name}: {age_text}")
        print(
            "Actual visible glucose fraction: "
            f"train={split_stats['train']['actual_visible_fraction']:.3f}, "
            f"val={split_stats['val']['actual_visible_fraction']:.3f}, "
            f"test={split_stats['test']['actual_visible_fraction']:.3f}"
        )
        if np.isfinite(split_stats["test"]["actual_mean_anchor_age_min"]):
            print(
                f"Actual mean test anchor age = "
                f"{split_stats['test']['actual_mean_anchor_age_min']:.2f} min"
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

            # Fair persistence baseline for this recency condition.
            pers_pred = last_visible_glucose(ds.X_test)
            ok = np.isfinite(pers_pred) & np.isfinite(y_true_last)
            pers_rmse = gm.rmse(y_true_last[ok], pers_pred[ok]) if np.any(ok) else np.nan
            skill = 100.0 * (1.0 - met["RMSE"] / pers_rmse) if np.isfinite(pers_rmse) and pers_rmse > 0 else np.nan

            row = {
                "condition": name,
                "age_min": condition["age_min"],
                "seed": seed,
                "RMSE": met["RMSE"],
                "MAE": met["MAE"],
                "MARD": met["MARD"],
                "Persistence_RMSE": pers_rmse,
                "Skill_%": skill,
                "n_samples": len(y_true_last),
                "n_test_patients": len(np.unique(ds.pid_test)),
            }
            per_seed_rows.append(row)
            preds_seed.append(y_pred_last)

            h_rmse = [gm.rmse(y_true[:, h], y_pred[:, h]) for h in range(H)]
            horizon_seed.append(h_rmse)

            print(
                f"    RMSE={met['RMSE']:.3f}, MAE={met['MAE']:.3f}, "
                f"MARD={met['MARD']:.2f}%"
            )

        pred_matrix = np.stack(preds_seed, axis=0)  # (S, N)
        horizon_by_condition[name] = np.asarray(horizon_seed, dtype=float)
        condition_store[name] = {
            "condition": condition,
            "split_stats": split_stats,
            "ds": ds,
            "y_true_last": y_true_reference[:, H - 1],
            "pred_by_seed": pred_matrix,
        }

    if "Age0" not in condition_store:
        raise RuntimeError("Experiment C 需要 Age0 作为 paired reference")

    ref_store = condition_store["Age0"]
    ref_preds = ref_store["pred_by_seed"]
    ref_y = ref_store["y_true_last"]

    summary_rows = {}
    per_seed_df = pd.DataFrame(per_seed_rows)

    for cond_idx, (name, store) in enumerate(condition_store.items()):
        pred_by_seed = store["pred_by_seed"]
        yt = store["y_true_last"]
        ds = store["ds"]
        condition = store["condition"]
        stats = store["split_stats"]["test"]

        if not np.allclose(yt, ref_y, equal_nan=True):
            raise RuntimeError(f"{name}: y_true 与 Age0 不一致，无法 paired bootstrap")
        if not np.array_equal(np.asarray(ds.pid_test, dtype=str), np.asarray(ref_store['ds'].pid_test, dtype=str)):
            raise RuntimeError(f"{name}: pid_test 与 Age0 不一致")

        seed_metrics = per_seed_df[per_seed_df["condition"] == name]
        mean_rmse = float(seed_metrics["RMSE"].mean())
        mean_mae = float(seed_metrics["MAE"].mean())
        mean_mard = float(seed_metrics["MARD"].mean())
        rmse_seed_sd = float(seed_metrics["RMSE"].std(ddof=1)) if len(seed_metrics) > 1 else 0.0

        ref_seed_metrics = per_seed_df[per_seed_df["condition"] == "Age0"]
        # Same seed order by construction.
        rmse_relative_seed = 100.0 * (
            seed_metrics["RMSE"].to_numpy(dtype=float)
            / ref_seed_metrics["RMSE"].to_numpy(dtype=float)
            - 1.0
        )
        relative_mean = float(np.mean(rmse_relative_seed))
        delta_mean = float(
            np.mean(seed_metrics["RMSE"].to_numpy(dtype=float) - ref_seed_metrics["RMSE"].to_numpy(dtype=float))
        )

        boot = hierarchical_bootstrap_ci(
            y_true=yt,
            pred_by_seed=pred_by_seed,
            pids=ds.pid_test,
            n_boot=args.bootstrap,
            bootstrap_seed=args.bootstrap_seed,  # same RNG stream => comparable bootstrap design
            ref_pred_by_seed=ref_preds,
            ci=args.ci,
        )

        pers_rmse_mean = float(seed_metrics["Persistence_RMSE"].mean()) if seed_metrics["Persistence_RMSE"].notna().any() else np.nan
        skill_mean = float(seed_metrics["Skill_%"].mean()) if seed_metrics["Skill_%"].notna().any() else np.nan

        margin_pct = 100.0 * args.noninferiority_margin
        # Conservative non-inferiority criterion: upper bound of paired relative
        # RMSE increase must remain at/below the prespecified margin.
        noninferior = bool(
            np.isfinite(boot["RMSE_relative_to_Age0_CI_high_%"])
            and boot["RMSE_relative_to_Age0_CI_high_%"] <= margin_pct
        )
        # A lower CI bound > 0 means statistically detectable worsening vs Age0.
        significantly_worse = bool(
            np.isfinite(boot["Delta_RMSE_vs_Age0_CI_low"])
            and boot["Delta_RMSE_vs_Age0_CI_low"] > 0
        )

        summary_rows[name] = {
            "planned_latest_glucose_age_min": condition["age_min"],
            "planned_glucose_points": condition["planned_glucose_points"],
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
            "Delta_RMSE_vs_Age0_mean": delta_mean,
            "Delta_RMSE_vs_Age0_CI_low": boot["Delta_RMSE_vs_Age0_CI_low"],
            "Delta_RMSE_vs_Age0_CI_high": boot["Delta_RMSE_vs_Age0_CI_high"],
            "RMSE_relative_to_Age0_mean_%": relative_mean,
            "RMSE_relative_to_Age0_CI_low_%": boot["RMSE_relative_to_Age0_CI_low_%"],
            "RMSE_relative_to_Age0_CI_high_%": boot["RMSE_relative_to_Age0_CI_high_%"],
            f"within_{int(margin_pct)}pct_of_Age0_at_95CI": noninferior,
            "significantly_worse_than_Age0_95CI": significantly_worse,
            "n_training_seeds": len(seeds),
            "n_samples": len(yt),
            "n_test_patients": boot["n_test_patients"],
            "bootstrap_replicates": boot["bootstrap_replicates"],
            "input_features": int(ds.n_features),
        }

    summary_df = pd.DataFrame(summary_rows).T

    per_seed_path = "experimentC_per_seed_results.csv"
    summary_path = "experimentC_glucose_recency_ci_results.csv"
    per_seed_df.round(5).to_csv(per_seed_path, index=False)
    summary_df.round(5).to_csv(summary_path)

    plot_rmse_with_ci(summary_df, "experimentC_rmse_vs_glucose_age_ci.png")
    plot_relative_loss_with_ci(
        summary_df,
        tolerance_pct=100.0 * args.noninferiority_margin,
        out_path="experimentC_relative_rmse_vs_age_ci.png",
    )
    plot_horizon_seed_mean(
        horizon_by_condition,
        freq_min,
        "experimentC_error_vs_horizon_seed_variability.png",
    )

    criterion_col = f"within_{int(100 * args.noninferiority_margin)}pct_of_Age0_at_95CI"
    eligible = summary_df[
        summary_df[criterion_col].astype(bool)
        & summary_df["planned_latest_glucose_age_min"].notna()
    ].copy()
    if len(eligible):
        max_age_condition = eligible["planned_latest_glucose_age_min"].astype(float).idxmax()
        max_age = float(summary_df.loc[max_age_condition, "planned_latest_glucose_age_min"])
    else:
        max_age_condition = None
        max_age = np.nan

    print("\n" + "=" * 80)
    print(f"Experiment C summary — {horizon_min:.0f}-min forecast")
    print("=" * 80)
    display_cols = [
        "planned_latest_glucose_age_min",
        "RMSE_mean",
        "RMSE_seed_SD",
        "RMSE_CI_low",
        "RMSE_CI_high",
        "RMSE_relative_to_Age0_mean_%",
        "RMSE_relative_to_Age0_CI_low_%",
        "RMSE_relative_to_Age0_CI_high_%",
        criterion_col,
        "significantly_worse_than_Age0_95CI",
    ]
    print(summary_df[display_cols].round(3).to_string())

    print(
        f"\nPre-specified non-inferiority margin: "
        f"upper {args.ci:.0%} CI of relative RMSE loss <= {args.noninferiority_margin:.0%}."
    )
    if max_age_condition is not None:
        print(
            f"Oldest tested single glucose measurement still within the margin: "
            f"{max_age_condition} ({max_age:.0f} min old)."
        )
    else:
        print("No tested AgeX condition satisfied the CI-based non-inferiority criterion.")

    print("\nSaved:")
    print(f"  {per_seed_path}")
    print(f"  {summary_path}")
    print("  experimentC_rmse_vs_glucose_age_ci.png")
    print("  experimentC_relative_rmse_vs_age_ci.png")
    print("  experimentC_error_vs_horizon_seed_variability.png")


if __name__ == "__main__":
    main()