"""Compare XGBoost, TEFN and late fusion on the same CUSP forecast windows."""

import argparse
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from TEFNmodel import glucose_data5 as gd


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_FOLDER = "big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3"
DEFAULT_DATA_DIR = Path(os.environ.get("CUSP_DATA_DIR", PROJECT_ROOT / "data" / DATASET_FOLDER))
WINDOW = 24
FEATURES = ["glucose", "hr", "activity", "eda", "temp", *gd.MEAL_FEATURES]
FREQUENCY = pd.Timedelta(gd.FREQ)
STEP_MINUTES = int(FREQUENCY / pd.Timedelta(minutes=1))
HORIZON_MINUTES = (15, 30, 60)
CGM_MODES = {
    "dense": None,
    **{f"g4_a{age}": tuple(age + 30 * k for k in range(4)) for age in (0, 15)},
    **{f"g2_a{age}": (age, age + 60) for age in (0, 15, 30, 45)},
    **{f"g1_a{age}": (age,) for age in (0, 15, 30, 45, 60, 90, 115)},
    "no_glucose": (),
}
TIMING_MODES = ("g2_a0", "g2_a15", "g2_a30")
OUTPUT_COLUMNS = {"xgboost": "pred_xgb", "tefn": "pred_tefn", "mean": "pred_mean", "weighted": "pred_fusion",
                  "ridge": "pred_ridge", "catboost": "pred_catboost"}


@dataclass
class Samples:
    metadata: pd.DataFrame
    windows: np.ndarray
    targets: np.ndarray
    anchors: np.ndarray


def prepare_samples(grids, mode, horizon_min=30, paired_timing=False, feature_names=FEATURES,
                    paired_density=False, *, history_steps=WINDOW):
    forecast_steps = horizon_min // STEP_MINUTES
    required_steps = max(HORIZON_MINUTES) // STEP_MINUTES if paired_timing or paired_density else forecast_steps
    paired_modes = CGM_MODES if paired_density else (*TIMING_MODES, mode) if paired_timing else ()
    shared_ages = sorted({age for name in paired_modes for age in CGM_MODES[name] or ()})
    shared_indices = [-(age // STEP_MINUTES + 1) for age in shared_ages]
    schedule = CGM_MODES[mode]
    rows, inputs, targets, anchors = [], [], [], []
    for subject, grid in sorted(grids.items()):
        # Allow missing wearables and meal logs. Both models receive the same missing inputs.
        x, y, origins = gd.make_windows(grid[feature_names], L=history_steps, H=required_steps, max_input_missing=1.0,
                                        use_tod=True, require_current_glucose=mode == "dense" or mode in TIMING_MODES)
        valid = np.ones(len(x), dtype=bool)
        if shared_indices:
            # Apply common eligibility before hiding any inputs, so timing runs share the same anchors.
            valid &= np.isfinite(x[:, shared_indices, 0]).all(axis=1)
        if schedule is None:
            anchor = x[:, -1, 0].copy()
        elif not schedule:
            anchor = np.full(len(x), np.nan, dtype=np.float32)
            x[:, :, 0] = np.nan
        else:
            visible_slots = [-(age // STEP_MINUTES + 1) for age in schedule]
            visible = x[:, visible_slots, 0].copy()
            anchor = visible[:, 0]
            valid &= np.isfinite(visible).all(axis=1)
            x[:, :, 0] = np.nan
            x[:, visible_slots, 0] = visible
        if not valid.any():
            print(f"{subject}: no valid {mode} windows", flush=True)
            continue
        origins = origins[valid]
        rows.append(pd.DataFrame({
            "subject_id": subject,
            "forecast_time": origins,
            "target_time": origins + forecast_steps * FREQUENCY,
            "horizon_min": horizon_min,
            "cgm_mode": mode,
            "minutes_since_meal": grid.loc[origins, "minutes_since_meal"].to_numpy(),
        }))
        inputs.append(x[valid])
        targets.append(y[valid, :forecast_steps, :])
        anchors.append(anchor[valid])
    if len(rows) < 6:
        raise ValueError("At least six participants with valid windows are required for this split.")
    metadata = pd.concat(rows, ignore_index=True)
    if metadata.duplicated(["subject_id", "forecast_time", "target_time"]).any():
        raise ValueError("Forecast keys must be unique.")
    return Samples(metadata, np.concatenate(inputs), np.concatenate(targets), np.concatenate(anchors))


def timeline_visible(subjects, timestamps, rate, seed):
    """Draw once per person and time, independent of window stride, order and split."""
    if rate == 0:
        return np.ones(timestamps.shape, dtype=bool)
    ids = pd.util.hash_array(np.asarray(subjects, dtype=str))
    ids = ids.reshape((-1,) + (1,) * (timestamps.ndim - 1))
    # Stateless SplitMix64 finalizer on participant, seed and timestamp.
    t = timestamps.astype("datetime64[ns]").view(np.uint64)
    z = (t ^ ids) + np.uint64(seed) * np.array([0x9E3779B97F4A7C15], dtype=np.uint64)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    z ^= z >> 31
    return (z >> 11) * (1.0 / 2**53) >= rate


def apply_cgm_missingness(samples, rate, block_minutes, seed):
    """Mask the primary sensor. A recent gap is a rolling observation delay."""
    if not 0 <= rate <= 1 or block_minutes < 0 or seed < 0:
        raise ValueError("Invalid missingness settings")
    meta = samples.metadata.copy()
    windows = samples.windows.copy()
    glucose = windows[:, :, 0]
    ages = np.arange(glucose.shape[1]-1, -1, -1) * STEP_MINUTES
    glucose[:, ages < block_minutes] = np.nan
    if rate:
        times = meta.forecast_time.to_numpy(dtype="datetime64[ns]")[:, None] - ages * np.timedelta64(1, "m")
        glucose[~timeline_visible(meta.subject_id, times, rate, seed)] = np.nan
    observed = np.isfinite(glucose)
    last = glucose.shape[1] - 1 - observed[:, ::-1].argmax(axis=1)
    anchors = glucose[np.arange(len(glucose)), last].copy()
    meta["visible_readings"] = observed.sum(axis=1)
    meta["last_visible_age_min"] = np.where(observed.any(axis=1), ages[last], np.nan)
    meta["random_missing_rate"] = float(rate)
    meta["block_missing_minutes"] = int(block_minutes)
    meta["missing_seed"] = int(seed)
    return replace(samples, windows=windows, metadata=meta, anchors=anchors)


def resolve_offsets(samples, train):
    """Only residual offsets use the training mean when no glucose is visible."""
    if np.isfinite(samples.anchors).all():
        return samples
    weights = subject_weights(samples.metadata.subject_id.to_numpy()[train])
    mean = np.average(samples.targets[train, -1, 0], weights=weights)
    return replace(samples, anchors=np.where(np.isfinite(samples.anchors), samples.anchors, mean).astype(np.float32))


def subject_weights(subjects):
    _, inverse, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


def rmse(truth, prediction, weights=None):
    return float(np.sqrt(np.average((truth - prediction) ** 2, weights=weights)))


def split_subjects(subjects, test_subject, seed, calibration_count=0, include_blend=True):
    eligible = sorted(set(subjects) - {test_subject})
    shuffled = np.random.default_rng(seed + int(test_subject)).permutation(eligible).tolist()
    cal_start = 4 if include_blend else 2
    cal_end = cal_start + calibration_count
    split = {"train": sorted(shuffled[cal_end:]), "validation": sorted(shuffled[:2])}
    if include_blend:
        split["blend"] = sorted(shuffled[2:4])
    if calibration_count:
        split["calibration"] = sorted(shuffled[cal_start:cal_end])
    split["test"] = [test_subject]
    return split


def fit_blend_weight(truth, xgb_pred, tefn_pred, subjects):
    """Minimise MSE with equal participant weights and constrain the weight to [0, 1]."""
    weights = subject_weights(subjects)
    difference = xgb_pred - tefn_pred
    denom = np.dot(weights, difference ** 2)
    if denom <= np.finfo(float).eps:
        return 0.5
    return float(np.clip(np.dot(weights, difference * (truth - tefn_pred)) / denom, 0, 1))


def fit_weights(truth, predictions, subjects):
    """Fit nonnegative participant-weighted blend weights summing to one."""
    weights = subject_weights(subjects)
    errors = np.column_stack(predictions) - np.asarray(truth)[:, None]
    covariance = (errors.T * weights) @ errors / weights.sum()
    covariance = covariance / max(float(np.diag(covariance).mean()), 1e-8)
    count = errors.shape[1]
    result = minimize(
        lambda x: float(x @ covariance @ x),
        np.full(count, 1 / count),
        jac=lambda x: 2 * (covariance @ x),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                     "jac": lambda x: np.ones_like(x)},
        options={"ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Blend-weight optimization failed: {result.message}")
    return result.x


def evaluate_fold(samples, frame, base_features, split, args):
    subjects = samples.metadata["subject_id"].to_numpy()
    indices = {key: np.flatnonzero(np.isin(subjects, people)) for key, people in split.items()}
    val_weights = subject_weights(subjects[indices["validation"]])
    test = indices["test"]
    y = samples.targets[:, -1, 0].astype(float)

    output = samples.metadata.iloc[test].copy()
    output["y"] = y[test]
    if args.cgm_mode == "no_glucose":
        training_mean = float(np.average(y[indices["train"]], weights=subject_weights(subjects[indices["train"]])))
        output["pred_train_mean"] = training_mean
        samples = replace(samples, anchors=np.full(len(y), training_mean, dtype=np.float32))
    else:
        output["pred_persistence"] = samples.anchors[test]
    reports = {"split": split, "candidates": []}
    selected = {}
    available = {}

    if args.model in ("xgboost", "fusion"):
        from XGBOOSTmodel.glucose_prediction import xgb_candidates

        scores, predictions = xgb_candidates(samples, frame, base_features, indices, val_weights, args)
        selected["xgb"] = min(scores, key=lambda report: report["val_rmse"])["candidate"]
        available["pred_xgb_baseline"] = predictions["direct_baseline"]
        available["pred_xgb"] = predictions[selected["xgb"]]
        reports["xgb_selected"] = selected["xgb"]
        reports["candidates"].extend(scores)

    if args.model in ("tefn", "fusion"):
        from TEFNmodel.run_comparison5 import tefn_candidates

        scores, predictions = tefn_candidates(samples, indices, val_weights, args)
        selected["tefn"] = min(scores, key=lambda report: report["val_rmse"])["candidate"]
        available["pred_tefn_baseline"] = predictions["direct_baseline"]
        available["pred_tefn"] = predictions[selected["tefn"]]
        reports["tefn_selected"] = selected["tefn"]
        reports["candidates"].extend(scores)

    if args.compare_models:
        from XGBOOSTmodel.point_alternatives import fit_alternatives

        alternatives, scores = fit_alternatives(samples, frame, indices, val_weights, args)
        available.update(alternatives)
        reports["candidates"].extend(scores)

    if args.model == "fusion":
        xb, tn = available["pred_xgb"], available["pred_tefn"]
        blend = indices["blend"]
        weight = fit_blend_weight(y[blend], xb["blend"], tn["blend"], subjects[blend])
        available["pred_mean"] = {part: (xb[part] + tn[part]) / 2 for part in xb}
        available["pred_fusion"] = {part: weight * xb[part] + (1 - weight) * tn[part] for part in xb}
        output["weight_xgb"] = weight
        reports["weight_xgb"] = weight

    for column, parts in available.items():
        output[column] = parts["test"]
    if not np.isfinite(output.filter(like="pred_").to_numpy()).all():
        raise ValueError("Non-finite point prediction in the held-out fold.")
    point_column = OUTPUT_COLUMNS[args.output_model]
    output["prediction_mg_dl"] = output[point_column]
    output["prediction_model"] = args.output_model
    if args.intervals:
        from XGBOOSTmodel.quantile_interval import evaluate_bands

        cal_weights = subject_weights(subjects[indices["calibration"]])
        bands, report = evaluate_bands(samples, frame, indices, available[point_column], val_weights, cal_weights, args)
        for method, bounds in bands.items():
            output[f"pi90_{method}_lower"], output[f"pi90_{method}_upper"] = bounds.T
        output["pi90_lower"], output["pi90_upper"] = bands[args.interval_method].T
        output["interval_method"] = args.interval_method
        reports["interval"] = report
    selected_names = ", ".join(f"{model}={candidate}" for model, candidate in selected.items())
    print(f"  selected {selected_names}; {args.output_model} output RMSE="
          f"{rmse(y[test], output['prediction_mg_dl'].to_numpy()):.2f}", flush=True)
    return output, reports


def summarize_predictions(predictions, seed):
    rows, per_subject, comparisons = [], [], []
    subjects = predictions["subject_id"].to_numpy()
    weights = subject_weights(subjects)
    mse_by_model = {}
    for column in predictions.filter(like="pred_"):
        errors = predictions[column] - predictions["y"]
        model = column.removeprefix("pred_")
        rows.append({"model": model, "n_samples": len(errors), "n_subjects": len(np.unique(subjects)),
                     "rmse_subject_weighted": np.sqrt(np.average(errors ** 2, weights=weights)),
                     "mae_subject_weighted": np.average(errors.abs(), weights=weights),
                     "rmse_pooled": np.sqrt(np.mean(errors ** 2)), "mae_pooled": errors.abs().mean()})
        mse = (errors ** 2).groupby(subjects).mean()
        mse_by_model[model] = mse.to_numpy()
        for subject, sub in errors.groupby(subjects):
            per_subject.append({"subject_id": subject, "model": model, "n_samples": len(sub),
                                "rmse": np.sqrt(mse.loc[subject]), "mae": sub.abs().mean()})

    add_ci = len(np.unique(subjects)) >= 6
    if add_ci:
        rng = np.random.default_rng(seed)
        size = len(np.unique(subjects))
        draws = rng.integers(0, size, size=(5000, size))
        for new, ref in [("xgb", "xgb_baseline"), ("tefn", "tefn_baseline"), ("mean", "xgb"),
                         ("fusion", "xgb"), ("fusion", "tefn"), ("fusion", "mean"),
                         ("ridge", "xgb"), ("catboost", "xgb")]:
            if new not in mse_by_model or ref not in mse_by_model:
                continue
            a, b = mse_by_model[new], mse_by_model[ref]
            deltas = np.sqrt(a[draws].mean(axis=1)) - np.sqrt(b[draws].mean(axis=1))
            lo, hi = np.quantile(deltas, [0.025, 0.975])
            comparisons.append({"model": new, "reference": ref, "rmse_delta": np.sqrt(a.mean()) - np.sqrt(b.mean()),
                                "bootstrap_lower": lo, "bootstrap_upper": hi})
    comparison_columns = ["model", "reference", "rmse_delta", "bootstrap_lower", "bootstrap_upper"]
    return pd.DataFrame(rows), pd.DataFrame(per_subject), pd.DataFrame(comparisons, columns=comparison_columns)


def main(argv=None, default_model="fusion", intervals_default=False):
    description = __doc__ if default_model == "fusion" else f"Run the CUSP {default_model.upper()} forecasts."
    epilog = None if default_model == "fusion" else "Use --legacy to run the original feature comparison."
    parser = argparse.ArgumentParser(description=description, epilog=epilog)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="PhysioNet dataset root")
    parser.add_argument("--out", type=Path, help="Output directory under the project by default")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "output" / "cusp_grid_cache")
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument("--no-cache", action="store_true", help="Read source CSVs without using the grid cache")
    cache_options.add_argument("--refresh-cache", action="store_true", help="Rebuild the cached grids")
    parser.add_argument("--cgm-mode", choices=CGM_MODES, default="dense")
    parser.add_argument("--horizon-min", type=int, choices=HORIZON_MINUTES, default=30,
                        help="Minutes from forecast issuance to the predicted glucose value")
    paired = parser.add_mutually_exclusive_group()
    paired.add_argument("--paired-timing", action="store_true",
                        help="Use common origins for the 0, 15 and 30 minute two-reading schedules")
    paired.add_argument("--paired-density", action="store_true", help="Use common origins across all CGM schedules")
    parser.add_argument("--feature-set", choices=("standard", "extended"), default="standard",
                        help="Include all wearable modalities, additional nutrients and reported gender")
    parser.add_argument("--baseline-hba1c", action="store_true",
                        help="Include HbA1c when a baseline result was available before forecasting")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3, help="TEFN learning rate")
    parser.add_argument("--xgb-rounds", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), help="TEFN device, auto-selected by default")
    parser.add_argument("--fold", action="append", help="Restrict outer test folds, e.g. --fold 001 --fold 002")
    parser.add_argument("--output-model", choices=OUTPUT_COLUMNS, help="Method exported as prediction_mg_dl")
    parser.add_argument("--compare-models", action="store_true", help="Compare CatBoost and Ridge on the same folds")
    parser.add_argument("--intervals", action="store_true", default=intervals_default,
                        help="Reserve separate participants for prediction interval calibration")
    parser.add_argument("--interval-method", choices=("cqr", "adaptive", "constant", "raw"), default="cqr",
                        help="Method exported as pi90_lower and pi90_upper")
    if default_model != "fusion":
        parser.add_argument("--fusion", action="store_true", help="Train both models and compare their fusion")
    args = parser.parse_args(argv)
    if args.baseline_hba1c and args.feature_set != "extended":
        parser.error("--baseline-hba1c requires --feature-set extended.")
    args.model = "fusion" if getattr(args, "fusion", False) else default_model
    if args.output_model is None:
        args.output_model = "xgboost" if args.model == "fusion" else args.model
    choices = set(OUTPUT_COLUMNS) - {"ridge", "catboost"} if args.model == "fusion" else {args.model}
    if args.compare_models:
        choices.update(("ridge", "catboost"))
    if args.output_model not in choices:
        parser.error("The requested output model requires --fusion or --compare-models.")
    if min(args.epochs, args.batch_size, args.xgb_rounds, args.threads) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch size, XGBoost rounds, threads and learning rate must be positive")
    if not args.data.is_dir():
        parser.error(f"Dataset folder does not exist: {args.data}. Supply it with --data.")
    if args.out is None:
        run_name = f"cusp_{args.model}_{args.cgm_mode}"
        if args.horizon_min != 30 or args.paired_timing or args.paired_density:
            run_name += f"_h{args.horizon_min}"
        if args.paired_timing:
            run_name += "_paired"
        if args.paired_density:
            run_name += "_density_paired"
        if args.feature_set == "extended":
            run_name += "_extended"
        if args.baseline_hba1c:
            run_name += "_hba1c"
        if args.model != "xgboost":
            run_name += f"_e{args.epochs}"
        if args.intervals:
            run_name += "_pi90"
        if args.compare_models:
            run_name += "_alternatives"
        if args.fold:
            run_name += "_fold_" + "_".join(sorted(set(args.fold)))
        args.out = PROJECT_ROOT / "output" / run_name

    if args.model != "xgboost":
        import torch

        torch.set_num_threads(args.threads)
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch installation")

    grids = gd.load_all_patient_grids(str(args.data.resolve()), cache_dir=str(args.cache_dir), causal_glucose=True,
                                     use_cache=not args.no_cache, refresh_cache=args.refresh_cache)
    feature_names = FEATURES.copy()
    if args.feature_set == "extended":
        from TEFNmodel.full_features import BASELINE_LAB_FEATURE, EXTENDED_FEATURES, add_full_features

        grids = add_full_features(args.data.resolve(), grids, args.cache_dir, use_cache=not args.no_cache,
                                  refresh_cache=args.refresh_cache, baseline_labs=args.baseline_hba1c)
        feature_names.extend(EXTENDED_FEATURES)
        if args.baseline_hba1c:
            feature_names.append(BASELINE_LAB_FEATURE)
    samples = prepare_samples(grids, args.cgm_mode, args.horizon_min, args.paired_timing,
                              feature_names, args.paired_density)
    subjects = sorted(samples.metadata["subject_id"].unique())
    calibration_count = (3 if args.model == "fusion" else 4) if args.intervals else 0
    include_blend = args.model == "fusion" or not args.intervals
    if len(subjects) < 4 + calibration_count + (2 if include_blend else 0):
        parser.error("Too few participants for the requested fit, validation, blend and calibration split.")
    if args.fold and set(args.fold) - set(subjects):
        parser.error(f"Unknown test fold(s): {sorted(set(args.fold) - set(subjects))}")
    targets = sorted(set(args.fold)) if args.fold else subjects
    frame, base_features = None, None
    if args.model != "tefn" or args.intervals or args.compare_models:
        from XGBOOSTmodel.glucose_prediction import tree_features

        frame, base_features = tree_features(samples, feature_names)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.cgm_mode}, +{args.horizon_min} min: {len(samples.metadata):,} windows, {len(subjects)} subjects, "
          f"{len(targets)} outer test folds", flush=True)

    forecasts, fold_reports = [], []
    for test_subject in targets:
        split = split_subjects(subjects, test_subject, args.seed, calibration_count, include_blend)
        held_out = ", ".join(f"{part} {people}" for part, people in split.items() if part not in ("train", "test"))
        print(f"Fold {test_subject}: {held_out}", flush=True)
        predictions, report = evaluate_fold(samples, frame, base_features, split, args)
        forecasts.append(predictions)
        fold_reports.append(report)

    predictions = pd.concat(forecasts, ignore_index=True)
    summary, people, comparisons = summarize_predictions(predictions, args.seed)
    predictions.to_parquet(args.out / "predictions.parquet", index=False)
    summary.to_csv(args.out / "metrics.csv", index=False)
    people.to_csv(args.out / "metrics_by_subject.csv", index=False)
    comparisons.to_csv(args.out / "paired_bootstrap.csv", index=False)
    settings = {"model": args.model, "output_model": args.output_model, "cgm_mode": args.cgm_mode,
                "horizon_min": args.horizon_min, "paired_timing": args.paired_timing,
                "paired_density": args.paired_density, "feature_set": args.feature_set,
                "feature_names": feature_names, "baseline_hba1c": args.baseline_hba1c,
                "seed": args.seed, "tefn_epochs": args.epochs, "tefn_batch_size": args.batch_size,
                "tefn_lr": args.lr, "xgb_rounds": args.xgb_rounds, "compare_models": args.compare_models,
                "interval_method": args.interval_method if args.intervals else None, "folds": fold_reports}
    if args.intervals:
        from XGBOOSTmodel.quantile_interval import interval_summary

        intervals = interval_summary(predictions)
        intervals.to_csv(args.out / "interval_metrics.csv", index=False)
        print(intervals.loc[intervals["scenario"] == "all"].round(3).to_string(index=False), flush=True)
    (args.out / "folds.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
