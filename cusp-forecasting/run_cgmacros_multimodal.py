"""Compare glucose forecasting models and their ensembles on multimodal CGMacros."""

import argparse
import json
import os
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

if os.name == "nt":
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_tirex2 as tirex
from run_cgmacros_external import ZIP_NAME
from run_cusp_fusion import (
    HORIZON_MINUTES,
    STEP_MINUTES,
    Samples,
    apply_cgm_missingness,
    resolve_offsets,
    gd,
    subject_weights,
)
from TEFNmodel.cgmacros_features import baseline_features, load_cgmacros
from TEFNmodel.early_meal_features import add_early_meals
from TEFNmodel.personal_calibration import calibrate_forecasts, personal_bias, select_calibration
from TEFNmodel.run_comparison5 import tefn_candidates
from XGBOOSTmodel.glucose_prediction import tree_features, xgb_candidates


HISTORY_STEPS = 48
FORECAST_STEPS = max(HORIZON_MINUTES) // STEP_MINUTES
SINGLE_MODELS = ("xgboost", "tefn", "tirex2")
PRIMARY = ("xgboost+tefn", "learned")
OPTIMIZED = ("optimized", "learned")
OPTIMIZED_MEMBERS = {
    15: ("xgboost", "tefn"),
    30: ("xgboost", "catboost", "ridge"),
    60: ("xgboost", "catboost", "ridge"),
}


def eligible_grids(grids):
    return {key: grid for key, grid in grids.items() if len(grid) >= HISTORY_STEPS + FORECAST_STEPS}


def split_roles(people, seed):
    split = tirex.participant_split(people, seed, False)
    split["blend"], split["train"] = split["train"][:7], split["train"][7:]
    if not split["train"] or not split["blend"]:
        raise ValueError("Insufficient participants for separate base model and blend fitting.")
    return split


def prepare_windows(grids, train_stride, eval_stride, seed, *, single_cgm=False):
    eligible = eligible_grids(grids)
    people = sorted({key.split("-segment-")[0] for key in eligible})
    split = split_roles(people, seed)
    role = {person: group for group, ids in split.items() for person in ids}
    stride = {person: train_stride if role[person] == "train" else eval_stride for person in people}
    feature_names = [name for name in next(iter(eligible.values()))
                     if name != "minutes_since_meal" and not name.startswith("_")
                     and not (single_cgm and name.startswith("libre_"))]
    features, targets, rows, counts = [], [], [], dict.fromkeys(people, 0)
    for key, grid in sorted(eligible.items()):
        person = key.split("-segment-")[0]
        x, y, origins = gd.make_windows(grid[feature_names], L=HISTORY_STEPS, H=FORECAST_STEPS,
                                        max_input_missing=1., use_tod=True)
        keep = (np.arange(len(x)) + counts[person]) % stride[person] == 0
        counts[person] += len(x)
        dates = origins[keep]
        features.append(x[keep])
        targets.append(y[keep])
        rows.append(pd.DataFrame({"subject_id": person, "forecast_time": dates,
                                  "minutes_since_meal": grid.loc[dates, "minutes_since_meal"].to_numpy()}))
    metadata, windows = pd.concat(rows, ignore_index=True), np.concatenate(features)
    if metadata.duplicated(["subject_id", "forecast_time"]).any():
        raise ValueError("Overlapping CGMacros forecast windows.")
    return Samples(metadata, windows, np.concatenate(targets), windows[:, -1, 0]), feature_names, split, sum(counts.values())


def compress_modalities(samples, features, static, training):
    matrices = []
    for prefix, components in (("libre_", 1), ("wear_", 2), ("meal_", 2), ("photo_", 1)):
        columns = [i for i, f in enumerate(features) if f.startswith(prefix)]
        if not columns:
            continue
        raw = samples.windows[:, :, columns]
        n, steps, channels = raw.shape
        matrix = raw.reshape(-1, channels)
        training_rows = raw[training[::4], ::2].reshape(-1, channels)
        reducer = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                                PCA(n_components=components, svd_solver="randomized", random_state=42))
        reducer.fit(training_rows)
        reduced = reducer.transform(matrix).astype(np.float32)
        reduced[~np.isfinite(matrix).any(axis=1)] = np.nan
        matrices.append(reduced.reshape(n, steps, components))

    reducer = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                            PCA(n_components=2, svd_solver="randomized", random_state=42))
    people = samples.metadata.subject_id
    reducer.fit(static.loc[people.iloc[training].unique()])
    reduced_static = pd.DataFrame(reducer.transform(static), index=static.index)
    values = reduced_static.loc[people].to_numpy(dtype=np.float32)
    matrices.append(np.broadcast_to(values[:, None, :], (len(values), HISTORY_STEPS, 2)))
    return np.concatenate([samples.windows[:, :, :1], *matrices, samples.windows[:, :, -2:]], axis=2)


def build_frames(samples, features, static):
    base, base_small = tree_features(replace(samples, windows=samples.windows[:, :, [0, -2, -1]]), ["glucose"])
    glucose = samples.windows[:, :, 0]
    extended = {}
    for period, values in (("older_2h", glucose[:, :24]), ("4h", glucose)):
        observed = pd.DataFrame(values)
        extended[f"glucose_{period}_mean"] = observed.mean(axis=1)
        extended[f"glucose_{period}_std"] = observed.std(axis=1, ddof=0)
        extended[f"glucose_{period}_coverage"] = observed.notna().mean(axis=1)
    if "last_visible_age_min" in samples.metadata:
        extended["last_visible_age_min"] = samples.metadata.last_visible_age_min.to_numpy()
    for minutes in (150, 180, 210, 235):
        extended[f"glucose_lag_{minutes}min"] = glucose[:, -(minutes // STEP_MINUTES + 1)]
    base = base.assign(**extended)
    base_small.extend(extended)
    raw = pd.DataFrame(samples.windows[:, -1, 1:-2], columns=features[1:])
    means = {}
    for i, name in enumerate(features):
        if name.startswith(("libre_", "wear_")):
            values = pd.DataFrame(samples.windows[:, -12:, i])
            means[f"{name}_past_60m_mean"] = values.mean(axis=1)
            means[f"{name}_past_60m_coverage"] = values.notna().mean(axis=1)
    profile = static.loc[samples.metadata.subject_id].reset_index(drop=True)
    full = pd.concat([base, raw, pd.DataFrame(means), profile], axis=1)
    full_small = [*base_small, *raw.columns, *means, *profile.columns]
    return base, base_small, full, full_small


def best(predict_result):
    reports, forecasts = predict_result
    selected = min(reports, key=lambda row: row["val_rmse"])
    return forecasts[selected["candidate"]], selected


def base_forecasts(samples, compact, names, indices, frames, args):
    xgb_base, small_base, xgb_full, small_full = frames
    val_weights = subject_weights(names[indices["validation"]])
    settings = SimpleNamespace(seed=args.seed, threads=4, xgb_rounds=600, epochs=args.tefn_epochs,
                               batch_size=512, lr=1e-3, device=args.device)
    model_names = ("xgboost_cgm_time", "xgboost", "tefn")
    if args.ensemble_profile == "optimized":
        from XGBOOSTmodel.point_alternatives import fit_alternatives
        model_names += ("catboost", "ridge")
    results = {key: {part: [] for part in ("validation", "blend", "test")} for key in model_names}
    chosen = {}
    for horizon in HORIZON_MINUTES:
        print(f"Fitting XGBoost and TEFN for {horizon} minutes", flush=True)
        target = resolve_offsets(replace(samples, targets=samples.targets[:, :horizon // STEP_MINUTES]), indices["train"])
        neural = replace(target, windows=compact)
        candidates = {
            "xgboost_cgm_time": best(xgb_candidates(target, xgb_base, small_base, indices, val_weights, settings)),
            "xgboost": best(xgb_candidates(target, xgb_full, small_full, indices, val_weights, settings)),
            "tefn": best(tefn_candidates(neural, indices, val_weights, settings, variants=[
                ("direct_baseline", HISTORY_STEPS, False), ("residual_48", HISTORY_STEPS, True),
            ])),
        }
        if args.ensemble_profile == "optimized":
            print(f"Fitting Ridge and CatBoost for {horizon} minutes", flush=True)
            forecasts, reports = fit_alternatives(target, xgb_full, indices, val_weights, settings)
            candidates.update({report["model"]: (forecasts[f"pred_{report['model']}"], report)
                               for report in reports})
        chosen[horizon] = {name: report for name, (_, report) in candidates.items()}
        for name, (pred, _) in candidates.items():
            for part in results[name]:
                results[name][part].append(pred[part])
    return {name: {part: np.column_stack(values) for part, values in parts.items()}
            for name, parts in results.items()}, chosen


def fit_tirex(samples, compact, names, indices, args):
    print("Fitting the pretrained TiRex-2 output layer", flush=True)
    torch.manual_seed(args.seed)
    model, _ = tirex.load_backbone(tirex.BASE_REPO, args.device)
    settings = SimpleNamespace(seed=args.seed, trainable="head", batch_size=args.tirex_batch,
                               epochs=args.tirex_epochs, patience=3, lr=3e-5, past_time=True)
    target = samples.targets[:, tirex.LEAD_STEPS, 0]
    log, best_epoch, median = tirex.train(model, compact, target, names, indices, settings, all_covariates=True)
    forecasts = {
        part: tirex.point_forecasts(model, compact, indices[part], args.tirex_batch, True, median, all_covariates=True)
        for part in ("blend", "test")
    }
    return forecasts, {"best_epoch": best_epoch, "validation_log": log}


def fit_weights(truth, predictions, participant_weights):
    errors = predictions - truth[:, None]
    covariance = (errors.T * participant_weights) @ errors / participant_weights.sum()
    covariance = covariance / max(float(np.diag(covariance).mean()), 1e-8)
    count = predictions.shape[-1]
    result = minimize(lambda x: float(x @ covariance @ x), np.full(count, 1 / count),
                      jac=lambda x: 2 * (covariance @ x), method="SLSQP",
                      bounds=[(0., 1.)] * count,
                      constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                                   "jac": lambda x: np.ones_like(x)},
                      options={"ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Fusion weight optimization failed: {result.message}")
    clipped = np.clip(result.x, 0, 1)
    return clipped / clipped.sum()


def assemble_ensembles(pred, targets, indices, names):
    test_predictions = {(name, "single"): parts["test"] for name, parts in pred.items()}
    blend = indices["blend"]
    weights = subject_weights(names[blend])
    learned = []
    members = tuple(name for name in SINGLE_MODELS if name in pred)
    blends = list(combinations(members, 2))
    if len(members) == 3:
        blends.append(members)
    for terms in blends:
        name = "+".join(terms)
        test = np.stack([pred[term]["test"] for term in terms], axis=-1)
        validation = np.stack([pred[term]["blend"] for term in terms], axis=-1)
        result = np.empty(test.shape[:2])
        for i, horizon in enumerate(HORIZON_MINUTES):
            coefficients = fit_weights(targets[blend, i], validation[:, i], weights)
            result[:, i] = test[:, i] @ coefficients
            learned.extend({"model": name, "horizon_min": horizon, "member": term, "weight": coefficient}
                           for term, coefficient in zip(terms, coefficients))
        test_predictions[name, "equal"] = test.mean(axis=-1)
        test_predictions[name, "learned"] = result
    return test_predictions, pd.DataFrame(learned)


def fit_optimized_ensemble(pred, targets, indices, names, baseline_forecasts, baseline_weights):
    blend = indices["blend"]
    weights = subject_weights(names[blend])
    forecasts = baseline_forecasts.copy()
    # The first horizon uses the original forecast and the same fitted weights.
    first = baseline_weights.model.eq(PRIMARY[0]) & baseline_weights.horizon_min.eq(HORIZON_MINUTES[0])
    learned = baseline_weights.loc[first].assign(model=OPTIMIZED[0]).to_dict("records")
    for i, horizon in enumerate(HORIZON_MINUTES[1:], start=1):
        members = OPTIMIZED_MEMBERS[horizon]
        blend_forecasts = np.column_stack([pred[name]["blend"][:, i] for name in members])
        test_forecasts = np.column_stack([pred[name]["test"][:, i] for name in members])
        coefficients = fit_weights(targets[blend, i], blend_forecasts, weights)
        forecasts[:, i] = test_forecasts @ coefficients
        learned.extend({"model": OPTIMIZED[0], "horizon_min": horizon, "member": name, "weight": value}
                       for name, value in zip(members, coefficients))
    return forecasts, pd.DataFrame(learned)


def score_predictions(all_predictions, truth, test_metadata, seed):
    output, paired = [], []
    names = test_metadata.subject_id.to_numpy()
    age = test_metadata.minutes_since_meal.to_numpy()
    for scenario, keep in (("all", np.ones(len(truth), dtype=bool)), ("meal_past_90m", (age > 0) & (age <= 90))):
        people = sorted(set(names[keep]))
        if not people:
            continue
        groups = [keep & (names == person) for person in people]
        holdout = {}
        for (model, scheme), point in all_predictions.items():
            if point.shape != truth.shape or not np.isfinite(point).all():
                raise ValueError(f"Invalid predictions for {model}/{scheme}")
            error = truth - point
            mse = np.array([(error[mask] ** 2).mean(axis=0) for mask in groups])
            mae = np.array([np.abs(error[mask]).mean(axis=0) for mask in groups]).mean(axis=0)
            holdout[model, scheme] = mse
            for i, horizon in enumerate(HORIZON_MINUTES):
                output.append({"model": model, "scheme": scheme, "scenario": scenario, "horizon_min": horizon,
                               "rmse": np.sqrt(mse[:, i].mean()), "mae": mae[i],
                               "test_windows": int(keep.sum()), "test_subjects": len(people)})
        draws = np.random.default_rng(seed).integers(0, len(people), size=(5000, len(people)))
        for (model, scheme), mse in holdout.items():
            if model == OPTIMIZED[0]:
                references = ((OPTIMIZED, (PRIMARY[0], "personal")) if scheme == "personal" else (PRIMARY,))
            elif scheme == "personal":
                references = (PRIMARY,)
            elif (model, scheme) == ("xgboost", "single"):
                references = (("xgboost_cgm_time", "single"),)
            elif "+" in model:
                references = tuple((name, "single") for name in model.split("+"))
            else:
                continue
            for reference, reference_scheme in references:
                previous = holdout[reference, reference_scheme]
                label = reference if reference_scheme == "single" else f"{reference}/{reference_scheme}"
                diff = np.sqrt(mse[draws].mean(1)) - np.sqrt(previous[draws].mean(1))
                lo, hi = np.quantile(diff, [0.025, 0.975], axis=0)
                change = np.sqrt(mse.mean(0)) - np.sqrt(previous.mean(0))
                for i, horizon in enumerate(HORIZON_MINUTES):
                    paired.append({"model": model, "scheme": scheme, "scenario": scenario,
                                   "reference": label, "horizon_min": horizon, "rmse_change": change[i],
                                   "bootstrap_lower": lo[i], "bootstrap_upper": hi[i]})
    return pd.DataFrame(output), pd.DataFrame(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgmacros", type=Path, default=tirex.DEFAULT_CGMACROS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-meal-photos", type=Path, help="Time-stamped meal-start embedding NPZ")
    parser.add_argument("--planned-meals", type=Path, help="CSV of time-stamped meal plans")
    parser.add_argument("--ensemble-profile", choices=("xgboost-tefn", "optimized"), default="xgboost-tefn",
                        help="Use the original blend or fit the best observed combination for each horizon")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Export individual held-out forecasts with matched timestamps and actual glucose")
    parser.add_argument("--personal-calibration", action="store_true",
                        help="Correct weighted forecasts using the participant's resolved CGM errors")
    parser.add_argument("--personal-calibration-horizons", nargs="+", type=int, choices=HORIZON_MINUTES,
                        default=(30, 60), help="Forecast leads to correct when personal calibration is enabled")
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--eval-stride", type=int, default=6)
    parser.add_argument("--tefn-epochs", type=int, default=24)
    parser.add_argument("--include-tirex2", action="store_true", help="Run the full three-model comparison")
    parser.add_argument("--tirex-epochs", type=int, default=3)
    parser.add_argument("--tirex-batch", type=int, default=64)
    parser.add_argument("--random-missing-rate", type=float, default=0.0,
                        help="MCAR fraction of observed CGM history points to hide")
    parser.add_argument("--block-missing-minutes", type=int, default=0,
                        help="Hide the most recent N minutes of CGM history")
    parser.add_argument("--missing-seed", type=int, default=2026,
                        help="Random seed for CGM missingness")
    parser.add_argument("--sensor-mode", choices=("single", "dual"), default=None,
                        help="Default: single Dexcom for masked runs, dual for dense. Dual always retains Libre.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    optimized = args.ensemble_profile == "optimized"
    args.personal_calibration = args.personal_calibration or optimized
    if min(args.train_stride, args.eval_stride, args.tefn_epochs, args.tirex_epochs, args.tirex_batch) < 1:
        parser.error("Strides, epoch limits and batch size must be positive.")
    if not 0 <= args.random_missing_rate <= 1:
        parser.error("--random-missing-rate must be in [0, 1].")
    if not 0 <= args.block_missing_minutes <= 4 * 60 or args.missing_seed < 0:
        parser.error("Gap must be within the 240-minute history and seed nonnegative.")
    masked = bool(args.random_missing_rate or args.block_missing_minutes)
    args.sensor_mode = args.sensor_mode or ("single" if masked else "dual")
    if masked and args.include_tirex2:
        parser.error("TiRex-2 requires dense CGM. Omit --include-tirex2 for masked runs.")

    torch.set_num_threads(4)
    archive = args.cgmacros / ZIP_NAME if args.cgmacros.is_dir() else args.cgmacros
    print("Reading CGMacros, recovering CGM anchors, and aligning observed meal events", flush=True)
    grids, baseline, audit = load_cgmacros(archive)
    early_meal = {}
    if args.early_meal_photos or args.planned_meals:
        people = sorted({key.split("-segment-")[0] for key in eligible_grids(grids)})
        training_people = split_roles(people, args.seed)["train"]
        grids, early_meal = add_early_meals(grids, archive, training_people,
                                          args.early_meal_photos, args.planned_meals)
        print("Early meal inputs", early_meal, flush=True)
    samples, feature_names, split, eligible_count = prepare_windows(
        grids, args.train_stride, args.eval_stride, args.seed, single_cgm=args.sensor_mode == "single")
    samples = apply_cgm_missingness(samples, args.random_missing_rate, args.block_missing_minutes,
                                    args.missing_seed)
    del grids
    names = samples.metadata.subject_id.to_numpy()
    indices = {part: np.flatnonzero(np.isin(names, people)) for part, people in split.items()}
    counts = {part: len(rows) for part, rows in indices.items()}
    print("Participant groups", {part: len(people) for part, people in split.items()}, "windows", counts, flush=True)
    static = baseline_features(baseline, split["train"], sorted(set(names)))
    compact = compress_modalities(samples, feature_names, static, indices["train"])
    frames = build_frames(samples, feature_names, static)
    pred, models = base_forecasts(samples, compact, names, indices, frames, args)
    if args.include_tirex2:
        pred["tirex2"], models["tirex2"] = fit_tirex(samples, compact, names, indices, args)
    targets = samples.targets[:, tirex.LEAD_STEPS, 0].astype(float)
    all_predictions, learned = assemble_ensembles(pred, targets, indices, names)
    primary_key = PRIMARY
    personal_calibration = []
    catboost_calibration = []
    if optimized:
        all_predictions[OPTIMIZED], fitted_weights = fit_optimized_ensemble(
            pred, targets, indices, names, all_predictions[PRIMARY], learned)
        learned = pd.concat([learned, fitted_weights], ignore_index=True)
        primary_key = OPTIMIZED
    if args.personal_calibration:
        for model, scheme in dict.fromkeys((PRIMARY, primary_key)):
            corrected, settings = calibrate_forecasts(
                samples.metadata, targets, all_predictions[model, scheme], pred, learned, indices,
                horizons=args.personal_calibration_horizons, model=model)
            all_predictions[model, "personal"] = corrected
            if model == primary_key[0]:
                personal_calibration = settings
        # Calibrate the single CatBoost comparator with the same rule so that
        # the final CUSP comparison is against a calibrated strong baseline.
        catboost_calibration = []
        if "catboost" in pred:
            corrected = all_predictions["catboost", "single"].copy()
            validation_metadata = samples.metadata.iloc[indices["validation"]]
            test_metadata = samples.metadata.iloc[indices["test"]]
            for i, horizon in enumerate(HORIZON_MINUTES):
                if horizon not in args.personal_calibration_horizons:
                    continue
                settings = select_calibration(
                    validation_metadata,
                    targets[indices["validation"], i],
                    pred["catboost"]["validation"][:, i],
                    horizon,
                )
                bias, support = personal_bias(
                    test_metadata,
                    targets[indices["test"], i],
                    corrected[:, i],
                    horizon,
                    settings["lookback_hours"],
                    settings["same_meal_context"],
                )
                corrected[:, i] += settings["strength"] * bias
                catboost_calibration.append({
                    "horizon_min": horizon,
                    **settings,
                    "test_supported_windows": int(support.sum()),
                    "test_adjusted_windows": int(np.count_nonzero(settings["strength"] * bias)),
                })
            all_predictions["catboost", "personal"] = corrected
        primary_key = (primary_key[0], "personal")
        print("Causal personal calibration", personal_calibration, flush=True)
    test = indices["test"]
    visible = np.isfinite(samples.anchors[test])
    if visible.all():
        all_predictions["persistence", "single"] = np.broadcast_to(samples.anchors[test, None], targets[test].shape)
    else:
        fallback = np.average(targets[indices["train"]], axis=0, weights=subject_weights(names[indices["train"]]))
        all_predictions["persistence_or_train_mean", "single"] = np.where(
            visible[:, None], samples.anchors[test, None], fallback)
    test_metadata = samples.metadata.iloc[test]
    metrics, paired = score_predictions(all_predictions, targets[test], test_metadata, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    paired.to_csv(args.out / "paired_differences.csv", index=False)
    learned.to_csv(args.out / "learned_weights.csv", index=False)
    if args.save_predictions:
        point = all_predictions[primary_key]
        baseline = all_predictions[PRIMARY[0], primary_key[1]]
        predictions = []
        for i, horizon in enumerate(HORIZON_MINUTES):
            extra = {}
            extra["uncalibrated_mg_dl"] = all_predictions[primary_key[0], "learned"][:, i]
            if ("catboost", "single") in all_predictions:
                extra["catboost_mg_dl"] = all_predictions["catboost", "single"][:, i]
            if ("catboost", "personal") in all_predictions:
                extra["catboost_calibrated_mg_dl"] = all_predictions["catboost", "personal"][:, i]
            predictions.append(test_metadata.assign(
                target_time=test_metadata.forecast_time + pd.to_timedelta(horizon, unit="min"),
                horizon_min=horizon, actual_mg_dl=targets[test, i], forecast_mg_dl=point[:, i],
                baseline_mg_dl=baseline[:, i],
                **extra))
        pd.concat(predictions, ignore_index=True).to_csv(args.out / "test_predictions.csv", index=False)
    fields = pd.DataFrame({
        "input": feature_names + ["hour_sin", "hour_cos"],
        "train_observed_fraction": np.isfinite(samples.windows[indices["train"]]).mean(axis=(0, 1)),
        "test_observed_fraction": np.isfinite(samples.windows[test]).mean(axis=(0, 1)),
    })
    fields.to_csv(args.out / "dynamic_input_coverage.csv", index=False)
    report = {
        "protocol": "timeline_v2", "history_minutes": HISTORY_STEPS * STEP_MINUTES,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "subjects": split, "window_counts": counts, "eligible_origins": eligible_count,
        "assumption": "Enrollment lab and microbiome reports were available at forecast time in this retrospective benchmark.",
        "data_counts": {key: sum(person[key] for person in audit.values()) for key in next(iter(audit.values()))},
        "tabular_feature_count": frames[2].shape[1], "neural_channel_count": compact.shape[-1],
        "baseline_columns": list(static.columns), "models": models,
        "primary_model": {"model": primary_key[0], "scheme": primary_key[1]},
        "personal_calibration": personal_calibration,
        "catboost_calibration": catboost_calibration if "catboost" in pred else [],
        "early_meal_inputs": early_meal,
    }
    if optimized:
        report["ensemble_members_by_horizon"] = OPTIMIZED_MEMBERS
    (args.out / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    all_windows = metrics[metrics.scenario.eq("all")]
    primary = all_windows.loc[all_windows.model.eq(primary_key[0]) & all_windows.scheme.eq(primary_key[1])]
    print(f"Primary forecasts ({primary_key[0]}/{primary_key[1]})", flush=True)
    print(primary[["horizon_min", "rmse", "mae"]].round(3).to_string(index=False), flush=True)
    print(all_windows.pivot(index=["model", "scheme"], columns="horizon_min", values="rmse")
          .round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
