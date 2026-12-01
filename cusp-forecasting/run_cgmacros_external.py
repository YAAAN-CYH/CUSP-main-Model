"""Test CUSP on CGMacros without fitting or calibrating on the external cohort."""

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from run_cusp_fusion import (
    DEFAULT_DATA_DIR, HORIZON_MINUTES, PROJECT_ROOT, STEP_MINUTES, WINDOW, Samples,
    evaluate_fold, gd, prepare_samples, summarize_predictions,
)


ZIP_NAME = "CGMacros_dateshifted365.zip"
MEMBER = re.compile(r"CGMacros/CGMacros-(\d+)/CGMacros-\1\.csv")
FEATURES = ["glucose"]
MODES = ("dense", "g2_a15")
TOLERANCE = 1e-6


def recover_dexcom_segments(series, *, step_minutes=5):
    """Recover candidate native readings from consistent, contiguous interpolation runs."""
    readings = series.dropna()
    timestamps = readings.index.to_numpy(dtype="datetime64[ns]")
    breaks = np.flatnonzero(np.diff(timestamps) != np.timedelta64(1, "m")) + 1
    bounds = np.r_[0, breaks, len(readings)]
    segments = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        run = readings.iloc[start:stop]
        values = run.to_numpy(dtype=float)
        kinks = np.flatnonzero(np.abs(np.diff(values, n=2)) > TOLERANCE) + 1
        if len(kinks) < 2 or np.unique(kinks % step_minutes).size != 1:
            continue
        knots = np.arange(kinks[0] % step_minutes, len(run), step_minutes)
        coarse = values[knots]
        if not np.allclose(coarse, np.rint(coarse), atol=TOLERANCE, rtol=0):
            continue
        interior = np.arange(knots[0], knots[-1] + 1)
        if not np.allclose(values[interior], np.interp(interior, knots, coarse), atol=TOLERANCE, rtol=0):
            continue
        segments.append(run.iloc[knots].rename("glucose"))
    return segments


def load_external_grids(archive):
    grids, people = {}, {}
    with ZipFile(archive) as dataset:
        for member in sorted(dataset.namelist()):
            match = MEMBER.fullmatch(member)
            if not match:
                continue
            participant = f"cgmacros-{match[1]}"
            with dataset.open(member) as file:
                data = pd.read_csv(file, usecols=["Timestamp", "Dexcom GL"])
            index = pd.DatetimeIndex(pd.to_datetime(data["Timestamp"], format="mixed"), name="timestamp")
            if index.hasnans or index.has_duplicates or not (index == index.floor("min")).all():
                raise ValueError(f"Unexpected timestamp grid for {participant}")
            glucose = pd.Series(pd.to_numeric(data["Dexcom GL"], errors="raise").to_numpy(), index=index).sort_index()
            segments = recover_dexcom_segments(glucose)
            people[participant] = {
                "published_dexcom_rows": int(glucose.count()),
                "reconstructed_5min_rows": sum(len(segment) for segment in segments),
                "verified_segments": len(segments),
            }
            for number, segment in enumerate(segments):
                grid = segment.to_frame()
                grid["minutes_since_meal"] = np.nan
                grids[f"{participant}-segment-{number}"] = grid
    if not people:
        raise ValueError("No participant CSVs found in the CGMacros archive")
    return grids, people


def join_cohorts(source, external):
    metadata = external.metadata.copy()
    metadata["subject_id"] = metadata["subject_id"].str.split("-segment-").str[0]
    if metadata.duplicated(["subject_id", "forecast_time", "target_time"]).any():
        raise ValueError("Overlapping recovered CGMacros segments")
    return Samples(
        pd.concat([source.metadata, metadata], ignore_index=True),
        np.concatenate([source.windows, external.windows]),
        np.concatenate([source.targets, external.targets]),
        np.concatenate([source.anchors, external.anchors]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgmacros", required=True, type=Path, help="PhysioNet folder or original ZIP")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="BIG IDEAs training dataset")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--horizon-min", type=int, choices=HORIZON_MINUTES, default=30)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--xgb-rounds", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intervals", action="store_true", help="Calibrate nominal 90%% bands on BIG IDEAs only")
    args = parser.parse_args()
    if min(args.epochs, args.xgb_rounds, args.threads) < 1:
        parser.error("epochs, XGBoost rounds and threads must be positive")
    archive = args.cgmacros / ZIP_NAME if args.cgmacros.is_dir() else args.cgmacros
    if not archive.is_file() or not args.data.is_dir():
        parser.error("Supply the CGMacros ZIP (or its parent folder) and a BIG IDEAs dataset folder")
    if args.out is None:
        horizon = "" if args.horizon_min == 30 else f"_h{args.horizon_min}"
        interval = "" if args.intervals else "_point"
        args.out = PROJECT_ROOT / "output" / f"cgmacros_external{horizon}{interval}"
    args.batch_size, args.lr, args.model = 1024, 1e-3, "fusion"
    args.compare_models, args.output_model, args.interval_method = False, "weighted", "adaptive"

    import torch
    from XGBOOSTmodel.glucose_prediction import tree_features

    torch.set_num_threads(args.threads)
    external_grids, audit = load_external_grids(archive)
    minimum_rows = WINDOW + max(HORIZON_MINUTES) // STEP_MINUTES
    eligible_grids = {key: grid for key, grid in external_grids.items() if len(grid) >= minimum_rows}
    source_grids = gd.load_all_patient_grids(
        str(args.data.resolve()), cache_dir=str(PROJECT_ROOT / "output" / "cusp_grid_cache"),
        causal_glucose=True,
    )
    source_ids = sorted(source_grids)
    if len(source_ids) < (9 if args.intervals else 6):
        parser.error("Too few BIG IDEAs subjects for separate training, validation, fusion and calibration")
    order = np.random.default_rng(args.seed).permutation(source_ids).tolist()
    next_train = 7 if args.intervals else 4
    source_split = {"train": order[next_train:], "validation": order[:2], "blend": order[2:4]}
    if args.intervals:
        source_split["calibration"] = order[4:7]

    results = []
    matched_keys = None
    for mode in MODES:
        args.cgm_mode = mode
        source = prepare_samples(source_grids, mode, args.horizon_min, paired_timing=True, feature_names=FEATURES)
        external = prepare_samples(eligible_grids, mode, args.horizon_min, paired_timing=True, feature_names=FEATURES)
        samples = join_cohorts(source, external)
        subjects = samples.metadata["subject_id"]
        test = sorted(set(subjects) - set(source_ids))
        if len(test) < 6 or set(source_ids) - set(subjects):
            raise ValueError("Insufficient participants with eligible windows for the predefined split")
        frame, base_features = tree_features(samples, FEATURES)
        forecasts, fit_report = evaluate_fold(samples, frame, base_features, {**source_split, "test": test}, args)
        keys = forecasts[["subject_id", "forecast_time", "target_time"]].reset_index(drop=True)
        if matched_keys is not None and not matched_keys.equals(keys):
            raise ValueError("Dense and sparse modes must score identical external forecast windows")
        matched_keys = keys
        metrics, _, comparisons = summarize_predictions(forecasts, args.seed)
        if args.intervals:
            from XGBOOSTmodel.quantile_interval import interval_summary

            intervals = interval_summary(forecasts)
        else:
            intervals = None
        results.append((mode, metrics, comparisons, fit_report, intervals))
        print(metrics[["model", "n_samples", "n_subjects", "rmse_subject_weighted", "mae_subject_weighted"]]
              .to_string(index=False), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat([metrics.assign(cgm_mode=mode) for mode, metrics, *_ in results], ignore_index=True).to_csv(
        args.out / "metrics.csv", index=False)
    pd.concat([comparisons.assign(cgm_mode=mode) for mode, _, comparisons, *_ in results], ignore_index=True).to_csv(
        args.out / "paired_comparisons.csv", index=False)
    if args.intervals:
        pd.concat([intervals.assign(cgm_mode=mode) for mode, *_, intervals in results], ignore_index=True).to_csv(
            args.out / "interval_metrics.csv", index=False)
    report = {
        "horizon_min": args.horizon_min,
        "history_min": WINDOW * STEP_MINUTES,
        "features": [*FEATURES, "hour_sin", "hour_cos"],
        "seed": args.seed,
        "epochs": args.epochs,
        "xgb_rounds": args.xgb_rounds,
        "source_split": source_split,
        "external_participants_in_archive": len(audit),
        "external_participants_scored": int(matched_keys["subject_id"].nunique()),
        "verified_segments": len(external_grids),
        "reconstructed_5min_rows": sum(row["reconstructed_5min_rows"] for row in audit.values()),
        "published_dexcom_rows": sum(row["published_dexcom_rows"] for row in audit.values()),
        "fit": {mode: {key: value for key, value in fit.items() if key != "split"}
                for mode, _, _, fit, _ in results},
    }
    (args.out / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
