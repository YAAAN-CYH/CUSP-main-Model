"""Run a matched 2-hour versus 4-hour glucose forecasting experiment on CGMacros."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

if os.name == "nt":
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import pandas as pd
import torch

import train_tirex2 as tirex
from run_cgmacros_external import ZIP_NAME, load_external_grids
from run_cusp_fusion import HORIZON_MINUTES, STEP_MINUTES, prepare_samples, subject_weights
from TEFNmodel.run_comparison5 import tefn_candidates
from XGBOOSTmodel.glucose_prediction import tree_features, xgb_candidates


HISTORY_HOURS = (2, 4)
FEATURES = ["glucose"]


def matched_samples(path):
    archive = path / ZIP_NAME if path.is_dir() else path
    grids, _ = load_external_grids(archive)
    steps = max(HISTORY_HOURS) * 60 // STEP_MINUTES
    minimum_rows = steps + max(HORIZON_MINUTES) // STEP_MINUTES
    grids = {key: grid for key, grid in grids.items() if len(grid) >= minimum_rows}
    samples = prepare_samples(grids, "dense", max(HORIZON_MINUTES), feature_names=FEATURES,
                              history_steps=steps)
    samples.metadata["subject_id"] = samples.metadata["subject_id"].str.split("-segment-").str[0]
    if samples.metadata.duplicated(["subject_id", "forecast_time"]).any():
        raise ValueError("A participant has overlapping verified segments.")
    return samples


def fusion_forecasts(samples, names, indices, args):
    frame, base_features = tree_features(samples, FEATURES)
    steps = samples.windows.shape[1]
    if steps == 48:
        glucose = samples.windows[:, :, 0]
        old = glucose[:, :24]
        extra = {
            "glucose_older_2h_mean": old.mean(axis=1),
            "glucose_older_2h_std": old.std(axis=1),
            "glucose_4h_mean": glucose.mean(axis=1),
            "glucose_4h_std": glucose.std(axis=1),
        }
        for age in (150, 180, 210, 235):
            extra[f"glucose_lag_{age}min"] = glucose[:, -(age // STEP_MINUTES + 1)]
        frame = frame.assign(**extra)
        base_features.extend(extra)
    fit_args = SimpleNamespace(threads=args.threads, seed=args.seed, xgb_rounds=args.xgb_rounds,
                               batch_size=1024, epochs=args.tefn_epochs, lr=1e-3, device=args.device)
    weights = subject_weights(names[indices["validation"]])
    results = {name: [] for name in ("xgboost", "tefn", "fusion_equal")}
    diagnostics = []
    variants = [("direct_baseline", steps, False), (f"residual_{steps}", steps, True)]
    for horizon in HORIZON_MINUTES:
        print(f"  Fitting XGBoost and TEFN for +{horizon} min", flush=True)
        target = replace(samples, targets=samples.targets[:, :horizon // STEP_MINUTES, :])
        xb_scores, xb = xgb_candidates(target, frame, base_features, indices, weights, fit_args)
        tefn_scores, tefn = tefn_candidates(target, indices, weights, fit_args, variants=variants)
        xb_chosen = min(xb_scores, key=lambda item: item["val_rmse"])
        tefn_chosen = min(tefn_scores, key=lambda item: item["val_rmse"])
        pred_xb = xb[xb_chosen["candidate"]]["test"]
        pred_tefn = tefn[tefn_chosen["candidate"]]["test"]
        results["xgboost"].append(pred_xb)
        results["tefn"].append(pred_tefn)
        results["fusion_equal"].append((pred_xb + pred_tefn) / 2)
        diagnostics.append({"horizon_min": horizon, "xgboost": xb_chosen, "tefn": tefn_chosen})
    return {name: np.column_stack(columns) for name, columns in results.items()}, diagnostics


def tirex_forecasts(samples, names, indices, args):
    torch.manual_seed(args.seed)
    model, _ = tirex.load_backbone(args.checkpoint, args.device)
    target = samples.targets[:, tirex.LEAD_STEPS, 0]
    test = indices["test"]
    median = int(torch.argmin((model.quantiles - 0.5).abs()))
    print("  Scoring original TiRex-2 on the test split", flush=True)
    original = tirex.point_forecasts(model, samples.windows, test, args.tirex_batch, True, median)
    settings = SimpleNamespace(seed=args.seed, trainable="head", batch_size=args.tirex_batch,
                               epochs=args.tirex_epochs, patience=3, lr=3e-5, past_time=True)
    log, best_epoch, median = tirex.train(model, samples.windows, target, names, indices, settings)
    tuned = tirex.point_forecasts(model, samples.windows, test, args.tirex_batch, True, median)
    return {"tirex2_pretrained": original, "tirex2_finetuned": tuned}, {
        "best_epoch": best_epoch, "validation_log": log,
    }


def summarize(test_truth, test_names, predictions, seed):
    people = sorted(set(test_names))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(people), size=(5000, len(people)))
    metrics, delta = [], []
    for model in predictions[2]:
        squared = {}
        for hours in HISTORY_HOURS:
            guess = predictions[hours][model]
            if guess.shape != test_truth.shape or not np.isfinite(guess).all():
                raise ValueError(f"Unexpected forecast for {model} with {hours} hours")
            errors = test_truth - guess
            groups = [errors[test_names == person] for person in people]
            squared[hours] = np.array([(group ** 2).mean(axis=0) for group in groups])
            mae = np.array([np.abs(group).mean(axis=0) for group in groups]).mean(axis=0)
            for i, horizon in enumerate(HORIZON_MINUTES):
                metrics.append({"model": model, "history_hours": hours, "horizon_min": horizon,
                                "rmse": np.sqrt(squared[hours][:, i].mean()), "mae": mae[i],
                                "test_windows": len(test_names), "test_subjects": len(people)})
        a, b = (squared[h] for h in HISTORY_HOURS)
        diffs = np.sqrt(b[draws].mean(axis=1)) - np.sqrt(a[draws].mean(axis=1))
        lower, upper = np.quantile(diffs, [0.025, 0.975], axis=0)
        point = np.sqrt(b.mean(axis=0)) - np.sqrt(a.mean(axis=0))
        for i, horizon in enumerate(HORIZON_MINUTES):
            delta.append({"model": model, "horizon_min": horizon, "rmse_change_4h_minus_2h": point[i],
                          "bootstrap_lower": lower[i], "bootstrap_upper": upper[i]})
    return pd.DataFrame(metrics), pd.DataFrame(delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgmacros", type=Path, default=tirex.DEFAULT_CGMACROS)
    parser.add_argument("--checkpoint", default=tirex.BASE_REPO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=("fusion", "tirex2"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-stride", type=int, default=12)
    parser.add_argument("--eval-stride", type=int, default=3)
    parser.add_argument("--xgb-rounds", type=int, default=600)
    parser.add_argument("--tefn-epochs", type=int, default=24)
    parser.add_argument("--tirex-epochs", type=int, default=5)
    parser.add_argument("--tirex-batch", type=int, default=128)
    args = parser.parse_args()
    if min(args.threads, args.train_stride, args.eval_stride, args.xgb_rounds, args.tefn_epochs,
           args.tirex_epochs, args.tirex_batch) < 1:
        parser.error("Strides, training budgets and batch size must be positive.")

    torch.set_num_threads(args.threads)
    samples = matched_samples(args.cgmacros)
    names = samples.metadata["subject_id"].to_numpy()
    split = tirex.participant_split(names, args.seed, False)
    indices = tirex.split_indices(names, split, args.train_stride, None)
    for part in ("validation", "test"):
        indices[part] = np.concatenate([
            np.flatnonzero(names == person)[::args.eval_stride] for person in split[part]
        ])
    print(f"Matched origins: {len(names):,}; windows " + str({k: len(v) for k, v in indices.items()}),
          flush=True)

    test = indices["test"]
    test_truth = samples.targets[test][:, tirex.LEAD_STEPS, 0].astype(float)
    persistence = np.broadcast_to(samples.anchors[test, None], test_truth.shape)
    predictions, details = {}, {}
    runner = fusion_forecasts if args.family == "fusion" else tirex_forecasts
    for hours in HISTORY_HOURS:
        steps = hours * 60 // STEP_MINUTES
        window = replace(samples, windows=samples.windows[:, -steps:, :])
        print(f"{args.family}: {hours}-hour input on the same participant and origin split", flush=True)
        point, details[hours] = runner(window, names, indices, args)
        predictions[hours] = {"persistence": persistence, **point}

    metrics, deltas = summarize(test_truth, names[test], predictions, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / f"{args.family}_metrics.csv", index=False)
    deltas.to_csv(args.out / f"{args.family}_paired.csv", index=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"settings": settings, "cohort": "CGMacros 1.0.0", "features": ["glucose", "hour_sin", "hour_cos"],
              "eligible_origins": len(names), "subjects": split,
              "split_windows": {k: len(v) for k, v in indices.items()}, "models": details}
    (args.out / f"{args.family}_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(metrics.round(3).to_string(index=False), flush=True)
    print(deltas.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
