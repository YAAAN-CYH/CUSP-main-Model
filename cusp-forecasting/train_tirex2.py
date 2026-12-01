"""Fine-tune the public TiRex-2 checkpoint on CUSP glucose forecast windows."""

import argparse
import json
import os
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from shutil import copyfile

# TiRex-2 decorates residual blocks with torch.compile. On Windows, use the
# eager path so the trainer also runs without the MSVC compiler.
if __name__ == "__main__" and os.name == "nt":
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np
import pandas as pd
import torch

from run_cgmacros_external import ZIP_NAME, join_cohorts, load_external_grids
from run_cusp_fusion import (
    CGM_MODES, DEFAULT_DATA_DIR, HORIZON_MINUTES, PROJECT_ROOT, STEP_MINUTES, WINDOW,
    gd, prepare_samples, subject_weights,
)


LEAD_STEPS = [horizon // STEP_MINUTES - 1 for horizon in HORIZON_MINUTES]
FEATURES = ["glucose"]
TIREX_VERSION = "0.5.0"
BASE_REPO = "NX-AI/TiRex-2"
LOCAL_CHECKPOINT = PROJECT_ROOT / "output" / "tirex2_setup" / "pretrained"
DATASET_DIR = PROJECT_ROOT / "data" / (
    "cgmacros-a-scientific-dataset-for-personalized-nutrition-and-diet-monitoring-1.0.0"
)
DEFAULT_CGMACROS = Path(os.environ.get("CUSP_CGMACROS_DIR", DATASET_DIR))


def load_cohorts(args):
    external = None
    if args.train_on == "cgmacros" or args.test_on_cgmacros:
        archive = args.cgmacros / ZIP_NAME if args.cgmacros.is_dir() else args.cgmacros
        if not archive.is_file():
            raise FileNotFoundError(f"CGMacros archive missing: {archive}. Supply it with --cgmacros.")
        grids, _ = load_external_grids(archive)
        minimum_rows = WINDOW + max(HORIZON_MINUTES) // STEP_MINUTES
        grids = {key: grid for key, grid in grids.items() if len(grid) >= minimum_rows}
        external = prepare_samples(grids, args.cgm_mode, max(HORIZON_MINUTES),
                                   paired_timing=True, feature_names=FEATURES)
    if args.train_on == "cgmacros":
        # Several verified Dexcom runs can belong to the same participant.
        external.metadata["subject_id"] = external.metadata["subject_id"].str.split("-segment-").str[0]
        return external

    source = gd.load_all_patient_grids(
        str(args.data.resolve()), cache_dir=str(PROJECT_ROOT / "output" / "cusp_grid_cache"),
        causal_glucose=True,
    )
    source = prepare_samples(source, args.cgm_mode, max(HORIZON_MINUTES),
                             paired_timing=True, feature_names=FEATURES)
    return source if external is None else join_cohorts(source, external)


def participant_split(names, seed, external_test):
    all_people = sorted(set(names))
    rng = np.random.default_rng(seed)
    if external_test:
        test = [name for name in all_people if name.startswith("cgmacros-")]
        source = rng.permutation([name for name in all_people if name not in test]).tolist()
        # Match the BIG IDEAs fitting participants in the original external experiment.
        split = {"train": source[7:], "validation": source[:2], "test": test}
    else:
        people = rng.permutation(all_people).tolist()
        holdout = max(2, round(0.15 * len(people)))
        split = {"train": people[2 * holdout:], "validation": people[:holdout],
                 "test": people[holdout:2 * holdout]}
    if not all(split.values()):
        raise ValueError("At least one participant is needed in each split.")
    return split


def split_indices(names, split, train_stride, max_windows):
    indices = {}
    for part, people in split.items():
        groups = []
        for person in people:
            rows = np.flatnonzero(names == person)
            if part == "train":
                rows = rows[::train_stride]
            if max_windows and len(rows) > max_windows:
                rows = rows[np.linspace(0, len(rows) - 1, num=max_windows, dtype=int)]
            groups.append(rows)
        indices[part] = np.concatenate(groups)
    return indices


def load_backbone(reference, device):
    from huggingface_hub import snapshot_download
    from tirex2 import load_model

    base = Path(reference)
    if not base.is_dir() and reference == BASE_REPO and LOCAL_CHECKPOINT.is_dir():
        base = LOCAL_CHECKPOINT
    if not base.is_dir() and len(reference.split("/")) == 2 and not reference.startswith("."):
        base = Path(snapshot_download(reference, allow_patterns=["config.json", "model.safetensors"],
                                      cache_dir=PROJECT_ROOT / "output" / "tirex2_setup" / "hf" / "hub"))
    model = load_model(base, device=device, use_flex_attention=False, cuda_graphs=False).model
    return model, base


def forecast_batch(model, windows, rows, use_time, *, all_covariates=False):
    from tirex2 import TimeseriesType

    series = [
        TimeseriesType(target=window[:, :1].T,
                       past_covariates=(window[:, 1:].T if all_covariates else
                                        window[:, -2:].T if use_time else None),
                       future_covariates=None)
        for window in torch.from_numpy(windows[rows])
    ]
    # The v0.5.0 public forecast API disables autograd. Its differentiable path
    # keeps the stock padding, scaling and quantile alignment.
    forecasts = model._predict(series, max(LEAD_STEPS) + 1, pad_context=False,
                               tta_diff=False, preserve_grad=True)
    return torch.cat(forecasts, dim=0)[:, :, LEAD_STEPS]


@torch.no_grad()
def point_forecasts(model, windows, rows, batch_size, use_time, median, *, all_covariates=False):
    batches = (rows[start:start + batch_size] for start in range(0, len(rows), batch_size))
    pred = torch.cat([forecast_batch(model, windows, batch, use_time, all_covariates=all_covariates)[:, median]
                      for batch in batches]).numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("TiRex-2 produced a non-finite forecast.")
    return pred


def score(truth, pred, weights):
    errors = truth - pred
    return np.sqrt(np.average(errors ** 2, axis=0, weights=weights)), np.average(
        np.abs(errors), axis=0, weights=weights)


def train(model, windows, targets, names, indices, args, *, all_covariates=False):
    model.requires_grad_(args.trainable == "full")
    trainable = model if args.trainable == "full" else model.output_patch_embedding.requires_grad_(True)
    parameters = list(trainable.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    quantiles = model.quantiles.detach().cpu().reshape(1, -1, 1)
    median = int(torch.argmin((quantiles.flatten() - 0.5).abs()))
    validation = indices["validation"]
    weights = subject_weights(names[validation])
    rng = np.random.default_rng(args.seed)
    log, best_state, best_score, best_epoch = [], None, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.eval()
        trainable.train()
        average_loss = 0.0
        order = rng.permutation(indices["train"])
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = forecast_batch(model, windows, batch, args.past_time, all_covariates=all_covariates)
            error = torch.from_numpy(targets[batch])[:, None, :] - prediction
            loss = torch.maximum(quantiles * error, (quantiles - 1.0) * error).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            average_loss += float(loss.detach()) * len(batch) / len(order)

        model.eval()
        pred = point_forecasts(model, windows, validation, args.batch_size, args.past_time, median,
                               all_covariates=all_covariates)
        rmse, _ = score(targets[validation], pred, weights)
        val_score = float(rmse.mean())
        log.append({"epoch": epoch, "pinball_loss": average_loss, "validation_rmse_mean": val_score,
                    **{f"rmse_h{horizon}": float(metric) for horizon, metric in zip(HORIZON_MINUTES, rmse)}})
        print(f"Epoch {epoch}: pinball={average_loss:.4f}, mean validation RMSE={val_score:.3f}", flush=True)
        if val_score < best_score:
            best_state = {name: tensor.detach().to("cpu", copy=True) for name, tensor in trainable.state_dict().items()}
            best_score, best_epoch = val_score, epoch
        if epoch - best_epoch >= args.patience:
            break
    trainable.load_state_dict(best_state)
    return log, best_epoch, median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-on", choices=("cgmacros", "bigideas"), default="cgmacros")
    parser.add_argument("--cgmacros", type=Path, default=DEFAULT_CGMACROS, help="CGMacros ZIP or parent directory")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="BIG IDEAs directory")
    parser.add_argument("--test-on-cgmacros", action="store_true", help="Hold out the entire CGMacros cohort")
    parser.add_argument("--cgm-mode", choices=[name for name in CGM_MODES if name != "no_glucose"], default="dense")
    parser.add_argument("--past-time", action="store_true", help="Add hour sine/cosine as past covariates")
    parser.add_argument("--checkpoint", default=BASE_REPO, help="Hugging Face model ID or checkpoint directory")
    parser.add_argument("--trainable", choices=("head", "full"), default="head")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=3, help="Use every Nth eligible training window per person")
    parser.add_argument("--max-windows-per-person", type=int, help="Cap each participant's windows for short checks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Training metrics and compatible checkpoint directory")
    args = parser.parse_args()
    if args.test_on_cgmacros and args.train_on != "bigideas":
        parser.error("--test-on-cgmacros requires --train-on bigideas")
    if args.train_on == "bigideas" and not args.data.is_dir():
        parser.error(f"BIG IDEAs directory missing: {args.data}")
    if min(args.epochs, args.patience, args.batch_size, args.train_stride) < 1:
        parser.error("epochs, patience, batch size and training stride must be positive")
    if (args.max_windows_per_person is not None and args.max_windows_per_person < 1
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("window cap and learning rate must be positive")
    try:
        if version("tirex-2") != TIREX_VERSION:
            parser.error(f"This trainer requires tirex-2=={TIREX_VERSION}")
    except PackageNotFoundError:
        parser.error("Install the pinned dependencies in requirements-tirex2.txt")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cuda_ready = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    device = ("cuda" if cuda_ready else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda_ready:
        parser.error("CUDA requires an Ampere or newer GPU and a CUDA-enabled PyTorch installation")
    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = PROJECT_ROOT / "output" / f"tirex2_{args.train_on}_{args.cgm_mode}_{stamp}"

    samples = load_cohorts(args)
    names = samples.metadata["subject_id"].to_numpy()
    split = participant_split(names, args.seed, args.test_on_cgmacros)
    indices = split_indices(names, split, args.train_stride, args.max_windows_per_person)
    targets = samples.targets[:, LEAD_STEPS, 0]
    test = indices["test"]
    test_weights = subject_weights(names[test])
    counts = {part: len(rows) for part, rows in indices.items()}
    print(f"{device}, {args.trainable}, {args.cgm_mode} | windows {counts}", flush=True)

    model, base = load_backbone(args.checkpoint, device)
    # Use the same non-augmented forward path before and after updating weights.
    median = int(torch.argmin((model.quantiles - 0.5).abs()))
    print("Scoring pretrained weights on the test split.", flush=True)
    pretrained = point_forecasts(model, samples.windows, test, args.batch_size, args.past_time, median)
    log, best_epoch, median = train(model, samples.windows, targets, names, indices, args)
    print("Scoring the best validation checkpoint on the test split.", flush=True)
    tuned = point_forecasts(model, samples.windows, test, args.batch_size, args.past_time, median)

    metrics = []
    for name, pred in (("persistence", samples.anchors[test, None]), ("tirex2_pretrained", pretrained),
                       ("tirex2_finetuned", tuned)):
        rmse, mae = score(targets[test], pred, test_weights)
        for horizon, error, abs_error in zip(HORIZON_MINUTES, rmse, mae):
            metrics.append({"model": name, "horizon_min": horizon, "rmse": error, "mae": abs_error,
                            "n_windows": len(test), "n_subjects": len(split["test"])})

    from safetensors.torch import save_file

    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    copyfile(base / "config.json", checkpoint / "config.json")
    save_file({key: value.detach().to("cpu", copy=True).contiguous() for key, value in model.state_dict().items()},
              checkpoint / "model.safetensors")
    pd.DataFrame(log).to_csv(out / "training.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"settings": settings, "base_checkpoint": str(base), "device": device, "best_epoch": best_epoch,
              "torch_version": torch.__version__, "tirex2_version": TIREX_VERSION,
              "participant_split": split, "window_counts": counts,
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    (out / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"Saved to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
