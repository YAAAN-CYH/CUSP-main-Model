"""Single-Dexcom stress test of the optimized 60-minute tabular pipeline."""
from pathlib import Path
import argparse
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_cgmacros_multimodal as cg
from run_cusp_fusion import Samples, apply_cgm_missingness, resolve_offsets, subject_weights, fit_weights
from TEFNmodel.personal_calibration import select_calibration, personal_bias
from XGBOOSTmodel.point_alternatives import fit_alternatives


def subset(data, ix):
    return Samples(data.metadata.iloc[ix].reset_index(drop=True), data.windows[ix],
                   data.targets[ix], data.anchors[ix])


def train_and_score(data, features, static, split, conditions, args, augment=False):
    """Additional scenario rows are prediction-only. No refitting on test data."""
    names = data.metadata.subject_id.to_numpy()
    ix = {role: np.flatnonzero(np.isin(names, ids)) for role, ids in split.items()}
    train, val, blend = (ix[k] for k in ('train','validation','blend'))
    origin = subset(data, ix['test'])
    frames, pieces = [], []
    start = 0
    for i, (label, (rate, gap, seed)) in enumerate(conditions.items()):
        s = apply_cgm_missingness(origin if i else data, rate, gap, seed)
        frame, small = cg.build_frames(s, features, static)[2:]
        if any('libre' in col for col in frame.columns):
            raise AssertionError("Libre leaked into single-sensor matrix")
        if i:
            ix[label] = np.arange(start, start + len(frame))
        pieces.append((s.metadata, s.targets, s.anchors))
        frames.append(frame)
        start += len(frame)
    augmentation = []
    if augment:
        # Keep validation, weight selection and calibration on the dense stream.
        # Replicate only training people, with equal window counts per scenario.
        training = subset(data, train)
        augmentation = [(0.3, 0, 1103), (0, 30, 1103), (0, 60, 1103),
                        (0, 120, 1103), (0, 240, 1103)]
        for rate, gap, seed in augmentation:
            s = apply_cgm_missingness(training, rate, gap, seed)
            frame = cg.build_frames(s, features, static)[2]
            pieces.append((s.metadata, s.targets, s.anchors))
            frames.append(frame)
            ix['train'] = np.r_[ix['train'], np.arange(start, start + len(frame))]
            start += len(frame)
        train = ix['train']
    frame = pd.concat(frames, ignore_index=True)
    meta, targets, anchors = zip(*pieces)
    # Windows have already been reduced to a frame. No model below reads the time series.
    inputs = Samples(pd.concat(meta, ignore_index=True), None, np.concatenate(targets), np.concatenate(anchors))
    samples = resolve_offsets(inputs, train)
    truth = samples.targets[:, -1, 0].astype(float)
    vw = subject_weights(names[val])
    settings = SimpleNamespace(seed=args.seed, threads=4, xgb_rounds=600)
    xgb, selected = cg.best(cg.xgb_candidates(samples, frame, small, ix, vw, settings))
    other, reports = fit_alternatives(samples, frame, ix, vw, settings)
    cat = other['pred_catboost']
    members = [xgb, cat, other['pred_ridge']]
    weights = fit_weights(truth[blend], [p['blend'] for p in members], names[blend])
    pred = {k: np.column_stack([p[k] for p in members]) @ weights for k in cat}
    config = dict(split=split, models=[selected, *reports], weights=weights.tolist(),
                  protocol='timeline_v2', sensor='single', horizon=60, seed=args.seed,
                  fit_condition='augmented' if augment else next(iter(conditions)),
                  augmentation=augmentation, scenarios=conditions, calibration={})
    models = {'ensemble': pred, 'catboost': cat}
    for name, point in models.items():
        config['calibration'][name] = select_calibration(inputs.metadata.iloc[val], truth[val], point['validation'], 60)
    outputs = []
    for i, label in enumerate(conditions):
        key = label if i else 'test'
        rows = ix[key]
        out = inputs.metadata.iloc[rows].copy()
        out['condition'] = label
        out['target_time'] = out.forecast_time + pd.Timedelta(minutes=60)
        out['actual'] = truth[rows]
        out['persistence_or_train_mean'] = samples.anchors[rows]
        for name, point in models.items():
            cfg = config['calibration'][name]
            bias, support = personal_bias(out, truth[rows], point[key], 60, cfg['lookback_hours'],
                                          cfg['same_meal_context'])
            out[name+'_raw'] = point[key]
            out[name] = point[key] + cfg['strength']*bias
            out[name+'_support'] = support
        outputs.append(out)
    return pd.concat(outputs, ignore_index=True), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cgmacros', type=Path, default=cg.tirex.DEFAULT_CGMACROS)
    parser.add_argument('--out', type=Path, default=ROOT/'output'/'embc_v2'/'cg60')
    parser.add_argument('--seed', type=int, default=321)
    parser.add_argument('--missing-seeds', nargs='+', type=int, default=[2026,2027,2028])
    parser.add_argument('--retrain', nargs='*', default=['mcar10_s2026','mcar30_s2026','mcar50_s2026',
                                                         'gap30','gap60','gap120'])
    parser.add_argument('--augmented-only', action='store_true')
    args = parser.parse_args()
    conditions = {'dense': (0,0,2026)}
    for seed in args.missing_seeds:
        for rate in (10,30,50):
            conditions[f'mcar{rate}_s{seed}'] = (rate/100,0,seed)
    for gap in (30,60,120,240):
        conditions[f'gap{gap}'] = (0,gap,2026)
    if set(args.retrain) - conditions.keys():
        parser.error('Unknown retrain condition. Check --missing-seeds.')
    archive = args.cgmacros / cg.ZIP_NAME if args.cgmacros.is_dir() else args.cgmacros
    print('Loading CGMacros', flush=True)
    grids, baseline, _ = cg.load_cgmacros(archive)
    samples, features, split, _ = cg.prepare_windows(grids, 8, 6, args.seed, single_cgm=True)
    del grids
    static = cg.baseline_features(baseline, split['train'], sorted(set(samples.metadata.subject_id)))
    args.out.mkdir(parents=True, exist_ok=True)
    for case in (['augmented'] if args.augmented_only else ['dense', 'augmented', *args.retrain]):
        print('Fitting', case, flush=True)
        scenarios = conditions if case in ('dense','augmented') else {case: conditions[case]}
        out, cfg = train_and_score(samples, features, static, split, scenarios, args, case == 'augmented')
        assert np.isfinite(out[['actual','ensemble','catboost']]).all().all()
        out.to_parquet(args.out/f'{case}.parquet', index=False)
        (args.out/f'{case}.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        print('Completed', case, len(out), flush=True)


if __name__ == '__main__':
    main()
