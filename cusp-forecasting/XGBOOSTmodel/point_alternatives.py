"""Tabular alternatives evaluated on the same residual target and held-out subjects."""

import numpy as np


def fit_alternatives(samples, frame, indices, val_weights, args):
    from catboost import CatBoostRegressor, Pool
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train, val = indices["train"], indices["validation"]
    anchor = samples.anchors
    residual = samples.targets[:, -1, 0] - anchor
    held_out = {part: idx for part, idx in indices.items() if part != "train"}

    ridge_trials = []
    for alpha in (10.0, 100.0, 1000.0):
        ridge = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=alpha))
        ridge.fit(frame.iloc[train], residual[train])
        errors = residual[val] - ridge.predict(frame.iloc[val])
        ridge_trials.append((float(np.sqrt(np.average(errors ** 2, weights=val_weights))), alpha, ridge))
    val_rmse, alpha, ridge = min(ridge_trials, key=lambda trial: trial[0])
    predictions = {"pred_ridge": {part: ridge.predict(frame.iloc[idx]) + anchor[idx]
                                  for part, idx in held_out.items()}}

    # Pool weights are used solely to select the best round by subject-balanced validation RMSE.
    catboost = CatBoostRegressor(iterations=args.xgb_rounds, depth=5, learning_rate=0.045,
                                 l2_leaf_reg=8, random_seed=args.seed, thread_count=args.threads,
                                 allow_writing_files=False, verbose=False)
    catboost.fit(frame.iloc[train], residual[train],
                 eval_set=Pool(frame.iloc[val], residual[val], weight=val_weights),
                 use_best_model=True, early_stopping_rounds=35)
    predictions["pred_catboost"] = {part: catboost.predict(frame.iloc[idx]) + anchor[idx]
                                    for part, idx in held_out.items()}
    errors = residual[val] - (predictions["pred_catboost"]["validation"] - anchor[val])
    reports = [{"model": "ridge", "alpha": alpha, "val_rmse": val_rmse},
               {"model": "catboost", "best_rounds": catboost.tree_count_,
                "val_rmse": float(np.sqrt(np.average(errors ** 2, weights=val_weights)))}]
    return predictions, reports
