"""Chronological bias correction from each participant's resolved CGM forecasts."""

import numpy as np
import pandas as pd

from run_cusp_fusion import HORIZON_MINUTES, subject_weights, timeline_visible


LOOKBACK_HOURS = (2, 6, 24, 72)
MIN_HISTORY = 3


def rolling_bias(observed_at, residuals, origins, lookback_hours, gap_minutes=0):
    """Use residuals that have been observed by each inclusive forecast cutoff."""
    left = np.searchsorted(observed_at, origins - np.timedelta64(lookback_hours, "h"), side="left")
    right = np.searchsorted(observed_at, origins - np.timedelta64(gap_minutes, "m"), side="right")
    right = np.maximum(left, right)
    count = right - left
    sums = np.r_[0., residuals.cumsum()]
    return np.divide(sums[right] - sums[left], count, out=np.zeros(len(origins)), where=count >= MIN_HISTORY), count


def personal_bias(metadata, truth, point, horizon, lookback_hours, same_meal_context=False):
    times = pd.DatetimeIndex(metadata.forecast_time)
    if times.hasnans:
        raise ValueError("Personal calibration requires valid forecast timestamps")
    times = times.to_numpy(dtype="datetime64[ns]")
    subjects = metadata.subject_id.to_numpy()
    meal_age = metadata.minutes_since_meal.to_numpy()
    after_meal = (meal_age > 0) & (meal_age <= 90)
    if truth.shape != (len(times),) or point.shape != truth.shape:
        raise ValueError("Forecasts and measured glucose must align with the forecast timestamps")

    # Fixed sparse schedules describe per-window inputs, not a continuous
    # feedback stream. Never infer access to additional values between slots.
    def setting(key, default):
        if key not in metadata:
            return default
        values = metadata[key].unique()
        if len(values) != 1:
            raise ValueError(f"Mixed {key} in calibration; evaluate scenarios separately")
        return values[0]

    if setting("cgm_mode", "dense") != "dense":
        return np.zeros(len(times)), np.zeros(len(times), dtype=bool)
    gap = int(setting("block_missing_minutes", 0))
    delay = np.timedelta64(horizon, "m")
    available = timeline_visible(subjects, times + delay, float(setting("random_missing_rate", 0)),
                                 int(setting("missing_seed", 0)))
    residual = np.where(available, truth - point, np.nan)
    bias = np.zeros(len(times))
    support = np.zeros(len(times), dtype=bool)
    for subject in np.unique(subjects):
        rows = np.flatnonzero(subjects == subject)
        rows = rows[np.argsort(times[rows])]
        resolved = rows[np.isfinite(residual[rows])]
        estimate, count = rolling_bias(times[resolved] + delay, residual[resolved], times[rows], lookback_hours, gap)
        bias[rows] = estimate
        support[rows] = count >= MIN_HISTORY
        if not same_meal_context:
            continue
        for context in (False, True):
            matching = rows[after_meal[rows] == context]
            previous = resolved[after_meal[resolved] == context]
            matched, count = rolling_bias(times[previous] + delay, residual[previous], times[matching],
                                          lookback_hours, gap)
            available = count >= MIN_HISTORY
            bias[matching[available]] = matched[available]
    return bias, support


def select_calibration(validation_metadata, validation_truth, validation_point, horizon):
    """Fit correction strength and select a history window on validation participants."""
    residual = validation_truth - validation_point
    weights = subject_weights(validation_metadata.subject_id.to_numpy())
    normal = float(np.average(residual ** 2, weights=weights))
    best = {"lookback_hours": LOOKBACK_HOURS[0], "same_meal_context": False,
            "strength": 0., "validation_rmse": float(np.sqrt(normal))}
    for hours in LOOKBACK_HOURS:
        for context in (False, True):
            bias, _ = personal_bias(validation_metadata, validation_truth, validation_point, horizon, hours, context)
            denom = float(np.dot(weights * bias, bias))
            if denom <= 0:
                continue
            strength = float(np.clip(np.dot(weights * bias, residual) / denom, 0., 1.))
            rmse = float(np.sqrt(np.average((residual - strength * bias) ** 2, weights=weights)))
            if rmse < best["validation_rmse"]:
                best.update(lookback_hours=hours, same_meal_context=context,
                            strength=strength, validation_rmse=rmse)
    return best


def calibrate_forecasts(metadata, truth, ordinary_test, members, learned, indices, *,
                        horizons=HORIZON_MINUTES, model="xgboost+tefn"):
    validation, test = indices["validation"], indices["test"]
    validation_metadata = metadata.iloc[validation]
    test_metadata = metadata.iloc[test]
    coefficients = learned.loc[learned.model.eq(model)].set_index(["horizon_min", "member"])["weight"]
    forecasts = ordinary_test.copy()
    details = []
    for i, horizon in enumerate(HORIZON_MINUTES):
        if horizon not in horizons:
            continue
        point = sum(members[name]["validation"][:, i] * weight
                    for name, weight in coefficients.loc[horizon].items())
        settings = select_calibration(validation_metadata, truth[validation, i], point, horizon)
        bias, support = personal_bias(test_metadata, truth[test, i], ordinary_test[:, i], horizon,
                                      settings["lookback_hours"], settings["same_meal_context"])
        forecasts[:, i] += settings["strength"] * bias
        details.append({"horizon_min": horizon, **settings,
                        "test_supported_windows": int(support.sum()),
                        "test_adjusted_windows": int(np.count_nonzero(settings["strength"] * bias))})
    return forecasts, details
